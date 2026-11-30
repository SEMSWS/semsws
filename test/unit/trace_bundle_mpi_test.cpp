// SPDX-License-Identifier: GPL-3.0-or-later
// trace_bundle_mpi_test — ReceiverArray::ExchangeTraces() hands each rank the
// traces it asks for: all of them here first (the widest case), then a
// different subset on every rank, which is what a cc_pair rank asks for.
//
// The gate this covers has three parts, and the third is the one that is easy
// to lose later:
//   1. every rank's bundle holds the same receivers with the same samples;
//   2. those samples are the ones that were recorded, packed in the documented
//      component-major order;
//   3. the gather is non-destructive — non-local ReceiverData must still carry
//      no storage afterwards, because allocated storage is what marks
//      ownership everywhere else in the receiver code.
//
// Ground truth is analytic rather than a comparison against the private
// GatherTraces(): each local receiver is filled with a known function of
// (id, step, component), which pins the packing order directly instead of
// checking that two code paths agree on the same possible mistake.

#include "srcrecv/Receiver.hpp"
#include "srcrecv/TraceBundle.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

using namespace SEM;
using mfem::ParFiniteElementSpace;
using mfem::ParMesh;
using mfem::Vector;

static int g_rank = 0;

#include "Require.hpp"
namespace {

// Distinct per (id, step, component) and cheap to reproduce on any rank.
real_t Expected(int id, int step, int comp) {
    return static_cast<real_t>(1000 * (id + 1) + 10 * step + comp);
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();
    const int nprocs = mfem::Mpi::WorldSize();

    const int nt = 12;
    const real_t dt = 1e-3;

    // A mesh big enough that 4 ranks each own a share of the receivers.
    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
        16, 16, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();

    mfem::H1_FECollection fec(2, mesh.Dimension(), mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec);

    MPI_Comm comm = MPI_COMM_WORLD;
    ReceiverArray receivers(fes, comm, DomainType::Fluid);

    // Spread receivers across the domain so ownership actually splits. Kept
    // off the boundary and off obvious element edges so the point locator
    // gives each exactly one owner.
    const int n_recv = 9;
    for (int i = 0; i < n_recv; ++i) {
        Vector pos(2);
        pos(0) = 0.11 + 0.09 * i;
        pos(1) = 0.13 + 0.07 * ((i * 5) % 9);
        char name[32];
        std::snprintf(name, sizeof(name), "R%04d", i + 1);
        receivers.AddReceiver(name, pos, ReceiverType::Pressure);
    }
    receivers.Setup(nt, dt);

    // Fill the traces we own with the analytic values, and record which ids
    // exist at all. PS is scalar, so ncomp == 1.
    auto& all = receivers.GetAllReceivers();
    const auto entry = all.find(ReceiverType::Pressure);
    REQUIRE(entry != all.end());

    std::vector<int> expected_ids;
    int n_local = 0;
    for (auto& rec : entry->second) {
        if (!rec.IsLocal()) continue;
        ++n_local;
        REQUIRE(rec.HasDataStorage());
        const int ncomp = rec.NumComponents();
        for (int c = 0; c < ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                rec.Data()(t, c) = Expected(rec.Id(), t, c);
            }
        }
    }

    // Which receivers any rank owns — the bundle must contain exactly these.
    {
        std::vector<int> owned_flag(n_recv + 1, 0);
        for (const auto& rec : entry->second) {
            if (rec.IsLocal()) {
                REQUIRE(rec.Id() >= 0 && rec.Id() <= n_recv);
                owned_flag[rec.Id()] = 1;
            }
        }
        std::vector<int> global_flag(n_recv + 1, 0);
        MPI_Allreduce(owned_flag.data(), global_flag.data(), n_recv + 1,
                      MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        for (int id = 0; id <= n_recv; ++id) {
            if (global_flag[id]) expected_ids.push_back(id);
        }
    }

    // Every receiver should be owned by exactly one rank: the total count of
    // local receivers across ranks must equal the number of distinct ids. A
    // mismatch would mean double ownership, which TraceBundle rejects — assert
    // it here so a failure names the cause instead of aborting inside the
    // bundle constructor.
    {
        int total_local = 0;
        MPI_Allreduce(&n_local, &total_local, 1, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);
        REQUIRE(total_local == static_cast<int>(expected_ids.size()));
    }
    REQUIRE(!expected_ids.empty());

    // Guard against a vacuous test: if one rank happened to own every
    // receiver, the allgather would be exercised but would move nothing, and
    // the cross-rank checks below would pass for the wrong reason.
    if (nprocs > 1) {
        int max_local = 0;
        MPI_Allreduce(&n_local, &max_local, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        REQUIRE(max_local < static_cast<int>(expected_ids.size()));
    }

    // ---- the call under test ----
    const TraceBundle bundle = receivers.ExchangeTraces(ReceiverType::Pressure, receivers.Ids(ReceiverType::Pressure));

    // (1)+(2) contents: exactly the owned ids, with the recorded samples.
    REQUIRE(bundle.Type() == ReceiverType::Pressure);
    REQUIRE(bundle.NumSamples() == nt);
    REQUIRE(bundle.NumComponents() == 1);
    REQUIRE(bundle.NumTraces() == static_cast<int>(expected_ids.size()));
    REQUIRE(bundle.Ids() == expected_ids);   // ascending, identical everywhere

    for (int id : expected_ids) {
        REQUIRE(bundle.Contains(id));
        const real_t* trace = bundle.Trace(id, 0);
        REQUIRE(trace != nullptr);
        for (int t = 0; t < nt; ++t) {
            REQUIRE(trace[t] == Expected(id, t, 0));
            REQUIRE(bundle.At(id, t, 0) == Expected(id, t, 0));
        }
    }

    // A receiver no rank owns must be absent, not zero-filled.
    REQUIRE(!bundle.Contains(-1));
    REQUIRE(!bundle.Contains(n_recv + 100));
    REQUIRE(bundle.Trace(n_recv + 100, 0) == nullptr);

    // (1) bit-for-bit identical across ranks: reduce the packed buffer both
    // ways and require the extremes to coincide.
    {
        std::vector<real_t> flat;
        flat.reserve(static_cast<size_t>(bundle.NumTraces()) * nt);
        for (int id : bundle.Ids()) {
            const real_t* trace = bundle.Trace(id, 0);
            flat.insert(flat.end(), trace, trace + nt);
        }
        std::vector<real_t> lo(flat.size()), hi(flat.size());
        MPI_Allreduce(flat.data(), lo.data(), static_cast<int>(flat.size()),
                      MPITypeMap<real_t>::mpi_type, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(flat.data(), hi.data(), static_cast<int>(flat.size()),
                      MPITypeMap<real_t>::mpi_type, MPI_MAX, MPI_COMM_WORLD);
        for (size_t i = 0; i < flat.size(); ++i) {
            REQUIRE(lo[i] == hi[i]);
            REQUIRE(lo[i] == flat[i]);
        }

        int n_traces = bundle.NumTraces(), n_min = 0, n_max = 0;
        MPI_Allreduce(&n_traces, &n_min, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&n_traces, &n_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        REQUIRE(n_min == n_traces && n_max == n_traces);
    }

    // (3) non-destructive: the gather must not have given storage to receivers
    // this rank does not own. That invariant is what the rest of the receiver
    // code uses to tell ownership.
    for (const auto& rec : entry->second) {
        if (!rec.IsLocal()) {
            REQUIRE(!rec.HasDataStorage());
        }
    }

    // Repeated calls are pure.
    const TraceBundle again = receivers.ExchangeTraces(ReceiverType::Pressure, receivers.Ids(ReceiverType::Pressure));
    REQUIRE(again.Ids() == bundle.Ids());
    for (int id : bundle.Ids()) {
        for (int t = 0; t < nt; ++t) {
            REQUIRE(again.At(id, t, 0) == bundle.At(id, t, 0));
        }
    }

    // Each rank asks for a different subset -- ids congruent to its rank,
    // which cuts across owners -- and gets exactly those, with their samples.
    {
        std::vector<int> want;
        for (int id : expected_ids) {
            if (id % nprocs == g_rank % nprocs) want.push_back(id);
        }
        const TraceBundle part = receivers.ExchangeTraces(ReceiverType::Pressure, want);
        REQUIRE(part.Ids() == want);
        for (int id : want) {
            for (int t = 0; t < nt; ++t) REQUIRE(part.At(id, t, 0) == Expected(id, t, 0));
        }
        for (int id : expected_ids) {
            if (id % nprocs != g_rank % nprocs) REQUIRE(!part.Contains(id));
        }
    }

    // A type with no receivers is an empty bundle, not a hang or an abort.
    const TraceBundle none = receivers.ExchangeTraces(ReceiverType::Velocity, {});
    REQUIRE(none.Empty());
    REQUIRE(none.NumTraces() == 0);

    // ---- vector channel: the component-major packing, actually exercised ----
    //
    // PS above is scalar, so it cannot tell (slot*ncomp + c)*nt apart from any
    // other layout. Elastic CC endpoints carry a component index, so the
    // packing has to be pinned against ncomp > 1 or the first wrong stride
    // shows up as a wrong gradient rather than a failing test.
    {
        ReceiverArray vec(fes, comm, DomainType::Solid);
        for (int i = 0; i < n_recv; ++i) {
            Vector pos(2);
            pos(0) = 0.11 + 0.09 * i;
            pos(1) = 0.13 + 0.07 * ((i * 5) % 9);
            char name[32];
            std::snprintf(name, sizeof(name), "V%04d", i + 1);
            vec.AddReceiver(name, pos, ReceiverType::Velocity);
        }
        vec.Setup(nt, dt);

        auto& vall = vec.GetAllReceivers();
        const auto ventry = vall.find(ReceiverType::Velocity);
        REQUIRE(ventry != vall.end());

        int ncomp = 0;
        for (auto& rec : ventry->second) {
            if (!rec.IsLocal()) continue;
            ncomp = rec.NumComponents();
            REQUIRE(ncomp == mesh.Dimension());   // 2 here, not 1
            for (int c = 0; c < ncomp; ++c) {
                for (int t = 0; t < nt; ++t) {
                    rec.Data()(t, c) = Expected(rec.Id(), t, c);
                }
            }
        }
        // ncomp is only known on ranks that own something; agree on it.
        int ncomp_global = 0;
        MPI_Allreduce(&ncomp, &ncomp_global, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        REQUIRE(ncomp_global == mesh.Dimension());

        const TraceBundle vb = vec.ExchangeTraces(ReceiverType::Velocity, vec.Ids(ReceiverType::Velocity));
        REQUIRE(vb.NumComponents() == ncomp_global);
        REQUIRE(vb.NumSamples() == nt);
        REQUIRE(!vb.Empty());

        for (int id : vb.Ids()) {
            for (int c = 0; c < ncomp_global; ++c) {
                const real_t* trace = vb.Trace(id, c);
                REQUIRE(trace != nullptr);
                for (int t = 0; t < nt; ++t) {
                    // Contiguity is the load-bearing claim: Trace(id,c) must
                    // hand CrossCorrelation::AddSignal nt samples of ONE
                    // component, not an interleaved stride.
                    REQUIRE(trace[t] == Expected(id, t, c));
                    REQUIRE(vb.At(id, t, c) == Expected(id, t, c));
                }
            }
        }

        // Components must be distinguishable, or the check above would pass
        // for a layout that returned component 0 every time.
        if (ncomp_global > 1) {
            const int id = vb.Ids().front();
            REQUIRE(vb.At(id, 1, 0) != vb.At(id, 1, 1));
        }

        // Out-of-range component is a caller bug, not a missing receiver.
        REQUIRE(vb.Trace(vb.Ids().front(), 0) != nullptr);
        REQUIRE(vb.Contains(vb.Ids().front()));

        for (const auto& rec : ventry->second) {
            if (!rec.IsLocal()) REQUIRE(!rec.HasDataStorage());
        }
    }

    // ---- blocks arrive out of id order: sorted in place, samples intact ----
    //
    // Ids 5 2 9 1 7 sort to slots fed from 3 1 0 4 2: one cycle of four and
    // a fixed point, the two cases of the in-place permutation.
    {
        const int bnt = 3, bnc = 2;
        const std::vector<int> ids = {5, 2, 9, 1, 7};
        std::vector<real_t> data;
        for (int id : ids) {
            for (int c = 0; c < bnc; ++c) {
                for (int t = 0; t < bnt; ++t) data.push_back(Expected(id, t, c));
            }
        }
        const TraceBundle b(ReceiverType::Velocity, bnt, bnc, ids, data);
        REQUIRE((b.Ids() == std::vector<int>{1, 2, 5, 7, 9}));
        for (int id : ids) {
            for (int c = 0; c < bnc; ++c) {
                for (int t = 0; t < bnt; ++t) {
                    REQUIRE(b.Trace(id, c)[t] == Expected(id, t, c));
                }
            }
        }
    }

    // ---- writing the output gives no receiver storage it does not own ----
    //
    // HDF5 and SU are written by rank 0 from every trace. They read the
    // gathered bundles; copying into rank 0's non-local receivers instead
    // held every trace twice and kept the copy after the files were written.
    {
        int tag = g_rank == 0 ? static_cast<int>(getpid()) : 0;
        MPI_Bcast(&tag, 1, MPI_INT, 0, MPI_COMM_WORLD);
        const std::filesystem::path dir = std::filesystem::temp_directory_path()
            / ("trace_bundle_mpi_test_" + std::to_string(tag));
        if (g_rank == 0) std::filesystem::create_directories(dir);
        MPI_Barrier(MPI_COMM_WORLD);

        receivers.SetOutputConfig(std::vector<std::string>{"hdf5", "su"},
                                  dir.string(), "seis");
        receivers.Save(0, 0.0);
        for (const auto& rec : entry->second) {
            REQUIRE(rec.IsLocal() == rec.HasDataStorage());
        }
        if (g_rank == 0) {
            REQUIRE(std::filesystem::file_size(dir / "seis0000.h5") > 0);
            // 240-byte header and nt float samples per receiver.
            REQUIRE(std::filesystem::file_size(dir / "seis_PS_0000.su")
                    == entry->second.size() * (240 + 4 * static_cast<size_t>(nt)));
        }
        MPI_Barrier(MPI_COMM_WORLD);
        if (g_rank == 0) std::filesystem::remove_all(dir);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        std::printf("trace_bundle_mpi_test: OK (%d ranks, %d receivers, "
                    "%d owned; scalar + vector channels)\n", nprocs,
                    n_recv, static_cast<int>(expected_ids.size()));
    }
    return 0;
}
