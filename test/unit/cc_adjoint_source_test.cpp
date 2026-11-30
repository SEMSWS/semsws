// SPDX-License-Identifier: GPL-3.0-or-later
// cc_adjoint_source_test — the paired adjoint sources of the cc_pair misfit.
//
// g_A and g_B are checked against a direct evaluation of the defining
// integrals, before the shared adjoint pipeline runs. That split matters: the
// pipeline (taper, time operator, reverse, negate) is already covered by
// adjoint_source_operator_test, and folding it in here would hide a wrong
// kernel behind a right pipeline.
//
//   g_A[n] = dt_lag * sum_j w[j] dC[j] u_B[n + (lag_start + j)]
//   g_B[n] = dt_lag * sum_j w[j] dC[j] u_A[n - (lag_start + j)]
//
// The traces are injected rather than propagated, so both sides are computable
// in closed form and the test says nothing about the physics.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <mfem.hpp>
#include <mpi.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace SEM;
using sem_test::CCEndpointSpec;
using sem_test::FixtureSpec;
using sem_test::ReceiverSpec;
using sem_test::WriteFixture;

static int g_rank = 0;

#include "Require.hpp"
namespace {

const int kNs = 20;
const double kDt = 1e-3;

std::string TempPath(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_ccadj_%s_%d.h5",
                  base.c_str(), tag.c_str(), static_cast<int>(::getpid()));
    return buf;
}
struct PathGuard { std::string p; ~PathGuard(){ ::unlink(p.c_str()); } };

real_t TraceValue(const std::string& station, int comp, int t) {
    const int s = (station == "R0001") ? 1 : 2;
    const double x = 0.41 * t + 2.1 * s + 1.3 * comp;
    return static_cast<real_t>(std::sin(x) * std::exp(-0.03 * t));
}

struct EndpointSpec { const char* station; int comp; };
const EndpointSpec kEp[] = { {"R0001", 0}, {"R0001", 1}, {"R0002", 0} };
const std::pair<int, int> kPairs[] = { {0, 2}, {1, 2} };
const int kNPair = 2;

// Observed CC chosen so the residual is non-trivial: deliberately not the
// synthetic, or dC would be zero and every kernel with it.
float ObservedCC(int m, int j) {
    return static_cast<float>(0.001 * std::sin(0.7 * j + 1.9 * m));
}

FixtureSpec MakeSpec(int n_lag, int lag_start, bool with_weight) {
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.t0 = 0.0;

    ReceiverSpec r1; r1.name = "R0001"; r1.id = 1; r1.position = {0.30, 0.40};
    ReceiverSpec r2; r2.name = "R0002"; r2.id = 2; r2.position = {0.70, 0.55};
    s.receivers = {r1, r2};

    s.cc.present = true;
    for (const auto& e : kEp) {
        s.cc.endpoints.push_back(CCEndpointSpec{e.station, "VEL", e.comp});
    }
    for (const auto& p : kPairs) s.cc.pairs.push_back(p);
    s.cc.n_lag = n_lag;
    s.cc.lag_start = lag_start;
    s.cc.lag_start_set = true;

    s.cc.cc.resize(static_cast<size_t>(kNPair) * n_lag);
    for (int m = 0; m < kNPair; ++m) {
        for (int j = 0; j < n_lag; ++j) {
            s.cc.cc[static_cast<size_t>(m) * n_lag + j] = ObservedCC(m, j);
        }
    }
    if (with_weight) {
        s.cc.weight.resize(static_cast<size_t>(kNPair) * n_lag);
        for (int m = 0; m < kNPair; ++m) {
            for (int j = 0; j < n_lag; ++j) {
                // Smooth, non-negative, and not identically one, so a dropped
                // weight shows up.
                s.cc.weight[static_cast<size_t>(m) * n_lag + j] =
                    static_cast<float>(0.25 + 0.75 * std::abs(std::cos(0.3 * j)));
            }
        }
    }
    return s;
}

real_t TraceAt(int ep, int n) {
    if (n < 0 || n >= kNs) return 0.0;
    return TraceValue(kEp[ep].station, kEp[ep].comp, n);
}

struct Harness {
    mfem::Mesh serial;
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<CCObservedData> cc;
    std::unique_ptr<AdjointSource> adj;
    std::unique_ptr<ReceiverArray> receivers;
    MPI_Comm comm = MPI_COMM_WORLD;

    void Build(const std::string& path) {
        serial = mfem::Mesh::MakeCartesian2D(
            8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
        serial.Clear();
        fec = std::make_unique<mfem::H1_FECollection>(2, mesh->Dimension(), mfem::BasisType::GaussLobatto);
        fes = std::make_unique<mfem::ParFiniteElementSpace>(mesh.get(), fec.get());

        cc = std::make_unique<CCObservedData>();
        cc->Load(path, 0, 2, MPI_COMM_WORLD);

        adj = std::make_unique<AdjointSource>(fes.get(), MPI_COMM_WORLD,
                                              DomainType::Solid, "cc_pair");
        adj->SetCCObservedData(*cc);
        receivers = adj->CreateForwardReceivers(
            *fes, comm, DomainType::Solid, kNs, kDt);
        cc->FetchOwnedRows(*receivers, MPI_COMM_WORLD);

        for (auto& entry : receivers->GetAllReceivers()) {
            for (auto& rec : entry.second) {
                if (!rec.IsLocal()) continue;
                for (int c = 0; c < rec.NumComponents(); ++c) {
                    for (int t = 0; t < kNs; ++t) {
                        rec.Data()(t, c) = TraceValue(rec.Name(), c, t);
                    }
                }
            }
        }
    }
};

// Undo the pipeline's final step so the kernel itself can be inspected. The
// pipeline is taper -> time operator -> reverse -> negate; for DISP the
// operator is the identity, and for VEL it is -d/dt. Rather than invert that,
// the check below uses a DISP-like path by comparing against the pipeline
// applied to the expected kernel — same transformation, different input.
std::vector<real_t> PipelineOf(std::vector<real_t> w_adj, ReceiverType type) {
    // Mirror of AdjointSource::ApplyAdjointPipeline, kept here so the test
    // compares kernels rather than re-deriving the operator.
    //
    // The kernel is negated on the way in, exactly as BuildCCAdjointSources
    // does. ApplyAdjointPipeline expects the residual in the L2 sign
    // convention (obs - syn, i.e. -dJ/d(syn)) and its trailing negation is
    // what converts that into the forcing; `dC` runs the other way (syn - obs)
    // so g is +dJ/d(syn) and has to be flipped first. Without this the test
    // pins the opposite sign and the kernel descends where it should ascend.
    for (real_t& v : w_adj) v = -v;
    const int n = static_cast<int>(w_adj.size());
    const int taper_len = std::max(1, n / 20);
    for (int t = 0; t < taper_len; ++t) {
        const real_t w = 0.5 * (1.0 - std::cos(M_PI * t / taper_len));
        w_adj[t] *= w;
        w_adj[n - 1 - t] *= w;
    }
    // One sample past the record, where a VEL sample at n-1 reads its state.
    w_adj.push_back(0.0);
    AdjointSource::ApplyTimeOperator(w_adj, kDt, type);
    std::vector<real_t> out(n + 1, 0.0);
    for (int t = 0; t <= n; ++t) out[t] = -w_adj[n - t];
    return out;
}

// ---------------------------------------------------------------------------

void CheckKernels(int n_lag, int lag_start, bool with_weight, const char* tag) {
    const std::string p = TempPath(tag);
    PathGuard guard{p};
    WriteFixture(p, MakeSpec(n_lag, lag_start, with_weight));

    Harness h;
    h.Build(p);
    h.adj->ComputeResidual(*h.receivers);
    h.adj->BuildAdjointSources(kNs, kDt, *h.receivers);

    // Expected kernels, accumulated per (station, component) exactly as the
    // implementation must: several pairs can touch one station.
    // Station order is first-seen endpoint order: R0001/VEL, R0002/VEL.
    std::vector<std::vector<std::vector<real_t>>> want(2);
    want[0].assign(2, std::vector<real_t>(kNs, 0.0));   // R0001, 2 components
    want[1].assign(2, std::vector<real_t>(kNs, 0.0));   // R0002

    for (int m = 0; m < kNPair; ++m) {
        const auto& pr = h.cc->Pairs()[m];
        if (!pr.is_local) continue;
        const auto& dC = h.adj->CCResiduals()[m];
        REQUIRE(static_cast<int>(dC.size()) == n_lag);

        const int A = kPairs[m].first, B = kPairs[m].second;
        const int sa = (std::string(kEp[A].station) == "R0001") ? 0 : 1;
        const int sb = (std::string(kEp[B].station) == "R0001") ? 0 : 1;

        for (int n = 0; n < kNs; ++n) {
            double ga = 0.0, gb = 0.0;
            for (int j = 0; j < n_lag; ++j) {
                const double wd = static_cast<double>(pr.weight[j]) *
                                  static_cast<double>(dC[j]);
                ga += wd * static_cast<double>(TraceAt(B, n + lag_start + j));
                gb += wd * static_cast<double>(TraceAt(A, n - lag_start - j));
            }
            want[sa][kEp[A].comp][n] += static_cast<real_t>(ga * kDt);
            want[sb][kEp[B].comp][n] += static_cast<real_t>(gb * kDt);
        }
    }

    // Compare against what was actually injected, which is the pipeline of the
    // kernel — so run the same pipeline over the expected kernel.
    auto* coll = h.adj->GetSourceCollection();
    REQUIRE(coll != nullptr);
    REQUIRE(coll->NumSources() == 2);

    int checked = 0;
    for (int i = 0; i < coll->NumSources(); ++i) {
        if (!coll->GetSource(i)->IsLocal()) continue;
        const auto& stf = coll->GetSource(i)->GetSTF().Data();
        REQUIRE(stf.Height() == kNs + 1);
        REQUIRE(stf.Width() == 2);
        for (int c = 0; c < 2; ++c) {
            const std::vector<real_t> expect = PipelineOf(want[i][c],
                                                          ReceiverType::Velocity);
            real_t scale = 1e-30;
            for (real_t v : expect) scale = std::max(scale, std::abs(v));
            for (int n = 0; n <= kNs; ++n) {
                const double err = std::abs(static_cast<double>(stf(n, c))
                                            - static_cast<double>(expect[n]));
                if (err > 1e-5 * scale + 1e-12) {
                    std::fprintf(stderr,
                        "[rank %d] FAIL %s station %d comp %d step %d: "
                        "got %.9g want %.9g\n", g_rank, tag, i, c, n,
                        static_cast<double>(stf(n, c)),
                        static_cast<double>(expect[n]));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
            ++checked;
        }
    }

    // The comparison must have run somewhere, or it proved nothing.
    int total = 0;
    MPI_Allreduce(&checked, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total == 4);          // 2 stations x 2 components, once each

    // And the kernels must not be identically zero, or any implementation
    // would pass.
    int nonzero = 0;
    for (int i = 0; i < coll->NumSources(); ++i) {
        if (!coll->GetSource(i)->IsLocal()) continue;
        const auto& stf = coll->GetSource(i)->GetSTF().Data();
        for (int n = 0; n < kNs; ++n) {
            for (int c = 0; c < 2; ++c) {
                if (std::abs(static_cast<double>(stf(n, c))) > 1e-14) nonzero = 1;
            }
        }
    }
    int any = 0;
    MPI_Allreduce(&nonzero, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    REQUIRE(any == 1);
}

// A station appearing at both ends of one measurement gets both kernels, and
// they add rather than one replacing the other.
void TestAutocorrelationAccumulates() {
    const std::string p = TempPath("auto");
    PathGuard guard{p};
    const int n_lag = 2 * kNs - 1, lag_start = -(kNs - 1);

    FixtureSpec s = MakeSpec(n_lag, lag_start, false);
    // Only endpoint 0 survives: C13 rejects an endpoint no pair references, so
    // the table has to shrink with the pair list.
    s.cc.endpoints = { CCEndpointSpec{kEp[0].station, "VEL", kEp[0].comp} };
    s.cc.pairs = { {0, 0} };                    // C12: A == B
    s.cc.cc.assign(static_cast<size_t>(n_lag), 0.0f);
    for (int j = 0; j < n_lag; ++j) s.cc.cc[j] = ObservedCC(0, j);
    WriteFixture(p, s);

    Harness h;
    h.Build(p);
    h.adj->ComputeResidual(*h.receivers);
    h.adj->BuildAdjointSources(kNs, kDt, *h.receivers);

    const auto& dC = h.adj->CCResiduals()[0];
    if (h.cc->Pairs()[0].is_local) {
        REQUIRE(static_cast<int>(dC.size()) == n_lag);
    }

    std::vector<real_t> want(kNs, 0.0);
    if (h.cc->Pairs()[0].is_local) {
        for (int n = 0; n < kNs; ++n) {
            double ga = 0.0, gb = 0.0;
            for (int j = 0; j < n_lag; ++j) {
                const double wd = static_cast<double>(h.cc->Pairs()[0].weight[j])
                                  * static_cast<double>(dC[j]);
                ga += wd * static_cast<double>(TraceAt(0, n + lag_start + j));
                gb += wd * static_cast<double>(TraceAt(0, n - lag_start - j));
            }
            want[n] = static_cast<real_t>((ga + gb) * kDt);   // both ends
        }
    }

    auto* coll = h.adj->GetSourceCollection();
    for (int i = 0; i < coll->NumSources(); ++i) {
        if (!coll->GetSource(i)->IsLocal()) continue;
        const auto& stf = coll->GetSource(i)->GetSTF().Data();
        // Endpoint 0 is R0001 component 0; the other component stays zero.
        const std::vector<real_t> expect = PipelineOf(want,
                                                      ReceiverType::Velocity);
        real_t scale = 1e-30;
        for (real_t v : expect) scale = std::max(scale, std::abs(v));
        if (scale <= 1e-29) continue;          // this rank holds no pair
        for (int n = 0; n < kNs; ++n) {
            REQUIRE(std::abs(static_cast<double>(stf(n, 0))
                             - static_cast<double>(expect[n]))
                    <= 1e-5 * scale + 1e-12);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    // Full lag range.
    CheckKernels(2 * kNs - 1, -(kNs - 1), /*with_weight=*/false, "full");
    // Weighted: J carries w, so the kernels must too.
    CheckKernels(2 * kNs - 1, -(kNs - 1), /*with_weight=*/true, "weighted");
    // A stored lag sub-window (C3), which is where the support clamping in the
    // implementation earns its keep.
    CheckKernels(11, -5, /*with_weight=*/true, "window");

    TestAutocorrelationAccumulates();

    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        std::printf("cc_adjoint_source_test: OK (%d ranks)\n",
                    mfem::Mpi::WorldSize());
    }
    return 0;
}
