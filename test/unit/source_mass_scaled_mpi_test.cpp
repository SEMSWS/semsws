// SPDX-License-Identifier: GPL-3.0-or-later
// source_mass_scaled_mpi_test — PointSourceCollection::InternalAcceleration
// subtracts M^-1 F where the acoustic sources are, and nowhere else:
//   got[d] = a[d] + l[d],  l = P P^T (sum over active sources of
//                               -m_inv[dof_k] * shape_k / kappa * stf(step))
// the sum over every copy of a dof that the assembly forms, so a source on a
// partition seam reaches the neighbour's copies too. Every other entry is a's,
// bit for bit: a -0.0 in `a` stays -0.0. That is what tells a correction
// restricted to the sources' dofs from one that adds a zero vector everywhere,
// which turns every -0.0 into +0.0.
//
// The reference forms l from the sources' public geometry with the assembly's
// own P^T and P. To the sum's rounding (compiled apart, FMAs may differ).
// Covered: several sources sharing an element, a source on a seam (required at
// more than one rank), STFs of different lengths and with zeros, steps past
// every STF, the active-source filter, and SetSTF and ScaleAmplitude after the
// first call. On the cpu and on mfem's debug device; ctest runs both.

#include "srcrecv/Source.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace SEM;
using mfem::Array;
using mfem::DenseMatrix;
using mfem::ParFiniteElementSpace;
using mfem::ParMesh;
using mfem::Vector;

static int g_rank = 0;

#include "Require.hpp"

namespace {

constexpr int kNt = 9;
constexpr real_t kKappa = 4.0;  // a power of two, so 1/kappa is exact

real_t Sample(int src, int step, int round) {
    if ((step + src) % 4 == 3) return 0.0;
    return static_cast<real_t>(std::cos(0.7 * step + 1.1 * src) * (1.0 + 0.5 * round));
}

SourceTimeFunction MakeSTF(int src, int nt, int round) {
    DenseMatrix m(nt, 1);
    for (int t = 0; t < nt; ++t) { m(t, 0) = Sample(src, t, round); }
    return SourceTimeFunction(m, 1e-3);
}

// The acceleration the correction starts from: a -0.0 at every third dof.
real_t Background(int dof) {
    return dof % 3 == 0 ? real_t(-0.0) : static_cast<real_t>(0.01 * std::sin(0.3 * dof));
}

real_t InverseMass(int dof) { return static_cast<real_t>(1.0 + 0.25 * std::cos(0.2 * dof)); }

void Check(ParFiniteElementSpace& fes, PointSourceCollection& sources,
           const std::vector<int>& nt, int active, int round, real_t scale, const char* label) {
    const int n = fes.GetVSize();
    Vector a(n), m_inv(n), scratch;
    a.UseDevice(true);
    m_inv.UseDevice(true);
    {
        real_t* ha = a.HostWrite();
        real_t* hm = m_inv.HostWrite();
        for (int i = 0; i < n; ++i) { ha[i] = Background(i); hm[i] = InverseMass(i); }
    }
    for (int step = 0; step < kNt + 2; ++step) {
        const Vector& got_v = sources.InternalAcceleration(step, &m_inv, a, scratch);

        // The reference: the old zeroed vector, P^T, P.
        const real_t* ha = a.HostRead();
        const real_t* hm = m_inv.HostRead();
        Vector l(n), mag(n), t(fes.GetTrueVSize());
        l = 0.0;
        mag = 0.0;
        for (int s = 0; s < sources.NumSources(); ++s) {
            const PointSourceBase& src = *sources.GetSource(s);
            if ((active >= 0 && s != active) || !src.IsLocal()) continue;
            const real_t v = step < nt[s] ? Sample(s, step, round) * scale : 0.0;
            if (v == 0.0) continue;
            const mfem::FiniteElement& fe = *fes.GetFE(src.ElementIndex());
            mfem::IntegrationPoint ip;
            const Vector& r = src.RefPosition();
            if (r.Size() == 2) { ip.Set2(r[0], r[1]); } else { ip.Set3(r[0], r[1], r[2]); }
            Vector shape(fe.GetDof());
            fe.CalcShape(ip, shape);
            Array<int> dofs;
            fes.GetElementVDofs(src.ElementIndex(), dofs);
            for (int k = 0; k < dofs.Size(); ++k) {
                const real_t term = -hm[dofs[k]] * (shape[k] / kKappa) * v;
                l[dofs[k]] += term;
                mag[dofs[k]] += std::abs(term);
            }
        }
        const mfem::Operator* P = fes.GetProlongationMatrix();
        P->MultTranspose(l, t);
        P->Mult(t, l);
        P->MultTranspose(mag, t);
        P->Mult(t, mag);

        const real_t* got = got_v.HostRead();
        const real_t* lh = l.HostRead();
        const real_t* mh = mag.HostRead();
        for (int i = 0; i < n; ++i) {
            const bool same_bits = std::memcmp(&got[i], &ha[i], sizeof(real_t)) == 0;
            if (mh[i] == 0.0) {
                if (same_bits) continue;
                std::fprintf(stderr, "[rank %d] %s step %d dof %d: %.17g, untouched %.17g\n",
                             g_rank, label, step, i, double(got[i]), double(ha[i]));
                REQUIRE(false);
            }
            const double want = double(ha[i] + lh[i]);
            if (std::abs(double(got[i]) - want) > SemTestTol(0.0) * (std::abs(ha[i]) + mh[i])) {
                std::fprintf(stderr, "[rank %d] %s step %d dof %d: %.17g, expected %.17g\n",
                             g_rank, label, step, i, double(got[i]), want);
                REQUIRE(false);
            }
        }
    }
}

template <typename KappaT>
void RunAll(ParFiniteElementSpace& fes, const KappaT& kappa,
            const std::vector<Vector>& positions, const std::vector<int>& nt,
            const char* label) {
    PointSourceCollection sources(&fes, MPI_COMM_WORLD);
    for (int s = 0; s < static_cast<int>(positions.size()); ++s) {
        sources.AddSingleForceAcoustic(s + 1, positions[s], kappa);
    }
    sources.Setup();
    auto set_all = [&](int round) {
        for (int s = 0; s < sources.NumSources(); ++s) {
            if (sources.GetSource(s)->IsLocal()) { sources.SetSTF(s, MakeSTF(s, nt[s], round)); }
        }
    };
    set_all(0);
    sources.EnableDevice();
    sources.SyncToDevice();

    // At more than one rank a source has to sit on a seam, or the exchange is
    // not under test.
    int seam = 0;
    const mfem::Table& group_ldof = fes.GroupComm().GroupLDofTable();
    std::vector<char> shared(static_cast<size_t>(fes.GetVSize()), 0);
    for (int e = group_ldof.GetI()[1]; e < group_ldof.GetI()[group_ldof.Size()]; ++e) {
        shared[static_cast<size_t>(group_ldof.GetJ()[e])] = 1;
    }
    for (int s = 0; s < sources.NumSources(); ++s) {
        const PointSourceBase& src = *sources.GetSource(s);
        if (!src.IsLocal()) continue;
        Array<int> dofs;
        fes.GetElementVDofs(src.ElementIndex(), dofs);
        for (int d : dofs) { seam |= shared[static_cast<size_t>(d)]; }
    }
    int any_seam = 0, size = 1;
    MPI_Allreduce(&seam, &any_seam, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    REQUIRE(size == 1 || any_seam);

    Check(fes, sources, nt, -1, 0, 1.0, label);
    set_all(1);
    Check(fes, sources, nt, -1, 1, 1.0, label);
    sources.ScaleAmplitude(0.5);
    Check(fes, sources, nt, -1, 1, 0.5, label);
    for (int s = 0; s < sources.NumSources(); ++s) {
        sources.SetActiveSource(s);
        Check(fes, sources, nt, s, 1, 0.5, label);
    }
    sources.ClearActiveSource();
    Check(fes, sources, nt, -1, 1, 0.5, label);
}

Vector Station(std::initializer_list<real_t> x) {
    Vector p(static_cast<int>(x.size()));
    int i = 0;
    for (real_t xi : x) { p(i++) = xi; }
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    const char* device_str = std::getenv("SEMSWS_TEST_DEVICE");
    mfem::Device device(device_str ? device_str : "cpu");
    if (mfem::Mpi::Root()) { device.Print(); }

    // Sources spread over the square, two in one element, one at its centre
    // and one beside each quarter's corner, where the partitions meet.
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
            8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mesh.EnsureNodes();
        const int order = 3;
        mfem::H1_FECollection fec(order, 2, mfem::BasisType::GaussLobatto);
        ParFiniteElementSpace fes(&mesh, &fec);
        MaterialField kappa(mesh.GetNE(), order + 1, order + 1);
        kappa.Data() = kKappa;
        RunAll(fes, kappa,
               {Station({0.31, 0.27}), Station({0.33, 0.29}), Station({0.51, 0.49}),
                Station({0.26, 0.74}), Station({0.74, 0.26}), Station({0.76, 0.77}),
                Station({0.12, 0.62})},
               {kNt, kNt - 2, kNt, kNt - 1, kNt, kNt, kNt - 3}, "2D");
    }
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
            4, 4, 4, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mesh.EnsureNodes();
        const int order = 2;
        mfem::H1_FECollection fec(order, 3, mfem::BasisType::GaussLobatto);
        ParFiniteElementSpace fes(&mesh, &fec);
        MaterialField3D kappa(mesh.GetNE(), order + 1, order + 1, order + 1);
        kappa.Data() = kKappa;
        RunAll(fes, kappa,
               {Station({0.41, 0.23, 0.77}), Station({0.43, 0.25, 0.71}),
                Station({0.51, 0.49, 0.52}), Station({0.24, 0.76, 0.26})},
               {kNt, kNt - 1, kNt, kNt}, "3D");
    }

    if (mfem::Mpi::Root()) { std::fprintf(stderr, "source_mass_scaled_mpi_test: OK\n"); }
    mfem::Mpi::Finalize();
    return 0;
}
