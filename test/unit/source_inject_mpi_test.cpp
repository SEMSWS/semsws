// SPDX-License-Identifier: GPL-3.0-or-later
// source_inject_mpi_test — PointSourceCollection::Assemble adds, at every step,
// what the per-source, per-component injection loop added before the sources
// were packed into one forall:
//   force:          rhs[vdof(c, k)] += shape_k * stf(step, c), c < min(ncomp, vdim)
//   acoustic force: rhs[dof_k]      += shape_k / kappa_k * stf(step, 0)
//   moment tensor:  rhs[vdof(d, k)] += (sum_j M_dj dN_k/dx_j) * stf(step, 0)
// with a zero sample adding nothing.
//
// The reference below forms those terms from the sources' public geometry
// (element, reference point) and the inputs the test gave them, and adds them
// in the old order. To the sum's rounding (see Matches): the forall body and
// the loop are compiled apart, and in single precision a compiler contracts
// them into FMAs differently; on a device the adds to one dof come in any
// order. A term missing, doubled, at the wrong dof or from the wrong step is
// off by the term itself and fails.
//
// Covered: several sources sharing an element (their terms land on the same
// dofs), STFs of different lengths and with zeros, steps past every STF, the
// active-source filter, and the pack following SetSTF and ScaleAmplitude made
// after an Assemble. On the cpu and on mfem's debug device; ctest runs both.

#include "srcrecv/Source.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

using namespace SEM;
using mfem::Array;
using mfem::DenseMatrix;
using mfem::ParFiniteElementSpace;
using mfem::ParGridFunction;
using mfem::ParMesh;
using mfem::Vector;

static int g_rank = 0;

#include "Require.hpp"

namespace {

constexpr int kNt = 9;
constexpr real_t kKappa = 4.0;  // a power of two, so 1/kappa is exact

enum class Kind { Force, Acoustic, Moment };

struct Spec {
    Kind kind;
    Vector position;
    DenseMatrix moment;  // Moment only
    int ncomp;           // STF columns
    int nt;              // STF length; shorter than kNt for some
};

// A distinct sample per (source, step, column), with zeros at some steps.
real_t Sample(int src, int step, int c, int round) {
    if ((step + src + c) % 4 == 3) return 0.0;
    return static_cast<real_t>(std::cos(0.7 * step + 1.1 * src + 0.3 * c)
                               * (1.0 + 0.5 * round));
}

SourceTimeFunction MakeSTF(int src, const Spec& s, int round) {
    DenseMatrix m(s.nt, s.ncomp);
    for (int t = 0; t < s.nt; ++t) {
        for (int c = 0; c < s.ncomp; ++c) { m(t, c) = Sample(src, t, c, round); }
    }
    return SourceTimeFunction(m, 1e-3);
}

struct Term { int vdof; real_t weight; int column; };

// The terms source i adds, in the order the per-source loop added them.
std::vector<Term> ReferenceTerms(ParFiniteElementSpace& fes,
                                 const PointSourceBase& src, const Spec& s) {
    std::vector<Term> terms;
    if (!src.IsLocal()) return terms;
    const int elem = src.ElementIndex();
    const int dim = fes.GetParMesh()->SpaceDimension();
    const mfem::FiniteElement& fe = *fes.GetFE(elem);
    const int ndof = fe.GetDof();
    mfem::IntegrationPoint ip;
    const Vector& r = src.RefPosition();
    if (dim == 2) { ip.Set2(r[0], r[1]); } else { ip.Set3(r[0], r[1], r[2]); }
    Array<int> vdofs;
    fes.GetElementVDofs(elem, vdofs);

    if (s.kind == Kind::Moment) {
        mfem::ElementTransformation* tr = fes.GetElementTransformation(elem);
        tr->SetIntPoint(&ip);
        DenseMatrix dshape(ndof, dim);
        fe.CalcPhysDShape(*tr, dshape);
        for (int d = 0; d < dim; ++d) {
            for (int k = 0; k < ndof; ++k) {
                real_t f = 0.0;
                for (int j = 0; j < dim; ++j) { f += s.moment(d, j) * dshape(k, j); }
                terms.push_back({vdofs[d * ndof + k], f, 0});
            }
        }
        return terms;
    }
    Vector shape(ndof);
    fe.CalcShape(ip, shape);
    if (s.kind == Kind::Acoustic) {
        for (int k = 0; k < ndof; ++k) { terms.push_back({vdofs[k], shape[k] / kKappa, 0}); }
        return terms;
    }
    const int ncomp = std::min(s.ncomp, fes.GetVDim());
    for (int c = 0; c < ncomp; ++c) {
        for (int k = 0; k < ndof; ++k) { terms.push_back({vdofs[c * ndof + k], shape[k], c}); }
    }
    return terms;
}

// The rhs every step starts from: nonzero, so an Assemble that overwrote it
// instead of adding to it fails.
real_t Background(int dof) { return static_cast<real_t>(0.01 * std::sin(0.3 * dof)); }

bool Matches(real_t got, real_t want, double magnitude) {
    return std::abs(double(got) - double(want)) <= SemTestTol(0.0) * magnitude;
}

// Assembles every step into a fresh rhs and checks it against the old loop
// over the sources `active` lets through, with STF round `round` scaled by
// `scale`. Returns the number of local dofs a source touched.
long Check(ParFiniteElementSpace& fes, PointSourceCollection& sources,
           const std::vector<Spec>& specs, int active, int round, real_t scale,
           const char* label) {
    ParGridFunction rhs(&fes);
    long touched = 0;
    for (int step = 0; step < kNt + 2; ++step) {
        real_t* h = rhs.HostWrite();
        for (int i = 0; i < rhs.Size(); ++i) { h[i] = Background(i); }
        sources.Assemble(step, rhs);

        Vector want(rhs.Size()), mag(rhs.Size());
        for (int i = 0; i < rhs.Size(); ++i) { want[i] = Background(i); mag[i] = std::abs(want[i]); }
        std::vector<char> hit(rhs.Size(), 0);
        for (int s = 0; s < static_cast<int>(specs.size()); ++s) {
            if (active >= 0 && s != active) continue;
            for (const Term& t : ReferenceTerms(fes, *sources.GetSource(s), specs[s])) {
                const real_t v = step < specs[s].nt ? Sample(s, step, t.column, round) * scale : 0.0;
                hit[t.vdof] = 1;
                if (v == 0.0) continue;
                want[t.vdof] += t.weight * v;
                mag[t.vdof] += std::abs(t.weight * v);
            }
        }
        const real_t* got = rhs.HostRead();
        for (int i = 0; i < rhs.Size(); ++i) {
            if (!Matches(got[i], want[i], mag[i])) {
                std::fprintf(stderr, "[rank %d] %s step %d dof %d: %.17g, expected %.17g\n",
                             g_rank, label, step, i, double(got[i]), double(want[i]));
                REQUIRE(false);
            }
            if (step == 0 && hit[i]) { ++touched; }
        }
    }
    return touched;
}

void RunAll(ParFiniteElementSpace& fes, const std::vector<Spec>& specs,
            const MaterialField* kappa2, const MaterialField3D* kappa3,
            const char* label) {
    PointSourceCollection sources(&fes, MPI_COMM_WORLD);
    for (int s = 0; s < static_cast<int>(specs.size()); ++s) {
        const Spec& sp = specs[s];
        switch (sp.kind) {
            case Kind::Force: sources.AddSingleForce(s + 1, sp.position); break;
            case Kind::Moment: sources.AddMomentTensor(s + 1, sp.position, sp.moment); break;
            case Kind::Acoustic:
                if (kappa2) { sources.AddSingleForceAcoustic(s + 1, sp.position, *kappa2); }
                else { sources.AddSingleForceAcoustic(s + 1, sp.position, *kappa3); }
                break;
        }
    }
    sources.Setup();
    auto set_all = [&](int round) {
        for (int s = 0; s < sources.NumSources(); ++s) {
            if (sources.GetSource(s)->IsLocal()) { sources.SetSTF(s, MakeSTF(s, specs[s], round)); }
        }
    };
    set_all(0);
    sources.EnableDevice();
    sources.SyncToDevice();

    long touched = Check(fes, sources, specs, -1, 0, 1.0, label);
    // A new STF and a scaling, each after the pack was built.
    set_all(1);
    touched += Check(fes, sources, specs, -1, 1, 1.0, label);
    sources.ScaleAmplitude(0.5);
    touched += Check(fes, sources, specs, -1, 1, 0.5, label);
    for (int s = 0; s < sources.NumSources(); ++s) {
        sources.SetActiveSource(s);
        touched += Check(fes, sources, specs, s, 1, 0.5, label);
    }
    sources.ClearActiveSource();
    touched += Check(fes, sources, specs, -1, 1, 0.5, label);

    long total = 0;
    MPI_Allreduce(&touched, &total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total > 0);
}

Vector Station(std::initializer_list<real_t> x) {
    Vector p(static_cast<int>(x.size()));
    int i = 0;
    for (real_t xi : x) { p(i++) = xi; }
    return p;
}

DenseMatrix Moment(int dim) {
    DenseMatrix m(dim);
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) { m(i, j) = (i == j) ? 1.0 + i : 0.3 + 0.1 * (i + j); }
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    const char* device_str = std::getenv("SEMSWS_TEST_DEVICE");
    mfem::Device device(device_str ? device_str : "cpu");
    if (mfem::Mpi::Root()) { device.Print(); }

    // 2D: forces with 2 and 1 STF columns and a moment tensor, two of them in
    // one element, on a vector space; acoustic forces on a scalar one.
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
            6, 6, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mesh.EnsureNodes();
        const int order = 3;
        mfem::H1_FECollection fec(order, 2, mfem::BasisType::GaussLobatto);

        ParFiniteElementSpace vector(&mesh, &fec, 2, mfem::Ordering::byNODES);
        RunAll(vector,
               {{Kind::Force, Station({0.11, 0.13}), {}, 2, kNt},
                {Kind::Moment, Station({0.12, 0.09}), Moment(2), 1, kNt - 3},
                {Kind::Force, Station({0.71, 0.53}), {}, 1, kNt},
                {Kind::Force, Station({0.47, 0.88}), {}, 3, kNt - 1}},
               nullptr, nullptr, "2D solid");

        ParFiniteElementSpace scalar(&mesh, &fec);
        MaterialField kappa(mesh.GetNE(), order + 1, order + 1);
        kappa.Data() = kKappa;
        RunAll(scalar,
               {{Kind::Acoustic, Station({0.31, 0.27}), {}, 1, kNt},
                {Kind::Acoustic, Station({0.33, 0.29}), {}, 1, kNt - 2},
                {Kind::Acoustic, Station({0.83, 0.61}), {}, 1, kNt}},
               &kappa, nullptr, "2D fluid");
    }

    // 3D: the vector space ordered by vdim, the other ordering the solver uses.
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
            3, 3, 3, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mesh.EnsureNodes();
        const int order = 2;
        mfem::H1_FECollection fec(order, 3, mfem::BasisType::GaussLobatto);
        ParFiniteElementSpace vector(&mesh, &fec, 3, mfem::Ordering::byVDIM);
        RunAll(vector,
               {{Kind::Force, Station({0.13, 0.21, 0.17}), {}, 3, kNt},
                {Kind::Moment, Station({0.15, 0.19, 0.12}), Moment(3), 1, kNt},
                {Kind::Moment, Station({0.71, 0.53, 0.81}), Moment(3), 1, kNt - 4}},
               nullptr, nullptr, "3D solid");

        ParFiniteElementSpace scalar(&mesh, &fec);
        MaterialField3D kappa(mesh.GetNE(), order + 1, order + 1, order + 1);
        kappa.Data() = kKappa;
        RunAll(scalar,
               {{Kind::Acoustic, Station({0.41, 0.23, 0.77}), {}, 1, kNt},
                {Kind::Acoustic, Station({0.43, 0.25, 0.71}), {}, 1, kNt - 1}},
               nullptr, &kappa, "3D fluid");
    }

    if (mfem::Mpi::Root()) { std::fprintf(stderr, "source_inject_mpi_test: OK\n"); }
    mfem::Mpi::Finalize();
    return 0;
}
