// SPDX-License-Identifier: GPL-3.0-or-later
// operator_ocean_normal_test — the ocean carries the normal motion only.
//
// Inviscid water presses on the seafloor along the normal and lets it slide
// underneath, so the water's inertia belongs to the normal component of the
// acceleration and to nothing else (Komatitsch & Tromp 2002; SPECFEM3D_GLOBE,
// compute_coupling_ocean). The operator once added the water to all three
// diagonal entries, which made the horizontal motion under the oceans too
// heavy -- a Love wave slowed by water it does not move.
//
// Checked here by stepping the same displacement through the same operator
// with and without a uniform 4 km ocean: at every wet node the tangential
// acceleration is unchanged and the normal one is scaled by M / (M + M_w);
// everywhere else nothing changes at all. In both dof orderings: the water was
// indexed by scalar dof in a vector of vdofs, which byNODES alone makes the
// first component.

#include "geo/RadialModel1D.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "operator/OceanLoad.hpp"
#include "operator/OperatorFactory.hpp"
#include "operator/WaveOperatorBase.hpp"
#include "timeinteg/TimeIntegrator.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

Mesh MakeChunk(const Geo::RadialModel1D& model) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.n_xi = 4;
    options.n_eta = 4;
    options.geometry_order = 2;
    const double r_top = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {r_top - 200000.0, r_top}, {2}, &model);
    return BuildChunkMesh(options, layering, nullptr);
}

OceanLoadOptions UniformOcean() {
    OceanLoadOptions o;
    o.source = OceanDepthSource::Constant;
    o.thickness = 4000.0;
    o.density = 1020.0;
    o.surface_attribute = kChunkSurface;
    return o;
}

int Check(Ordering::Type ordering) {
    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();

    const int order = 4;
    H1_FECollection fec(order, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 3, ordering);

    const int ngll = order + 1;
    IsotropicElasticMaterial3D material(fes.GetNE(), ngll);
    const real_t rho = 3300.0, vs = 4500.0, vp = 8000.0;
    material.Mu().SetConstant(rho * vs * vs);
    material.Lambda().SetConstant(rho * (vp * vp - 2.0 * vs * vs));
    material.Rho().SetConstant(rho);
    material.ComputeKappaFromLambdaMu();

    std::unique_ptr<WaveOperator> plain =
        CreateElasticOperator<3>(fes, order, material);

    OperatorConfig with_ocean;
    with_ocean.ocean_load = [&fes, &prem](Vector& mass, Vector& normal) {
        return AddOceanLoad(mass, fes, prem, UniformOcean(), &normal);
    };
    std::unique_ptr<WaveOperator> ocean =
        CreateElasticOperator<3>(fes, order, material, with_ocean);

    // The water and the normal on their own, to check against.
    Vector water(fes.GetVSize()), normal(fes.GetVSize());
    water = 0.0;
    AddOceanLoad(water, fes, prem, UniformOcean(), &normal);

    // Any displacement with a component along and across the surface.
    VectorFunctionCoefficient field(3, [](const Vector& x, Vector& u) {
        const double s = 1.0e-6;
        u(0) = std::sin(s * x(1)) + 0.3 * std::cos(s * x(2));
        u(1) = std::cos(s * x(0)) - 0.2 * std::sin(s * x(2));
        u(2) = std::sin(s * (x(0) + x(1)));
    });
    ParGridFunction u(&fes), v(&fes), a_plain(&fes), a_ocean(&fes);
    u.ProjectCoefficient(field);
    v = 0.0;
    plain->ExplicitSolve(u, v, a_plain, 0.01);
    ocean->ExplicitSolve(u, v, a_ocean, 0.01);

    const auto* base = dynamic_cast<const WaveOperatorBase*>(plain.get());
    REQUIRE(base != nullptr);
    const ParGridFunction& m_inv = base->InverseMassDiagonal();

    const real_t* ap = a_plain.HostRead();
    const real_t* ao = a_ocean.HostRead();
    const real_t* w = water.HostRead();
    const real_t* n = normal.HostRead();
    const real_t* mi = m_inv.HostRead();

    long wet = 0;
    double worst_t = 0.0, worst_n = 0.0, worst_dry = 0.0, worst_dir = 0.0;
    for (int d = 0; d < fes.GetNDofs(); d++) {
        const int i[3] = {fes.DofToVDof(d, 0), fes.DofToVDof(d, 1),
                          fes.DofToVDof(d, 2)};
        double scale = 0.0;
        for (int c = 0; c < 3; c++) {
            scale = std::max(scale, std::fabs(static_cast<double>(ap[i[c]])));
        }
        scale = std::max(scale, 1.0e-300);
        if (w[i[0]] <= 0.0) {
            for (int c = 0; c < 3; c++) {
                worst_dry = std::max(worst_dry,
                    std::fabs(static_cast<double>(ao[i[c]] - ap[i[c]])));
            }
            continue;
        }
        wet++;

        const double nn[3] = {n[i[0]], n[i[1]], n[i[2]]};

        const double an_p = ap[i[0]] * nn[0] + ap[i[1]] * nn[1] + ap[i[2]] * nn[2];
        const double an_o = ao[i[0]] * nn[0] + ao[i[1]] * nn[1] + ao[i[2]] * nn[2];
        const double m = 1.0 / mi[i[0]];
        worst_n = std::max(worst_n,
            std::fabs(an_o - an_p * m / (m + w[i[0]])) / scale);
        for (int c = 0; c < 3; c++) {
            const double tp = ap[i[c]] - an_p * nn[c];
            const double to = ao[i[c]] - an_o * nn[c];
            worst_t = std::max(worst_t, std::fabs(to - tp) / scale);
        }
        worst_dir = std::max(worst_dir,
            std::fabs(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2] - 1.0));
    }

    long wet_all = 0;
    MPI_Allreduce(&wet, &wet_all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    double local[4] = {worst_t, worst_n, worst_dry, worst_dir}, all[4];
    MPI_Allreduce(local, all, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (Mpi::Root()) {
        std::printf("wet nodes %ld; tangential change %.3e, normal error "
                    "%.3e, dry change %.3e, |n|-1 %.3e\n",
                    wet_all, all[0], all[1], all[2], all[3]);
    }

    // Rounding of real_t, which is float on a single-precision build.
    const double tol = 100.0 * std::numeric_limits<real_t>::epsilon();
    REQUIRE(wet_all > 0);
    REQUIRE(all[0] < tol);       // tangential acceleration: untouched
    REQUIRE(all[1] < tol);       // normal: scaled by M/(M+M_w)
    REQUIRE(all[2] == 0.0);      // away from the water: bit for bit
    REQUIRE(all[3] < tol);       // the normal is a unit vector

    // A step's corrector uses the acceleration the step ends with, whether it
    // rides on the mass inversion (plain) or waits for the water (ocean):
    // from rest but for u, v is dt/2 a to the bit.
    const real_t dt = 0.25;
    for (WaveOperator* op : {plain.get(), ocean.get()}) {
        ParGridFunction us(u), vs_(&fes), as(&fes);
        vs_ = 0.0;
        as = 0.0;
        NewmarkCentralDifference().Advance({{*op, us, vs_, as}}, dt, [&] {
            op->ExplicitSolve(us, vs_, as, 0.01);
        });
        const real_t* vh = vs_.HostRead();
        const real_t* ah = as.HostRead();
        long off = 0, moving = 0;
        for (int i = 0; i < vs_.Size(); i++) {
            off += (vh[i] != real_t(0.5) * dt * ah[i]);
            moving += (ah[i] != real_t(0));
        }
        REQUIRE(moving > 0);
        REQUIRE(off == 0);
    }

    // The normal of a sphere is its radius: check it against the node's own
    // position, read off the coordinate field.
    ParGridFunction coords(&fes);
    VectorFunctionCoefficient position(3, [](const Vector& x, Vector& p) {
        p = x;
    });
    coords.ProjectCoefficient(position);
    const real_t* xc = coords.HostRead();
    double worst_radial = 0.0;
    for (int d = 0; d < fes.GetNDofs(); d++) {
        const int i[3] = {fes.DofToVDof(d, 0), fes.DofToVDof(d, 1),
                          fes.DofToVDof(d, 2)};
        if (w[i[0]] <= 0.0) { continue; }
        const double r = std::sqrt(xc[i[0]] * xc[i[0]] + xc[i[1]] * xc[i[1]] +
                                   xc[i[2]] * xc[i[2]]);
        const double dot =
            (xc[i[0]] * n[i[0]] + xc[i[1]] * n[i[1]] + xc[i[2]] * n[i[2]]) / r;
        worst_radial = std::max(worst_radial, 1.0 - dot);
    }
    double worst_radial_all = 0.0;
    MPI_Allreduce(&worst_radial, &worst_radial_all, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    if (Mpi::Root()) {
        std::printf("normal vs radius: 1 - cos(angle) at worst %.3e\n",
                    worst_radial_all);
    }
    // Geometry order 2 on a 5-degree element: the face is a curved patch
    // close to, not exactly on, the sphere.
    REQUIRE(worst_radial_all < 1.0e-5);
    return 0;
}

/// The ocean rides on the mass inversion's step end: one Newmark step through
/// the scheme, which carries v += dt/2 a and the taper into the inversion, is
/// to the bit the step taken apart -- the inversion carrying nothing, the
/// rescaling of the normal, the corrector, the taper -- from the same state,
/// with a velocity of its own and a sponge across the wet surface.
int CheckCarriedStepEnd(Ordering::Type ordering) {
    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();

    const int order = 4;
    H1_FECollection fec(order, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 3, ordering);

    const int ngll = order + 1;
    IsotropicElasticMaterial3D material(fes.GetNE(), ngll);
    const real_t rho = 3300.0, vs = 4500.0, vp = 8000.0;
    material.Mu().SetConstant(rho * vs * vs);
    material.Lambda().SetConstant(rho * (vp * vp - 2.0 * vs * vs));
    material.Rho().SetConstant(rho);
    material.ComputeKappaFromLambdaMu();

    OperatorConfig config;
    config.dt = 0.01;
    config.damping = DampingConfig({300000.0, 300000.0, 300000.0}, {5.0, 5.0, 5.0},
                                   {kChunkEtaMin});
    config.damping.spherical_chunk = true;
    config.ocean_load = [&fes, &prem](Vector& mass, Vector& normal) {
        return AddOceanLoad(mass, fes, prem, UniformOcean(), &normal);
    };
    std::unique_ptr<WaveOperator> op = CreateElasticOperator<3>(fes, order, material, config);
    REQUIRE(op->SpongeConfig() != nullptr);

    VectorFunctionCoefficient field(3, [](const Vector& x, Vector& u) {
        const double s = 1.0e-6;
        u(0) = std::sin(s * x(1)) + 0.3 * std::cos(s * x(2));
        u(1) = std::cos(s * x(0)) - 0.2 * std::sin(s * x(2));
        u(2) = std::sin(s * (x(0) + x(1)));
    });
    VectorFunctionCoefficient speed(3, [](const Vector& x, Vector& v) {
        const double s = 2.0e-6;
        v(0) = 1.0e-3 * std::cos(s * x(2));
        v(1) = 2.0e-3 * std::sin(s * x(0));
        v(2) = -1.5e-3 * std::cos(s * (x(1) - x(2)));
    });
    ParGridFunction u(&fes), v(&fes), a(&fes);
    u.ProjectCoefficient(field);
    v.ProjectCoefficient(speed);
    a = 0.0;
    ParGridFunction up(&fes), vp_(&fes), ap(&fes);

    const real_t dt = 0.25;
    const real_t half_dt = real_t(0.5) * dt;
    NewmarkCentralDifference().Advance({{*op, u, v, a}}, dt, [&] {
        up = u;      // the state the predictor left
        vp_ = v;
        ap = a;
        op->ExplicitSolve(u, v, a, 0.01);
    });

    // Apart: nothing carried, so the inversion leaves the corrector and the
    // taper to the caller, as the scheme does when an operator declines.
    op->ExplicitSolve(up, vp_, ap, 0.01);
    {
        real_t* vh = vp_.HostReadWrite();
        const real_t* ah = ap.HostRead();
        for (int i = 0; i < vp_.Size(); i++) { vh[i] += half_dt * ah[i]; }
    }
    const ParGridFunction before(vp_);
    op->ApplyCerjanTaper(up, vp_, ap);

    long off = 0;
    const ParGridFunction* pairs[3][2] = {{&u, &up}, {&v, &vp_}, {&a, &ap}};
    for (const auto& pair : pairs) {
        const real_t* x = pair[0]->HostRead();
        const real_t* y = pair[1]->HostRead();
        for (int i = 0; i < pair[0]->Size(); i++) { off += (x[i] != y[i]); }
    }

    // Not vacuous: the sponge reaches wet nodes.
    Vector water(fes.GetVSize()), normal(fes.GetVSize());
    water = 0.0;
    AddOceanLoad(water, fes, prem, UniformOcean(), &normal);
    long wet_damped = 0;
    {
        const real_t* w = water.HostRead();
        const real_t* x = before.HostRead();
        const real_t* y = vp_.HostRead();
        for (int i = 0; i < water.Size(); i++) { wet_damped += (w[i] > 0.0 && x[i] != y[i]); }
    }
    long wet_damped_all = 0;
    MPI_Allreduce(&wet_damped, &wet_damped_all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(wet_damped_all > 0);
    long off_all = 0;
    MPI_Allreduce(&off, &off_all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (Mpi::Root()) {
        std::printf("carried step end with the ocean and a sponge (%ld wet vdofs damped): "
                    "%ld values off the step taken apart\n", wet_damped_all, off_all);
    }
    REQUIRE(off_all == 0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");
    for (const Ordering::Type ordering : {Ordering::byNODES, Ordering::byVDIM}) {
        if (const int failed = Check(ordering)) { return failed; }
        if (const int failed = CheckCarriedStepEnd(ordering)) { return failed; }
    }
    return 0;
}
