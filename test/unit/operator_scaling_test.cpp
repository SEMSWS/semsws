// SPDX-License-Identifier: GPL-3.0-or-later
// operator_scaling_test — an operator in scaled units is the SI one, exactly.
//
// simulation.scaling divides the diagonal mass by a mass unit m0 and every
// modulus by a stiffness unit k0, both powers of two, and leaves the geometry
// in metres. One application of the operator to the same displacement then
// has to give the SI acceleration times m0 / k0, bit for bit: every product
// in it is scaled by a power of two and nothing else changes.
//
// The ocean is the case worth having: its water is added to the diagonal in
// SI before the mass unit divides it, and the normal correction is a ratio of
// two masses. Getting either side of that wrong gives a factor, not a bit.

#include "geo/RadialModel1D.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "operator/OceanLoad.hpp"
#include "operator/OperatorFactory.hpp"

#include <mfem.hpp>

#include <cmath>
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

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();

    const int order = 4;
    H1_FECollection fec(order, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 3, Ordering::byNODES);

    const int ngll = order + 1;
    IsotropicElasticMaterial3D material(fes.GetNE(), ngll);
    const real_t rho = 3300.0, vs = 4500.0, vp = 8000.0;
    material.Mu().SetConstant(rho * vs * vs);
    material.Lambda().SetConstant(rho * (vp * vp - 2.0 * vs * vs));
    material.Rho().SetConstant(rho);
    material.ComputeKappaFromLambdaMu();

    // Units of the size a whole-Earth run takes: L = 2^17 m, rho0 = 2^14,
    // V = 2^14 m/s.
    const double L = std::ldexp(1.0, 17), rho0 = std::ldexp(1.0, 14),
                 V = std::ldexp(1.0, 14);
    const double m0 = rho0 * L * L * L, k0 = rho0 * V * V * L;

    VectorFunctionCoefficient field(3, [](const Vector& x, Vector& u) {
        const double s = 1.0e-6;
        u(0) = std::sin(s * x(1)) + 0.3 * std::cos(s * x(2));
        u(1) = std::cos(s * x(0)) - 0.2 * std::sin(s * x(2));
        u(2) = std::sin(s * (x(0) + x(1)));
    });
    ParGridFunction u(&fes), v(&fes);
    u.ProjectCoefficient(field);
    v = 0.0;

    for (const bool with_ocean : {false, true}) {
        OperatorConfig si, scaled;
        if (with_ocean) {
            si.ocean_load = [&fes, &prem](Vector& mass, Vector& normal) {
                return AddOceanLoad(mass, fes, prem, UniformOcean(), &normal);
            };
            scaled.ocean_load = si.ocean_load;
        }
        scaled.mass_unit = m0;
        scaled.stiffness_unit = k0;
        std::unique_ptr<WaveOperator> op_si =
            CreateElasticOperator<3>(fes, order, material, si);
        std::unique_ptr<WaveOperator> op_scaled =
            CreateElasticOperator<3>(fes, order, material, scaled);

        ParGridFunction a_si(&fes), a_scaled(&fes);
        op_si->ExplicitSolve(u, v, a_si, 0.01);
        op_scaled->ExplicitSolve(u, v, a_scaled, 0.01);

        // T^2 = m0 / k0: the scaled acceleration of the same displacement.
        const real_t t2 = real_t(m0 / k0);
        const real_t* as = a_si.HostRead();
        const real_t* ak = a_scaled.HostRead();
        long nonzero = 0;
        for (int i = 0; i < a_si.Size(); i++) {
            REQUIRE(ak[i] == as[i] * t2);
            if (as[i] != 0.0) { nonzero++; }
        }
        REQUIRE(nonzero > a_si.Size() / 2);
    }
    return 0;
}
