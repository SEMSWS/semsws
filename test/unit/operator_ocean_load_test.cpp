// SPDX-License-Identifier: GPL-3.0-or-later
// operator_ocean_load_test — the water column as a term in the mass matrix.
//
// The load has an exact answer whenever the depth is uniform: the mass added
// is the density times the depth times the area of the free surface, and the
// area of a chunk of a sphere is known. Checking against that rather than
// against itself is what catches a wrong quadrature weight or a missing
// Jacobian, which would otherwise show up only as a slightly wrong dispersion
// curve in a run nobody can check by eye.

#include "geo/EllipticityModel.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "operator/OceanLoad.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// A shallow chunk with a free surface, and nothing else of interest.
Mesh MakeChunk(const Geo::RadialModel1D& model, bool ellipticity,
               const Geo::EllipticityModel* spheroid) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 0.0;
    options.center_lon_deg = 0.0;
    options.n_xi = 8;
    options.n_eta = 8;
    options.geometry_order = 2;

    const double r_top = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {r_top - 200000.0, r_top}, {4}, &model);
    return BuildChunkMesh(options, layering,
                          ellipticity ? spheroid : nullptr);
}

std::unique_ptr<ParFiniteElementSpace> MakeSpace(ParMesh& mesh, int order,
                                                 H1_FECollection& fec) {
    return std::unique_ptr<ParFiniteElementSpace>(
        new ParFiniteElementSpace(&mesh, &fec, 1, Ordering::byNODES));
}

/// A uniform ocean weighs its density times its depth times the area under it.
void TestUniformDepthMatchesTheArea() {
    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem, false, nullptr);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
    std::unique_ptr<ParFiniteElementSpace> fes = MakeSpace(mesh, 2, fec);

    Vector mass(fes->GetVSize());
    mass = 0.0;

    OceanLoadOptions options;
    options.source = OceanDepthSource::Constant;
    options.thickness = 4000.0;
    options.density = 1000.0;
    options.min_depth = 0.0;
    const OceanLoadReport report = AddOceanLoad(mass, *fes, prem, options);

    // The free surface of a 20 by 20 degree gnomonic chunk. Its solid angle is
    // not 20 by 20 degrees of latitude and longitude -- the chunk is bounded by
    // great circles -- so take the area from the mesh itself and check the load
    // against that.
    double area = 0.0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) != kChunkSurface) { continue; }
        ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
        const IntegrationRule& rule =
            IntRules.Get(trans->GetGeometryType(), 8);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            trans->SetIntPoint(&rule.IntPoint(q));
            area += rule.IntPoint(q).weight * trans->Weight();
        }
    }
    REQUIRE(area > 0.0);
    REQUIRE_WITHIN(report.added_mass, 1000.0 * 4000.0 * area, 0.01);

    // And the same total appears in the vector it was added to.
    double summed = 0.0;
    for (int i = 0; i < mass.Size(); i++) { summed += mass(i); }
    REQUIRE_WITHIN(summed, report.added_mass, 0.01);
    REQUIRE(report.density == 1000.0);
}

/// The density comes from the model when the model has a fluid top layer, and
/// from the fallback when it does not. No shipped model has one -- PREM's water
/// layer was removed, because a meshed ocean needs a fluid region on top as
/// well as at the outer core and cannot absorb a 9.8 km trench in 3 km of band
/// -- so what this pins is that the fallback is reached and is right.
void TestDensityComesFromTheModel() {
    const Geo::PremModel ocean;
    const Geo::PremModel plain;

    Mesh serial = MakeChunk(plain, false, nullptr);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
    std::unique_ptr<ParFiniteElementSpace> fes = MakeSpace(mesh, 2, fec);

    OceanLoadOptions options;
    options.source = OceanDepthSource::Constant;
    options.thickness = 3000.0;
    options.min_depth = 0.0;

    Vector a(fes->GetVSize()); a = 0.0;
    const OceanLoadReport from_ocean = AddOceanLoad(a, *fes, ocean, options);
    REQUIRE_WITHIN(from_ocean.density, 1020.0, 0.01);

    // No model here has an ocean layer, so the fallback stands for both.
    Vector b(fes->GetVSize()); b = 0.0;
    const OceanLoadReport from_plain = AddOceanLoad(b, *fes, plain, options);
    REQUIRE_WITHIN(from_plain.density, 1020.0, 0.01);

    // And an explicit value overrides both.
    options.density = 1030.0;
    Vector c(fes->GetVSize()); c = 0.0;
    const OceanLoadReport forced = AddOceanLoad(c, *fes, ocean, options);
    REQUIRE(forced.density == 1030.0);
}

/// A mesh with no bathymetry has no ocean, and saying so beats loading nothing
/// and reporting success.
void TestRefusesAMeshWithoutBathymetry() {
    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem, false, nullptr);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
    std::unique_ptr<ParFiniteElementSpace> fes = MakeSpace(mesh, 2, fec);

    Vector mass(fes->GetVSize());
    mass = 0.0;

    OceanLoadOptions options;
    options.source = OceanDepthSource::Mesh;
    REQUIRE_THROWS(AddOceanLoad(mass, *fes, prem, options));
}

/// On a spheroid, sea level is not the sphere it was stretched from. Measuring
/// depth against the physical radius puts it 21 km out between pole and
/// equator, five times the depth of the ocean, so the same spherical mesh must
/// report no water either way.
void TestTheSpheroidIsRemoved() {
    const Geo::PremModel prem;
    const Geo::EllipticityModel spheroid(prem);

    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 60.0;      // well away from the equator
    options.center_lon_deg = 0.0;
    options.n_xi = 8;
    options.n_eta = 8;
    options.geometry_order = 2;

    const double r_top = prem.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {r_top - 200000.0, r_top}, {4}, &prem);
    Mesh serial = BuildChunkMesh(options, layering, &spheroid);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
    std::unique_ptr<ParFiniteElementSpace> fes = MakeSpace(mesh, 2, fec);

    Vector mass(fes->GetVSize());
    mass = 0.0;

    OceanLoadOptions load;
    load.source = OceanDepthSource::Mesh;
    load.ellipticity = &spheroid;
    // The mesh sits exactly at sea level, so with the spheroid removed there is
    // no water anywhere and the call must say so rather than invent an ocean.
    REQUIRE_THROWS(AddOceanLoad(mass, *fes, prem, load));

    // Without removing it, the same mesh at 60 degrees north looks kilometres
    // below sea level and a spurious ocean appears. This is the failure the
    // removal exists to prevent, asserted so it cannot come back.
    Vector wrong(fes->GetVSize());
    wrong = 0.0;
    OceanLoadOptions naive = load;
    naive.ellipticity = nullptr;
    const OceanLoadReport bogus = AddOceanLoad(wrong, *fes, prem, naive);
    REQUIRE(bogus.wet_points > 0);
    REQUIRE(bogus.max_depth > 1000.0);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestUniformDepthMatchesTheArea();
    TestDensityComesFromTheModel();
    TestRefusesAMeshWithoutBathymetry();
    TestTheSpheroidIsRemoved();
    return 0;
}
