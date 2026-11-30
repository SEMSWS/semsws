// SPDX-License-Identifier: GPL-3.0-or-later
// ocean_load_test — the water column's inertia, against answers that are known
// rather than plausible.
//
// The ocean is added to the diagonal mass as a surface integral, and a surface
// integral of a constant has a closed form: rho * h * (area of the boundary).
// So the load can be checked exactly rather than eyeballed, and every way it
// can go wrong -- the wrong boundary, faces counted twice, faces missed, the
// quadrature weight, the MPI reduction -- moves that number.
//
// It is checked at one, two and four ranks. The load is assembled per rank on
// a piece of the surface and reduced, and a partition of a ball that does not
// touch the surface at all is ordinary rather than exceptional: the core is
// several of them. Asserting the same total at every rank count is what pins
// that down.

#include "operator/OceanLoad.hpp"

#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;
using namespace mfem;

namespace {

constexpr int kOrder = 4;
constexpr double kWaterDensity = 1020.0;   // AddOceanLoad's fallback

/// What "the same number" means here. The load and the area integral below
/// sum the same faces in different orders and with different rules, so they
/// agree to round-off and not to the bit. Nine digits is still three orders
/// tighter than the smallest thing that can go wrong: one missing face out of
/// ninety-six is a per cent.
// Rounding of the build's real_t: 1e-9 in double.
const double kExact = SemTestTol(1.0e-9);

/// A coarse whole Earth. Only the free surface matters here, but the layering
/// has to reach the centre or there is no ball.
RadialLayering EarthLayering(const Geo::RadialModel1D& model) {
    const double r_cube = SuggestCubeRadius(model);
    return RadialLayering::FromInterfaces(
        {r_cube, Geo::kPremRICB, Geo::kPremRCMB, model.SurfaceRadius()},
        {1, 1, 1}, &model);
}

int g_n_lateral = 4;
int g_geometry_order = 2;

Mesh MakeBall(const Geo::RadialModel1D& model,
              const Geo::EllipticityModel* spheroid) {
    GlobalMeshOptions options;
    options.n_lateral = g_n_lateral;
    options.geometry_order = g_geometry_order;
    return BuildGlobalMesh(options, EarthLayering(model), spheroid);
}

/// The area of the free surface, integrated independently of the load.
///
/// Not 4 pi R^2: the mesh's surface is a degree-two approximation of a sphere
/// and its area is its own. Comparing the load against this rather than
/// against the analytic sphere separates "the load is wrong" from "the mesh is
/// coarse", which are different complaints.
double FreeSurfaceArea(ParFiniteElementSpace& fes, int attribute) {
    Mesh* mesh = fes.GetMesh();
    double local = 0.0;
    for (int b = 0; b < mesh->GetNBE(); b++) {
        if (mesh->GetBdrAttribute(b) != attribute) { continue; }
        ElementTransformation* trans = mesh->GetBdrElementTransformation(b);
        const IntegrationRule& ir =
            IntRules.Get(trans->GetGeometryType(), 2 * kOrder + 2);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            trans->SetIntPoint(&ip);
            local += ip.weight * trans->Weight();
        }
    }
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, fes.GetComm());
    return total;
}

struct Case {
    std::unique_ptr<Geo::EllipticityModel> spheroid;
    std::unique_ptr<Mesh> serial;
    std::unique_ptr<ParMesh> mesh;
    std::unique_ptr<H1_FECollection> fec;
    std::unique_ptr<ParFiniteElementSpace> fes;
};

/// A ball and a scalar space on it, spherical or spheroidal.
Case MakeCase(const Geo::RadialModel1D& model, bool ellipticity) {
    Case c;
    if (ellipticity) {
        c.spheroid.reset(new Geo::EllipticityModel(model));
    }
    c.serial.reset(new Mesh(MakeBall(model, c.spheroid.get())));
    c.mesh.reset(new ParMesh(MPI_COMM_WORLD, *c.serial));
    c.fec.reset(new H1_FECollection(kOrder, 3, mfem::BasisType::GaussLobatto));
    c.fes.reset(new ParFiniteElementSpace(c.mesh.get(), c.fec.get(), 1,
                                          Ordering::byNODES));
    return c;
}

OceanLoadOptions ConstantWater(double thickness, double min_depth = 50.0) {
    OceanLoadOptions options;
    options.source = OceanDepthSource::Constant;
    options.thickness = thickness;
    options.min_depth = min_depth;
    options.surface_attribute = kGlobalSurface;
    return options;
}

/**
 * A uniform ocean weighs its own volume, exactly.
 *
 * The strongest statement available: the load is a surface integral of a
 * constant, so it equals the density times the thickness times the area, and
 * the area can be integrated separately. Round-off is the only slack.
 */
void TestAUniformOceanWeighsItsVolume() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    const double thickness = 4000.0;
    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    const OceanLoadReport report =
        AddOceanLoad(mass, *c.fes, prem, ConstantWater(thickness));

    const double area = FreeSurfaceArea(*c.fes, kGlobalSurface);
    const double expected = kWaterDensity * thickness * area;
    if (Mpi::Root()) {
        std::printf("uniform ocean: %.10e kg against %.10e (area %.6e m^2)\n",
                    report.added_mass, expected, area);
    }
    REQUIRE_REL(report.added_mass, expected, kExact);
    REQUIRE(report.dry_points == 0);
    REQUIRE(report.wet_points > 0);
    REQUIRE_REL(report.density, kWaterDensity, kExact);
    REQUIRE_REL(report.mean_depth, thickness, kExact);

    // The mesh is a coarse sphere, so its area is near the analytic one but
    // not equal to it. Loose on purpose: this checks the mesh, not the load.
    const double sphere = 4.0 * M_PI * prem.SurfaceRadius() *
                          prem.SurfaceRadius();
    REQUIRE_REL(area, sphere, 0.02);
}

/**
 * The total does not depend on how the mesh was cut up.
 *
 * Run at one, two and four ranks against the same closed form. The load is
 * assembled on each rank's own piece of the surface and reduced, and a
 * partition that holds none of the surface is ordinary -- so both the sum and
 * the "is there a free surface at all" question have to be asked of the whole
 * mesh. Asked per rank, the first understates and the second aborts.
 */
void TestTheTotalIsIndependentOfThePartition() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    const double thickness = 3000.0;
    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    const OceanLoadReport report =
        AddOceanLoad(mass, *c.fes, prem, ConstantWater(thickness));

    const double expected =
        kWaterDensity * thickness * FreeSurfaceArea(*c.fes, kGlobalSurface);
    if (Mpi::Root()) {
        std::printf("at %d rank(s): %.10e kg, %lld wet points\n",
                    Mpi::WorldSize(), report.added_mass, report.wet_points);
    }
    REQUIRE_REL(report.added_mass, expected, kExact);

    // Every rank sees the same total, not just the root: the value is used to
    // decide whether to abort, and a decision taken on some ranks only hangs.
    double from_root = report.added_mass;
    MPI_Bcast(&from_root, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    REQUIRE(from_root == report.added_mass);
}

/**
 * Doubling the water doubles the mass, and no water is no mass.
 *
 * Cheap, and it separates a scale error from an area error: the first case
 * would move both numbers, the second only their ratio.
 */
void TestItScalesWithTheWater() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    const double one = AddOceanLoad(mass, *c.fes, prem,
                                    ConstantWater(1000.0)).added_mass;
    mass = 0.0;
    const double two = AddOceanLoad(mass, *c.fes, prem,
                                    ConstantWater(2000.0)).added_mass;
    REQUIRE_REL(two, 2.0 * one, kExact);
}

/**
 * `min_depth` is a threshold, not a taper.
 *
 * Water just under it is not water at all and water just over it is water at
 * full depth. Both sides are checked because a wrong comparison passes one of
 * them.
 */
void TestTheThresholdIsHard() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    const OceanLoadReport dry =
        AddOceanLoad(mass, *c.fes, prem, ConstantWater(49.0, 50.0));
    REQUIRE(dry.wet_points == 0);
    REQUIRE(dry.added_mass == 0.0);
    REQUIRE(dry.dry_points > 0);

    mass = 0.0;
    const OceanLoadReport wet =
        AddOceanLoad(mass, *c.fes, prem, ConstantWater(51.0, 50.0));
    REQUIRE(wet.dry_points == 0);
    REQUIRE(wet.wet_points == dry.dry_points);
    REQUIRE_REL(wet.added_mass,
                kWaterDensity * 51.0 * FreeSurfaceArea(*c.fes, kGlobalSurface),
                kExact);
}

/**
 * What a mesh with no relief reports is its own geometry, and nothing else.
 *
 * `source: mesh` reads the depth as `sea level - radius` at the quadrature
 * points of the free surface, and a face of geometry degree p passes through
 * the sphere at its nodes and sags between them. So a ball with no topography
 * at all reports an ocean, and the ocean is the interpolation error:
 *
 *     eight elements per chunk edge, geometry order 2   1053 m
 *                                                 3       19 m
 *                                                 4        0.3 m
 *
 * The load is right; the surface really is that far below sea level, and the
 * waves reflect off the same surface. What this pins is where the number comes
 * from, because it does not look like a discretisation error -- it looks like
 * bathymetry. Measured at the nodes of an order-4 field on an order-2 geometry
 * it is unchanged, since those nodes are not the geometry's.
 *
 * It matters at production resolution. Sixteen elements per chunk edge at
 * geometry order 2 leaves 150 m, which is above the 50 m `min_depth` the
 * examples use and a seventh of the highest ground a filtered ETOPO leaves --
 * so it floods plains. Either the geometry order carries the sphere, or
 * `min_depth` has to clear the sag.
 *
 * The ellipticity is not involved: a spheroidal mesh with the stretch properly
 * removed reports the same number as a mesh that was never stretched.
 */
void TestAFlatMeshReportsItsOwnGeometry() {
    const Geo::PremModel prem;

    OceanLoadOptions options;
    options.source = OceanDepthSource::Mesh;
    options.min_depth = 0.001;
    options.surface_attribute = kGlobalSurface;

    double worst[3] = {0.0, 0.0, 0.0};
    const int orders[3] = {2, 3, 4};
    for (int k = 0; k < 3; k++) {
        g_geometry_order = orders[k];
        g_n_lateral = 8;
        Case c = MakeCase(prem, /*ellipticity=*/false);
        Vector mass(c.fes->GetVSize());
        mass = 0.0;
        try {
            worst[k] = AddOceanLoad(mass, *c.fes, prem, options).max_depth;
        } catch (const std::invalid_argument&) {
            worst[k] = 0.0;   // nothing below sea level at all
        }
        if (Mpi::Root()) {
            std::printf("geometry order %d: %.2f m of ocean on a flat ball\n",
                        orders[k], worst[k]);
        }
    }
    g_geometry_order = 2;
    g_n_lateral = 4;

    // Hundreds of metres at order two, and gone by order four. The gap is the
    // whole point: a test that only checked "small at order four" would pass
    // on a load that returned zero for the wrong reason.
    REQUIRE(worst[0] > 500.0);
    REQUIRE(worst[1] < 0.1 * worst[0]);
    // One metre, or the rounding of a position at the Earth's surface when
    // real_t is float (~0.4 m per ulp), whichever is larger.
    REQUIRE(worst[2] < std::max(1.0, SemTestTol(0.0) * prem.SurfaceRadius()));

    // And the stretch is not what produces it.
    g_geometry_order = 2;
    Case spheroidal = MakeCase(prem, /*ellipticity=*/true);
    OceanLoadOptions told = options;
    told.ellipticity = spheroidal.spheroid.get();
    Vector mass(spheroidal.fes->GetVSize());
    mass = 0.0;
    const double on_spheroid =
        AddOceanLoad(mass, *spheroidal.fes, prem, told).max_depth;

    Case spherical = MakeCase(prem, /*ellipticity=*/false);
    Vector flat(spherical.fes->GetVSize());
    flat = 0.0;
    const double on_sphere =
        AddOceanLoad(flat, *spherical.fes, prem, options).max_depth;
    if (Mpi::Root()) {
        std::printf("spheroid %.1f m against sphere %.1f m\n", on_spheroid,
                    on_sphere);
    }
    REQUIRE_REL(on_spheroid, on_sphere, 0.05);
}

/**
 * The water lands on the free surface and nowhere else.
 *
 * `surface_elements == 0` is the only thing the load checks about its
 * boundary, so an attribute that exists but is not the surface passes it. What
 * distinguishes the two is where the mass ends up: every degree of freedom the
 * load touched has to belong to a boundary element of the free surface.
 */
void TestTheMassLandsOnTheSurfaceOnly() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    AddOceanLoad(mass, *c.fes, prem, ConstantWater(4000.0));

    std::set<int> on_surface;
    Array<int> dofs;
    for (int b = 0; b < c.mesh->GetNBE(); b++) {
        if (c.mesh->GetBdrAttribute(b) != kGlobalSurface) { continue; }
        c.fes->GetBdrElementDofs(b, dofs);
        for (int i = 0; i < dofs.Size(); i++) {
            on_surface.insert(dofs[i] < 0 ? -1 - dofs[i] : dofs[i]);
        }
    }

    int touched = 0, stray = 0;
    for (int d = 0; d < mass.Size(); d++) {
        if (mass(d) == 0.0) { continue; }
        touched++;
        if (on_surface.count(d) == 0) { stray++; }
    }
    if (Mpi::Root()) {
        std::printf("mass on %d dofs, %d of them off the surface\n", touched,
                    stray);
    }
    REQUIRE(touched > 0);
    REQUIRE(stray == 0);

    // And it reached the whole surface, not a corner of it: every surface dof
    // of a uniformly flooded planet carries water.
    REQUIRE(touched == static_cast<int>(on_surface.size()));
}

/**
 * A boundary that is not the free surface is refused.
 *
 * A ball has one boundary, so asking for another finds nothing anywhere --
 * which is the case that has to abort rather than return an empty load. The
 * question is asked of the whole mesh, so this also fails if the check went
 * back to being per rank.
 */
/**
 * The water in the vector weighs what the report says it weighs.
 *
 * The report is MPI-reduced and has always been right, and every test above
 * reads it. The vector was not: it is accumulated from boundary-element
 * quadrature, so a free-surface node on a partition seam held only the faces
 * of the rank looking at it. That vector is what goes into the diagonal mass,
 * so the mass carried less water than the report claimed and a different
 * amount on each side of every seam, and the inverse mass -- which multiplies
 * the right-hand side elementwise -- differed between ranks from the first
 * step. At one rank there are no seams and the two agree, which is why nothing
 * showed.
 *
 * Summing over the true DOFs is the reading that catches it: one owner per
 * shared node, so an unassembled vector loses the other ranks' share and the
 * total comes out short. It is exact at every rank count only if the vector
 * has been assembled.
 */
void TestTheVectorCarriesTheWholeOceanAtEveryRankCount() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, false);

    ParGridFunction water(c.fes.get());
    water = 0.0;
    const OceanLoadReport report =
        AddOceanLoad(water, *c.fes, prem, ConstantWater(4000.0));

    Vector owned(c.fes->GetTrueVSize());
    water.GetTrueDofs(owned);
    double local = owned.Sum();
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, c.fes->GetComm());

    if (Mpi::Root()) {
        std::printf("np=%d: vector holds %.6e, report says %.6e\n",
                    Mpi::WorldSize(), total, report.added_mass);
    }
    REQUIRE_REL(total, report.added_mass, kExact);
}

void TestAnAbsentBoundaryIsRefused() {
    const Geo::PremModel prem;
    Case c = MakeCase(prem, /*ellipticity=*/false);

    OceanLoadOptions options = ConstantWater(4000.0);
    // Past every attribute the mesh has. Not kGlobalSurface + 1: the band
    // interfaces are boundary elements, and that is the first of them.
    int highest = 0;
    for (int b = 0; b < c.fes->GetParMesh()->GetNBE(); b++) {
        highest = std::max(highest, c.fes->GetParMesh()->GetBdrAttribute(b));
    }
    options.surface_attribute = highest + 1;

    Vector mass(c.fes->GetVSize());
    mass = 0.0;
    bool refused = false;
    try {
        AddOceanLoad(mass, *c.fes, prem, options);
    } catch (const std::invalid_argument& e) {
        refused = true;
        if (Mpi::Root()) { std::printf("refused: %s\n", e.what()); }
    }
    REQUIRE(refused);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestAUniformOceanWeighsItsVolume();
    TestTheTotalIsIndependentOfThePartition();
    TestItScalesWithTheWater();
    TestTheThresholdIsHard();
    TestAFlatMeshReportsItsOwnGeometry();
    TestTheMassLandsOnTheSurfaceOnly();
    TestTheVectorCarriesTheWholeOceanAtEveryRankCount();
    TestAnAbsentBoundaryIsRefused();
    return 0;
}
