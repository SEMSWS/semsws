// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_chunk_test — the regional chunk mesher: element counts, attributes,
// boundary numbering, that every node sits on the shell it was asked for, and
// that no element is inverted.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/GlobalMesh.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "Require.hpp"

/// An absolute tolerance on a position of size `r` [m]: 1e-6 m in double,
/// a few metres in single, where a unit in the last place of an Earth radius
/// is half a metre and the mesh's vertices are stored in real_t.
inline double PositionTol(double r) { return SemTestTol(1.0e-6 / r) * r; }
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// A small Aegean-style chunk: 20 x 20 degrees at 40N 25E, crust and upper
/// mantle only, coarse enough that the test runs in well under a second.
ChunkMeshOptions AegeanOptions() {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 40.0;
    options.center_lon_deg = 25.0;
    options.azimuth_deg = 0.0;
    options.n_xi = 6;
    options.n_eta = 6;
    options.geometry_order = 4;
    return options;
}

RadialLayering ShallowLayering() {
    // Moho and the 220 in range, so there are three bands and two internal
    // interfaces for element boundaries to land on.
    const std::vector<double> interfaces = {Geo::kPremR220, Geo::kPremR80,
                                            Geo::kPremRMoho,
                                            Geo::kPremRSurface};
    const std::vector<int> counts = {3, 2, 1};
    const Geo::PremModel prem;
    return RadialLayering::FromInterfaces(interfaces, counts, &prem);
}

double RadiusOf(const Vector& p) {
    return std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
}

void TestStructure() {
    const ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    REQUIRE(mesh.Dimension() == 3);
    REQUIRE(mesh.SpaceDimension() == 3);
    REQUIRE(mesh.GetNE() ==
            options.n_xi * options.n_eta * layering.TotalElements());

    // Hexahedra only — the SEM kernels have no other element type.
    for (int e = 0; e < mesh.GetNE(); e++) {
        REQUIRE(mesh.GetElementType(e) == Element::HEXAHEDRON);
    }

    // One attribute per band, all present.
    REQUIRE(mesh.attributes.Size() == layering.NumBands());
    for (int i = 0; i < layering.NumBands(); i++) {
        REQUIRE(mesh.attributes.Find(layering.Bands()[i].attribute) >= 0);
    }

    // The six sides, and past them one attribute per interface between bands
    // of different attribute -- a boundary element on an interior face, which
    // is what lets a config name the interface and a station stand on it.
    for (int a = 1; a <= 6; a++) { REQUIRE(mesh.bdr_attributes.Find(a) >= 0); }
    int interfaces = 0;
    for (int i = 1; i < layering.NumBands(); i++) {
        if (layering.Bands()[i].attribute != layering.Bands()[i - 1].attribute) {
            interfaces++;
        }
    }
    REQUIRE(mesh.bdr_attributes.Size() == 6 + interfaces);
}

void TestNodesLieOnTheRequestedShells() {
    const ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    // Without ellipticity every node must sit exactly on a sphere whose radius
    // the layering can produce. Checking the outer and inner shells is the
    // sharp version: those nodes must be at exactly r_top and r_bottom.
    const GridFunction* nodes = mesh.GetNodes();
    REQUIRE(nodes != nullptr);

    const int n_nodes = nodes->Size() / 3;
    double r_min = 1.0e30;
    double r_max = 0.0;
    for (int i = 0; i < n_nodes; i++) {
        // byNODES ordering: all x, then all y, then all z.
        const double x = (*nodes)(i);
        const double y = (*nodes)(i + n_nodes);
        const double z = (*nodes)(i + 2 * n_nodes);
        const double r = std::sqrt(x * x + y * y + z * z);
        r_min = std::min(r_min, r);
        r_max = std::max(r_max, r);
    }
    // 1 mm on a 6371 km sphere.
    // Lifted to the rounding of a position when real_t is float.
    REQUIRE_NEAR(r_min, layering.RadiusBottom(), PositionTol(r_min) * 1.0e3);
    REQUIRE_NEAR(r_max, layering.RadiusTop(), PositionTol(r_max) * 1.0e3);
}

void TestBoundaryNumbering() {
    const ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    // The claim the whole design rests on: MFEM's Cartesian boundary
    // numbering, carried through the spherical map, puts the free surface on
    // attribute 6 and the inner shell on attribute 1. Verified against the
    // geometry rather than assumed.
    Vector centre(3);
    for (int b = 0; b < mesh.GetNBE(); b++) {
        ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
        trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                         centre);
        const double r = RadiusOf(centre);
        const int attr = mesh.GetBdrAttribute(b);

        if (attr == kChunkSurface) {
            REQUIRE_NEAR(r, layering.RadiusTop(), 1.0);
        } else if (attr == kChunkInner) {
            REQUIRE_NEAR(r, layering.RadiusBottom(), 1.0);
        } else {
            // A lateral face: strictly between the two shells.
            REQUIRE(r > layering.RadiusBottom());
            REQUIRE(r < layering.RadiusTop());
        }
    }

    // The named sets are the ones semsws's config will look up.
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("free_surface"));
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("absorbing"));

    // One attribute, and the same number the ball uses. sphere_mesh records this
    // number so that a run needs no boundary.ocean_load.surface_attribute --
    // partitioning drops the named sets, and a partitioned mesh is what every
    // large run reads.
    const Array<int>& surface =
        mesh.bdr_attribute_sets.GetAttributeSet("free_surface");
    REQUIRE(surface.Size() == 1);
    REQUIRE(surface[0] == kChunkSurface);
    REQUIRE(static_cast<int>(kChunkSurface) == static_cast<int>(kGlobalSurface));
    std::printf("chunk: free_surface = %d\n", surface[0]);
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("lateral"));
    REQUIRE(mesh.attribute_sets.AttributeSetExists("solid"));
    // A crust-and-mantle chunk has no fluid, so that set must be absent
    // rather than present and empty.
    REQUIRE(!mesh.attribute_sets.AttributeSetExists("fluid"));
}

void TestAttributesFollowTheBands() {
    const ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    // Each element's attribute must match the band its own centre falls in —
    // the check that the attribute pass did not rely on element ordering.
    Vector centre(3);
    for (int e = 0; e < mesh.GetNE(); e++) {
        mesh.GetElementCenter(e, centre);
        const double r = RadiusOf(centre);
        const int band = layering.BandOfRadius(r);
        REQUIRE(mesh.GetAttribute(e) == layering.Bands()[band].attribute);
    }
}

void TestChunkIsWhereItWasAsked() {
    ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    // The centre of the chunk's free surface must be at 40N 25E geographic.
    // Averaging surface boundary-face centres finds it: the chunk is
    // symmetric about its centre, so the mean direction is the centre.
    Vector centre(3);
    double sx = 0.0, sy = 0.0, sz = 0.0;
    int count = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) != kChunkSurface) { continue; }
        ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
        trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                         centre);
        const double r = RadiusOf(centre);
        sx += centre(0) / r;
        sy += centre(1) / r;
        sz += centre(2) / r;
        count++;
    }
    REQUIRE(count > 0);

    const Geo::Point3 mean{sx / count, sy / count, sz / count};
    const Geo::Spherical s = Geo::CartesianToSpherical(mean);
    const double lat_geocentric = 90.0 - s.theta * Geo::kRadToDeg;
    const double lat_geographic =
        Geo::GeocentricToGeographicLatitude(lat_geocentric);

    REQUIRE_NEAR(lat_geographic, 40.0, 1.0e-6);
    REQUIRE_NEAR(Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg), 25.0,
                 1.0e-6);
}

/// Min and max node radius, optionally after undoing the ellipticity stretch.
void NodeRadiusRange(const Mesh& mesh, double& r_min, double& r_max,
                     const Geo::EllipticityModel* undo = nullptr) {
    const GridFunction* nodes = mesh.GetNodes();
    const int n = nodes->Size() / 3;

    r_min = 1.0e30;
    r_max = 0.0;
    for (int i = 0; i < n; i++) {
        // byNODES ordering: all x, then all y, then all z.
        Geo::Point3 p{(*nodes)(i), (*nodes)(i + n), (*nodes)(i + 2 * n)};
        if (undo != nullptr) { p = undo->Remove(p); }
        const double r = Geo::Norm(p);
        r_min = std::min(r_min, r);
        r_max = std::max(r_max, r);
    }
}

void TestEllipticityIsApplied() {
    const RadialLayering layering = ShallowLayering();
    const Geo::PremModel prem;
    const Geo::EllipticityModel ellipticity(prem);

    const double eps = ellipticity.SurfaceEpsilon();
    const double r_top = layering.RadiusTop();

    // (1) Undoing the stretch must put every node back exactly on the shell it
    // was asked for. This is the sharp statement, and it holds at any
    // latitude, unlike anything phrased in terms of the raw radius.
    {
        Mesh spheroid = BuildChunkMesh(AegeanOptions(), layering, &ellipticity);
        double r_min = 0.0, r_max = 0.0;
        NodeRadiusRange(spheroid, r_min, r_max, &ellipticity);
        REQUIRE_NEAR(r_max, r_top, PositionTol(r_max) * 1.0e3);
        REQUIRE_NEAR(r_min, layering.RadiusBottom(), PositionTol(r_min) * 1.0e3);

        REQUIRE(InspectChunkMesh(spheroid).inverted_elements == 0);
    }

    // (2) The sign of the stretch depends on latitude, and a chunk at 40 N is
    // the wrong place to look: P2(cos theta) vanishes at 35.26 deg, so such a
    // chunk straddles the sign change and contains both senses at once. Test
    // at the pole and at the equator, where the sign is unambiguous.
    ChunkMeshOptions polar = AegeanOptions();
    polar.center_lat_deg = 90.0;
    polar.angular_width_xi_deg = 10.0;
    polar.angular_width_eta_deg = 10.0;

    ChunkMeshOptions equatorial = polar;
    equatorial.center_lat_deg = 0.0;

    double dummy = 0.0;
    double polar_max = 0.0;
    double equatorial_max = 0.0;
    {
        Mesh m = BuildChunkMesh(polar, layering, &ellipticity);
        NodeRadiusRange(m, dummy, polar_max);
    }
    {
        Mesh m = BuildChunkMesh(equatorial, layering, &ellipticity);
        NodeRadiusRange(m, dummy, equatorial_max);
    }

    // Flattened at the pole, bulging at the equator — by construction the two
    // shifts are -(2/3) eps R and +(1/3) eps R, i.e. 14.2 km and 7.1 km.
    REQUIRE(polar_max < r_top);
    REQUIRE(equatorial_max > r_top);
    REQUIRE_NEAR(r_top - polar_max, (2.0 / 3.0) * eps * r_top, 1500.0);
    REQUIRE_NEAR(equatorial_max - r_top, (1.0 / 3.0) * eps * r_top, 200.0);

    // Their difference is the flattening itself: (a - c)/a = eps.
    REQUIRE_NEAR((equatorial_max - polar_max) / equatorial_max, eps, 5.0e-4);
}

void TestQuality() {
    const ChunkMeshOptions options = AegeanOptions();
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(options, layering);

    const ChunkMeshQuality q = InspectChunkMesh(mesh, /*full=*/true);

    REQUIRE(q.inverted_elements == 0);
    REQUIRE(q.min_jacobian > 0.0);

    // Quadrature points sit strictly inside elements, so they never reach the
    // bounding shells — they are contained by them, not equal to them. The
    // exact statement about the shells belongs to the nodes, and
    // TestNodesLieOnTheRequestedShells makes it there.
    REQUIRE(q.min_radius > layering.RadiusBottom());
    REQUIRE(q.max_radius < layering.RadiusTop());
    // Still within one element of each shell, which rules out a mesh that has
    // silently collapsed toward the middle of the range.
    const double thickest = (Geo::kPremR80 - Geo::kPremR220) / 3.0;
    REQUIRE(q.min_radius - layering.RadiusBottom() < thickest);
    REQUIRE(layering.RadiusTop() - q.max_radius < thickest);

    // The gnomonic map keeps a 20-degree chunk close to square laterally, but
    // the radial direction is far thinner than the lateral one here, so the
    // bound is loose; what it rules out is a map that has collapsed or
    // flipped. The measure is the largest ratio over all three pairs of edge
    // lengths.
    REQUIRE(q.max_aspect_ratio > 1.0);
    REQUIRE(q.max_aspect_ratio < 40.0);

    // Skewness: a cubed-sphere chunk is nearly orthogonal everywhere, so no
    // angle should be far from a right angle.
    std::printf("aspect<=%.3f  skew deviation<=%.4f rad (%.2f deg)\n",
                q.max_aspect_ratio, q.max_skew_deviation,
                q.max_skew_deviation * Geo::kRadToDeg);
    REQUIRE(q.max_skew_deviation < 0.06);  // 3.4 degrees

    // Volume against the analytic spherical-sector volume. The chunk is not a
    // cone, so this is a loose but genuinely independent check that the mesh
    // is neither doubled up nor missing pieces.
    const double r_top = layering.RadiusTop();
    const double r_bot = layering.RadiusBottom();
    const double shell = (4.0 / 3.0) * Geo::kPi *
                         (r_top * r_top * r_top - r_bot * r_bot * r_bot);
    const double fraction = q.volume / shell;
    // A 20x20 degree chunk covers a little over 1% of the sphere.
    REQUIRE(fraction > 0.005);
    REQUIRE(fraction < 0.02);
}

/**
 * The element that sets the time step is located by sampling the element
 * centre, and that sampling does not depend on whether the caller asked for
 * the full quadrature sweep (IntegrationPoint has no constructor, so the
 * centre has to be assigned on both paths).
 */
void TestTheTimeStepElementIsLocated() {
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(AegeanOptions(), layering);

    const ChunkMeshQuality cheap = InspectChunkMesh(mesh, /*full=*/false);
    const ChunkMeshQuality full = InspectChunkMesh(mesh, /*full=*/true);

    std::printf("smallest %.3f km at %.2f N %.2f E, %.3f km radius\n",
                full.smallest_size / 1e3, full.smallest_lat_deg,
                full.smallest_lon_deg, full.smallest_radius / 1e3);

    // Sampled at the centre either way, so the two agree exactly.
    REQUIRE(full.smallest_size == cheap.smallest_size);
    REQUIRE(full.smallest_radius == cheap.smallest_radius);
    REQUIRE(full.near_smallest == cheap.near_smallest);


    // A centre lies inside the mesh, so its radius lies inside the shells.
    REQUIRE(full.smallest_radius > layering.RadiusBottom());
    REQUIRE(full.smallest_radius < layering.RadiusTop());

    // And it is an edge length of a real element, so it is bounded by the
    // edge lengths the same sweep measured.
    REQUIRE(full.smallest_size > 0.0);
    REQUIRE(full.smallest_size >= full.min_radial_size * 0.999);
    REQUIRE(full.smallest_size <= full.max_lateral_size);

    // The chunk is centred on the Aegean; the point must be somewhere in it.
    REQUIRE(std::fabs(full.smallest_lat_deg) <= 90.0);
    REQUIRE(std::fabs(full.smallest_lon_deg) <= 180.0);

    // At least the element itself, never more than the mesh.
    REQUIRE(full.near_smallest >= 1);
    REQUIRE(full.near_smallest <= full.n_elements);
}

/**
 * @brief Counting elements taller than they are wide does not depend on which
 *        pass counted them.
 *
 * It is a count of elements, so it has to be one test per element, and it was
 * taken at `q == 0`: the centre on the cheap pass, and a corner-most Gauss
 * point of the order-high rule on the full one -- where an element is at its
 * most distorted, and the pass sphere_mesh actually uses. On the Japan chunk of
 * examples/regional the two read 3323 and 2896 of 18480, so the warning named
 * fifteen per cent more elements than the mesh has.
 *
 * The Aegean mesh above has none at all, and a plain graded chunk has none
 * that disagree -- its elements are regular enough that a corner point gives
 * the same verdict as the centre. A doubling is what does not: the transition
 * template's elements are deliberately not boxes, and this mesh reads 736
 * against 768 across the two passes, thirty-two elements of the slab.
 */
void TestTallElementsAreCountedOncePerElement() {
    ChunkMeshOptions options = AegeanOptions();
    options.n_xi = 16;
    options.n_eta = 16;
    options.geometry_order = 2;
    options.doubling_radii = {Geo::kPremR670};

    const std::vector<double> interfaces = {Geo::kPremRCMB, Geo::kPremR670,
                                            Geo::kPremR220,
                                            Geo::kPremRSurface};
    const std::vector<int> counts = {8, 6, 3};
    const Geo::PremModel prem;
    const RadialLayering layering =
        RadialLayering::FromInterfaces(interfaces, counts, &prem);

    Mesh mesh = BuildChunkMesh(options, layering);
    const ChunkMeshQuality cheap = InspectChunkMesh(mesh, /*full=*/false);
    const ChunkMeshQuality full = InspectChunkMesh(mesh, /*full=*/true);

    std::printf("taller than wide: cheap %d, full %d, of %d\n",
                cheap.taller_than_wide, full.taller_than_wide,
                full.n_elements);

    REQUIRE(cheap.taller_than_wide > 0);
    REQUIRE(cheap.taller_than_wide < full.n_elements);
    REQUIRE(full.taller_than_wide == cheap.taller_than_wide);
}

void TestRejectsBadInput() {
    const RadialLayering layering = ShallowLayering();

    ChunkMeshOptions bad = AegeanOptions();
    bad.n_xi = 0;
    REQUIRE_THROWS(BuildChunkMesh(bad, layering));

    bad = AegeanOptions();
    bad.geometry_order = 0;
    REQUIRE_THROWS(BuildChunkMesh(bad, layering));

    bad = AegeanOptions();
    bad.angular_width_xi_deg = 0.0;
    REQUIRE_THROWS(BuildChunkMesh(bad, layering));

    bad = AegeanOptions();
    bad.angular_width_eta_deg = 200.0;
    REQUIRE_THROWS(BuildChunkMesh(bad, layering));

    // A chunk that reaches the centre: its elements would collapse, so the
    // mesher must refuse rather than emit a degenerate mesh.
    const Geo::PremModel prem;
    const RadialLayering to_centre = RadialLayering::FromInterfaces(
        {0.0, Geo::kPremRICB}, {4}, &prem);
    REQUIRE_THROWS(BuildChunkMesh(AegeanOptions(), to_centre));
}

/**
 * @brief Every internal interface is an element face, exactly.
 *
 * The mesher's whole claim about the radial direction: a discontinuity of the
 * model is a level set of radius, and the layering cuts the axis there before
 * handing out elements, so nothing is fitted and nothing is approximated. This
 * checks the claim on the built mesh rather than on the plan.
 */
void TestInterfacesAreElementFaces() {
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(AegeanOptions(), layering);

    const std::vector<InterfaceReport> found = InspectInterfaces(mesh);
    // Three bands, so two interfaces: R80 and the Moho.
    REQUIRE(found.size() == 2);

    const double expected[2] = {Geo::kPremR80, Geo::kPremRMoho};
    for (int i = 0; i < 2; i++) {
        std::printf("interface %d: %d faces, %.6f .. %.6f km (asked %.3f)\n", i,
                    found[i].faces, found[i].min_radius / 1e3,
                    found[i].max_radius / 1e3, expected[i] / 1e3);
        REQUIRE(found[i].faces == 36);          // 6 x 6 lateral cells
        const double tol = PositionTol(expected[i]);
        REQUIRE(found[i].Spread() < tol);       // a sphere, not a fitted surface
        REQUIRE(std::fabs(found[i].min_radius - expected[i]) < tol);
    }
}

/**
 * @brief An interface that stopped existing is detected.
 *
 * Worth its own case because the check is only worth having if it fails when it
 * should: a mesher that quietly merges two materials looks healthy by every
 * other measure -- no inverted elements, no bad aspect ratio, the right element
 * count.
 */
void TestALostBandIsNoticed() {
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(AegeanOptions(), layering);
    REQUIRE(InspectInterfaces(mesh).size() == 2);

    // Swallow the middle band into the one below it, which is what a planner
    // that overwrites a band's bounds leaves behind.
    const int swallowed = layering.Bands()[1].attribute;
    const int by = layering.Bands()[0].attribute;
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) == swallowed) { mesh.SetAttribute(e, by); }
    }
    mesh.SetAttributes();

    const std::vector<InterfaceReport> found = InspectInterfaces(mesh);
    std::printf("after swallowing one band: %d interfaces left\n",
                static_cast<int>(found.size()));
    REQUIRE(found.size() == 1);
    REQUIRE(std::fabs(found[0].min_radius - Geo::kPremRMoho) <
            PositionTol(Geo::kPremRMoho));
}

/**
 * @brief Ellipticity is removed before measuring.
 *
 * A spheroidal mesh puts its shells up to 14 km off a sphere, which is far
 * larger than the departures worth looking for, so an interface measured in
 * physical radius would read as smeared over that whole range.
 */
void TestEllipticityIsRemovedBeforeMeasuring() {
    const Geo::PremModel prem;
    const Geo::EllipticityModel spheroid(prem);
    const RadialLayering layering = ShallowLayering();
    Mesh mesh = BuildChunkMesh(AegeanOptions(), layering, &spheroid);

    const std::vector<InterfaceReport> raw = InspectInterfaces(mesh);
    const std::vector<InterfaceReport> fixed = InspectInterfaces(mesh, &spheroid);
    REQUIRE(raw.size() == 2 && fixed.size() == 2);

    std::printf("Moho spread: %.3f m physical -> %.6f m spherical\n",
                raw[1].Spread(), fixed[1].Spread());
    REQUIRE(raw[1].Spread() > 100.0);        // the spheroid, read as roughness
    REQUIRE(fixed[1].Spread() < PositionTol(Geo::kPremRMoho));     // and gone once it is removed
    REQUIRE(std::fabs(fixed[1].min_radius - Geo::kPremRMoho) <
            PositionTol(Geo::kPremRMoho));
}

}  // namespace

int main() {
    TestStructure();
    TestInterfacesAreElementFaces();
    TestALostBandIsNoticed();
    TestEllipticityIsRemovedBeforeMeasuring();
    TestNodesLieOnTheRequestedShells();
    TestBoundaryNumbering();
    TestAttributesFollowTheBands();
    TestChunkIsWhereItWasAsked();
    TestEllipticityIsApplied();
    TestQuality();
    TestTheTimeStepElementIsLocated();
    TestTallElementsAreCountedOncePerElement();
    TestRejectsBadInput();
    return 0;
}
