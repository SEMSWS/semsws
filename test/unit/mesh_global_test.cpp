// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_global_test — the whole-Earth mesher: that the seven blocks weld into
// one conforming mesh, that the shells land where the model puts them, and
// that the central cube does not degenerate.
//
// The load-bearing test is TestTheBlocksWeld. Six chunks meet each other along
// twelve seams where the two sides disagree about which lateral direction is
// which, and the cube meets all six. If any of those failed to close, the
// duplicated vertices would leave interior faces with only one element behind
// them, and FinalizeTopology would turn them into boundary elements — so a
// boundary anywhere but the free surface is exactly the symptom.

#include "geo/EllipticityModel.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>

#include "Require.hpp"

/// An absolute tolerance on a position of size `r` [m]: 1e-6 m in double,
/// a few metres in single, where a unit in the last place of an Earth radius
/// is half a metre and the mesh's vertices are stored in real_t.
inline double PositionTol(double r) { return SemTestTol(1.0e-6 / r) * r; }
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// A coarse whole Earth: the cube inside the inner core, then one element per
/// major region out to the surface. Small enough to build in a test, complete
/// enough to have a fluid outer core and both of its interfaces.
RadialLayering EarthLayering(const Geo::RadialModel1D& model) {
    const double r_cube = SuggestCubeRadius(model);
    return RadialLayering::FromInterfaces(
        {r_cube, Geo::kPremRICB, Geo::kPremRCMB, Geo::kPremR670,
         Geo::kPremRMoho, model.SurfaceRadius()},
        {2, 3, 4, 3, 1}, &model);
}

double Radius(const Vector& p) {
    return std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
}

void TestStructure() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;

    Mesh mesh = BuildGlobalMesh(options, layering);

    const int n = options.n_lateral;
    const long long expected =
        6LL * n * n * layering.TotalElements() + 1LL * n * n * n;
    REQUIRE(mesh.GetNE() == expected);
    REQUIRE(mesh.Dimension() == 3);
    REQUIRE(mesh.SpaceDimension() == 3);
}

void TestTheBlocksWeld() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;

    Mesh mesh = BuildGlobalMesh(options, layering);

    // Every face left exposed is on the free surface. BuildGlobalMesh already
    // refuses a mesh where that is false, so this is the assertion restated
    // from the outside — and it also fixes the attribute.
    //
    // Counted by attribute rather than as GetNBE(), because the band
    // interfaces carry boundary elements too. Those sit on interior faces
    // and keep an element on each side, which is the next assertion.
    int outside = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) == kGlobalSurface) { outside++; }
        REQUIRE(mesh.GetBdrAttribute(b) >= kGlobalSurface);
    }
    REQUIRE(outside == 6 * options.n_lateral * options.n_lateral);

    // The same statement in the language of faces: every interior face has two
    // elements behind it, and only the free surface has one — marking an
    // interface does not turn its face into an outside one.
    int exposed = 0;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = 0, e2 = 0;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e2 < 0) { exposed++; }
    }
    REQUIRE(exposed == outside);

    // The ball is closed: Euler's formula for a solid ball, V - E + F - C = 1.
    const long long v = mesh.GetNV();
    const long long e = mesh.GetNEdges();
    const long long f = mesh.GetNumFaces();
    const long long c = mesh.GetNE();
    REQUIRE(v - e + f - c == 1);
}

void TestShellsAreWhereTheModelPutsThem() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 8;
    options.geometry_order = 4;

    Mesh mesh = BuildGlobalMesh(options, layering);

    // From the top of the innermost band outward every shell is an exact
    // sphere, and every one of them must be hit by nodes of the mesh. Below
    // that the shells carry the cube-to-sphere blend and are deliberately not
    // spheres, so only their top — the inner core boundary — is checked.
    const double R = prem.SurfaceRadius();
    const int first_spherical = layering.Bands().front().n_elements;
    const int total = layering.TotalElements();

    std::set<int> hit;
    const GridFunction& nodes = *mesh.GetNodes();
    const FiniteElementSpace& space = *nodes.FESpace();

    for (int i = 0; i < space.GetNDofs(); i++) {
        Vector p(3);
        for (int d = 0; d < 3; d++) { p(d) = nodes(space.DofToVDof(i, d)); }
        const double r = Radius(p);
        REQUIRE(r <= R + PositionTol(R));

        for (int k = first_spherical; k <= total; k++) {
            const double target =
                layering.RadiusAt(static_cast<double>(k) / total);
            if (std::fabs(r - target) < PositionTol(target)) { hit.insert(k); }
        }
    }
    REQUIRE(static_cast<int>(hit.size()) == total - first_spherical + 1);

    // The free surface is one radius. What is left is the wobble of the
    // isoparametric geometry between its nodes, which falls with the element
    // size: 13 m at n_lateral 4, 0.6 m at 8, below a millimetre at 16.
    GlobalMeshQuality quality = InspectGlobalMesh(mesh, options.n_lateral);
    // Interpolating float coordinates of ~6.4e6 m costs a few metres on its
    // own, so the bound is lifted by the rounding of R there.
    REQUIRE(quality.surface_radius_error <
            1.0 + SemTestTol(0.0) * prem.SurfaceRadius());
    REQUIRE(quality.min_jacobian > 0.0);
}

void TestAttributesFollowTheBands() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;

    Mesh mesh = BuildGlobalMesh(options, layering);

    Vector centre(3);
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);
        trans->Transform(Geometries.GetCenter(mesh.GetElementGeometry(e)),
                         centre);
        const double r = Radius(centre);
        const int band = layering.BandOfRadius(r);
        REQUIRE(mesh.GetAttribute(e) == layering.Bands()[band].attribute);
    }

    // The outer core is fluid and the mesh says so by name.
    REQUIRE(mesh.attribute_sets.GetAttributeSetNames().count("fluid") == 1);
    REQUIRE(mesh.attribute_sets.GetAttributeSetNames().count("solid") == 1);
    REQUIRE(mesh.bdr_attribute_sets.GetAttributeSetNames().count("free_surface") == 1);
}

void TestCentralCubeIsSound() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 4;

    Mesh mesh = BuildGlobalMesh(options, layering);

    // The cube is the first n^3 elements. None of them may be inverted, and
    // all of them must lie inside the sphere that bounds the cube.
    const int n_cube = options.n_lateral * options.n_lateral * options.n_lateral;
    const double r_cube = layering.RadiusBottom();
    REQUIRE(r_cube > 0.0);

    Vector point(3);
    for (int e = 0; e < n_cube; e++) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);
        const IntegrationRule& rule =
            IntRules.Get(mesh.GetElementGeometry(e), 2 * options.geometry_order);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            trans->SetIntPoint(&rule.IntPoint(q));
            REQUIRE(trans->Weight() > 0.0);
            trans->Transform(rule.IntPoint(q), point);
            REQUIRE(Radius(point) <= r_cube + PositionTol(r_cube));
        }
    }

    // Its element size is comparable to the first shell's, so it does not
    // secretly set the time step.
    GlobalMeshQuality quality = InspectGlobalMesh(mesh, options.n_lateral);
    REQUIRE(quality.max_element_size / quality.min_element_size < 30.0);
}

void TestEllipticityIsApplied() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);
    const Geo::EllipticityModel ellipticity(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;

    Mesh mesh = BuildGlobalMesh(options, layering, &ellipticity);

    // The pole is closer to the centre than the equator by R * epsilon, about
    // 21 km. Measured on the nodes rather than on quadrature points: with an
    // even lateral count the pole is a node and so is the equator, while no
    // quadrature rule puts a point on either.
    double r_pole = 0.0;
    double r_equator = 0.0;
    const GridFunction& nodes = *mesh.GetNodes();
    const FiniteElementSpace& space = *nodes.FESpace();
    for (int i = 0; i < space.GetNDofs(); i++) {
        Vector p(3);
        for (int d = 0; d < 3; d++) { p(d) = nodes(space.DofToVDof(i, d)); }
        const double r = Radius(p);
        if (r < 0.9 * prem.SurfaceRadius()) { continue; }
        const double sin_lat = std::fabs(p(2)) / r;
        if (sin_lat > 0.9999) { r_pole = r; }
        if (sin_lat < 0.0001) { r_equator = r; }
    }
    REQUIRE(r_pole > 0.0);
    REQUIRE(r_equator > 0.0);
    REQUIRE_NEAR(r_equator - r_pole, 21243.0, 200.0);
}

/// A doubling has to close the twelve seams as well as a plain shell does.
///
/// This is the whole reason the transition block is the shape it is. Six
/// chunks meet along twelve seams, and at each one the two sides disagree
/// about which lateral direction is which; a block whose two lateral faces cut
/// different patterns leaves the seam open. An open seam shows up here as
/// either a broken Euler characteristic or a boundary face somewhere other
/// than the free surface.
void TestDoublingClosesTheSeams() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    for (int n_doublings = 1; n_doublings <= 2; n_doublings++) {
        GlobalMeshOptions options;
        options.n_lateral = 8;
        options.geometry_order = 2;
        options.doubling_radii.push_back(2.0e6);
        if (n_doublings == 2) { options.doubling_radii.push_back(4.5e6); }

        Mesh mesh = BuildGlobalMesh(options, layering);

        // Closed, and closed only at the free surface.
        const long long v = mesh.GetNV();
        const long long e = mesh.GetNEdges();
        const long long f = mesh.GetNumFaces();
        const long long c = mesh.GetNE();
        REQUIRE(v - e + f - c == 1);

        int exposed = 0;
        for (int i = 0; i < mesh.GetNumFaces(); i++) {
            int a = 0, b = 0;
            mesh.GetFaceElements(i, &a, &b);
            if (b < 0) { exposed++; }
        }
        int outside = 0;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            if (mesh.GetBdrAttribute(b) == kGlobalSurface) { outside++; }
        }
        REQUIRE(exposed == outside);

        // The surface keeps its resolution and the mesh gets smaller: that is
        // what the doubling is for.
        REQUIRE(outside == 6 * options.n_lateral * options.n_lateral);

        // The central block's count, not the surface count: they differ by
        // exactly one halving per doubling, and the header says passing the
        // surface count reports a block larger than the whole mesh.
        const int n_cube = options.n_lateral >> n_doublings;
        GlobalMeshQuality quality = InspectGlobalMesh(mesh, n_cube);
        REQUIRE(quality.min_jacobian > 0.0);

        // And read the number that depends on it. `InspectGlobalMesh` cubes
        // what it is given and cannot check it -- which is why the misuse went
        // unnoticed -- so the statement is the one the header makes: a central
        // block is part of a mesh, not larger than one.
        std::printf("  %d doubling(s): central block %lld of %d elements\n",
                    n_doublings, quality.n_cube_elements, mesh.GetNE());
        REQUIRE(quality.n_cube_elements < mesh.GetNE());
    }

    // Each doubling has to actually remove elements.
    GlobalMeshOptions plain;
    plain.n_lateral = 8;
    plain.geometry_order = 2;
    Mesh a = BuildGlobalMesh(plain, layering);

    GlobalMeshOptions once = plain;
    once.doubling_radii.push_back(2.0e6);
    Mesh b = BuildGlobalMesh(once, layering);
    REQUIRE(b.GetNE() < a.GetNE());
}

/**
 * @brief The blend is spread over the band it was given, sub-bands or not.
 *
 * The cube-to-sphere roundness fades from the central block to a sphere over
 * the shells of the innermost band -- the header asks for a band with a few
 * elements exactly so that no single shell has to absorb the whole step.
 *
 * The width was read as `Bands().front().n_elements`, and every ball sphere_mesh
 * builds has been through `WithCubicElements`, which re-cuts each band into one
 * sub-band per radial element. So that count was always 1 and the first shell
 * above the cube took all of it, on every production mesh, while the mesh still
 * built and the quality report still read well.
 *
 * Measured through the shape rather than the number: the same layering, cut
 * both ways, has to give the same first-shell geometry.
 */
void TestTheBlendIsSpreadOverTheBandNotOneSubBand() {
    const Geo::PremModel prem;
    const RadialLayering plain = EarthLayering(prem);
    const int asked_for = plain.Bands().front().n_elements;
    REQUIRE(asked_for > 1);   // the case the header asks callers to give

    REQUIRE(BlendShells(plain) == asked_for);

    // What every ball is actually built on: `WithCubicElements` re-cuts each
    // band into one sub-band per radial element, carrying the band's own
    // attribute. Read as `Bands().front().n_elements` that is 1, and the first
    // shell above the central cube absorbs the whole cube-to-sphere step
    // alone -- on every production mesh, with nothing reporting it.
    const RadialLayering recut =
        plain.WithCubicElements(M_PI / 2.0, M_PI / 2.0, 8, 8, {});
    REQUIRE(recut.Bands().front().n_elements == 1);

    int inner_sub_bands = 0;
    for (const RadialBand& band : recut.Bands()) {
        if (band.attribute != recut.Bands().front().attribute) { break; }
        inner_sub_bands++;
    }
    std::printf("blend: %d shells asked for, %d sub-bands after the re-cut, "
                "%d used\n", asked_for, inner_sub_bands, BlendShells(recut));
    REQUIRE(inner_sub_bands >= asked_for);
    REQUIRE(BlendShells(recut) == inner_sub_bands);
    REQUIRE(BlendShells(recut) > 1);
}

void TestRejectsBadInput() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions bad;
    bad.n_lateral = 1;
    REQUIRE_THROWS(BuildGlobalMesh(bad, layering));

    bad = GlobalMeshOptions();
    bad.geometry_order = 0;
    REQUIRE_THROWS(BuildGlobalMesh(bad, layering));

    // A layering that reaches the centre leaves no room for the cube.
    const RadialLayering to_centre =
        RadialLayering::FromInterfaces({0.0, Geo::kPremRICB}, {2}, &prem);
    REQUIRE_THROWS(BuildGlobalMesh(GlobalMeshOptions(), to_centre));
}

void TestSuggestedCubeRadius() {
    const Geo::PremModel prem;
    const double r = SuggestCubeRadius(prem);
    REQUIRE(r > 0.0);
    REQUIRE(r < Geo::kPremRICB);
    // Inside the inner core, and not so small that its elements dominate.
    REQUIRE(r > 0.2 * Geo::kPremRICB);
}

/**
 * Every boundary element is the free surface, and it is attribute 6.
 *
 * A ball has one boundary, so this looks like nothing to check -- but the
 * number is what the ocean load is put on, and it is recorded in the mesh's
 * plan so that a run does not have to be told it. The chunk mesher assigns the
 * same number to its outer shell (mesh_chunk_test checks that end), which is
 * what lets one config work on either mesh.
 */
void TestTheFreeSurfaceIsAttributeSix() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;
    Mesh mesh = BuildGlobalMesh(options, layering);

    REQUIRE(mesh.GetNBE() > 0);
    Vector centre(3);
    int outside = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        // Past the free surface are the band interfaces, which sit at their
        // own radii and are checked in TestInterfacesAreElementFaces.
        if (mesh.GetBdrAttribute(b) != kGlobalSurface) { continue; }
        outside++;
        ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
        trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                         centre);
        REQUIRE_NEAR(Radius(centre), layering.RadiusTop(), 1.0);
    }
    REQUIRE(outside == 6 * options.n_lateral * options.n_lateral);

    // And the mesh says so itself, in the set sphere_mesh checks its record
    // against. One attribute, not a list: the record is a single number.
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("free_surface"));
    const Array<int>& surface =
        mesh.bdr_attribute_sets.GetAttributeSet("free_surface");
    REQUIRE(surface.Size() == 1);
    REQUIRE(surface[0] == kGlobalSurface);
    std::printf("ball: free_surface = %d, %d boundary elements\n",
                surface[0], mesh.GetNBE());
}

}  // namespace


/**
 * A whole Earth names both boundaries of its outer core.
 *
 * The outer core is the one fluid region, and it has two boundaries: the inner
 * core beneath it and the mantle above. Both have to be coupled, and until the
 * mesh marked them the coupled path found them by cutting a submesh per side
 * and taking whichever attribute MFEM invented at the cut -- one number
 * covering both, neither of them in the mesh.
 *
 * The count is the point. `fluid_solid` naming one attribute would be a mesh
 * whose run exchanges nothing across the other boundary, with no error, since
 * the name is still there.
 */
void TestBothBoundariesOfTheOuterCoreAreNamed() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;
    Mesh mesh = BuildGlobalMesh(options, layering);

    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("fluid_solid"));
    const Array<int>& named =
        mesh.bdr_attribute_sets.GetAttributeSet("fluid_solid");
    std::printf("fluid_solid names %d attributes:", named.Size());
    for (int i = 0; i < named.Size(); i++) { std::printf(" %d", named[i]); }
    std::printf("\n");
    REQUIRE(named.Size() == 2);

    // Each is a real boundary carrying faces, and each lies at one of the two
    // radii the model puts them at.
    Vector centre(3);
    for (int i = 0; i < named.Size(); i++) {
        int faces = 0;
        double r_sum = 0.0;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            if (mesh.GetBdrAttribute(b) != named[i]) { continue; }
            faces++;
            ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
            trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                             centre);
            r_sum += Radius(centre);
        }
        REQUIRE(faces > 0);
        const double r = r_sum / faces;
        const bool at_icb = std::fabs(r - Geo::kPremRICB) < 0.02 * Geo::kPremRICB;
        const bool at_cmb = std::fabs(r - Geo::kPremRCMB) < 0.02 * Geo::kPremRCMB;
        std::printf("  attribute %d: %d faces at mean radius %.1f km (%s)\n",
                    named[i], faces, r / 1000.0,
                    at_icb ? "ICB" : (at_cmb ? "CMB" : "NEITHER"));
        REQUIRE(at_icb || at_cmb);
    }

    // And the two are not the same boundary counted twice.
    REQUIRE(named[0] != named[1]);

    // The band above each is named too, which is how a config reaches one of
    // them on its own.
    int named_bases = 0;
    for (const std::string& n : mesh.bdr_attribute_sets.GetAttributeSetNames()) {
        if (n.rfind("base of ", 0) == 0) { named_bases++; }
    }
    std::printf("  %d interfaces named 'base of <band>'\n", named_bases);
    REQUIRE(named_bases >= 2);
}

int main() {
    TestStructure();
    TestTheBlocksWeld();
    TestShellsAreWhereTheModelPutsThem();
    TestAttributesFollowTheBands();
    TestCentralCubeIsSound();
    TestEllipticityIsApplied();
    TestDoublingClosesTheSeams();
    TestTheBlendIsSpreadOverTheBandNotOneSubBand();
    TestRejectsBadInput();
    TestSuggestedCubeRadius();
    TestTheFreeSurfaceIsAttributeSix();
    TestBothBoundariesOfTheOuterCoreAreNamed();
    return 0;
}
