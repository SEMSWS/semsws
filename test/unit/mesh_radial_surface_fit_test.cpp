// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_radial_surface_fit_test — deform a spherical shell onto a non-spherical
// surface and check that it actually lands on it, without inverting elements.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialSurfaceFit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "Require.hpp"

/// An absolute tolerance on a position of size `r` [m]: 1e-6 m in double,
/// a few metres in single, where a unit in the last place of an Earth radius
/// is half a metre and the mesh's vertices are stored in real_t.
inline double PositionTol(double r) { return SemTestTol(1.0e-6 / r) * r; }
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// A small chunk, coarse enough to fit in a second.
Mesh BuildTestChunk() {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 40.0;
    options.center_lon_deg = 25.0;
    options.n_xi = 4;
    options.n_eta = 4;
    options.geometry_order = 2;

    const Geo::PremModel prem;
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {Geo::kPremR80, Geo::kPremRMoho, Geo::kPremRSurface}, {2, 2}, &prem);

    // No ellipticity: the test is about the fitting, and a spherical start
    // makes the initial fit error exactly the surface's own amplitude.
    return BuildChunkMesh(options, layering, nullptr);
}

void TestFitsAnAnalyticSurface() {
    Mesh mesh = BuildTestChunk();

    // 3 km of relief on the free surface — the scale of real topography.
    const double amplitude = 3000.0;
    const HarmonicRadialSurface surface(Geo::kPremRSurface, amplitude, 2);

    SurfaceFitOptions options;
    options.shell_tolerance = 1.0;

    const SurfaceFitReport r = FitMeshToSurface(mesh, surface, options);

    std::printf("fitted %d nodes; error max %.3f -> %.3f m, avg %.3f -> %.3f m\n",
                r.fitted_nodes, r.fit_error_max_before, r.fit_error_max_after,
                r.fit_error_avg_before, r.fit_error_avg_after);
    std::printf("skew %.3f deg, min|J| %.4g\n",
                r.skew_after * Geo::kRadToDeg, r.min_jacobian_after);

    REQUIRE(r.fitted_nodes > 0);

    // A spherical mesh starts off the surface by up to the full amplitude.
    REQUIRE(r.fit_error_max_before > 0.5 * amplitude);

    // The point of the exercise: the shell must end up on the surface. The
    // taper reaches it exactly.
    REQUIRE(r.fit_error_max_after < 100.0);
    REQUIRE(r.fit_error_avg_after < r.fit_error_avg_before * 0.05);

    // And it must still be a usable mesh — that is the whole reason for
    // carrying the quality metric alongside the fitting penalty rather than
    // just stretching the nodes radially.
    REQUIRE(r.inverted_after == 0);
    REQUIRE(r.min_jacobian_after > 0.0);
}

void TestLeavesOtherShellsAlone() {
    Mesh mesh = BuildTestChunk();

    const HarmonicRadialSurface surface(Geo::kPremRSurface, 3000.0, 2);
    SurfaceFitOptions options;
    const SurfaceFitReport r = FitMeshToSurface(mesh, surface, options);
    REQUIRE(r.inverted_after == 0);

    // The inner shell bounds the domain and is held, so the smallest radius in
    // the mesh must still be exactly R80. Checking the minimum rather than
    // "every node below some cut" matters: this layering puts an element
    // boundary half way between R80 and the Moho, and a cut would sweep those
    // perfectly legitimate nodes in and call them displacement.
    const GridFunction* nodes = mesh.GetNodes();
    const int n = nodes->Size() / 3;
    double r_min = 1.0e30;
    for (int i = 0; i < n; i++) {
        const double x = (*nodes)(i);
        const double y = (*nodes)(i + n);
        const double z = (*nodes)(i + 2 * n);
        r_min = std::min(r_min, std::sqrt(x * x + y * y + z * z));
    }
    std::printf("inner shell radius %.3f m (nominal %.1f)\n", r_min,
                Geo::kPremR80);
    REQUIRE(std::fabs(r_min - Geo::kPremR80) < PositionTol(Geo::kPremR80));
}

void TestHarmonicSurfaceItself() {
    const HarmonicRadialSurface surface(1000.0, 10.0, 2);
    REQUIRE(surface.NominalRadius() == 1000.0);

    // cos(2 * colatitude): +10 at the poles, -10 at the equator.
    REQUIRE(std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(90.0), 0.0) - 1010.0) < 1e-9);
    REQUIRE(std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(-90.0), 0.0) - 1010.0) < 1e-9);
    REQUIRE(std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 0.0) - 990.0) < 1e-9);
    // Independent of longitude.
    REQUIRE(std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(30.0), 0.0) -
                      surface.RadiusAt(Geo::Latitude::Geocentric(30.0), 170.0)) < 1e-9);
}

void TestRejectsBadInput() {
    Mesh mesh = BuildTestChunk();

    // A shell that no node lies on.
    const HarmonicRadialSurface nowhere(1.0e6, 100.0, 2);
    SurfaceFitOptions options;
    REQUIRE_THROWS(FitMeshToSurface(mesh, nowhere, options));

    // The taper switched off: nothing would move, and the mesh would come
    // back untouched under a report saying it had been fitted.
    const HarmonicRadialSurface surface(Geo::kPremRSurface, 1000.0, 2);
    SurfaceFitOptions tiny;
    tiny.taper_depth = 0.0;
    REQUIRE_THROWS(FitMeshToSurface(mesh, surface, tiny));
}

/**
 * @brief The taper alone places the surface.
 *
 * Nothing runs after it: on a chunk the surface lands on the data and no
 * element turns over.
 */
void TestTheTaperAlonePlacesTheSurface() {
    Mesh mesh = BuildTestChunk();

    const double amplitude = 2000.0;
    const HarmonicRadialSurface surface(Geo::kPremRSurface, amplitude, 2);

    SurfaceFitOptions options;
    options.taper_depth = 100000.0;
    const SurfaceFitReport r = FitMeshToSurface(mesh, surface, options);

    REQUIRE(r.fitted_nodes > 0);

    // The surface started a full amplitude away and the taper put it there.
    REQUIRE(r.fit_error_max_before > 0.5 * amplitude);
    REQUIRE(r.fit_error_max_after < 1.0);
    REQUIRE(r.inverted_after == 0);
}

/**
 * @brief An internal shell can be fitted without disturbing the free surface.
 *
 * Every fit so far has been the free surface, where a node can move as far as
 * it likes because there is nothing above it. An interface is pinned between
 * the elements above and below, and `taper_above` exists so the displacement
 * dies out before it reaches whatever was fitted earlier. The path had never
 * been exercised, and it is the one the Moho needs.
 */
void TestAnInternalShellLeavesTheSurfaceAlone() {
    const Geo::PremModel prem;

    ChunkMeshOptions options;
    options.angular_width_xi_deg = options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 36.0;
    options.center_lon_deg = 138.0;
    options.n_xi = options.n_eta = 8;
    options.geometry_order = 4;

    ResolutionTarget target;
    target.max_freq = 0.05;
    target.ppw = 5.0;
    target.order = 4;
    const RadialLayering layering = RadialLayering::FromModel(
        prem, Geo::kPremR220, Geo::kPremRSurface, target);
    Mesh mesh = BuildChunkMesh(options, layering, nullptr);

    // Eight kilometres is the scale CRUST1.0's Moho moves over a margin.
    const double amplitude = 8000.0;
    const HarmonicRadialSurface moho(Geo::kPremRMoho, amplitude, 2);

    SurfaceFitOptions fit;
    fit.taper_above = 20000.0;    // dies out well below the free surface
    fit.taper_depth = 120000.0;
    const SurfaceFitReport r = FitMeshToSurface(mesh, moho, fit);

    std::printf("internal shell: error %.3f -> %.3f m, inverted %d\n",
                r.fit_error_max_before, r.fit_error_max_after, r.inverted_after);
    REQUIRE(r.fit_error_max_before > 0.5 * amplitude);
    REQUIRE(r.fit_error_max_after < 1.0);
    REQUIRE(r.inverted_after == 0);
    REQUIRE(r.min_jacobian_after > 0.0);

    // The free surface must not have moved: it is fitted first in a real run,
    // and a one-sided taper would carry the whole crust up with the Moho.
    const GridFunction& nodes = *mesh.GetNodes();
    const int n = nodes.FESpace()->GetNDofs();
    double r_max = 0.0;
    for (int d = 0; d < n; d++) {
        r_max = std::max(
            r_max, static_cast<double>(
                       std::sqrt(nodes(d) * nodes(d) +
                                 nodes(d + n) * nodes(d + n) +
                                 nodes(d + 2 * n) * nodes(d + 2 * n))));
    }
    std::printf("free surface %.6f km, nominal %.6f, moved %.3f m\n",
                r_max / 1000.0, Geo::kPremRSurface / 1000.0,
                std::fabs(r_max - Geo::kPremRSurface));
    REQUIRE(std::fabs(r_max - Geo::kPremRSurface) <
            PositionTol(Geo::kPremRSurface));
}

/**
 * @brief The order a real run uses: topography first, then the Moho.
 *
 * `TestAnInternalShellLeavesTheSurfaceAlone` above fits the Moho on a mesh
 * nothing has touched, so its "the surface must not have moved" assertion
 * cannot fail. This is the case it does not run.
 *
 * Both things the fit decides are absolute radii against the nominal:
 *
 *   the shell    |r - nominal| <= 1 m
 *   the taper    (nominal + taper_above - r) / taper_above
 *
 * and neither survives the mesh no longer being the one that was built. After a
 * topographic fit the Moho nodes have been carried by that taper -- 90 per cent
 * of the way at 21 km down against a 220 km taper -- so they are nowhere near
 * the nominal radius. And every free-surface node under an ocean is BELOW the
 * nominal radius, so the falling limb would not evaluate to zero there.
 *
 * A basin rather than a mountain, because it is the downward case that
 * matters: a node above the nominal radius is clamped by the max(0, ...).
 */
void TestTheSurfaceStaysWhereTheFirstFitPutIt() {
    const Geo::PremModel prem;

    ChunkMeshOptions options;
    options.angular_width_xi_deg = options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 36.0;
    options.center_lon_deg = 138.0;
    options.n_xi = options.n_eta = 8;
    options.geometry_order = 4;

    ResolutionTarget target;
    target.max_freq = 0.05;
    target.ppw = 5.0;
    target.order = 4;
    const RadialLayering layering = RadialLayering::FromModel(
        prem, Geo::kPremR220, Geo::kPremRSurface, target);
    Mesh mesh = BuildChunkMesh(options, layering, nullptr);

    // What a real run does first, and what makes the difference: a basin, so
    // the free surface ends up below the nominal radius the way a sea floor
    // does. Four kilometres is an ordinary ocean.
    const Vector as_built(*mesh.GetNodes());
    const HarmonicRadialSurface basin(Geo::kPremRSurface, -4000.0, 2);
    {
        SurfaceFitOptions fit;
        fit.taper_depth = 220000.0;
        fit.reference_nodes = &as_built;
        const SurfaceFitReport r = FitMeshToSurface(mesh, basin, fit);
        REQUIRE(r.fit_error_max_after < 1.0);
    }

    // Where the surface is now. Read per node so a later comparison is per
    // node too: a maximum over the shell cannot see a node being dragged if
    // another one is dragged further.
    const int n = mesh.GetNodes()->FESpace()->GetNDofs();
    const auto radius_of = [&](const GridFunction& g, int d) {
        return std::sqrt(static_cast<double>(g(d)) * g(d) +
                         static_cast<double>(g(d + n)) * g(d + n) +
                         static_cast<double>(g(d + 2 * n)) * g(d + 2 * n));
    };
    std::vector<int> on_surface;
    std::vector<double> was;
    for (int d = 0; d < n; d++) {
        // Identified in the as-built mesh, where the surface is still a sphere.
        const double r_built =
            std::sqrt(static_cast<double>(as_built(d)) * as_built(d) +
                      static_cast<double>(as_built(d + n)) * as_built(d + n) +
                      static_cast<double>(as_built(d + 2 * n)) *
                          as_built(d + 2 * n));
        if (std::fabs(r_built - Geo::kPremRSurface) < 1.0) {
            on_surface.push_back(d);
            was.push_back(radius_of(*mesh.GetNodes(), d));
        }
    }
    REQUIRE(!on_surface.empty());

    // Now the Moho, exactly as sphere_mesh asks for it.
    const HarmonicRadialSurface moho(Geo::kPremRMoho, 8000.0, 2);
    SurfaceFitOptions fit;
    fit.taper_above = Geo::kPremRSurface - Geo::kPremRMoho;
    fit.taper_depth = 220000.0;
    fit.reference_nodes = &as_built;
    const SurfaceFitReport r = FitMeshToSurface(mesh, moho, fit);

    // The shell has to be found. Before the reference frame went in, the
    // topographic taper had moved every Moho node off the nominal radius and
    // the marker collected only the accidents that landed within a metre --
    // which is also the set the reach-versus-room refusal is computed over.
    std::printf("moho after a basin: fitted %d nodes, error %.3f -> %.3f m\n",
                r.fitted_nodes, r.fit_error_max_before, r.fit_error_max_after);
    REQUIRE(r.fitted_nodes >= static_cast<int>(on_surface.size()));

    // And it has to land on the surface. The displacement is written as a step
    // from the nominal radius, so without subtracting what the basin already
    // moved this node by, the shell arrives at `target + prior` -- 3.5 km low
    // under a 4 km basin, reported as a fit that converged.
    REQUIRE(r.fit_error_max_after < 1.0);

    double worst = 0.0;
    for (std::size_t k = 0; k < on_surface.size(); k++) {
        worst = std::max(worst,
                         std::fabs(radius_of(*mesh.GetNodes(), on_surface[k]) -
                                   was[k]));
    }
    std::printf("free surface moved at most %.3f m during the Moho fit\n",
                worst);
    REQUIRE(worst < 1.0e-6);
    REQUIRE(r.inverted_after == 0);
}

}  // namespace

int main() {
    TestHarmonicSurfaceItself();
    TestFitsAnAnalyticSurface();
    TestLeavesOtherShellsAlone();
    TestTheTaperAlonePlacesTheSurface();
    TestAnInternalShellLeavesTheSurfaceAlone();
    TestTheSurfaceStaysWhereTheFirstFitPutIt();
    TestRejectsBadInput();
    return 0;
}
