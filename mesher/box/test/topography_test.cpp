// SPDX-License-Identifier: GPL-3.0-or-later
// topography_test — the grid, and the taper that puts it into a mesh.
//
// The controls come first, because a taper that moves nodes always looks like
// it is working:
//
//   flat relief must move nothing at all, bit for bit. That separates "the
//   taper works" from "the taper does something".
//
//   constant relief must move the surface by exactly that constant, leave
//   everything at and below the taper depth untouched, and interpolate
//   linearly between. With a known answer at every height there is nowhere for
//   an off-by-one in gamma to hide.
//
// Then the case the whole two-sided form exists for: an internal surface. A
// seafloor raised by a one-sided taper carries the water column and the free
// surface up with it, and the mesh still looks perfectly reasonable. The test
// asserts the free surface does not move.

#include "mesher/box/BandedBox.hpp"
#include "mesher/box/ElevationFit.hpp"
#include "mesher/box/ElevationGrid.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using mesher::box::BoxBand;
using mesher::box::BoxSpec;
using mesher::box::SurfaceFit;
using mesher::box::ElevationGrid;
using mfem::Mesh;
using mfem::real_t;

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr real_t SX = 2000.0;
constexpr real_t Z_BOTTOM = -1500.0;
constexpr real_t Z_TOP = 500.0;      // two bands of 1000 m

BoxSpec Box2D() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, Z_BOTTOM};
    spec.sx = SX;
    spec.nx = 8;
    spec.geometry_order = 2;
    spec.bands.push_back(BoxBand{1000.0, 5, 1, false, "upper"});
    spec.bands.push_back(BoxBand{1000.0, 5, 2, false, "lower"});
    return spec;
}

/// A 1D profile of `n` samples spanning the box, from a function of x.
ElevationGrid Profile(int n, real_t (*f)(real_t)) {
    std::vector<real_t> v(n);
    const real_t dx = SX / (n - 1);
    for (int i = 0; i < n; ++i) v[i] = f(i * dx);
    ElevationGrid g;
    g.Set(std::move(v), n, 1, dx, 1.0, 0.0, 0.0);
    return g;
}

std::vector<real_t> NodeHeights(Mesh& mesh) {
    const mfem::FiniteElementSpace& fes = *mesh.GetNodalFESpace();
    const mfem::GridFunction& nodes = *mesh.GetNodes();
    const int zc = mesh.Dimension() - 1;
    std::vector<real_t> z(fes.GetNDofs());
    for (int d = 0; d < fes.GetNDofs(); ++d) {
        z[d] = nodes(fes.DofToVDof(d, zc));
    }
    return z;
}

void TestGridReadsAndInterpolates() {
    ElevationGrid g = Profile(5, [](real_t x) -> real_t { return 100.0 * x / SX; });
    // Exactly on a sample, and halfway between two.
    REQUIRE(std::fabs(g.At(0.0) - 0.0) < 1e-12);
    REQUIRE(std::fabs(g.At(SX) - 100.0) < 1e-9);
    REQUIRE(std::fabs(g.At(0.5 * SX) - 50.0) < 1e-9);
    // Outside clamps to the edge rather than falling to zero: a mesh wider than
    // its topography continues at the edge elevation.
    REQUIRE(std::fabs(g.At(-1000.0) - 0.0) < 1e-12);
    REQUIRE(std::fabs(g.At(SX + 1000.0) - 100.0) < 1e-9);
    std::printf("  grid: samples, midpoints and the clamp outside all read\n");
}

void TestFlatReliefMovesNothing() {
    Mesh mesh = mesher::box::BuildLayeredBox(Box2D());
    const std::vector<real_t> before = NodeHeights(mesh);

    SurfaceFit fit;
    fit.level = Z_TOP;
    fit.taper_depth = 800.0;
    fit.grid = Profile(9, [](real_t) -> real_t { return 0.0; });
    fit.name = "flat";
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {fit}, rep).empty());

    const std::vector<real_t> after = NodeHeights(mesh);
    REQUIRE(before.size() == after.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        REQUIRE(before[i] == after[i]);      // bit for bit
    }
    REQUIRE(rep[0].nodes_moved == 0);
    std::printf("  flat relief: not one node moved\n");
}

void TestConstantReliefIsExact() {
    const real_t lift = 120.0;
    const real_t depth = 800.0;
    Mesh mesh = mesher::box::BuildLayeredBox(Box2D());
    const std::vector<real_t> before = NodeHeights(mesh);

    SurfaceFit fit;
    fit.level = Z_TOP;
    fit.taper_depth = depth;
    fit.grid = Profile(9, [](real_t) -> real_t { return 120.0; });
    fit.name = "constant";
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {fit}, rep).empty());
    const std::vector<real_t> after = NodeHeights(mesh);

    real_t worst = 0.0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const real_t z = before[i];
        real_t want;
        if (z <= Z_TOP - depth) {
            want = z;                                   // below the taper
        } else {
            want = z + lift * (z - (Z_TOP - depth)) / depth;
        }
        worst = std::max(worst, std::fabs(after[i] - want));
    }
    REQUIRE(worst < 1e-9 * (SX + std::fabs(Z_BOTTOM)));

    // The surface itself lands exactly on the data, which is what gamma == 1
    // there means.
    REQUIRE(rep[0].worst_fit_error < 1e-9);
    REQUIRE(std::fabs(rep[0].largest_move - lift) < 1e-9);
    REQUIRE(rep[0].min_detJ > 0.0);
    std::printf("  constant relief: linear in z to %.3g m, surface exact, "
                "min detJ %.4g\n", static_cast<double>(worst),
                static_cast<double>(rep[0].min_detJ));
}

void TestAnalyticReliefLandsOnTheData() {
    Mesh mesh = mesher::box::BuildLayeredBox(Box2D());
    SurfaceFit fit;
    fit.level = Z_TOP;
    fit.taper_depth = 900.0;
    fit.grid = Profile(65, [](real_t x) -> real_t {
        return 80.0 * std::sin(2.0 * M_PI * x / SX);
    });
    fit.name = "harmonic";
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {fit}, rep).empty());

    REQUIRE(rep[0].worst_fit_error < 1e-9);
    REQUIRE(rep[0].min_detJ > 0.0);
    REQUIRE(rep[0].nodes_moved > 0);
    std::printf("  harmonic relief: %d nodes moved, largest %.4g m, "
                "surface error %.3g m, min detJ %.4g\n",
                rep[0].nodes_moved, static_cast<double>(rep[0].largest_move),
                static_cast<double>(rep[0].worst_fit_error),
                static_cast<double>(rep[0].min_detJ));
}

/// The reason `taper_above` exists. An internal surface -- a seafloor -- moved
/// with a one-sided taper takes everything above it along, and the mesh still
/// looks fine. Here the free surface must not move at all.
void TestAnInternalSurfaceLeavesTheFreeSurfaceAlone() {
    const real_t seafloor = Z_TOP - 1000.0;    // the band boundary
    Mesh mesh = mesher::box::BuildLayeredBox(Box2D());
    const std::vector<real_t> before = NodeHeights(mesh);

    SurfaceFit fit;
    fit.level = seafloor;
    fit.taper_depth = 600.0;
    fit.taper_above = 600.0;       // the falling limb, so the water stays put
    fit.grid = Profile(33, [](real_t x) -> real_t {
        return 90.0 * std::cos(2.0 * M_PI * x / SX);
    });
    fit.name = "seafloor";
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {fit}, rep).empty());
    const std::vector<real_t> after = NodeHeights(mesh);

    REQUIRE(rep[0].nodes_moved > 0);
    REQUIRE(rep[0].worst_fit_error < 1e-9);
    REQUIRE(rep[0].min_detJ > 0.0);

    int moved_at_top = 0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (std::fabs(before[i] - Z_TOP) < 1e-9 && before[i] != after[i]) {
            ++moved_at_top;
        }
    }
    if (moved_at_top != 0) {
        std::fprintf(stderr,
                     "FAIL a seafloor fit moved %d free-surface nodes; the "
                     "taper is carrying the water column with it\n",
                     moved_at_top);
        std::exit(1);
    }
    std::printf("  seafloor: %d nodes moved, free surface untouched, "
                "min detJ %.4g\n", rep[0].nodes_moved,
                static_cast<double>(rep[0].min_detJ));
}

/// Two surfaces at once, fitted deepest first. Each must end on its own data:
/// if the shallow one were fitted first, the deep taper would displace nodes it
/// had already placed.
void TestTwoSurfacesStayIndependent() {
    const real_t seafloor = Z_TOP - 1000.0;
    Mesh mesh = mesher::box::BuildLayeredBox(Box2D());

    SurfaceFit sea;
    sea.level = seafloor;
    sea.taper_depth = 500.0;
    sea.taper_above = 500.0;
    sea.grid = Profile(33, [](real_t x) -> real_t {
        return 60.0 * std::cos(2.0 * M_PI * x / SX);
    });
    sea.name = "seafloor";

    SurfaceFit top;
    top.level = Z_TOP;
    top.taper_depth = 400.0;
    top.grid = Profile(33, [](real_t x) -> real_t {
        return 40.0 * std::sin(2.0 * M_PI * x / SX);
    });
    top.name = "free surface";

    // Given shallowest first on purpose: the routine must reorder.
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {top, sea}, rep).empty());
    REQUIRE(rep.size() == 2);
    for (const auto& r : rep) {
        REQUIRE(r.worst_fit_error < 1e-9);
        REQUIRE(r.min_detJ > 0.0);
        std::printf("  %s\n", r.note.c_str());
    }
}

/// The inversion guard has to fire, or it is decoration.
void TestSteepReliefIsCaught() {
    // 400 m of relief spread over a 100 m taper: each element in the taper is
    // 200 m tall and asked to stretch by several times that. The same relief
    // given room must be accepted, or the guard is not measuring steepness at
    // all -- it would just be rejecting large numbers.
    auto fit_with = [](real_t taper_depth, const char* name) {
        Mesh mesh = mesher::box::BuildLayeredBox(Box2D());
        SurfaceFit fit;
        fit.level = Z_TOP;
        fit.taper_depth = taper_depth;
        fit.grid = Profile(33, [](real_t x) -> real_t {
            return 400.0 * std::sin(4.0 * M_PI * x / SX);
        });
        fit.name = name;
        std::vector<mesher::box::SurfaceFitReport> rep;
        const std::string err = mesher::box::FitSurfaces(mesh, {fit}, rep);
        return std::make_pair(err, rep.empty() ? real_t(0.0) : rep[0].min_detJ);
    };

    const auto ok = fit_with(1200.0, "room to spread");
    REQUIRE(ok.first.empty());
    REQUIRE(ok.second > 0.0);

    const auto bad = fit_with(100.0, "too steep");
    REQUIRE(!bad.first.empty());
    REQUIRE(bad.first.find("inverted") != std::string::npos);
    REQUIRE(bad.second <= 0.0);

    std::printf("  steepness: 400 m over 1200 m is fine (min detJ %.4g); "
                "over 100 m it inverts (min detJ %.4g) and is refused\n",
                static_cast<double>(ok.second), static_cast<double>(bad.second));
}

void TestSmoothingIsSkippedOnACoarseGrid() {
    ElevationGrid g = Profile(5, [](real_t x) -> real_t { return 100.0 * x / SX; });
    // dx here is 500 m; a 100 m filter asks for nothing the grid could carry.
    const std::string note = g.Smooth(100.0);
    REQUIRE(note.find("no smoothing") != std::string::npos);

    ElevationGrid fine = Profile(201, [](real_t x) -> real_t {
        return 50.0 * std::sin(20.0 * M_PI * x / SX);
    });
    real_t lo0, hi0;
    fine.Range(lo0, hi0);
    const std::string did = fine.Smooth(200.0);
    real_t lo1, hi1;
    fine.Range(lo1, hi1);
    REQUIRE(did.find("smoothed") != std::string::npos);
    // A filter far wider than the wiggle must flatten it.
    REQUIRE(hi1 - lo1 < 0.2 * (hi0 - lo0));
    std::printf("  smoothing: skipped on a coarse grid; a 200 m filter cut "
                "%.4g m of relief to %.4g m\n",
                static_cast<double>(hi0 - lo0), static_cast<double>(hi1 - lo1));
}

/// The filter follows the mesh's own geometry, and nothing else.
///
/// The question the filter answers is what wavenumbers this geometry can carry,
/// which its node spacing decides: elements of width W at degree p hold the
/// shape at nodes W * largest_gap apart.
void TestFilterWidthFollowsTheMesh() {
    BoxSpec spec = Box2D();
    const real_t element_width = SX / spec.nx;      // 250 m at nx = 8

    // Proportional to the element, at fixed order.
    {
        BoxSpec wide = spec;
        wide.nx = 4;                                 // 500 m elements
        Mesh coarse = mesher::box::BuildLayeredBox(wide);
        Mesh fine = mesher::box::BuildLayeredBox(spec);
        real_t w_coarse = 0.0, w_fine = 0.0;
        const real_t s_coarse =
            mesher::box::FilterWidthForSurface(coarse, Z_TOP, 5.0, &w_coarse);
        const real_t s_fine =
            mesher::box::FilterWidthForSurface(fine, Z_TOP, 5.0, &w_fine);
        REQUIRE(std::fabs(w_fine - element_width) < 1e-9);
        REQUIRE(std::fabs(w_coarse - 2 * element_width) < 1e-9);
        REQUIRE(std::fabs(s_coarse - 2 * s_fine) < 1e-6 * s_fine);
        std::printf("  filter: %g m elements -> sigma %.4g m; %g m -> %.4g m, "
                    "exactly twice\n",
                    static_cast<double>(w_fine), static_cast<double>(s_fine),
                    static_cast<double>(w_coarse),
                    static_cast<double>(s_coarse));
    }

    // Raising the geometry order packs the nodes closer, so the geometry can
    // carry more and the filter asks for less. Read off poly1d, so no constant
    // here decides it.
    {
        std::printf("  filter: geometry order against node spacing, at 5 "
                    "points per wavelength --\n");
        real_t prev_spacing = 1e30, prev_sigma = 1e30;
        for (int p : {2, 3, 4, 6, 8}) {
            BoxSpec s = spec;
            s.geometry_order = p;
            Mesh mesh = mesher::box::BuildLayeredBox(s);
            real_t w = 0.0, spacing = 0.0;
            const real_t sigma =
                mesher::box::FilterWidthForSurface(mesh, Z_TOP, 5.0, &w, &spacing);
            std::printf("      order %d: node spacing %.4g m of a %g m "
                        "element, sigma %.4g m\n", p,
                        static_cast<double>(spacing),
                        static_cast<double>(w), static_cast<double>(sigma));
            // Strictly decreasing: a denser node set resolves more.
            REQUIRE(spacing < prev_spacing);
            REQUIRE(sigma < prev_sigma);
            prev_spacing = spacing;
            prev_sigma = sigma;
        }
    }

    // And it scales with the points per wavelength asked of it.
    {
        Mesh mesh = mesher::box::BuildLayeredBox(spec);
        const real_t s5 = mesher::box::FilterWidthForSurface(mesh, Z_TOP, 5.0);
        const real_t s10 = mesher::box::FilterWidthForSurface(mesh, Z_TOP, 10.0);
        REQUIRE(std::fabs(s10 - 2 * s5) < 1e-6 * s5);
        std::printf("  filter: 5 points per wavelength -> %.4g m, 10 -> %.4g m\n",
                    static_cast<double>(s5), static_cast<double>(s10));
    }
}

/// A seafloor that comes up out of the sea. Under water the base stays at least
/// `min_thickness` below the band top whatever the data say, so no water element
/// closes up; under land it leaves the coast at that thickness and goes back
/// down at 45 degrees. Every element keeps a positive Jacobian through the fit.
void TestAShorelineKeepsTheWaterOpen() {
    const real_t water = 300.0, min_thickness = 20.0;
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -2000.0};
    spec.sx = SX;
    spec.nx = 16;
    spec.geometry_order = 2;
    spec.bands.push_back(BoxBand{water, 2, 1, true, "water"});
    spec.bands.push_back(BoxBand{1700.0, 8, 2, false, "rock"});

    // Offsets of the seafloor from the band base, positive up: 300 m of water
    // on the left, shoaling to 10 m and then land from x = 1500.
    ElevationGrid raw = Profile(81, [](real_t x) -> real_t {
        if (x < 500.0) return 0.0;
        if (x < 1500.0) return 290.0 * (x - 500.0) / 1000.0;
        return 320.0;
    });
    spec.bands[0].dry = mesher::box::DryColumns(raw, water, 0.0, SX, spec.nx);
    spec.bands[0].dry_attribute = 2;
    int ndry = 0;
    for (char c : spec.bands[0].dry) ndry += c ? 1 : 0;
    REQUIRE(ndry == 4);                          // 1500..2000, 125 m columns
    REQUIRE(mesher::box::ValidateBoxSpec(spec).empty());

    ElevationGrid shaped = raw;
    mesher::box::ShapeShoreline(shaped, spec.bands[0].dry, 0.0, SX, water,
                                min_thickness);
    for (int i = 0; i < raw.Nx(); ++i) {
        const real_t x = i * raw.Dx();
        const real_t thick = water - shaped.At(x);
        REQUIRE(thick >= min_thickness - 1e-9);
        if (water - raw.At(x) > min_thickness) {
            REQUIRE(std::fabs(shaped.At(x) - raw.At(x)) < 1e-9);   // untouched
        }
    }
    // The foot of the step is on the coast column's edge, x = 1500, with
    // exactly min_thickness of water: the mesh's coast, not the data's.
    REQUIRE(std::fabs(water - shaped.At(1500.0) - min_thickness) < 1e-9);
    // 45 degrees under the land: 100 m inland the base is min_thickness + 100 m
    // down, and at the far edge the band is back to its full thickness.
    REQUIRE(std::fabs(water - shaped.At(1600.0) -
                      (min_thickness + 100.0)) < 1e-6);
    REQUIRE(std::fabs(shaped.At(SX)) < 1e-9);

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    SurfaceFit fit;
    fit.level = -2000.0 + 1700.0;
    fit.taper_depth = 1000.0;
    fit.taper_above = water;
    fit.grid = shaped;
    fit.name = "seafloor";
    std::vector<mesher::box::SurfaceFitReport> rep;
    REQUIRE(mesher::box::FitSurfaces(mesh, {fit}, rep).empty());
    REQUIRE(rep[0].min_detJ > 0.0);

    // The band is nowhere thinner than the minimum: the fitted base, at the
    // geometry's own nodes and between them.
    real_t thinnest = 1e30;
    for (int k = 0; k < rep[0].NumSurfacePoints(); ++k) {
        thinnest = std::min(thinnest, -rep[0].surface_points[2 * k + 1]);
    }
    const std::vector<real_t> dense =
        mesher::box::SampleFittedSurface(mesh, fit, 12);
    for (std::size_t k = 0; k + 1 < dense.size(); k += 2) {
        thinnest = std::min(thinnest, -dense[k + 1]);
    }
    REQUIRE(thinnest >= min_thickness - 1e-6);
    std::printf("  shoreline: %d land columns, water at least %.4g m, "
                "min detJ %.4g\n", ndry, static_cast<double>(thinnest),
                static_cast<double>(rep[0].min_detJ));
}

}  // namespace

int main() {
    std::printf("topography_test\n");
    TestGridReadsAndInterpolates();
    TestFlatReliefMovesNothing();
    TestConstantReliefIsExact();
    TestAnalyticReliefLandsOnTheData();
    TestAnInternalSurfaceLeavesTheFreeSurfaceAlone();
    TestTwoSurfacesStayIndependent();
    TestSteepReliefIsCaught();
    TestFilterWidthFollowsTheMesh();
    TestSmoothingIsSkippedOnACoarseGrid();
    TestAShorelineKeepsTheWaterOpen();
    std::printf("  all passed\n");
    return 0;
}
