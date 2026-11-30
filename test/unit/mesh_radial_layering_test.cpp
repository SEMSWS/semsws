// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_radial_layering_test — the radial element structure: that the map from
// the unit interval to radius is monotone, that element boundaries land on the
// model's discontinuities, and above all that no element straddles one.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// Radii nearer than this are treated as the same interface, matching the
/// tolerance the layering itself uses.
constexpr double kTol = 1.0e-6;  // [m]

void TestResolutionRule() {
    // The convention has to match util/WavelengthReport exactly, or a mesh
    // built to this size fails the check the solver runs at startup:
    //   ppw = (N+1) v / (f h)
    const double h = ElementSizeForResolution(3200.0, 0.05, 5.0, 4);
    REQUIRE_NEAR(h, 5.0 * 3200.0 / (0.05 * 5.0), 1.0e-9);

    // Round-trip: an element of exactly this size scores exactly ppw.
    const double ppw_back = 5.0 * 3200.0 / (0.05 * h);
    REQUIRE_NEAR(ppw_back, 5.0, 1.0e-9);

    // Slower media and higher frequencies both demand smaller elements.
    REQUIRE(ElementSizeForResolution(1500.0, 0.05, 5.0, 4) < h);
    REQUIRE(ElementSizeForResolution(3200.0, 0.10, 5.0, 4) < h);
    // Higher order buys larger elements at the same points per wavelength.
    REQUIRE(ElementSizeForResolution(3200.0, 0.05, 5.0, 8) > h);

    REQUIRE_THROWS(ElementSizeForResolution(0.0, 0.05, 5.0, 4));
    REQUIRE_THROWS(ElementSizeForResolution(3200.0, 0.0, 5.0, 4));
    REQUIRE_THROWS(ElementSizeForResolution(3200.0, 0.05, 0.0, 4));
    REQUIRE_THROWS(ElementSizeForResolution(3200.0, 0.05, 5.0, 0));
}

/// The property the whole class exists for: an element may touch a
/// discontinuity but must never contain one, because the spectral element
/// basis is a polynomial inside an element and cannot represent a jump.
void CheckNoElementStraddlesADiscontinuity(const RadialLayering& layering,
                                           const Geo::RadialModel1D& model) {
    const int n = layering.TotalElements();
    const std::vector<double> discontinuities = model.Discontinuities();

    for (int k = 0; k < n; k++) {
        const double r_lo = layering.RadiusAt(static_cast<double>(k) / n);
        const double r_hi = layering.RadiusAt(static_cast<double>(k + 1) / n);
        REQUIRE(r_hi > r_lo);

        for (double d : discontinuities) {
            if (d > r_lo + kTol && d < r_hi - kTol) {
                std::fprintf(stderr,
                             "FAIL: element %d spans [%.3f, %.3f] m and "
                             "contains the discontinuity at %.3f m\n",
                             k, r_lo, r_hi, d);
                std::exit(1);
            }
        }
    }
}

/// No element is taller than the size the resolution rule asks for.
///
/// The rule is the only thing that decides an element count -- surfaces are
/// matched by smoothing or refused, never by moving counts -- so a band that
/// comes out coarser than `ElementSizeForResolution` is not a cheaper mesh, it
/// is the rule not applied. Rounding the count to nearest did exactly that for
/// any band between one and one and a half elements thick: PREM's D'' is 150 km
/// against an h of 144 km at 0.05 Hz, so it was meshed as a single element at
/// 4.81 points per wavelength where 5 were asked for, and the worst case
/// approaches 1.5 h -- a third short.
///
/// Nothing downstream would have said so. The mesh is valid, the interfaces are
/// exact and the total looks sensible; only measuring a band against its own h
/// finds it.
void TestEveryBandMeetsTheResolutionItWasBuiltFor() {
    const Geo::PremModel prem;

    for (double max_freq : {0.02, 0.05, 0.1}) {
        ResolutionTarget target;
        target.max_freq = max_freq;
        target.ppw = 5.0;
        target.order = 4;

        const RadialLayering layering =
            RadialLayering::FromModel(prem, 0.0, Geo::kPremRSurface, target);

        for (const RadialBand& band : layering.Bands()) {
            const double inset = 1.0e-3 * band.Thickness();
            const double v_min = prem.MinimumVelocity(band.r_bottom + inset,
                                                      band.r_top - inset);
            const double h = ElementSizeForResolution(v_min, target.max_freq,
                                                      target.ppw, target.order);
            const double got = band.Thickness() / band.n_elements;
            if (got > h * (1.0 + 1.0e-9)) {
                std::fprintf(stderr,
                    "FAIL: f=%.3f Hz band [%.1f, %.1f] km has %d element(s) of "
                    "%.1f km against a resolution size of %.1f km "
                    "(%.2f points per wavelength, %.1f asked for)\n",
                    max_freq, band.r_bottom / 1e3, band.r_top / 1e3,
                    band.n_elements, got / 1e3, h / 1e3,
                    target.ppw * h / got, target.ppw);
                std::exit(1);
            }
        }
    }
}

void TestFromModelMantle() {
    const Geo::PremModel prem;

    ResolutionTarget target;
    target.max_freq = 0.05;   // 20 s — a normal global/regional band
    target.ppw = 5.0;
    target.order = 4;

    const RadialLayering layering =
        RadialLayering::FromModel(prem, Geo::kPremRCMB, Geo::kPremRSurface,
                                  target);

    REQUIRE(layering.NumBands() > 0);
    REQUIRE(layering.TotalElements() >= layering.NumBands());
    REQUIRE_NEAR(layering.RadiusBottom(), Geo::kPremRCMB, kTol);
    REQUIRE_NEAR(layering.RadiusTop(), Geo::kPremRSurface, kTol);

    // Bands tile the range, ascending and gapless.
    const std::vector<RadialBand>& bands = layering.Bands();
    for (std::size_t i = 0; i < bands.size(); i++) {
        REQUIRE(bands[i].n_elements >= 1);
        REQUIRE(bands[i].r_top > bands[i].r_bottom);
        REQUIRE(bands[i].attribute == static_cast<int>(i) + 1);
        if (i > 0) {
            REQUIRE_NEAR(bands[i].r_bottom, bands[i - 1].r_top, kTol);
        }
    }

    // Every discontinuity strictly inside the range became a band edge.
    for (double d : prem.Discontinuities()) {
        if (d <= Geo::kPremRCMB + kTol || d >= Geo::kPremRSurface - kTol) {
            continue;
        }
        bool is_edge = false;
        for (const RadialBand& band : bands) {
            if (std::fabs(band.r_bottom - d) < kTol) { is_edge = true; }
        }
        if (!is_edge) {
            std::fprintf(stderr, "FAIL: discontinuity %.1f m is not a band edge\n",
                         d);
            std::exit(1);
        }
    }

    CheckNoElementStraddlesADiscontinuity(layering, prem);

    // Sizing is per band, so the slow crust must end up with thinner elements
    // than the fast lower mantle. That contrast is the reason for doing it
    // per band at all.
    const RadialBand& crust = bands.back();
    const RadialBand& deep = bands.front();
    const double h_crust = crust.Thickness() / crust.n_elements;
    const double h_deep = deep.Thickness() / deep.n_elements;
    REQUIRE(h_crust < h_deep);

    // A mantle-and-crust range is entirely solid.
    REQUIRE(!layering.HasFluid());
}

void TestFromModelWholeEarth() {
    const Geo::PremModel prem;

    ResolutionTarget target;
    target.max_freq = 0.1;
    target.ppw = 5.0;
    target.order = 4;

    // From the centre to the surface: this is the range that has to carry the
    // fluid outer core.
    const RadialLayering layering =
        RadialLayering::FromModel(prem, 0.0, Geo::kPremRSurface, target);

    CheckNoElementStraddlesADiscontinuity(layering, prem);
    REQUIRE(layering.HasFluid());

    // Exactly one band is fluid, it is the outer core, and it is bounded by
    // the ICB below and the CMB above.
    int fluid_bands = 0;
    for (const RadialBand& band : layering.Bands()) {
        if (!band.is_fluid) { continue; }
        fluid_bands++;
        REQUIRE(band.name == "outer_core");
        REQUIRE_NEAR(band.r_bottom, Geo::kPremRICB, kTol);
        REQUIRE_NEAR(band.r_top, Geo::kPremRCMB, kTol);
    }
    REQUIRE(fluid_bands == 1);

    // The innermost band starts at the centre and is the solid inner core.
    REQUIRE_NEAR(layering.RadiusBottom(), 0.0, kTol);
    REQUIRE(!layering.Bands().front().is_fluid);
    REQUIRE(layering.Bands().front().name == "inner_core");
}

void TestRadiusMapping() {
    // A deliberately uneven layering: three bands of different thickness with
    // different element counts, which is where an index-versus-radius mix-up
    // would show up.
    const std::vector<double> interfaces = {3480000.0, 5701000.0, 6346600.0,
                                            6371000.0};
    const std::vector<int> counts = {7, 3, 2};
    const RadialLayering layering =
        RadialLayering::FromInterfaces(interfaces, counts);

    REQUIRE(layering.NumBands() == 3);
    REQUIRE(layering.TotalElements() == 12);

    // Ends are exact.
    REQUIRE_NEAR(layering.RadiusAt(0.0), interfaces.front(), 0.0);
    REQUIRE_NEAR(layering.RadiusAt(1.0), interfaces.back(), 0.0);
    // Clamped, not extrapolated.
    REQUIRE_NEAR(layering.RadiusAt(-0.5), interfaces.front(), 0.0);
    REQUIRE_NEAR(layering.RadiusAt(1.5), interfaces.back(), 0.0);

    // Strictly increasing across a fine sweep.
    double previous = -1.0;
    for (int i = 0; i <= 1000; i++) {
        const double r = layering.RadiusAt(i / 1000.0);
        REQUIRE(r > previous);
        previous = r;
    }

    // Band edges land on interfaces: element 0 starts at the bottom, element 7
    // at the first interface, element 10 at the second.
    const int n = layering.TotalElements();
    REQUIRE_NEAR(layering.RadiusAt(7.0 / n), interfaces[1], kTol);
    REQUIRE_NEAR(layering.RadiusAt(10.0 / n), interfaces[2], kTol);

    // Within a band the spacing is uniform.
    for (int k = 0; k < 7; k++) {
        const double lo = layering.RadiusAt(static_cast<double>(k) / n);
        const double hi = layering.RadiusAt(static_cast<double>(k + 1) / n);
        REQUIRE_NEAR(hi - lo, (interfaces[1] - interfaces[0]) / 7.0, kTol);
    }

    // Element-to-band lookup agrees with the radii.
    for (int k = 0; k < n; k++) {
        const int b = layering.BandOfElement(k);
        const double mid =
            layering.RadiusAt((k + 0.5) / n);
        REQUIRE(mid > layering.Bands()[b].r_bottom - kTol);
        REQUIRE(mid < layering.Bands()[b].r_top + kTol);
        REQUIRE(layering.BandOfRadius(mid) == b);
    }
    REQUIRE(layering.BandOfElement(0) == 0);
    REQUIRE(layering.BandOfElement(6) == 0);
    REQUIRE(layering.BandOfElement(7) == 1);
    REQUIRE(layering.BandOfElement(9) == 1);
    REQUIRE(layering.BandOfElement(10) == 2);
    REQUIRE(layering.BandOfElement(11) == 2);
}

void TestRejectsBadInput() {
    const std::vector<double> ok_interfaces = {1000.0, 2000.0, 3000.0};
    const std::vector<int> ok_counts = {2, 3};

    // Count list the wrong length.
    REQUIRE_THROWS(RadialLayering::FromInterfaces(ok_interfaces, {2}));
    // Interfaces not ascending.
    REQUIRE_THROWS(
        RadialLayering::FromInterfaces({1000.0, 3000.0, 2000.0}, ok_counts));
    // A repeated interface — a band of zero thickness.
    REQUIRE_THROWS(
        RadialLayering::FromInterfaces({1000.0, 2000.0, 2000.0}, ok_counts));
    // A band with no elements.
    REQUIRE_THROWS(RadialLayering::FromInterfaces(ok_interfaces, {2, 0}));
    // Not enough interfaces to make a band.
    REQUIRE_THROWS(RadialLayering::FromInterfaces({1000.0}, {}));

    const Geo::PremModel prem;
    ResolutionTarget target;
    REQUIRE_THROWS(RadialLayering::FromModel(prem, 6000000.0, 5000000.0,
                                             target));
    REQUIRE_THROWS(RadialLayering::FromModel(prem, -1.0, 5000000.0, target));
}

/**
 * @brief A doubling window belongs to one band, and takes nothing from the rest.
 *
 * The window is a coarse lateral cell either side of the doubling radius, and a
 * coarse cell deep in the mesh is enormous -- on a ball at n=8 the half-widths
 * were 2042 and 3299 km, so one window ran from 901 to 7499 km, wider than the
 * planet. It was clipped into every band it overlapped and each of those became
 * a single element: eleven of twelve bands, including a 2258 km outer core and
 * a 1970 km lower mantle. The transition block then landed in whichever of them
 * scored best rather than where it was asked for.
 *
 * Checked here rather than through the mesher because this is where the rule
 * is: outside the band holding the doubling, the count may only rise.
 */
void TestADoublingWindowStaysInItsBand() {
    const Geo::PremModel prem;
    ResolutionTarget target;
    target.max_freq = 0.1;
    target.ppw = 5.0;
    target.order = 4;

    const RadialLayering before =
        RadialLayering::FromModel(prem, 0.0, Geo::kPremRSurface, target);

    // Two doublings, because one is not enough to show it: the window is a
    // coarse cell wide, and the coarse cell only becomes enormous once the
    // count has halved twice. On a ball at n=8 the half-widths were 2042 km at
    // the first and 3299 at the second, and it is the second that reaches from
    // 901 to 7499 km.
    const double r_doubling = 5271.7e3;
    const double r_second = 3103.6e3;
    const int surface_lateral = 8;
    const double width = M_PI / 2.0;
    const RadialLayering after = before.WithCubicElements(
        width, width, surface_lateral, surface_lateral,
        {r_doubling, r_second});

    // Elements per material, which the sub-bands of the re-cut share.
    auto CountByAttribute = [](const RadialLayering& layering) {
        std::map<int, int> counts;
        for (const RadialBand& band : layering.Bands()) {
            counts[band.attribute] += band.n_elements;
        }
        return counts;
    };
    const std::map<int, int> was = CountByAttribute(before);
    const std::map<int, int> now = CountByAttribute(after);

    const int doubling_band =
        before.Bands()[before.BandOfRadius(r_doubling)].attribute;
    const int second_band =
        before.Bands()[before.BandOfRadius(r_second)].attribute;

    for (const auto& entry : was) {
        const int attribute = entry.first;
        const int had = entry.second;
        const int has = now.count(attribute) ? now.at(attribute) : 0;
        std::printf("  attribute %2d: %3d -> %3d%s\n", attribute, had, has,
                    (attribute == doubling_band || attribute == second_band)
                        ? "   (holds a doubling)" : "");
        REQUIRE(has >= 1);
        // Every band, including the two holding a doubling: a window is one
        // coarse lateral cell either side of the doubling, and a band can be
        // thinner than that.
        //
        // "Counts only ever rise" is what the header promises and what the
        // standing ruling requires: the resolution rule decides the count and
        // nothing else does. A transition of two elements is a worse aspect
        // ratio; a band of one element is a worse model.
        REQUIRE(has >= had);
    }
}

}  // namespace

int main() {
    TestResolutionRule();
    TestEveryBandMeetsTheResolutionItWasBuiltFor();
    TestFromModelMantle();
    TestFromModelWholeEarth();
    TestRadiusMapping();
    TestRejectsBadInput();
    TestADoublingWindowStaysInItsBand();
    return 0;
}
