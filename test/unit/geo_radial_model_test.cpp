// SPDX-License-Identifier: GPL-3.0-or-later
// geo_radial_model_test — PREM layer table: published values at known radii,
// the discontinuity list the mesher keys off, and the fluid outer core.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"

#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "Require.hpp"
using namespace SEM::Geo;

namespace {

void TestPublishedValues() {
    const PremModel prem;

    // Centre of the Earth: rho = 13.0885 g/cm^3, vp = 11.2622 km/s,
    // vs = 3.6678 km/s (Dziewonski & Anderson 1981, Table 1).
    const RadialProperties centre = prem.At(0.0);
    REQUIRE_NEAR(centre.rho, 13088.5, 1.0e-6);
    REQUIRE_NEAR(centre.vp, 11262.2, 1.0e-6);
    REQUIRE_NEAR(centre.vs, 3667.8, 1.0e-6);

    // Just below the ICB (x = RICB/R): the inner-core polynomials evaluated
    // there give the classic 11.03 / 3.50 km/s.
    const RadialProperties icb_below = prem.At(kPremRICB);
    REQUIRE_NEAR(icb_below.vp, 11028.3, 1.0);
    REQUIRE_NEAR(icb_below.vs, 3504.3, 1.0);
    REQUIRE_NEAR(icb_below.rho, 12763.6, 1.0);

    // Just above it the outer core takes over: same vp to within the known
    // ~0.05 km/s PREM jump, but no shear at all.
    const RadialProperties icb_above = prem.At(kPremRICB + 1.0);
    REQUIRE(icb_above.vs == 0.0);
    REQUIRE(icb_above.qmu == 0.0);
    REQUIRE_NEAR(icb_above.vp, 10355.7, 5.0);

    // Just below the CMB, the base of the mantle.
    const RadialProperties cmb_below = prem.At(kPremRCMB + 1.0);
    REQUIRE_NEAR(cmb_below.vp, 13716.6, 5.0);
    REQUIRE_NEAR(cmb_below.vs, 7264.7, 5.0);

    // And just above the Moho, in the lower crust.
    const RadialProperties crust = prem.At(kPremRMoho + 1.0);
    REQUIRE_NEAR(crust.vp, 6800.0, 1.0e-6);
    REQUIRE_NEAR(crust.vs, 3900.0, 1.0e-6);
    REQUIRE_NEAR(crust.rho, 2900.0, 1.0e-6);

    // Surface, with the ocean suppressed: PREM's upper crust reaches up.
    const RadialProperties surface = prem.At(kPremRSurface);
    REQUIRE_NEAR(surface.vp, 5800.0, 1.0e-6);
    REQUIRE_NEAR(surface.vs, 3200.0, 1.0e-6);
    REQUIRE_NEAR(surface.rho, 2600.0, 1.0e-6);
}

void TestAttenuation() {
    const PremModel prem;

    // Qmu is markedly lower in the asthenosphere than anywhere else in the
    // mantle; getting this wrong shows up directly as mis-modelled surface
    // wave amplitudes.
    REQUIRE_NEAR(prem.At(kPremR220 + 1.0).qmu, 80.0, 1.0e-12);
    REQUIRE_NEAR(prem.At(kPremR400).qmu, 143.0, 1.0e-12);
    REQUIRE_NEAR(prem.At(kPremR771).qmu, 312.0, 1.0e-12);
    REQUIRE_NEAR(prem.At(kPremR80 + 1.0).qmu, 600.0, 1.0e-12);

    // Qkappa is essentially infinite in the mantle and finite in the inner
    // core, which is the only place PREM allows bulk attenuation to matter.
    REQUIRE_NEAR(prem.At(kPremR400).qkappa, 57827.0, 1.0e-12);
    REQUIRE_NEAR(prem.At(0.0).qkappa, 1327.7, 1.0e-12);
}

void TestDiscontinuities() {
    const PremModel prem;
    const std::vector<double> d = prem.Discontinuities();

    // Ascending, all strictly inside the planet, and no duplicates — the
    // mesher turns each of these into an element boundary, so a repeated or
    // out-of-order entry would produce a zero-thickness layer.
    REQUIRE(!d.empty());
    for (std::size_t i = 0; i < d.size(); i++) {
        REQUIRE(d[i] > 0.0);
        REQUIRE(d[i] < prem.SurfaceRadius());
        if (i > 0) { REQUIRE(d[i] > d[i - 1]); }
    }

    // The ones that matter most must all be present.
    const double expect[] = {kPremRICB, kPremRCMB, kPremRTopDDoublePrime,
                             kPremR771, kPremR670, kPremR600, kPremR400,
                             kPremR220, kPremR80, kPremRMoho,
                             kPremRMiddleCrust};
    for (double want : expect) {
        bool found = false;
        for (double got : d) {
            if (std::fabs(got - want) < 1.0e-6) { found = true; }
        }
        if (!found) {
            std::fprintf(stderr, "FAIL: discontinuity %.1f m missing\n", want);
            std::exit(1);
        }
    }
}

void TestLayerCoverage() {
    const PremModel prem;
    const std::vector<RadialLayer>& layers = prem.Layers();

    // The table must tile [0, R] with no gap and no overlap: LayerIndex walks
    // it linearly and a gap would silently return the wrong layer.
    REQUIRE_NEAR(layers.front().r_bottom, 0.0, 0.0);
    REQUIRE_NEAR(layers.back().r_top, prem.SurfaceRadius(), 1.0e-9);
    for (std::size_t i = 1; i < layers.size(); i++) {
        REQUIRE_NEAR(layers[i].r_bottom, layers[i - 1].r_top, 1.0e-9);
        REQUIRE(layers[i].r_top > layers[i].r_bottom);
    }

    // Exactly one fluid layer, and it is the outer core.
    int fluid = 0;
    for (const RadialLayer& l : layers) {
        if (l.IsFluid()) {
            fluid++;
            REQUIRE(l.name == "outer_core");
        }
    }
    REQUIRE(fluid == 1);
}

void TestVariants() {
    // There is no ocean variant. The only fluid is the outer core, and the
    // free surface is solid all the way up -- which is what a mesh that
    // carries the ocean as a boundary load, rather than as elements, needs.
    const PremModel no_ocean;
    REQUIRE(no_ocean.At(kPremRSurface).vs > 0.0);
    REQUIRE(!no_ocean.Layers().back().IsFluid());

    // The one-crust variant replaces the two crustal layers with one, so it
    // has exactly one fewer layer and no 15 km discontinuity.
    PremModel::Options one;
    one.one_crust = true;
    const PremModel one_crust(one);
    const PremModel standard;
    REQUIRE(one_crust.Layers().size() + 1 == standard.Layers().size());
    for (double r : one_crust.Discontinuities()) {
        REQUIRE(std::fabs(r - kPremRMiddleCrust) > 1.0);
    }
    REQUIRE_NEAR(one_crust.At(kPremRMoho + 1.0).vp, 5800.0, 1.0e-6);
}

void TestMinimumVelocity() {
    const PremModel prem;

    // Over the crust and mantle the slowest shear velocity is the 3.2 km/s of
    // the upper crust — this is the number an automatic resolution rule uses.
    REQUIRE_NEAR(prem.MinimumVelocity(kPremRCMB, kPremRSurface, 4000), 3200.0,
                 5.0);

    // Inside the outer core there is no shear velocity at all, so the rule
    // has to fall back on vp rather than return zero.
    const double core = prem.MinimumVelocity(kPremRICB + 1000.0,
                                             kPremRCMB - 1000.0, 500);
    REQUIRE(core > 8000.0);
    REQUIRE(core < 11000.0);
}

void TestFactory() {
    REQUIRE(MakeRadialModel("prem") != nullptr);
    REQUIRE(MakeRadialModel("prem_ocean") == nullptr);   // removed
    REQUIRE(MakeRadialModel("prem_one_crust") != nullptr);
    REQUIRE(MakeRadialModel("no_such_model") == nullptr);

    const std::unique_ptr<RadialModel1D> m = MakeRadialModel("prem");
    REQUIRE(std::string(m->Name()) == "prem");
    REQUIRE_NEAR(m->SurfaceRadius(), kEarthRadius, 1.0e-9);
}

/**
 * A layer's polynomial is held at that layer's own edge.
 *
 * AtLayer is reached with a radius from outside the layer: relief lifts the
 * free surface above the reference radius, and the band next to a Moho moved
 * onto a crustal model reaches past the layer it was cut from. The cubics are
 * fitted on their own interval, so carrying on past it is an extrapolation --
 * PREM's inner core runs to 11.26 km/s in P and the fit turns over outside.
 */
void TestALayerIsEvaluatedOnlyWithinItself() {
    const PremModel prem;
    const std::vector<RadialLayer>& layers = prem.Layers();

    int lid = -1;
    for (std::size_t i = 0; i < layers.size(); i++) {
        if (layers[i].name == "lid_80_moho") { lid = static_cast<int>(i); }
    }
    REQUIRE(lid >= 0);

    const double top = layers[lid].r_top;
    const RadialProperties at_top = prem.AtLayer(top, lid);
    const RadialProperties above = prem.AtLayer(top + 20000.0, lid);
    REQUIRE_NEAR(above.vp, at_top.vp, 1.0e-9);
    REQUIRE_NEAR(above.rho, at_top.rho, 1.0e-9);

    const double bottom = layers[lid].r_bottom;
    const RadialProperties at_bottom = prem.AtLayer(bottom, lid);
    const RadialProperties below = prem.AtLayer(bottom - 20000.0, lid);
    REQUIRE_NEAR(below.vs, at_bottom.vs, 1.0e-9);

    // Inside, it still varies -- the hold is at the edges, not everywhere.
    const RadialProperties middle = prem.AtLayer(0.5 * (top + bottom), lid);
    REQUIRE(std::fabs(middle.vp - at_top.vp) > 1.0);
}

}  // namespace

int main() {
    TestPublishedValues();
    TestAttenuation();
    TestDiscontinuities();
    TestLayerCoverage();
    TestVariants();
    TestMinimumVelocity();
    TestFactory();
    TestALayerIsEvaluatedOnlyWithinItself();
    return 0;
}
