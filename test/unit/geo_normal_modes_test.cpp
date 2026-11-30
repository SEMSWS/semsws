// SPDX-License-Identifier: GPL-3.0-or-later
// geo_normal_modes_test — toroidal free oscillations of PREM.
//
// This is the reference a whole-Earth mesh is checked against, so it has to be
// right on its own terms first. The fundamental toroidal periods of PREM are
// long-established, and agreeing with them to within the approximations made
// here — spherical, non-rotating, unattenuated, with the mantle bounded at the
// core-mantle boundary — is what makes the comparison mean anything.
//
// Measured against this reference, a whole-Earth run reproduced 0T6 through
// 0T9 to within 0.4 percent, which is a tenth of the frequency resolution the
// record length allows.

#include "geo/NormalModes.hpp"
#include "geo/RadialModel1D.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

/// The fundamental mode at one angular order, or a zero mode if none was
/// found in the band searched.
Geo::ToroidalMode Fundamental(const Geo::RadialModel1D& model, int degree) {
    Geo::ToroidalModeOptions options;
    options.f_max = 2.5e-3;
    const std::vector<Geo::ToroidalMode> modes =
        Geo::ToroidalModes(model, degree, options);
    for (std::size_t i = 0; i < modes.size(); i++) {
        if (modes[i].overtone == 0) { return modes[i]; }
    }
    return Geo::ToroidalMode();
}

/// Against an independent normal-mode code run on the same physics.
///
/// The reference is minosy from modeslib (Y. Capdeville, yannos/minos), run on
/// isotropic PREM without the ocean, without gravity and without attenuation or
/// physical dispersion -- which is what this calculation and the solver model.
/// Settings and the regeneration recipe: docs/gr/NORMAL_MODES.md.
///
/// The published PREM periods are for anelastic PREM with an ocean, 0.6-0.8 %
/// away from this Earth. Against the like-for-like reference the two codes
/// agree to about 5e-4 %, so 0.01 % is a check with room to spare.
void TestAgainstReferenceCode() {
    const Geo::PremModel prem;

    struct Known { int degree; double period; };
    const Known known[] = {
        {2, 2614.401}, {3, 1691.858}, {4, 1295.461}, {5, 1068.653}, {6, 919.532}
    };

    for (const Known& k : known) {
        const Geo::ToroidalMode mode = Fundamental(prem, k.degree);
        REQUIRE(mode.degree == k.degree);
        REQUIRE(mode.overtone == 0);
        REQUIRE_WITHIN(mode.period, k.period, 0.01);
    }
}

/// Periods fall as the angular order rises: a higher order is a shorter
/// wavelength around the same sphere.
void TestPeriodsDecreaseWithDegree() {
    const Geo::PremModel prem;
    double previous = 1.0e9;
    for (int l = 2; l <= 8; l++) {
        const Geo::ToroidalMode mode = Fundamental(prem, l);
        REQUIRE(mode.period > 0.0);
        REQUIRE(mode.period < previous);
        previous = mode.period;
    }
}

/// Overtones exist above the fundamental and are correctly numbered by the
/// nodes in the displacement, which is what lets the fundamental be picked out
/// without knowing where it should be.
void TestOvertonesAreOrdered() {
    const Geo::PremModel prem;
    Geo::ToroidalModeOptions options;
    options.f_max = 4.0e-3;
    const std::vector<Geo::ToroidalMode> modes =
        Geo::ToroidalModes(prem, 2, options);

    REQUIRE(modes.size() >= 3);
    REQUIRE(modes[0].overtone == 0);
    for (std::size_t i = 1; i < modes.size(); i++) {
        REQUIRE(modes[i].frequency > modes[i - 1].frequency);
        REQUIRE(modes[i].overtone >= modes[i - 1].overtone);
    }
}

/// The answer must not depend on how finely the shooting integrates, or the
/// reference is reporting its own discretisation rather than the model's.
void TestConvergesWithIntegrationSteps() {
    const Geo::PremModel prem;
    Geo::ToroidalModeOptions coarse;
    coarse.integration_steps = 1000;
    Geo::ToroidalModeOptions fine;
    fine.integration_steps = 8000;

    for (int l : {2, 5, 8}) {
        const std::vector<Geo::ToroidalMode> a =
            Geo::ToroidalModes(prem, l, coarse);
        const std::vector<Geo::ToroidalMode> b =
            Geo::ToroidalModes(prem, l, fine);
        REQUIRE(!a.empty() && !b.empty());
        REQUIRE_WITHIN(a[0].period, b[0].period, 0.2);
    }
}

void TestRejectsDegreesBelowTwo() {
    const Geo::PremModel prem;
    REQUIRE(Geo::ToroidalModes(prem, 0).empty());
    REQUIRE(Geo::ToroidalModes(prem, 1).empty());
}

}  // namespace

int main() {
    TestAgainstReferenceCode();
    TestPeriodsDecreaseWithDegree();
    TestOvertonesAreOrdered();
    TestConvergesWithIntegrationSteps();
    TestRejectsDegreesBelowTwo();
    return 0;
}
