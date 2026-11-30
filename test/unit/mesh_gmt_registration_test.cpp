// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_gmt_registration_test — grid-line or cell, told apart by the numbers a
// real file carries.
//
// Half a cell is 927 m at one arc minute, a large elevation error on a steep
// slope, so the registration is read from the file, not assumed.

#include "mesher/sphere/GmtGrid.hpp"

#include <cstdio>

#include "Require.hpp"

using namespace SEM;
using namespace mesher::sphere;

namespace {

/// ETOPO1 at one arc minute, the two registrations it is published in.
///
/// Grid-line: 21601 x 10801 samples, the outer ones ON +-180 and +-90.
/// Cell:      21600 x 10800 samples at cell centres, so the first is half a
///            cell inside the meridian and the spacing is 360/21600.
void TestTheTwoEtopoRegistrations() {
    const double arcmin = 1.0 / 60.0;

    // Grid-line: -180 is a whole number of cells from zero.
    REQUIRE(SamplesSitOnTheBounds(-180.0, arcmin));
    REQUIRE(SamplesSitOnTheBounds(-90.0, arcmin));
    REQUIRE(SamplesSitOnTheBounds(180.0, arcmin));

    // Cell: the first sample sits at -180 + d/2, half a cell off.
    const double first = -180.0 + 0.5 * arcmin;
    REQUIRE(!SamplesSitOnTheBounds(first, arcmin));
    REQUIRE(!SamplesSitOnTheBounds(-90.0 + 0.5 * arcmin, arcmin));

    std::printf("one arc minute: grid-line bound -180 sits on the lattice, "
                "cell bound %.6f does not\n", first);
}

void TestOtherCellSizes() {
    // 15 arc seconds -- GEBCO's spacing, published cell-registered.
    const double d = 15.0 / 3600.0;
    REQUIRE(SamplesSitOnTheBounds(-180.0, d));
    REQUIRE(!SamplesSitOnTheBounds(-180.0 + 0.5 * d, d));

    // A whole degree, and a regional cut on whole degrees.
    REQUIRE(SamplesSitOnTheBounds(120.0, 1.0));
    REQUIRE(SamplesSitOnTheBounds(30.0, 0.5));
    REQUIRE(!SamplesSitOnTheBounds(30.25, 0.5));
}

void TestTheEdgesOfTheDecision() {
    // Round-off on a bound that is on the lattice must not flip it.
    REQUIRE(SamplesSitOnTheBounds(-180.0 + 1.0e-12, 1.0 / 60.0));
    REQUIRE(SamplesSitOnTheBounds(-180.0 - 1.0e-12, 1.0 / 60.0));

    // A degenerate cell size cannot decide anything; say grid-line rather
    // than divide by it.
    REQUIRE(SamplesSitOnTheBounds(-180.0, 0.0));
    REQUIRE(SamplesSitOnTheBounds(-180.0, -1.0));

    // Zero is on every lattice.
    REQUIRE(SamplesSitOnTheBounds(0.0, 1.0 / 60.0));
}

}  // namespace

int main() {
    TestTheTwoEtopoRegistrations();
    TestOtherCellSizes();
    TestTheEdgesOfTheDecision();
    std::printf("mesh_gmt_registration_test: all checks passed\n");
    return 0;
}
