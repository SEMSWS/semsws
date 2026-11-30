// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_gmt_date_line_test — a relief grid read for a box over the date line.
//
// A chunk over 180 asks for a box written across the seam, 170..190, of a file
// that runs -180..180. The reader has to wrap, not clip the box to the file.

#include "geo/GeoCoords.hpp"
#include "mesher/sphere/GmtGrid.hpp"

#include <cstdio>
#include <string>

#include "GmtGridFixture.hpp"
#include "Require.hpp"

using namespace SEM;
using namespace mesher::sphere;

namespace {

const double kR = 6371000.0;

double At(const GriddedSurface& s, double lon) {
    return s.RadiusAt(Geo::Latitude::Geographic(0.0), lon) - kR;
}

GriddedSurface Read(const std::string& path, double lon_min, double lon_max,
                    GridReduction reduction = GridReduction::kArea) {
    GmtGridRequest q;
    q.lat_min = -5.0;
    q.lat_max = 5.0;
    q.lon_min = lon_min;
    q.lon_max = lon_max;
    q.reduction = reduction;
    q.sigma_deg = 0.5;
    q.cell_deg = 0.25;
    q.nominal_radius = kR;
    GmtGridReport report;
    return ReadGmtGrid(path, q, report);
}

/// Both halves of a box over 180, from a file written -180..180.
void TestABoxOverTheDateLine() {
    const std::string path = "gmt_date_line_test.grd";
    REQUIRE(sem_test::WriteGmtGrid(path, -10.0, 10.0, -180.0, 180.0, 0.25,
                                   sem_test::DateLineRamp));
    const GriddedSurface s = Read(path, 170.0, 190.0);
    std::printf("170..190 of a -180..180 file: %.1f m at 175, %.1f m at 185 "
                "(asked as -175)\n", At(s, 175.0), At(s, -175.0));
    REQUIRE_NEAR(At(s, 175.0), -500.0, 1.0e-3);
    REQUIRE_NEAR(At(s, -175.0), 500.0, 1.0e-3);
    REQUIRE_NEAR(At(s, 185.0), 500.0, 1.0e-3);
    REQUIRE_NEAR(At(s, 180.0), 0.0, 1.0e-3);

    // The smoothing pass too: a Gaussian of 0.5 degrees leaves a linear ramp
    // as it was, away from the clamp and from the box's edges.
    const GriddedSurface g = Read(path, 170.0, 190.0, GridReduction::kGaussian);
    REQUIRE_NEAR(At(g, -175.0), 500.0, 1.0);
    REQUIRE_NEAR(At(g, 176.0), -400.0, 1.0);

    // And a box west of the seam written below -180 reads the same place.
    const GriddedSurface w = Read(path, -190.0, -170.0);
    REQUIRE_NEAR(At(w, 175.0), -500.0, 1.0e-3);
    REQUIRE_NEAR(At(w, -175.0), 500.0, 1.0e-3);
    std::remove(path.c_str());
}

/// A file written 0..360 serves a box written in -180..180 across 0.
void TestAFileFromThePrimeMeridian() {
    const std::string path = "gmt_date_line_test_360.grd";
    REQUIRE(sem_test::WriteGmtGrid(path, -10.0, 10.0, 0.0, 360.0, 0.25,
                                   [](double, double lon) {
                                       return 10.0 * (lon > 180.0 ? lon - 360.0 : lon);
                                   }));
    const GriddedSurface s = Read(path, -10.0, 10.0);
    REQUIRE_NEAR(At(s, -5.0), -50.0, 1.0e-3);
    REQUIRE_NEAR(At(s, 5.0), 50.0, 1.0e-3);
    std::remove(path.c_str());
}

/// A regional file has edges, and a box past them is still clipped to them.
void TestARegionalFileIsClipped() {
    const std::string path = "gmt_date_line_test_regional.grd";
    REQUIRE(sem_test::WriteGmtGrid(path, -10.0, 10.0, 160.0, 179.0, 0.25,
                                   sem_test::DateLineRamp));
    GmtGridRequest q;
    q.lat_min = -5.0;
    q.lat_max = 5.0;
    q.lon_min = 170.0;
    q.lon_max = 190.0;
    GmtGridReport report;
    const GriddedSurface s = ReadGmtGrid(path, q, report);
    REQUIRE(report.out_n_lon == 37);   // 170..179 at the file's quarter degree
    REQUIRE_NEAR(At(s, 175.0), -500.0, 1.0e-3);
    std::remove(path.c_str());
}

}  // namespace

int main() {
    TestABoxOverTheDateLine();
    TestAFileFromThePrimeMeridian();
    TestARegionalFileIsClipped();
    std::printf("mesh_gmt_date_line_test: all checks passed\n");
    return 0;
}
