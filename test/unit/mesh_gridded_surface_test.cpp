// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_gridded_surface_test — reading a surface from a latitude/longitude grid.
//
// The interpolation is the whole content of this class, and the two things it
// has to get right are the ones a published grid will punish: longitude has to
// wrap, or every mesh has a scar down the date line, and the values have to
// land where the grid says rather than half a cell away.

#include "geo/GeoCoords.hpp"
#include "mesher/sphere/GriddedSurface.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

const double kR = 6371000.0;

/// A grid whose value is a known function of position, so that interpolation
/// can be checked against the exact answer rather than against itself.
///
/// Regional on purpose: a ramp in longitude is not periodic, so putting one on
/// a grid that closes around the globe asks the interpolation to be two things
/// at the date line.
const double kLatMin = -80.0, kLatMax = 80.0;
const double kLonMin = -170.0, kLonMax = 170.0;

GriddedSurface Ramp(int n_lat, int n_lon) {
    std::vector<double> v(static_cast<std::size_t>(n_lat) * n_lon);
    for (int j = 0; j < n_lat; j++) {
        const double lat = kLatMin + (kLatMax - kLatMin) * j / (n_lat - 1);
        for (int i = 0; i < n_lon; i++) {
            const double lon = kLonMin + (kLonMax - kLonMin) * i / (n_lon - 1);
            v[static_cast<std::size_t>(j) * n_lon + i] = 100.0 * lat + lon;
        }
    }
    return GriddedSurface(std::move(v), n_lat, n_lon, kLatMin, kLatMax,
                          kLonMin, kLonMax, kR);
}

/**
 * @brief The grid is indexed geographically; RadiusAt is asked geocentrically.
 *
 * RadialSurface promises a geocentric direction and RadialSurfaceFit hands it one,
 * because a node of the mesh is a direction from the centre. ETOPO, GEBCO and
 * every other grid drawn on a map is on geographic latitude; without the
 * conversion the free surface would be fitted to the elevation from up to
 * 0.1924 degrees away, 21.4 km at latitude 45.
 */
void TestHitsItsOwnGridPoints() {
    const int n_lat = 19, n_lon = 37;
    GriddedSurface surface = Ramp(n_lat, n_lon);

    for (int j = 0; j < n_lat; j++) {
        const double lat = kLatMin + (kLatMax - kLatMin) * j / (n_lat - 1);
        for (int i = 0; i < n_lon; i++) {
            const double lon = kLonMin + (kLonMax - kLonMin) * i / (n_lon - 1);
            // Ask in the frame the caller has, read in the frame the grid has.
            REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geographic(lat), lon) - kR,
                         100.0 * lat + lon, 1.0e-6);
        }
    }
}

/// And the conversion is not a no-op, or the check above would pass without it.
void TestTheFrameMatters() {
    GriddedSurface surface = Ramp(19, 37);
    double worst = 0.0, worst_lat = 0.0;
    for (double lat = -80.0; lat <= 80.0; lat += 5.0) {
        const double gap = std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(lat), 10.0) -
                                     surface.RadiusAt(Geo::Latitude::Geographic(lat), 10.0));
        if (gap > worst) { worst = gap; worst_lat = lat; }
    }
    // The ramp is 100 m per degree, and the frames differ by up to 0.1924.
    std::printf("asking in the wrong frame moves this ramp by %.2f m at "
                "%.0f N\n", worst, worst_lat);
    REQUIRE(worst > 15.0);
}

/// Bilinear interpolation is exact on a function linear in each coordinate,
/// so anywhere between the grid points is exact too.
void TestInterpolatesExactlyOnARamp() {
    GriddedSurface surface = Ramp(19, 37);
    // Geographic positions; RadiusAt is asked for the matching geocentric one.
    const double lats[] = {-73.2, -12.5, 0.0, 33.7, 61.9};
    const double lons[] = {-166.4, -95.0, -0.3, 42.8, 161.1};
    for (const double lat : lats) {
        for (const double lon : lons) {
            REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geographic(lat), lon) - kR,
                         100.0 * lat + lon, 1.0e-6);
        }
    }
}

/// Longitude wraps. A grid covering the globe has no seam at the date line,
/// and asking outside the stated range asks for the same place again.
void TestLongitudeWraps() {
    // Constant in longitude so the wrapped answer is checkable by eye.
    const int n_lat = 5, n_lon = 9;
    std::vector<double> v(static_cast<std::size_t>(n_lat) * n_lon);
    for (int j = 0; j < n_lat; j++) {
        for (int i = 0; i < n_lon; i++) {
            v[static_cast<std::size_t>(j) * n_lon + i] = 10.0 * j;
        }
    }
    GriddedSurface surface(std::move(v), n_lat, n_lon, -90.0, 90.0, -180.0,
                           180.0, kR);

    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 190.0), surface.RadiusAt(Geo::Latitude::Geocentric(0.0), -170.0),
                 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), -190.0), surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 170.0),
                 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 540.0), surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 180.0),
                 1.0e-9);
}

/// A grid written without repeating its first column has one more cell than
/// it has columns, and the last of them closes onto the first. Getting that
/// wrong puts every value one cell out, which is a scar down the date line.
void TestExclusiveGridJoinsUp() {
    const int n_lat = 3, n_lon = 4;          // 90 degrees per column
    std::vector<double> v(static_cast<std::size_t>(n_lat) * n_lon);
    for (int j = 0; j < n_lat; j++) {
        for (int i = 0; i < n_lon; i++) {
            v[static_cast<std::size_t>(j) * n_lon + i] = 10.0 * i;
        }
    }
    // -180 to 90 inclusive is -180, -90, 0, 90: the next would be 180 = -180.
    GriddedSurface surface(std::move(v), n_lat, n_lon, -90.0, 90.0, -180.0,
                           90.0, kR);

    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), -180.0) - kR, 0.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 90.0) - kR, 30.0, 1.0e-9);
    // Halfway round the closing cell, from 30 back to 0.
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 135.0) - kR, 15.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 180.0) - kR, 0.0, 1.0e-9);
}

/// A regional grid written across the date line, 170..190, is asked about
/// its eastern half as -175: the direction a node gives. That is the same
/// place as 185, not a point off the grid's western edge to be clamped there.
void TestARegionalGridOverTheDateLine() {
    const int n_lat = 3, n_lon = 21;          // one degree per column
    std::vector<double> v(static_cast<std::size_t>(n_lat) * n_lon);
    for (int j = 0; j < n_lat; j++) {
        for (int i = 0; i < n_lon; i++) {
            v[static_cast<std::size_t>(j) * n_lon + i] = 100.0 * (i - 10);
        }
    }
    GriddedSurface surface(std::move(v), n_lat, n_lon, -10.0, 10.0, 170.0,
                           190.0, kR);
    const Geo::Latitude equator = Geo::Latitude::Geographic(0.0);
    REQUIRE_NEAR(surface.RadiusAt(equator, -175.0) - kR, 500.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(equator, 185.0) - kR, 500.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(equator, 175.0) - kR, -500.0, 1.0e-9);
    // Off the grid it is still clamped, to the edge it is nearer.
    REQUIRE_NEAR(surface.RadiusAt(equator, -160.0) - kR, 1000.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(equator, 160.0) - kR, -1000.0, 1.0e-9);
}

/// A file, since that is how a published grid actually arrives.
void TestReadsAFile() {
    const std::string path = "gridded_surface_test.txt";
    {
        std::ofstream out(path);
        out << "# a tiny grid, in kilometres\n";
        out << "2 3 -10 10 -20 20\n";
        out << "1 2 3\n";
        out << "4 5 6\n";
    }

    // scale turns kilometres into metres and flips the sign, which is what a
    // published depth needs to become an inward offset.
    GriddedSurface surface(path, kR, -1000.0);
    REQUIRE(surface.NumLatitudes() == 2);
    REQUIRE(surface.NumLongitudes() == 3);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(-10.0), -20.0), kR - 1000.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(10.0), 20.0), kR - 6000.0, 1.0e-9);
    REQUIRE_NEAR(surface.RadiusAt(Geo::Latitude::Geocentric(0.0), 0.0), kR - 3500.0, 1.0e-9);

    double lowest = 0.0, highest = 0.0;
    surface.OffsetRange(lowest, highest);
    REQUIRE_NEAR(lowest, -6000.0, 1.0e-9);
    REQUIRE_NEAR(highest, -1000.0, 1.0e-9);

    std::remove(path.c_str());
}

void TestRejectsBadFiles() {
    const std::string path = "gridded_surface_bad.txt";
    REQUIRE_THROWS(GriddedSurface("no_such_file_at_all.txt", kR));

    {
        std::ofstream out(path);
        out << "2 3 -10 10 -20 20\n1 2 3\n4 5\n";   // one value short
    }
    REQUIRE_THROWS(GriddedSurface(path, kR));

    {
        std::ofstream out(path);
        out << "2 3 10 -10 -20 20\n1 2 3\n4 5 6\n";  // latitude decreasing
    }
    REQUIRE_THROWS(GriddedSurface(path, kR));

    std::remove(path.c_str());
}

}  // namespace

int main() {
    TestHitsItsOwnGridPoints();
    TestTheFrameMatters();
    TestInterpolatesExactlyOnARamp();
    TestLongitudeWraps();
    TestExclusiveGridJoinsUp();
    TestARegionalGridOverTheDateLine();
    TestReadsAFile();
    TestRejectsBadFiles();
    return 0;
}
