// SPDX-License-Identifier: GPL-3.0-or-later
// geo_crust1_test — CRUST1.0 read back and checked against known geology.
//
// A reader that transposes latitude, mistakes kilometres for metres, or drops
// the sign of an elevation still returns numbers, and a wave still propagates
// through them. What it cannot do is put a 40 km Moho under Tibet and a 10 km
// one under the Pacific, so that is what is asserted rather than a checksum of
// the file.

#include "geo/Crust1Model.hpp"
#include "geo/DataPath.hpp"
#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "Require.hpp"
using namespace SEM;

namespace {

/// CRUST1.0 is fetched, not shipped (scripts/fetch_crust1.sh). SEM_CRUST1_DIR
/// names a copy outright; otherwise it is found the way the tools find it.
std::string Directory() {
    if (const char* env = std::getenv("SEM_CRUST1_DIR")) { return env; }
    return Geo::FindBundledData("crust1.0", "crust1.bnds");
}

/// The Moho is deep under mountains, shallow under oceans, and in between
/// under stable continent. Nothing else about the file matters if this fails.
void TestMohoDepthMatchesGeology(const Geo::Crust1Model& crust) {
    struct Place {
        const char* name;
        double lat, lon;
        double min_km, max_km;   ///< depth below sea level
    };
    // Ranges wide enough that CRUST1.0's own values sit comfortably inside,
    // narrow enough that a transposed or shifted grid falls outside.
    const Place places[] = {
        {"Tibet",              33.0,  90.0, 55.0, 80.0},
        {"central Pacific",     0.0, -150.0, 5.0, 17.0},
        {"Siberian craton",    65.0, 105.0, 35.0, 50.0},
        {"Atlantic abyss",    -20.0, -20.0,  5.0, 17.0},
        {"Andes",             -22.0, -67.0, 50.0, 75.0},
    };
    for (const Place& p : places) {
        const double depth_km =
            -crust.MohoElevation(p.lat, p.lon) / 1000.0;
        std::printf("  Moho under %-18s %6.1f km\n", p.name, depth_km);
        REQUIRE_BETWEEN(depth_km, p.min_km, p.max_km);
    }
}

/// Continental crust is thick and slow at the top; oceanic crust is thin and
/// sits under kilometres of water.
void TestPropertiesAreCrustal(const Geo::Crust1Model& crust) {
    // Just below the Siberian Moho is mantle in the file's ninth column, but
    // At() reports only the crust, so sample the lower crust instead.
    const double moho = crust.MohoElevation(65.0, 105.0);
    const Geo::Crust1Sample lower = crust.At(65.0, 105.0, moho + 1000.0);
    REQUIRE(lower.found);
    REQUIRE(lower.layer == Geo::kCrust1LowerCrust);
    REQUIRE_BETWEEN(lower.vp, 6500.0, 7800.0);
    REQUIRE_BETWEEN(lower.vs, 3500.0, 4400.0);
    REQUIRE_BETWEEN(lower.rho, 2800.0, 3200.0);

    // Below the Moho there is nothing to report; the caller falls back.
    const Geo::Crust1Sample under = crust.At(65.0, 105.0, moho - 1000.0);
    REQUIRE(!under.found);

    // Under the ocean the solid surface is the seafloor, kilometres down, not
    // sea level. Getting this wrong fills the water column with rock.
    const double seafloor = crust.SolidSurfaceElevation(0.0, -150.0);
    REQUIRE_BETWEEN(seafloor / 1000.0, -6.5, -3.0);

    // And a point in the water reads as the seafloor beneath it rather than
    // as sea, because the solver meshes no water. What comes back is marine
    // sediment -- soft, at 550 m/s in shear, but not water: water is the one
    // thing with no shear strength at all.
    const Geo::Crust1Sample wet = crust.At(0.0, -150.0, -1000.0);
    REQUIRE(wet.found);
    REQUIRE(wet.layer != Geo::kCrust1Water);
    REQUIRE(wet.vs > 0.0);
    REQUIRE(wet.rho > 1500.0);

    // Deeper down the same column the layers arrive in order, which is what
    // fails if the search stops at the first layer whose top is above the
    // point instead of bracketing it.
    REQUIRE(crust.At(0.0, -150.0, -5000.0).layer == Geo::kCrust1UpperCrust);
    REQUIRE(crust.At(0.0, -150.0, -6000.0).layer == Geo::kCrust1MiddleCrust);
    REQUIRE(crust.At(0.0, -150.0, -10000.0).layer == Geo::kCrust1LowerCrust);
}

/// Land is above sea level and the deep ocean is not, which is the cheapest
/// possible check that latitude and longitude have not been exchanged.
void TestSurfaceElevationMatchesGeography(const Geo::Crust1Model& crust) {
    REQUIRE(crust.SolidSurfaceElevation(33.0, 90.0) > 3000.0);      // Tibet
    REQUIRE(crust.SolidSurfaceElevation(23.0, 13.0) > 0.0);         // Sahara
    REQUIRE(crust.SolidSurfaceElevation(0.0, -150.0) < -3000.0);    // Pacific
    REQUIRE(crust.SolidSurfaceElevation(-80.0, 0.0) > 1000.0);      // Antarctica
}

/// Longitude wraps and the poles clamp, so a global mesh can ask anywhere.
void TestTheEdgesAreReachable(const Geo::Crust1Model& crust) {
    const double a = crust.MohoElevation(0.0, 179.9);
    const double b = crust.MohoElevation(0.0, -180.1);   // the same meridian
    REQUIRE(std::fabs(a - b) < 1.0);

    const double c = crust.MohoElevation(0.0, 200.0);
    const double d = crust.MohoElevation(0.0, -160.0);
    REQUIRE(std::fabs(c - d) < 1.0);

    // The tables stop at +/-89.5, so the poles themselves must clamp rather
    // than run off the end.
    REQUIRE(std::isfinite(crust.MohoElevation(90.0, 0.0)));
    REQUIRE(std::isfinite(crust.MohoElevation(-90.0, 0.0)));
}

/**
 * @brief Nothing anywhere is slower than a rock the mesh could resolve.
 *
 * Two separate ways to fail meet here. CRUST1.0 genuinely contains 60 m/s
 * unconsolidated marine sediment, in a third of all cells, under layers tens
 * of metres thick -- honest, and it set the time step for a whole run over
 * Japan at 65 m/s. And an absent layer is written as zeros, which a bilinear
 * interpolation will average in and report as a velocity that is in no table.
 * The minimum sediment thickness handles the first; interpolating only over
 * the corners where a layer exists handles the second. Neither shows up as
 * anything but a slow simulation.
 */
void TestInterpolationInventsNothingSlow(const Geo::Crust1Model& crust) {
    // A sweep over coastlines and shelf edges, where layers appear and vanish
    // between neighbouring cells and the zeros are there to be averaged in.
    double worst_vs = 1.0e30, worst_vp = 1.0e30, worst_rho = 1.0e30;
    double at_lat = 0.0, at_lon = 0.0, at_elev = 0.0;
    for (double lat = -60.0; lat <= 70.0; lat += 0.37) {
        for (double lon = -180.0; lon < 180.0; lon += 0.53) {
            const double top = crust.SolidSurfaceElevation(lat, lon);
            const double moho = crust.MohoElevation(lat, lon);
            for (int k = 1; k < 8; k++) {
                const double e = moho + (top - moho) * k / 8.0;
                const Geo::Crust1Sample s = crust.At(lat, lon, e);
                if (!s.found) { continue; }
                if (s.vs < worst_vs) {
                    worst_vs = s.vs;
                    at_lat = lat; at_lon = lon; at_elev = e;
                }
                worst_vp = std::min(worst_vp, s.vp);
                worst_rho = std::min(worst_rho, s.rho);
            }
        }
    }
    std::printf("  slowest interpolated  vp %.1f  vs %.1f  rho %.1f"
                "  (vs at %.2f, %.2f, %.0f m)\n",
                worst_vp, worst_vs, worst_rho, at_lat, at_lon, at_elev);

    // What is left is thick sediment, which is real and resolvable: the
    // slowest is the Gulf of Mexico at 1.9 / 0.44 km/s under kilometres of
    // it. Below that lies either an unresolvable veneer or an averaged-in
    // zero, and both are excluded.
    REQUIRE(worst_vp >= 1800.0);
    REQUIRE(worst_vs >= 400.0);
    REQUIRE(worst_rho >= 1400.0);
}

void TestRejectsAMissingDirectory() {
    bool threw = false;
    try {
        Geo::Crust1Model bad("/nonexistent/crust1.0");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
}

/**
 * @brief The dataset is indexed by geographic latitude, and a mesh gives
 *        geocentric.
 *
 * Every callers-side conversion in this codebase exists because of this, and
 * the crustal coefficient did not have one: it took the geocentric latitude of
 * a quadrature point straight to CellAt. The two differ by up to 0.1924 degrees
 * at latitude 45 -- 21.4 km on the ground, always displaced towards the equator
 * -- which is a whole cell of a one-degree model and about the width of a
 * continental margin.
 *
 * This checks the size of the offence rather than the fix, so it fails whether
 * the conversion is missing, inverted, or applied twice.
 */
void TestGeographicAndGeocentricAreFarApart(const Geo::Crust1Model& crust) {
    double worst = 0.0, worst_lat = 0.0, worst_lon = 0.0;
    for (double lat = -80.0; lat <= 80.0; lat += 5.0) {
        const double geocentric = Geo::GeographicToGeocentricLatitude(lat);
        for (double lon = -175.0; lon < 180.0; lon += 5.0) {
            const double correct = crust.MohoElevation(lat, lon);
            const double wrong = crust.MohoElevation(geocentric, lon);
            const double gap = std::fabs(correct - wrong);
            if (gap > worst) { worst = gap; worst_lat = lat; worst_lon = lon; }
        }
    }
    std::printf("reading the Moho at the geocentric latitude instead of the "
                "geographic one moves it by up to %.2f km, at %.0f N %.0f E\n",
                worst / 1000.0, worst_lat, worst_lon);

    // The largest separation is 0.1924 degrees at latitude 45; on a Moho that
    // steps by tens of kilometres across a margin, that has to show.
    REQUIRE(worst > 1000.0);

    // And the two conversions are inverses, so a round trip is a no-op -- the
    // way to get this wrong twice is to apply one of them in both directions.
    for (double lat = -85.0; lat <= 85.0; lat += 5.0) {
        const double round_trip = Geo::GeocentricToGeographicLatitude(
            Geo::GeographicToGeocentricLatitude(lat));
        REQUIRE(std::fabs(round_trip - lat) < 1.0e-9);
    }
}

}  // namespace

int main() {
    TestRejectsAMissingDirectory();

    const std::string dir = Directory();
    if (dir.empty()) {
        // CTest's skip code: without the data these tests assert nothing.
        std::printf("skipping the data tests: no CRUST1.0 -- run "
                    "scripts/fetch_crust1.sh\n");
        return 77;
    }

    const Geo::Crust1Model crust(dir);
    TestMohoDepthMatchesGeology(crust);
    TestPropertiesAreCrustal(crust);
    TestGeographicAndGeocentricAreFarApart(crust);
    TestSurfaceElevationMatchesGeography(crust);
    TestTheEdgesAreReachable(crust);
    TestInterpolationInventsNothingSlow(crust);
    std::printf("crust1 tests passed against %s\n", dir.c_str());
    return 0;
}
