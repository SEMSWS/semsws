// SPDX-License-Identifier: GPL-3.0-or-later
// geo_crust1_surface_test — the CRUST1.0 Moho as a surface a mesh can carry.
//
// The thing being tested is a filter, and a filter that does nothing still
// returns plausible Moho depths: every assertion here is about the difference
// between the smoothed surface and the table it came from, or between this
// smoothing and the one it must not be.
//
// The references it is checked against are deliberately the slow, obvious
// forms -- a convolution over all 64800 cells with no truncation and no grid
// -- so that agreeing with them says something about the windowing, the
// weighting and the interpolation that the class does instead.

#include "geo/Crust1Surface.hpp"
#include "geo/DataPath.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeoConstants.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

const int kNumLat = 180;
const int kNumLon = 360;

/// Sea level, the radius elevations are measured from.
const double kSurface = Geo::kEarthRadius;

double CellLatitude(int j) { return -89.5 + j; }
double CellLongitude(int i) { return -179.5 + i; }

/// CRUST1.0 is fetched, not shipped (scripts/fetch_crust1.sh). SEM_CRUST1_DIR
/// names a copy outright; otherwise it is found the way the tools find it.
std::string Directory() {
    if (const char* env = std::getenv("SEM_CRUST1_DIR")) { return env; }
    return Geo::FindBundledData("crust1.0", "crust1.bnds");
}

/// The published table, read once: the references below sweep it per point.
std::vector<double> Elevations(const Geo::Crust1Model& crust) {
    std::vector<double> raw(static_cast<std::size_t>(kNumLat) * kNumLon, 0.0);
    for (int j = 0; j < kNumLat; j++) {
        for (int i = 0; i < kNumLon; i++) {
            raw[static_cast<std::size_t>(j) * kNumLon + i] =
                crust.MohoElevation(CellLatitude(j), CellLongitude(i));
        }
    }
    return raw;
}

/// The sphere the widths are measured on: the mean Moho, 6349.6 km.
double KernelRadius(const std::vector<double>& raw) {
    double sum = 0.0, weight = 0.0;
    for (int j = 0; j < kNumLat; j++) {
        const double c = std::cos(CellLatitude(j) * Geo::kDegToRad);
        for (int i = 0; i < kNumLon; i++) {
            sum += c * raw[static_cast<std::size_t>(j) * kNumLon + i];
        }
        weight += c * kNumLon;
    }
    return kSurface + sum / weight;
}

double Separation(double lat0, double lon0, double lat1, double lon1) {
    const double a = std::sin(0.5 * (lat1 - lat0) * Geo::kDegToRad);
    const double b = std::sin(0.5 * (lon1 - lon0) * Geo::kDegToRad);
    const double h = a * a + std::cos(lat0 * Geo::kDegToRad) *
                                 std::cos(lat1 * Geo::kDegToRad) * b * b;
    return 2.0 * std::asin(std::sqrt(std::min(1.0, h)));
}

/// A Gaussian in great-circle distance, over every cell, area-weighted.
double SphericalReference(const std::vector<double>& raw, double radius,
                          double lat, double lon, double sigma) {
    double sum = 0.0, weight = 0.0;
    for (int j = 0; j < kNumLat; j++) {
        const double la = CellLatitude(j);
        const double area = std::cos(la * Geo::kDegToRad);
        for (int i = 0; i < kNumLon; i++) {
            const double d = Separation(lat, lon, la, CellLongitude(i)) * radius;
            const double w = area * std::exp(-0.5 * (d / sigma) * (d / sigma));
            sum += w * raw[static_cast<std::size_t>(j) * kNumLon + i];
            weight += w;
        }
    }
    return sum / weight;
}

/// The same width, laid out in the latitude/longitude plane instead. This is
/// the thing the class must not be.
double PlaneReference(const std::vector<double>& raw, double radius, double lat,
                      double lon, double sigma) {
    const double sigma_deg = sigma / (radius * Geo::kDegToRad);
    double sum = 0.0, weight = 0.0;
    for (int j = 0; j < kNumLat; j++) {
        const double dla = CellLatitude(j) - lat;
        for (int i = 0; i < kNumLon; i++) {
            const double dlo =
                std::fmod(CellLongitude(i) - lon + 540.0, 360.0) - 180.0;
            const double w = std::exp(-0.5 * (dla * dla + dlo * dlo) /
                                      (sigma_deg * sigma_deg));
            sum += w * raw[static_cast<std::size_t>(j) * kNumLon + i];
            weight += w;
        }
    }
    return sum / weight;
}

/**
 * @brief Largest change in the surface between two points one element apart.
 *
 * This is the number a conforming face has to swallow: the mesher moves the
 * two ends of an edge onto the surface, and whatever sits between them is
 * carried by one element. The traverse is the element edge at a lateral count
 * of @a lateral, east-west and north-south, over the whole globe.
 */
double LargestChangePerElement(const Geo::Crust1MohoSurface& surface,
                               int lateral) {
    const double step = 90.0 / lateral;
    double worst = 0.0;
    for (double lat = -89.0; lat <= 89.0; lat += step) {
        // Element edges follow the ground, not the meridian, so the east-west
        // traverse has to open out towards the poles to stay the same length.
        const double d_lon =
            step / std::max(0.05, std::cos(lat * Geo::kDegToRad));
        for (double lon = -180.0; lon < 180.0; lon += d_lon) {
            const double here = surface.RadiusAtGeographic(lat, lon);
            worst = std::max(worst,
                             std::fabs(here - surface.RadiusAtGeographic(lat, lon + d_lon)));
            worst = std::max(worst,
                             std::fabs(here - surface.RadiusAtGeographic(lat + step, lon)));
        }
    }
    return worst;
}

/**
 * @brief The nominal radius is the mean of the surface, weighted by ground.
 *
 * A one-degree cell at 89.5 N covers a hundredth of the ground one at the
 * equator does, and the thick polar crust is what is over-counted by ignoring
 * that. The two means are 1.48 km apart, which is where the radial layering
 * would lay the band boundary wrongly.
 */
void TestNominalIsTheAreaWeightedMean(
    const std::shared_ptr<const Geo::Crust1Model>& crust,
    const std::vector<double>& raw) {
    double plain = 0.0;
    double area = 0.0, area_weight = 0.0;
    for (int j = 0; j < kNumLat; j++) {
        const double c = std::cos(CellLatitude(j) * Geo::kDegToRad);
        for (int i = 0; i < kNumLon; i++) {
            const double e = raw[static_cast<std::size_t>(j) * kNumLon + i];
            plain += e;
            area += c * e;
            area_weight += c;
        }
    }
    plain /= static_cast<double>(kNumLat) * kNumLon;
    area /= area_weight;

    const Geo::Crust1MohoSurface unsmoothed(crust, kSurface, 0.0);
    std::printf("  mean Moho depth: plain %.3f km, area-weighted %.3f km"
                "  (nominal %.1f m)\n",
                -plain / 1000.0, -area / 1000.0, unsmoothed.NominalRadius());

    REQUIRE(std::fabs(unsmoothed.NominalRadius() - (kSurface + area)) < 1.0);
    // And is not the mean it would be if the cells were counted equally.
    REQUIRE(std::fabs(unsmoothed.NominalRadius() - (kSurface + plain)) > 1000.0);
    REQUIRE_BETWEEN((area - plain) / 1000.0, 1.3, 1.7);

    // Smoothing is an average and leaves an average alone, so the band
    // boundary does not move when the filter width does.
    const Geo::Crust1MohoSurface smoothed(crust, kSurface, 150000.0);
    std::printf("  nominal moves %.2f m between 0 and 150 km of smoothing\n",
                smoothed.NominalRadius() - unsmoothed.NominalRadius());
    REQUIRE(std::fabs(smoothed.NominalRadius() - unsmoothed.NominalRadius()) <
            5.0);
}

/**
 * @brief Smoothing flattens what one element has to carry, and more of it at a
 *        wider filter.
 *
 * The raw table steps by 28.80 km between two cells at the Peru-Chile margin.
 * A traverse sees less than the whole step -- `Crust1Model` interpolates over
 * the degree between the cell centres, so an element 0.70 degrees long crosses
 * 21.73 km of it -- and that is still an element face asked to fall by a fifth
 * of the crust's thickness across itself.
 */
void TestSmoothingFlattensTheSteps(
    const std::shared_ptr<const Geo::Crust1Model>& crust) {
    const Geo::Crust1MohoSurface raw(crust, kSurface, 0.0);
    const Geo::Crust1MohoSurface narrow(crust, kSurface, 100000.0);
    const Geo::Crust1MohoSurface wide(crust, kSurface, 200000.0);

    const double raw_step = LargestChangePerElement(raw, 128);
    const double narrow_step = LargestChangePerElement(narrow, 128);
    const double wide_step = LargestChangePerElement(wide, 128);
    std::printf("  largest change across one element (128 elements a side):"
                "  raw %.3f km  100 km %.3f km  200 km %.3f km\n",
                raw_step / 1000.0, narrow_step / 1000.0, wide_step / 1000.0);

    REQUIRE(raw_step > 20000.0);
    REQUIRE(narrow_step < 0.75 * raw_step);
    REQUIRE(wide_step < 0.75 * narrow_step);

    // Refining is not the answer, which is the reason this class exists at all.
    // Halving the element halves what one of them carries only once the data
    // has been filtered: unfiltered it buys a quarter, because the shortest
    // thing in the field is a cell edge and no mesh outruns it.
    const double fine_raw = LargestChangePerElement(raw, 256);
    const double fine_wide = LargestChangePerElement(wide, 256);
    std::printf("  and at 256 a side:                                     "
                "  raw %.3f km               %.3f km\n",
                fine_raw / 1000.0, fine_wide / 1000.0);
    REQUIRE(fine_raw > 0.6 * raw_step);
    REQUIRE(fine_wide < 0.6 * wide_step);
}

/// A width of zero is a no-op, not a narrow filter: it gives back CRUST1.0.
void TestZeroWidthIsTheModelItself(
    const std::shared_ptr<const Geo::Crust1Model>& crust) {
    const Geo::Crust1MohoSurface surface(crust, kSurface, 0.0);
    double worst = 0.0;
    for (double lat = -89.5; lat <= 89.5; lat += 1.7) {
        for (double lon = -180.0; lon < 180.0; lon += 3.3) {
            const double mine = surface.RadiusAtGeographic(lat, lon) - kSurface;
            worst = std::max(worst,
                             std::fabs(mine - crust->MohoElevation(lat, lon)));
        }
    }
    std::printf("  zero width against MohoElevation: worst %.2e m\n", worst);
    REQUIRE(worst < 1.0e-6);
}

/**
 * @brief The Gaussian is in kilometres along the ground, not in degrees.
 *
 * Near the equator the two are the same thing and the class must agree with
 * either. Near the pole they are not: a degree of longitude is 970 m at
 * 89.5 N, so a kernel written in degrees narrows to nothing there and never
 * carries weight across the pole at all -- two points 111 km apart either side
 * of it are half the planet apart in longitude.
 *
 * That is what "the same great-circle separation is smoothed the same amount
 * everywhere" means operationally: one kernel, stated once in metres, matched
 * at both latitudes.
 */
void TestTheKernelIsSpherical(
    const std::shared_ptr<const Geo::Crust1Model>& crust,
    const std::vector<double>& raw) {
    const double sigma = 150000.0;
    const double radius = KernelRadius(raw);
    const Geo::Crust1MohoSurface surface(crust, kSurface, sigma);

    // Cell centres, where the interpolation is the identity, so what is left
    // is the kernel itself.
    struct Place {
        const char* name;
        double lat, lon;
        double plane_min;  ///< how far the plane kernel must be, [m]
    };
    const Place places[] = {
        {"89.5 N, 0.5 E",   89.5,   0.5, 500.0},
        {"89.5 N, 179.5 E", 89.5, 179.5, 400.0},
        {"88.5 N, 90.5 E",  88.5,  90.5, 500.0},
        {"0.5 N, 0.5 E",     0.5,   0.5,   0.0},
    };
    for (const Place& p : places) {
        const double mine = surface.RadiusAtGeographic(p.lat, p.lon) - kSurface;
        const double sphere = SphericalReference(raw, radius, p.lat, p.lon, sigma);
        const double plane = PlaneReference(raw, radius, p.lat, p.lon, sigma);
        std::printf("  %-15s  great circle %+8.1f m   lat/lon %+8.1f m\n",
                    p.name, mine - sphere, mine - plane);

        // The windowing, the area weighting and the grid together are worth
        // tens of metres against the plain convolution.
        REQUIRE(std::fabs(mine - sphere) < 150.0);
        REQUIRE(std::fabs(mine - plane) >= p.plane_min);
    }
    // At the equator the plane kernel is the spherical one, so agreeing with
    // it there is what says the *width* is right and not merely different.
    REQUIRE(std::fabs(surface.RadiusAtGeographic(0.5, 0.5) - kSurface -
                      PlaneReference(raw, radius, 0.5, 0.5, sigma)) < 50.0);

    // The consequence, and the reason it matters: every cell at 89.5 N lies
    // within 111 km of the pole, so a 150 km filter sees one place there and
    // the row comes out nearly flat. A kernel in degrees leaves it as rough as
    // it found it, and the elements over the pole get the roughness.
    double raw_lo = 1e30, raw_hi = -1e30;
    double mine_lo = 1e30, mine_hi = -1e30;
    double plane_lo = 1e30, plane_hi = -1e30;
    for (int i = 0; i < kNumLon; i += 5) {
        const double lon = CellLongitude(i);
        const double r = raw[static_cast<std::size_t>(kNumLat - 1) * kNumLon + i];
        const double m = surface.RadiusAtGeographic(89.5, lon) - kSurface;
        const double p = PlaneReference(raw, radius, 89.5, lon, sigma);
        raw_lo = std::min(raw_lo, r); raw_hi = std::max(raw_hi, r);
        mine_lo = std::min(mine_lo, m); mine_hi = std::max(mine_hi, m);
        plane_lo = std::min(plane_lo, p); plane_hi = std::max(plane_hi, p);
    }
    std::printf("  spread along 89.5 N:  raw %.3f km  great circle %.3f km"
                "  lat/lon %.3f km\n",
                (raw_hi - raw_lo) / 1000.0, (mine_hi - mine_lo) / 1000.0,
                (plane_hi - plane_lo) / 1000.0);
    REQUIRE(raw_hi - raw_lo > 2000.0);
    REQUIRE(mine_hi - mine_lo < 0.25 * (raw_hi - raw_lo));
    REQUIRE(plane_hi - plane_lo > 3.0 * (mine_hi - mine_lo));
}

/// Finite, in range, and continuous where the coordinates are not: a mesh asks
/// at the poles and either side of the date line like anywhere else.
void TestTheSurfaceIsFiniteEverywhere(
    const std::shared_ptr<const Geo::Crust1Model>& crust) {
    const Geo::Crust1MohoSurface surface(crust, kSurface, 150000.0);

    double lowest = 0.0, highest = 0.0;
    surface.RadiusRange(lowest, highest);
    std::printf("  Moho depth over the globe: %.2f to %.2f km\n",
                (kSurface - highest) / 1000.0, (kSurface - lowest) / 1000.0);
    REQUIRE_BETWEEN((kSurface - lowest) / 1000.0, 30.0, 90.0);
    REQUIRE_BETWEEN((kSurface - highest) / 1000.0, 3.0, 20.0);

    for (double lat = -90.0; lat <= 90.0; lat += 2.3) {
        for (double lon = -200.0; lon <= 200.0; lon += 3.1) {
            const double depth = (kSurface - surface.RadiusAtGeographic(lat, lon)) / 1000.0;
            REQUIRE(std::isfinite(depth));
            REQUIRE_BETWEEN(depth, 3.0, 90.0);
        }
    }

    // The poles are a single point, so both meridians through them have to
    // give the same answer to within what a degree of latitude carries.
    REQUIRE(std::isfinite(surface.RadiusAtGeographic(90.0, 0.0)));
    REQUIRE(std::isfinite(surface.RadiusAtGeographic(-90.0, 137.0)));
    std::printf("  north pole from 0 E and from 180 E: %.1f m apart\n",
                std::fabs(surface.RadiusAtGeographic(90.0, 0.0) -
                          surface.RadiusAtGeographic(90.0, 180.0)));
    REQUIRE(std::fabs(surface.RadiusAtGeographic(90.0, 0.0) -
                      surface.RadiusAtGeographic(90.0, 180.0)) < 200.0);

    // Longitude wraps: the date line is not a seam.
    REQUIRE(std::fabs(surface.RadiusAtGeographic(35.0, 179.999) -
                      surface.RadiusAtGeographic(35.0, -180.001)) < 1.0);
    REQUIRE(std::fabs(surface.RadiusAtGeographic(-12.0, 220.0) -
                      surface.RadiusAtGeographic(-12.0, -140.0)) < 1.0e-6);
}

void TestRejectsWhatItCannotUse(
    const std::shared_ptr<const Geo::Crust1Model>& crust) {
    bool threw = false;
    try {
        Geo::Crust1MohoSurface bad(nullptr, kSurface, 0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    threw = false;
    try {
        Geo::Crust1MohoSurface bad(crust, kSurface, -1000.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);
}

/**
 * @brief RadiusAt takes the direction the mesher has, not the one the data has.
 *
 * RadialSurface promises a geocentric direction and RadialSurfaceFit hands it
 * one, because a node of the mesh is a direction from the centre. CRUST1.0 is
 * published on geographic latitude. The conversion has to happen somewhere, and
 * the place it was missing next door -- Crust1Coefficient -- read the crust
 * from up to 21.4 km away.
 */
void TestTheGeocentricContract(std::shared_ptr<const Geo::Crust1Model> crust) {
    const Geo::Crust1MohoSurface surface(crust, kSurface, 100000.0);

    double worst = 0.0, worst_lat = 0.0;
    for (double lat = -80.0; lat <= 80.0; lat += 5.0) {
        const double geocentric = Geo::GeographicToGeocentricLatitude(lat);
        for (double lon = -170.0; lon < 180.0; lon += 10.0) {
            // The two ways of asking must agree once the frames are lined up.
            REQUIRE(std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(geocentric), lon) -
                              surface.RadiusAtGeographic(lat, lon)) < 1.0e-6);

            // And they must not agree when they are not: a surface that
            // ignored the conversion would pass the line above trivially.
            const double gap = std::fabs(surface.RadiusAt(Geo::Latitude::Geocentric(lat), lon) -
                                         surface.RadiusAtGeographic(lat, lon));
            if (gap > worst) { worst = gap; worst_lat = lat; }
        }
    }
    std::printf("geocentric against geographic: up to %.0f m at %.0f N\n",
                worst, worst_lat);
    REQUIRE(worst > 100.0);
}

}  // namespace

int main() {
    const std::string dir = Directory();
    if (dir.empty()) {
        // CTest's skip code: without the data these tests assert nothing.
        std::printf("skipping the surface tests: no CRUST1.0 -- run "
                    "scripts/fetch_crust1.sh\n");
        return 77;
    }

    const std::shared_ptr<const Geo::Crust1Model> crust =
        std::make_shared<const Geo::Crust1Model>(dir);
    const std::vector<double> raw = Elevations(*crust);

    TestRejectsWhatItCannotUse(crust);
    TestNominalIsTheAreaWeightedMean(crust, raw);
    TestZeroWidthIsTheModelItself(crust);
    TestSmoothingFlattensTheSteps(crust);
    TestTheKernelIsSpherical(crust, raw);
    TestTheSurfaceIsFiniteEverywhere(crust);
    TestTheGeocentricContract(crust);
    std::printf("crust1 surface tests passed against %s\n", dir.c_str());
    return 0;
}
