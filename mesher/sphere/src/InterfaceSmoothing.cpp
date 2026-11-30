// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceSmoothing.cpp
 * @brief Solving for the width an interface has to be smoothed to
 */

#include "mesher/sphere/InterfaceSmoothing.hpp"

#include "mesher/sphere/GmtGrid.hpp"

#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

/// Great-circle step in degrees of latitude for a separation on the sphere.
double AngularStep(double distance, double radius) {
    return distance / radius * Geo::kRadToDeg;
}

/**
 * @brief Walk the search box at the element spacing.
 *
 * The longitude step widens by 1/cos(lat) so the physical spacing stays the
 * element width. Sampling in degrees instead would oversample the poles by a
 * factor of sixty and let a step between two cells a kilometre apart set the
 * width for the whole planet -- which it did: measured that way, CRUST1.0's
 * worst Moho gradient reads 462 km per 100 km, all of it at 89.5 degrees.
 */
template <typename Visit>
void WalkBox(const InterfaceSmoothingOptions& o, double step_deg, Visit visit) {
    // The poles are in. They are where a grid-based interface is least
    // reliable, so leaving them out is the opposite of what the search is for;
    // the 1/cos widening below is what makes them cheap rather than a clamp,
    // and it is already floored so that cos cannot reach zero.
    const double lat_lo = std::max(-90.0, o.lat_min_deg);
    const double lat_hi = std::min(90.0, o.lat_max_deg);
    for (double lat = lat_lo; lat <= lat_hi; lat += step_deg) {
        const double shrink = std::max(std::cos(lat * Geo::kDegToRad), 1.0e-3);
        double lon_step = step_deg / shrink;
        if (lon_step > 180.0) { lon_step = 180.0; }
        for (double lon = o.lon_min_deg; lon < o.lon_max_deg; lon += lon_step) {
            visit(lat, lon, lon_step, std::cos(lat * Geo::kDegToRad));
        }
    }
}

/// Relief across one element, and where the worst of it is.
struct Followability {
    double worst_ratio = 0.0;    ///< relief over room; one is the limit
    double worst_relief = 0.0;
    double worst_room = 0.0;
    double worst_lat = 0.0, worst_lon = 0.0;
    double beyond_reach = 0.0;   ///< area fraction with ratio above one
};

Followability Measure(const InterfaceSampler& sample,
                      const ThicknessSampler& room, double element_width,
                      double sigma, const InterfaceSmoothingOptions& options) {
    const double step = AngularStep(element_width, options.radius);
    Followability f;
    double total = 0.0, bad = 0.0;
    WalkBox(options, step,
            [&](double lat, double lon, double lon_step, double weight) {
                const double here = sample(lat, lon, sigma);
                // Both directions: an interface can be steep across a margin
                // and flat along it, and the fit sees the steeper one.
                const double relief =
                    std::max(std::fabs(sample(lat + step, lon, sigma) - here),
                             std::fabs(sample(lat, lon + lon_step, sigma) - here));
                const double have = std::max(room(lat, lon), 1.0);
                const double ratio = relief / have;

                total += weight;
                if (ratio > 1.0) { bad += weight; }
                if (ratio > f.worst_ratio) {
                    f.worst_ratio = ratio;
                    f.worst_relief = relief;
                    f.worst_room = have;
                    f.worst_lat = lat;
                    f.worst_lon = lon;
                }
            });
    f.beyond_reach = total > 0.0 ? bad / total : 0.0;
    return f;
}

/// What the smoothing took out, against the raw interface.
void MeasureRemoved(const InterfaceSampler& sample, double element_width,
                    double sigma, const InterfaceSmoothingOptions& options,
                    InterfaceSmoothingReport& report) {
    const double step = AngularStep(element_width, options.radius);
    double sum = 0.0, weight_sum = 0.0;
    WalkBox(options, step, [&](double lat, double lon, double, double weight) {
        const double difference =
            std::fabs(sample(lat, lon, sigma) - sample(lat, lon, 0.0));
        sum += weight * difference * difference;
        weight_sum += weight;
        if (difference > report.removed_max) {
            report.removed_max = difference;
            report.removed_max_lat_deg = lat;
            report.removed_max_lon_deg = lon;
        }
    });
    report.removed_rms = weight_sum > 0.0 ? std::sqrt(sum / weight_sum) : 0.0;
}

}  // namespace

InterfaceSmoothingReport SolveInterfaceSmoothing(
    const InterfaceSampler& raw, const ThicknessSampler& room,
    double element_width, const InterfaceSmoothingOptions& options) {
    InterfaceSmoothingReport report;
    report.element_width = element_width;
    if (element_width <= 0.0) { return report; }

    // The floor: what the free surface's filter would have chosen for elements
    // this size. The room constraint can only ask for more, never less.
    const double floor_sigma =
        options.node_spacing > 0.0
            ? FilterSigmaForNodeSpacing(options.node_spacing,
                                        options.points_per_wavelength)
            : 0.0;

    // Bisect. The predicate is monotone in sigma -- smoothing can only reduce
    // the relief -- so the smallest width that works is the one to keep, and
    // fifteen halvings put it inside a kilometre of a megametre bracket.
    double lo = floor_sigma, hi = std::max(floor_sigma, options.max_sigma);
    const Followability at_most = Measure(raw, room, element_width, hi, options);
    if (at_most.worst_ratio > 1.0) {
        // Not followable at any width worth trying. Say where and by how much;
        // that is the number a caller decides on.
        report.sigma = hi;
        report.honoured = false;
        // The room is exactly what could not be met, whatever the floor said.
        report.room_decided = true;
        report.worst_relief = at_most.worst_relief;
        report.worst_room = at_most.worst_room;
        report.worst_lat_deg = at_most.worst_lat;
        report.worst_lon_deg = at_most.worst_lon;
        report.unfollowable_fraction = at_most.beyond_reach;
        const double k_capped = std::sqrt(std::log(1.0 / kFilterResidual)) /
                                (M_PI * std::sqrt(2.0));
        const double spacing_capped = options.node_spacing > 0.0
                                          ? options.node_spacing
                                          : element_width;
        report.nodes_per_wavelength =
            report.sigma / (k_capped * spacing_capped);
        MeasureRemoved(raw, element_width, hi, options, report);
        return report;
    }

    // At the floor already, when the elements have room to spare. Then the
    // interface is smoothed exactly as much as the free surface would be.
    const Followability at_floor =
        Measure(raw, room, element_width, floor_sigma, options);
    if (floor_sigma > 0.0 && at_floor.worst_ratio <= 1.0) {
        hi = floor_sigma;
    } else {
        for (int step = 0; step < 15; step++) {
            const double mid = 0.5 * (lo + hi);
            const Followability f =
                Measure(raw, room, element_width, mid, options);
            if (f.worst_ratio > 1.0) { lo = mid; } else { hi = mid; }
        }
    }

    const Followability final_state =
        Measure(raw, room, element_width, hi, options);
    report.sigma = hi;
    report.honoured = true;
    report.worst_relief = final_state.worst_relief;
    report.worst_room = final_state.worst_room;
    report.worst_lat_deg = final_state.worst_lat;
    report.worst_lon_deg = final_state.worst_lon;
    report.unfollowable_fraction = final_state.beyond_reach;
    report.room_decided = report.sigma > floor_sigma * (1.0 + 1.0e-9);

    // The same conversion the free surface is quoted in, inverted. There,
    // sigma = sqrt(ln(1/residual)) / (pi * sqrt(2)) * nodes * spacing.
    const double k = std::sqrt(std::log(1.0 / kFilterResidual)) /
                     (M_PI * std::sqrt(2.0));
    const double spacing = options.node_spacing > 0.0 ? options.node_spacing
                                                      : element_width;
    report.nodes_per_wavelength =
        k > 0.0 ? report.sigma / (k * spacing) : 0.0;

    MeasureRemoved(raw, element_width, report.sigma, options, report);
    return report;
}

}  // namespace mesher::sphere
