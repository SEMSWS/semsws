// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Surface.cpp
 * @brief Smoothing the CRUST1.0 Moho onto the sphere
 */

#include "geo/Crust1Surface.hpp"

#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SEM {
namespace Geo {

namespace {

/// Cell centres sit half a degree in from the edges, as in Crust1Model.
double CellLatitude(int j) { return -89.5 + j; }
double CellLongitude(int i) { return -179.5 + i; }

/**
 * @brief Angle between two points on the sphere [rad], by the haversine form.
 *
 * The law of cosines is the shorter expression and it loses its precision
 * exactly where this kernel puts its weight: at a tenth of a degree the cosine
 * differs from one by 1.5e-6, so the distance comes back with three digits.
 */
double Separation(double lat0_deg, double lat1_deg, double dlon_deg) {
    const double dlat = (lat1_deg - lat0_deg) * kDegToRad;
    const double dlon = dlon_deg * kDegToRad;
    const double s_lat = std::sin(0.5 * dlat);
    const double s_lon = std::sin(0.5 * dlon);
    const double a = s_lat * s_lat +
                     std::cos(lat0_deg * kDegToRad) *
                         std::cos(lat1_deg * kDegToRad) * s_lon * s_lon;
    return 2.0 * std::asin(std::sqrt(std::min(1.0, a)));
}

/// Mean over the lattice weighted by the ground each cell covers.
double AreaWeightedMean(const std::vector<double>& values,
                        const std::vector<double>& cos_lat, int n_lat,
                        int n_lon) {
    double sum = 0.0;
    double weight = 0.0;
    for (int j = 0; j < n_lat; j++) {
        for (int i = 0; i < n_lon; i++) {
            sum += cos_lat[j] * values[static_cast<std::size_t>(j) * n_lon + i];
        }
        weight += cos_lat[j] * n_lon;
    }
    return sum / weight;
}

/// One cell's contribution to a target row: which row, how far east or west,
/// and with what weight. The separation between two cells depends on their
/// latitudes and on the longitude *difference* alone, so a table built once per
/// target row serves all 360 targets in it.
struct KernelEntry {
    int row;
    int lon_offset;
    double weight;
};

/// Where the Gaussian is cut off. Three sigma leaves 1.1% of the kernel
/// outside, which normalising folds back in, and it is what the topography
/// path already truncates at.
const double kReachInSigma = 3.0;

}  // namespace

Crust1MohoSurface::Crust1MohoSurface(std::shared_ptr<const Crust1Model> crust,
                                     double surface_radius, double sigma)
    : crust_(std::move(crust)), sigma_(sigma) {
    if (crust_ == nullptr) {
        throw std::invalid_argument("Crust1MohoSurface: no model");
    }
    if (!(sigma >= 0.0)) {
        throw std::invalid_argument(
            "Crust1MohoSurface: the filter width must not be negative");
    }

    const std::size_t cells =
        static_cast<std::size_t>(kNumLat) * kNumLon;

    std::vector<double> cos_lat(kNumLat);
    for (int j = 0; j < kNumLat; j++) {
        cos_lat[j] = std::cos(CellLatitude(j) * kDegToRad);
    }

    // Sampled at the cell centres, where CellAt's interpolation reduces to the
    // cell itself, so this is the published table and not a blend of it.
    std::vector<double> raw(cells, 0.0);
    for (int j = 0; j < kNumLat; j++) {
        for (int i = 0; i < kNumLon; i++) {
            raw[static_cast<std::size_t>(j) * kNumLon + i] =
                surface_radius +
                crust_->MohoElevation(CellLatitude(j), CellLongitude(i));
        }
    }

    // The kernel is a distance along the surface being smoothed, so it is
    // measured on the Moho's own sphere rather than on the free surface 21 km
    // above it. Worth 0.3% of the width, i.e. nothing -- but the mean is
    // wanted anyway and spending it here costs no more.
    const double kernel_radius =
        AreaWeightedMean(raw, cos_lat, kNumLat, kNumLon);

    if (sigma_ <= 0.0) {
        // No smoothing, and in particular no division by a zero width.
        radius_ = raw;
    } else {
        radius_.assign(cells, 0.0);

        const double reach_rad = kReachInSigma * sigma_ / kernel_radius;
        const double reach_deg = reach_rad * kRadToDeg;
        const int reach_rows =
            std::min(kNumLat, static_cast<int>(std::ceil(reach_deg)) + 1);

        std::vector<KernelEntry> kernel;
        for (int j = 0; j < kNumLat; j++) {
            const double lat0 = CellLatitude(j);

            // How far east and west the cap reaches: sin(dlon) = sin(reach) /
            // cos(lat), which is the longitude extent of a spherical cap and
            // has no solution once the cap swallows the pole. There every
            // longitude is inside it -- which is the whole point of smoothing
            // on the sphere, and what a kernel written in degrees can never do.
            int half = kNumLon / 2;
            if (cos_lat[j] > 0.0) {
                const double s = std::sin(reach_rad) / cos_lat[j];
                if (s < 1.0) {
                    half = std::min(half, static_cast<int>(std::ceil(
                                              std::asin(s) * kRadToDeg)) + 1);
                }
            }

            kernel.clear();
            const int row_lo = std::max(0, j - reach_rows);
            const int row_hi = std::min(kNumLat - 1, j + reach_rows);
            for (int row = row_lo; row <= row_hi; row++) {
                const double lat1 = CellLatitude(row);
                // One offset per column and no more: at half a turn the two
                // ends of the range are the same meridian, and near the pole
                // that meridian is a degree away and carries real weight.
                const int d_hi = 2 * half >= kNumLon ? half - 1 : half;
                for (int d = -half; d <= d_hi; d++) {
                    const double angle = Separation(lat0, lat1, d);
                    if (angle > reach_rad) { continue; }
                    const double distance = angle * kernel_radius;
                    const double w =
                        cos_lat[row] *
                        std::exp(-0.5 * (distance / sigma_) * (distance / sigma_));
                    KernelEntry e;
                    e.row = row;
                    e.lon_offset = d;
                    e.weight = w;
                    kernel.push_back(e);
                }
            }

            for (int i = 0; i < kNumLon; i++) {
                double sum = 0.0;
                double weight = 0.0;
                for (std::size_t k = 0; k < kernel.size(); k++) {
                    const KernelEntry& e = kernel[k];
                    int col = (i + e.lon_offset) % kNumLon;
                    if (col < 0) { col += kNumLon; }
                    sum += e.weight *
                           raw[static_cast<std::size_t>(e.row) * kNumLon + col];
                    weight += e.weight;
                }
                radius_[static_cast<std::size_t>(j) * kNumLon + i] =
                    sum / weight;
            }
        }
    }

    // Of the smoothed field, not of the table: the band boundary belongs at
    // the mean of the surface the nodes are actually moved onto. The two agree
    // to within metres, since a normalised average leaves a mean alone.
    nominal_ = AreaWeightedMean(radius_, cos_lat, kNumLat, kNumLon);
}

double Crust1MohoSurface::RadiusAt(Latitude lat, double lon_deg) const {
    // CRUST1.0 is indexed geographically, so that is the frame to ask for.
    return RadiusAtGeographic(lat.Geographic(), lon_deg);
}

double Crust1MohoSurface::RadiusAtGeographic(double lat_deg, double lon_deg) const {
    // The corners and the order of the sum are Crust1Model::CellAt's: a width
    // of zero has to give back the model itself, and "the same to within a
    // rounding" is a weaker statement than this file can afford to make about
    // its own no-op.
    const Crust1Model::Corners at = Crust1Model::CornersAt(lat_deg, lon_deg);
    double radius = 0.0;
    for (int c = 0; c < 4; c++) { radius += at.weight[c] * radius_[at.cell[c]]; }
    return radius;
}

void Crust1MohoSurface::RadiusRange(double& lowest, double& highest) const {
    lowest = radius_[0];
    highest = radius_[0];
    for (std::size_t k = 1; k < radius_.size(); k++) {
        lowest = std::min(lowest, radius_[k]);
        highest = std::max(highest, radius_[k]);
    }
}

}  // namespace Geo
}  // namespace SEM
