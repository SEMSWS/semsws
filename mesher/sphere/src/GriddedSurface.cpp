// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GriddedSurface.cpp
 * @brief Reading a surface from a latitude/longitude grid
 */

#include "mesher/sphere/GriddedSurface.hpp"

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

void Bad(const std::string& path, const std::string& what) {
    throw std::runtime_error("GriddedSurface: " + path + ": " + what);
}

/// Longitude brought into [lon_min, lon_min + 360).
double WrapLongitude(double lon, double lon_min) {
    double x = std::fmod(lon - lon_min, 360.0);
    if (x < 0.0) { x += 360.0; }
    return lon_min + x;
}

}  // namespace

GriddedSurface::GriddedSurface(const std::string& path, double nominal,
                               double scale)
    : nominal_(nominal), name_(path) {
    std::ifstream in(path);
    if (!in) { Bad(path, "cannot open"); }

    std::string line;
    bool have_header = false;
    while (std::getline(in, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') { continue; }
        std::istringstream header(line);
        if (!(header >> n_lat_ >> n_lon_ >> lat_min_ >> lat_max_ >> lon_min_
                     >> lon_max_)) {
            Bad(path, "the header must be "
                      "'n_lat n_lon lat_min lat_max lon_min lon_max'");
        }
        have_header = true;
        break;
    }
    if (!have_header) { Bad(path, "no header found"); }
    if (n_lat_ < 2 || n_lon_ < 2) {
        Bad(path, "the grid needs at least two points in each direction");
    }
    if (!(lat_max_ > lat_min_) || !(lon_max_ > lon_min_)) {
        Bad(path, "the ranges must increase");
    }

    values_.reserve(static_cast<std::size_t>(n_lat_) * n_lon_);
    double v = 0.0;
    while (in >> v) { values_.push_back(v * scale); }
    if (values_.size() != static_cast<std::size_t>(n_lat_) * n_lon_) {
        std::ostringstream oss;
        oss << "expected " << n_lat_ << " * " << n_lon_ << " = "
            << static_cast<long long>(n_lat_) * n_lon_ << " values, found "
            << values_.size();
        Bad(path, oss.str());
    }

    SetWrapping();
}

GriddedSurface::GriddedSurface(std::vector<double> values, int n_lat,
                               int n_lon, double lat_min, double lat_max,
                               double lon_min, double lon_max, double nominal)
    : values_(std::move(values)),
      n_lat_(n_lat),
      n_lon_(n_lon),
      lat_min_(lat_min),
      lat_max_(lat_max),
      lon_min_(lon_min),
      lon_max_(lon_max),
      nominal_(nominal),
      name_("grid") {
    if (values_.size() != static_cast<std::size_t>(n_lat_) * n_lon_) {
        throw std::runtime_error("GriddedSurface: value count does not match "
                                 "the grid size");
    }
    SetWrapping();
}

/**
 * @brief Decide how the grid closes around the globe, if it does.
 *
 * Two things that look the same and are not. A grid covering the whole globe
 * always wraps in *longitude*, so a query at 190 degrees means 170 west. But
 * whether the column after the last is the first one again depends on how the
 * grid was written: with both -180 and 180 present the last column already
 * repeats the first, and wrapping the index there interpolates across a cell
 * that has no width, putting every value one cell out. Only a grid that stops
 * short of its own start wraps by index.
 */
void GriddedSurface::SetWrapping() {
    const double span = lon_max_ - lon_min_;
    const double step = span / (n_lon_ - 1);
    wraps_ = span > 360.0 - step - 1.0e-6;
    // Inclusive of both ends: the last column is the first one again.
    index_wraps_ = wraps_ && std::fabs(span - 360.0) > 1.0e-6;
}

double GriddedSurface::Sample(int i_lat, int i_lon) const {
    i_lat = std::min(std::max(i_lat, 0), n_lat_ - 1);
    if (index_wraps_) {
        i_lon = ((i_lon % n_lon_) + n_lon_) % n_lon_;
    } else {
        i_lon = std::min(std::max(i_lon, 0), n_lon_ - 1);
    }
    return values_[static_cast<std::size_t>(i_lat) * n_lon_ + i_lon];
}

double GriddedSurface::RadiusAt(Latitude lat, double lon_deg) const {
    // Every file drawn on a map is indexed geographically.
    const double lat_deg = lat.Geographic();
    // A regional grid is not periodic, but longitude still is: a grid written
    // 170..190 over the date line is asked about -175 by a node that is at
    // 185, so the query is taken a turn round to the side of the grid it is
    // nearest. A query already within half a turn of the grid's middle is
    // left exactly as it came.
    double lon = lon_deg;
    if (wraps_) {
        lon = WrapLongitude(lon_deg, lon_min_);
    } else {
        const double middle = 0.5 * (lon_min_ + lon_max_);
        if (lon < middle - 180.0) { lon += 360.0; }
        else if (lon >= middle + 180.0) { lon -= 360.0; }
    }

    const double fy = (lat_deg - lat_min_) / (lat_max_ - lat_min_) *
                      (n_lat_ - 1);
    // Divide by the cell width rather than scaling by the stated range. The
    // range runs to the *last column*, not to the end of the grid, so on a
    // grid that does not repeat its first column the two differ by one cell --
    // and scaling by the range then puts the last column back at the first.
    const double step = (lon_max_ - lon_min_) / (n_lon_ - 1);
    const double fx = (lon - lon_min_) / step;

    const int j = static_cast<int>(std::floor(fy));
    const int i = static_cast<int>(std::floor(fx));
    const double ty = fy - j;
    const double tx = fx - i;

    const double v00 = Sample(j, i);
    const double v10 = Sample(j, i + 1);
    const double v01 = Sample(j + 1, i);
    const double v11 = Sample(j + 1, i + 1);

    const double offset = (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) +
                          ty * ((1.0 - tx) * v01 + tx * v11);
    return nominal_ + offset;
}

void GriddedSurface::OffsetRange(double& lowest, double& highest) const {
    lowest = 0.0;
    highest = 0.0;
    if (values_.empty()) { return; }
    lowest = *std::min_element(values_.begin(), values_.end());
    highest = *std::max_element(values_.begin(), values_.end());
}

}  // namespace mesher::sphere
