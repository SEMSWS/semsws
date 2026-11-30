// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Model.cpp
 * @brief Reading CRUST1.0 and looking it up
 */

#include "geo/Crust1Model.hpp"
#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SEM {
namespace Geo {

namespace {

[[noreturn]] void Bad(const std::string& path, const std::string& what) {
    throw std::runtime_error("Crust1Model: " + path + ": " + what);
}

/// Read one table: 64800 lines of nine numbers.
std::vector<double> ReadTable(const std::string& path, int cells) {
    std::ifstream in(path);
    if (!in) { Bad(path, "cannot open"); }

    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(cells) * kCrust1Entries);
    double v = 0.0;
    while (in >> v) { values.push_back(v); }

    const std::size_t want =
        static_cast<std::size_t>(cells) * kCrust1Entries;
    if (values.size() != want) {
        std::ostringstream oss;
        oss << "expected " << cells << " x " << kCrust1Entries << " = " << want
            << " values, found " << values.size();
        Bad(path, oss.str());
    }
    return values;
}

}  // namespace

Crust1Model::Crust1Model(const std::string& directory,
                         const Crust1ModelOptions& options)
    : directory_(directory) {
    const std::string base =
        directory.empty() || directory[directory.size() - 1] == '/'
            ? directory
            : directory + "/";

    const int cells = kNumLat * kNumLon;
    const std::vector<double> bnds = ReadTable(base + "crust1.bnds", cells);
    const std::vector<double> vp = ReadTable(base + "crust1.vp", cells);
    const std::vector<double> vs = ReadTable(base + "crust1.vs", cells);
    const std::vector<double> rho = ReadTable(base + "crust1.rho", cells);

    auto own = std::make_shared<std::vector<Crust1Cell>>(
        static_cast<std::size_t>(cells));
    for (int j = 0; j < kNumLat; j++) {
        // The files run north to south; store south to north so that the index
        // increases with latitude and interpolation reads naturally.
        const int row = kNumLat - 1 - j;
        for (int i = 0; i < kNumLon; i++) {
            const std::size_t src =
                (static_cast<std::size_t>(j) * kNumLon + i) * kCrust1Entries;
            Crust1Cell& c = (*own)[static_cast<std::size_t>(row) * kNumLon + i];
            for (int k = 0; k < kCrust1Entries; k++) {
                c.top[k] = bnds[src + k] * 1000.0;   // km -> m
                c.vp[k] = vp[src + k] * 1000.0;      // km/s -> m/s
                c.vs[k] = vs[src + k] * 1000.0;
                c.rho[k] = rho[src + k] * 1000.0;    // g/cm^3 -> kg/m^3
            }

            // Sediment too thin for any mesh to resolve is given the basement
            // it sits on. Done here, on the raw cell, because after
            // interpolation the thicknesses are blends and the question no
            // longer has an answer.
            const double sediment = c.top[kCrust1UpperSediment] -
                                    c.top[kCrust1UpperCrust];
            if (sediment < options.min_sediment_thickness) {
                for (int k = kCrust1UpperSediment; k <= kCrust1LowerSediment;
                     k++) {
                    c.vp[k] = c.vp[kCrust1UpperCrust];
                    c.vs[k] = c.vs[kCrust1UpperCrust];
                    c.rho[k] = c.rho[kCrust1UpperCrust];
                }
            }
        }
    }
    cells_ = own->data();
    keep_ = std::move(own);
}

Crust1Model::Crust1Model(const Crust1Cell* cells, std::shared_ptr<const void> keep,
                         std::string directory)
    : cells_(cells), keep_(std::move(keep)), directory_(std::move(directory)) {}

Crust1Model::Corners Crust1Model::CornersAt(double lat_deg, double lon_deg) {
    // Cell centres sit half a degree in from the edges: the southernmost row
    // is at -89.5 and the westernmost column at -179.5.
    const double fy = lat_deg + 89.5;
    const double fx = WrapLongitude(lon_deg) + 179.5;

    const int j = static_cast<int>(std::floor(fy));
    const int i = static_cast<int>(std::floor(fx));
    const double ty = std::min(1.0, std::max(0.0, fy - j));
    const double tx = fx - i;

    auto cell = [](int i_lat, int i_lon) {
        i_lat = std::min(std::max(i_lat, 0), kNumLat - 1);
        i_lon = ((i_lon % kNumLon) + kNumLon) % kNumLon;
        return static_cast<std::size_t>(i_lat) * kNumLon + i_lon;
    };
    return {{cell(j, i), cell(j, i + 1), cell(j + 1, i), cell(j + 1, i + 1)},
            {(1.0 - ty) * (1.0 - tx), (1.0 - ty) * tx, ty * (1.0 - tx), ty * tx}};
}

Crust1Cell Crust1Model::CellAt(double lat_deg, double lon_deg) const {
    const Corners at = CornersAt(lat_deg, lon_deg);
    const double* weight = at.weight;
    const Crust1Cell* corner[4];
    for (int c = 0; c < 4; c++) { corner[c] = &cells_[at.cell[c]]; }

    Crust1Cell out;
    for (int k = 0; k < kCrust1Entries; k++) {
        // Boundaries interpolate over all four corners: that is what lets a
        // layer thin smoothly to nothing across a cell instead of stepping.
        out.top[k] = 0.0;
        for (int c = 0; c < 4; c++) {
            out.top[k] += weight[c] * corner[c]->top[k];
        }

        // Properties interpolate only over the corners where the layer is
        // actually present. An absent layer is written as two equal boundaries
        // and its properties as literal zeros, and averaging those in would
        // report velocities that exist nowhere -- a cell of ocean without
        // sediment dragging its neighbours' sediment towards zero across the
        // degree between them.
        double sum = 0.0;
        double vp = 0.0, vs = 0.0, rho = 0.0;
        for (int c = 0; c < 4; c++) {
            const bool present = k == kCrust1Mantle
                                     ? true
                                     : corner[c]->top[k] > corner[c]->top[k + 1];
            if (!present || weight[c] == 0.0) { continue; }
            sum += weight[c];
            vp += weight[c] * corner[c]->vp[k];
            vs += weight[c] * corner[c]->vs[k];
            rho += weight[c] * corner[c]->rho[k];
        }
        if (sum > 0.0) {
            out.vp[k] = vp / sum;
            out.vs[k] = vs / sum;
            out.rho[k] = rho / sum;
        } else {
            // Nowhere near this point does the layer exist, so the
            // interpolated boundaries close it too and it is never sampled.
            out.vp[k] = 0.0;
            out.vs[k] = 0.0;
            out.rho[k] = 0.0;
        }
    }
    return out;
}

double Crust1Model::MohoElevation(double lat_deg, double lon_deg) const {
    return CellAt(lat_deg, lon_deg).top[kCrust1Mantle];
}

double Crust1Model::SolidSurfaceElevation(double lat_deg,
                                          double lon_deg) const {
    const Crust1Cell c = CellAt(lat_deg, lon_deg);
    // The top of the first layer that has any thickness, skipping water. On
    // land that is the ground; at sea it is the seafloor, which is where the
    // solid mesh stops and the ocean load takes over.
    for (int k = kCrust1Ice; k < kCrust1Mantle; k++) {
        if (c.top[k] > c.top[k + 1]) { return c.top[k]; }
    }
    return c.top[kCrust1Mantle];
}

Crust1Sample Crust1Model::At(double lat_deg, double lon_deg,
                             double elevation) const {
    const Crust1Cell c = CellAt(lat_deg, lon_deg);

    Crust1Sample s;
    if (elevation < c.top[kCrust1Mantle]) { return s; }   // below the Moho

    // Downward from the top. Water is skipped rather than returned: the solver
    // meshes no water, so a point that falls inside the column belongs to the
    // seafloor beneath it, not to the sea.
    for (int k = kCrust1Ice; k < kCrust1Mantle; k++) {
        const double top = c.top[k];
        const double bottom = c.top[k + 1];
        if (bottom >= top) { continue; }        // layer has no thickness
        // Both ends. Testing only the top returns the shallowest layer that
        // exists for every point beneath it, which fills the whole crust with
        // sediment and still looks like a working lookup.
        if (elevation > top || elevation < bottom) { continue; }
        s.vp = c.vp[k];
        s.vs = c.vs[k];
        s.rho = c.rho[k];
        s.layer = k;
        s.found = true;
        return s;
    }

    // Above every layer that exists: the caller asked about a point over the
    // solid surface. Report the topmost real layer rather than nothing, so
    // that relief the mesh carries but CRUST1.0 does not still gets a value.
    for (int k = kCrust1Ice; k < kCrust1Mantle; k++) {
        if (c.top[k] > c.top[k + 1]) {
            s.vp = c.vp[k];
            s.vs = c.vs[k];
            s.rho = c.rho[k];
            s.layer = k;
            s.found = true;
            return s;
        }
    }
    return s;
}

}  // namespace Geo
}  // namespace SEM
