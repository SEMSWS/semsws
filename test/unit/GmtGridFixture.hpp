// SPDX-License-Identifier: GPL-3.0-or-later
// GmtGridFixture.hpp — a netCDF-classic grid, written by hand, for the tests
// that need a relief file.
//
// The mesher reads GMT grids without a netCDF library, so the tests write them
// without one too: a CDF-1 header, double coordinate arrays and a float z
// array, big-endian, as GmtGrid.cpp reads them.

#ifndef SEM_TEST_GMT_GRID_FIXTURE_HPP
#define SEM_TEST_GMT_GRID_FIXTURE_HPP

#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace sem_test {

/// A grid-line registered grid from lon_min to lon_max and lat_min to lat_max
/// every @a step degrees, z = elevation(lat, lon). True when written.
inline bool WriteGmtGrid(const std::string& path, double lat_min,
                         double lat_max, double lon_min, double lon_max,
                         double step,
                         const std::function<double(double, double)>& elevation) {
    const int n_lon = static_cast<int>((lon_max - lon_min) / step + 0.5) + 1;
    const int n_lat = static_cast<int>((lat_max - lat_min) / step + 0.5) + 1;
    std::string out;
    auto u32 = [&](uint32_t v) {
        for (int s = 24; s >= 0; s -= 8) { out.push_back(char((v >> s) & 0xff)); }
    };
    auto f64 = [&](double d) {
        uint64_t v = 0;
        std::memcpy(&v, &d, 8);
        u32(static_cast<uint32_t>(v >> 32));
        u32(static_cast<uint32_t>(v));
    };
    auto f32 = [&](float f) {
        uint32_t v = 0;
        std::memcpy(&v, &f, 4);
        u32(v);
    };
    auto name = [&](const std::string& s) {
        u32(static_cast<uint32_t>(s.size()));
        out += s;
        out.append((4 - s.size() % 4) % 4, '\0');
    };

    const uint32_t lon_bytes = 8u * n_lon, lat_bytes = 8u * n_lat;
    const uint32_t z_bytes = 4u * n_lon * n_lat;
    out = "CDF";
    out.push_back('\1');
    u32(0);                                   // numrecs
    u32(10); u32(2);                          // dimensions
    name("lon"); u32(static_cast<uint32_t>(n_lon));
    name("lat"); u32(static_cast<uint32_t>(n_lat));
    u32(0); u32(0);                           // no global attributes
    u32(11); u32(3);                          // variables
    // Each entry is name, rank, dims, no attributes, type, size, begin; the
    // begins are filled in once the header's length is known.
    std::vector<std::size_t> begin_at;
    auto variable = [&](const std::string& n, std::vector<uint32_t> dims,
                        uint32_t type, uint32_t size) {
        name(n);
        u32(static_cast<uint32_t>(dims.size()));
        for (uint32_t d : dims) { u32(d); }
        u32(0); u32(0);
        u32(type); u32(size);
        begin_at.push_back(out.size());
        u32(0);
    };
    variable("lon", {0}, 6, lon_bytes);
    variable("lat", {1}, 6, lat_bytes);
    variable("z", {1, 0}, 5, z_bytes);
    const uint32_t begins[3] = {static_cast<uint32_t>(out.size()),
                                static_cast<uint32_t>(out.size()) + lon_bytes,
                                static_cast<uint32_t>(out.size()) + lon_bytes +
                                    lat_bytes};
    for (int k = 0; k < 3; k++) {
        for (int b = 0; b < 4; b++) {
            out[begin_at[k] + b] = char((begins[k] >> (24 - 8 * b)) & 0xff);
        }
    }
    for (int i = 0; i < n_lon; i++) { f64(lon_min + i * step); }
    for (int j = 0; j < n_lat; j++) { f64(lat_min + j * step); }
    for (int j = 0; j < n_lat; j++) {
        for (int i = 0; i < n_lon; i++) {
            f32(static_cast<float>(elevation(lat_min + j * step, lon_min + i * step)));
        }
    }
    std::ofstream file(path, std::ios::binary);
    file.write(out.data(), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(file);
}

/// Elevation rising 100 m per degree east of the date line and falling west
/// of it, held at +-3000 m: on a chunk over 180 the two sides differ in sign,
/// and anything that reads one side for the other shows at once.
inline double DateLineRamp(double /*lat*/, double lon) {
    const double east = lon < 0.0 ? lon + 360.0 : lon;   // 0 .. 360
    const double v = 100.0 * (east - 180.0);
    return v < -3000.0 ? -3000.0 : (v > 3000.0 ? 3000.0 : v);
}

}  // namespace sem_test

#endif  // SEM_TEST_GMT_GRID_FIXTURE_HPP
