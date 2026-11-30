// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/sphere/GmtGrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

void Fail(const std::string& what) {
    throw std::runtime_error("GmtGrid: " + what);
}

/// netCDF-classic is big-endian throughout, whatever the machine is.
uint32_t Swap32(uint32_t v) {
    return ((v & 0x000000ffu) << 24) | ((v & 0x0000ff00u) << 8) |
           ((v & 0x00ff0000u) >> 8) | ((v & 0xff000000u) >> 24);
}

uint64_t Swap64(uint64_t v) {
    return (static_cast<uint64_t>(Swap32(static_cast<uint32_t>(v))) << 32) |
           Swap32(static_cast<uint32_t>(v >> 32));
}

class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_) { Fail("cannot open " + path); }
    }

    uint32_t U32() {
        uint32_t v = 0;
        in_.read(reinterpret_cast<char*>(&v), 4);
        if (!in_) { Fail("file ends inside the header"); }
        return Swap32(v);
    }

    int32_t I32() { return static_cast<int32_t>(U32()); }

    double F64() {
        uint64_t v = 0;
        in_.read(reinterpret_cast<char*>(&v), 8);
        if (!in_) { Fail("file ends inside the header"); }
        v = Swap64(v);
        double d = 0.0;
        std::memcpy(&d, &v, 8);
        return d;
    }

    /// Names and values are padded to a multiple of four bytes.
    std::string Name() {
        const uint32_t n = U32();
        std::string s(n, '\0');
        in_.read(&s[0], n);
        Skip((4 - n % 4) % 4);
        return s;
    }

    void Skip(std::streamoff n) { in_.seekg(n, std::ios::cur); }
    void Seek(std::streamoff n) { in_.seekg(n, std::ios::beg); }
    std::streamoff Tell() { return in_.tellg(); }
    std::ifstream& Stream() { return in_; }

private:
    std::ifstream in_;
};

int TypeSize(uint32_t nc_type) {
    switch (nc_type) {
        case 1: return 1;   // byte
        case 2: return 1;   // char
        case 3: return 2;   // short
        case 4: return 4;   // int
        case 5: return 4;   // float
        case 6: return 8;   // double
        default: Fail("unknown nc_type"); return 0;
    }
}

/// Attributes are skipped rather than kept, except the ones worth reporting.
void ReadAttributes(Reader& r, std::string* title) {
    const uint32_t tag = r.U32();
    const uint32_t n = r.U32();
    if (tag == 0) { return; }              // NC_ABSENT; n is zero with it
    if (tag != 12) { Fail("expected an attribute list"); }
    for (uint32_t i = 0; i < n; i++) {
        const std::string name = r.Name();
        const uint32_t type = r.U32();
        const uint32_t count = r.U32();
        const std::streamoff bytes = TypeSize(type) * count;
        if (title != nullptr && type == 2 && (name == "title" || name == "long_name") &&
            title->empty()) {
            std::string s(count, '\0');
            r.Stream().read(&s[0], count);
            *title = s;
        } else {
            r.Skip(bytes);
        }
        r.Skip((4 - bytes % 4) % 4);
    }
}

struct Variable {
    std::string name;
    std::vector<int> dims;
    uint32_t type = 0;
    long long begin = 0;
    uint32_t size = 0;
};

double ReadCoordinate(const std::string& path, const Variable& v, int index) {
    std::ifstream in(path, std::ios::binary);
    const int w = TypeSize(v.type);
    in.seekg(v.begin + static_cast<std::streamoff>(index) * w, std::ios::beg);
    if (v.type == 6) {
        uint64_t raw = 0;
        in.read(reinterpret_cast<char*>(&raw), 8);
        raw = Swap64(raw);
        double d = 0.0;
        std::memcpy(&d, &raw, 8);
        return d;
    }
    if (v.type == 5) {
        uint32_t raw = 0;
        in.read(reinterpret_cast<char*>(&raw), 4);
        raw = Swap32(raw);
        float f = 0.0f;
        std::memcpy(&f, &raw, 4);
        return f;
    }
    Fail("coordinate variable is neither float nor double");
    return 0.0;
}

}  // namespace

const char* GridReductionName(GridReduction r) {
    switch (r) {
        case GridReduction::kPoint: return "point";
        case GridReduction::kArea: return "area";
        case GridReduction::kMax: return "max";
        case GridReduction::kMin: return "min";
        case GridReduction::kGaussian: return "gaussian";
    }
    return "?";
}

GmtGridInfo InspectGmtGrid(const std::string& path) {
    Reader r(path);
    char magic[4];
    r.Stream().read(magic, 4);
    if (std::memcmp(magic, "CDF", 3) != 0) {
        Fail(path + " is not netCDF-classic (no CDF magic)");
    }
    if (magic[3] != 1 && magic[3] != 2) {
        Fail("netCDF version " + std::to_string(int(magic[3])) + " is not supported");
    }
    r.U32();  // numrecs

    // Dimensions.
    std::vector<std::pair<std::string, int>> dims;
    {
        const uint32_t tag = r.U32();
        const uint32_t n = r.U32();
        if (tag == 10) {
            for (uint32_t i = 0; i < n; i++) {
                const std::string name = r.Name();
                dims.push_back({name, static_cast<int>(r.U32())});
            }
        } else if (tag != 0) {
            Fail("expected a dimension list");
        }
    }

    GmtGridInfo info;
    ReadAttributes(r, &info.title);

    // Variables.
    std::vector<Variable> vars;
    {
        const uint32_t tag = r.U32();
        const uint32_t n = r.U32();
        if (tag == 11) {
            for (uint32_t i = 0; i < n; i++) {
                Variable v;
                v.name = r.Name();
                const uint32_t rank = r.U32();
                for (uint32_t d = 0; d < rank; d++) {
                    v.dims.push_back(static_cast<int>(r.U32()));
                }
                ReadAttributes(r, nullptr);
                v.type = r.U32();
                v.size = r.U32();
                v.begin = static_cast<long long>(r.U32());
                vars.push_back(v);
            }
        } else if (tag != 0) {
            Fail("expected a variable list");
        }
    }

    // The elevation is the only rank-two variable; the coordinates are the
    // rank-one ones named for its dimensions.
    const Variable* z = nullptr;
    for (const Variable& v : vars) {
        if (v.dims.size() == 2) { z = &v; break; }
    }
    if (z == nullptr) { Fail("no two-dimensional array in " + path); }

    const int dy = z->dims[0];   // slowest
    const int dx = z->dims[1];
    info.n_lat = dims[dy].second;
    info.n_lon = dims[dx].second;
    info.z_offset = z->begin;
    info.z_bytes = TypeSize(z->type);
    info.z_is_float = (z->type == 5 || z->type == 6);
    info.source = path;

    const Variable* xv = nullptr;
    const Variable* yv = nullptr;
    for (const Variable& v : vars) {
        if (v.dims.size() != 1) { continue; }
        if (v.dims[0] == dx) { xv = &v; }
        if (v.dims[0] == dy) { yv = &v; }
    }
    if (xv == nullptr || yv == nullptr) {
        Fail("no coordinate arrays; the grid's extent cannot be established");
    }

    info.lon_min = ReadCoordinate(path, *xv, 0);
    info.lon_max = ReadCoordinate(path, *xv, info.n_lon - 1);
    info.lat_min = ReadCoordinate(path, *yv, 0);
    info.lat_max = ReadCoordinate(path, *yv, info.n_lat - 1);

    info.south_first = info.lat_max > info.lat_min;
    if (!info.south_first) { std::swap(info.lat_min, info.lat_max); }

    info.d_lon = (info.lon_max - info.lon_min) / (info.n_lon - 1);
    info.d_lat = (info.lat_max - info.lat_min) / (info.n_lat - 1);

    // Read off the bounds, not off the count: `d_lon` is `span / (n - 1)`, so
    // comparing the span against `(n - 1) * d_lon` compares the span with
    // itself and was true for every file ever passed in.
    info.grid_line_registered =
        SamplesSitOnTheBounds(info.lon_min, info.d_lon) &&
        SamplesSitOnTheBounds(info.lat_min, info.d_lat);

    return info;
}

namespace {

double SampleValue(const char* raw, const GmtGridInfo& info) {
    if (info.z_bytes == 4 && !info.z_is_float) {
        uint32_t v = 0;
        std::memcpy(&v, raw, 4);
        return static_cast<double>(static_cast<int32_t>(Swap32(v)));
    }
    if (info.z_bytes == 4) {
        uint32_t v = 0;
        std::memcpy(&v, raw, 4);
        v = Swap32(v);
        float f = 0.0f;
        std::memcpy(&f, &v, 4);
        return f;
    }
    if (info.z_bytes == 2) {
        uint16_t v = 0;
        std::memcpy(&v, raw, 2);
        v = static_cast<uint16_t>((v >> 8) | (v << 8));
        return static_cast<double>(static_cast<int16_t>(v));
    }
    uint64_t v = 0;
    std::memcpy(&v, raw, 8);
    v = Swap64(v);
    double d = 0.0;
    std::memcpy(&d, &v, 8);
    return d;
}

}  // namespace

GriddedSurface ReadGmtGrid(const std::string& path,
                           const GmtGridRequest& request,
                           GmtGridReport& report) {
    const GmtGridInfo info = InspectGmtGrid(path);
    report.info = info;
    report.reduction = request.reduction;

    const double lat_lo = std::max(request.lat_min, info.lat_min);
    const double lat_hi = std::min(request.lat_max, info.lat_max);
    // A grid round the whole globe has no edge in longitude, so a box is
    // served wherever it is written: a chunk over the date line asks for
    // 170..190 of a file that runs -180..180, and its eastern half is the
    // file's columns from -180 on, a turn further east. Clipping the box to
    // the file instead read only the western half, and every node past 180
    // took the value at the west edge. A box that closes round the globe is
    // the whole file, and a regional grid does have edges, and is clipped to
    // them as before.
    const bool global = info.lon_max - info.lon_min >= 360.0 - info.d_lon - 1.0e-6;
    const bool wrap = global && request.lon_max - request.lon_min < 360.0;
    const double lon_lo = wrap ? request.lon_min
                               : std::max(request.lon_min, info.lon_min);
    const double lon_hi = wrap ? request.lon_max
                               : std::min(request.lon_max, info.lon_max);
    if (lat_hi <= lat_lo || lon_hi <= lon_lo) {
        Fail("the requested box does not overlap the grid");
    }

    // Output cell. Never finer than the file: asking for that would invent
    // detail the data does not have.
    const double cell_lat =
        request.cell_deg > 0.0 ? std::max(request.cell_deg, info.d_lat) : info.d_lat;
    const double cell_lon =
        request.cell_deg > 0.0 ? std::max(request.cell_deg, info.d_lon) : info.d_lon;

    const int out_lat = std::max(2, static_cast<int>(
        std::floor((lat_hi - lat_lo) / cell_lat)) + 1);
    const int out_lon = std::max(2, static_cast<int>(
        std::floor((lon_hi - lon_lo) / cell_lon)) + 1);
    const double d_lat_out = (lat_hi - lat_lo) / (out_lat - 1);
    const double d_lon_out = (lon_hi - lon_lo) / (out_lon - 1);

    std::vector<double> acc(static_cast<size_t>(out_lat) * out_lon, 0.0);
    std::vector<double> weight(acc.size(), 0.0);
    const bool reducing =
        (d_lat_out > info.d_lat * 1.5) || (d_lon_out > info.d_lon * 1.5);
    report.streamed = reducing;

    if (request.reduction == GridReduction::kMax) { std::fill(acc.begin(), acc.end(), -1e30); }
    if (request.reduction == GridReduction::kMin) { std::fill(acc.begin(), acc.end(), 1e30); }

    std::ifstream in(path, std::ios::binary);
    if (!in) { Fail("cannot reopen " + path); }

    // Rows of the file that touch the box, read whole and once, in order. That
    // is the access pattern the disk wants and it is what keeps the memory at
    // the output grid rather than the input.
    const int row_lo = std::max(0, static_cast<int>(
        std::floor((lat_lo - info.lat_min) / info.d_lat)));
    const int row_hi = std::min(info.n_lat - 1, static_cast<int>(
        std::ceil((lat_hi - info.lat_min) / info.d_lat)));

    std::vector<char> row(static_cast<size_t>(info.n_lon) * info.z_bytes);
    long long read_count = 0;
    double raw_lo = 1e30, raw_hi = -1e30;

    for (int r = row_lo; r <= row_hi; r++) {
        const double lat = info.lat_min + r * info.d_lat;
        const int file_row = info.south_first ? r : (info.n_lat - 1 - r);
        in.seekg(info.z_offset +
                     static_cast<std::streamoff>(file_row) * info.n_lon * info.z_bytes,
                 std::ios::beg);
        in.read(row.data(), static_cast<std::streamsize>(row.size()));
        if (!in) { Fail("file ends inside the elevation array"); }

        // A Gaussian reaches beyond its own cell, so the row is scattered
        // into every output row within three sigma of it.
        int i_lo = 0, i_hi = -1;
        if (request.reduction == GridReduction::kGaussian &&
            request.sigma_deg > 0.0) {
            const double reach = 3.0 * request.sigma_deg;
            i_lo = std::max(0, static_cast<int>(
                std::floor((lat - reach - lat_lo) / d_lat_out)));
            i_hi = std::min(out_lat - 1, static_cast<int>(
                std::ceil((lat + reach - lat_lo) / d_lat_out)));
        } else {
            i_lo = i_hi = static_cast<int>(std::lround((lat - lat_lo) / d_lat_out));
            if (i_lo < 0 || i_lo >= out_lat) { continue; }
        }
        for (int i = i_lo; i <= i_hi; i++) {

        const double out_lat_v = lat_lo + i * d_lat_out;
        // Each column where the file has it, and on a global grid a turn
        // either side of that too, where the box runs past the file's own
        // range. Inside that range the column is already there, so a grid
        // that writes both -180 and 180 is not counted twice.
        for (int c = 0; c < info.n_lon; c++) {
          for (const double turn : {0.0, 360.0, -360.0}) {
            if (turn != 0.0 && !wrap) { break; }
            const double lon = info.lon_min + c * info.d_lon + turn;
            if (turn != 0.0 && lon >= info.lon_min - 1.0e-9 &&
                lon <= info.lon_max + 1.0e-9) {
                continue;
            }
            if (lon < lon_lo || lon > lon_hi) { continue; }
            const double v = SampleValue(
                row.data() + static_cast<size_t>(c) * info.z_bytes, info);

            if (request.reduction == GridReduction::kGaussian &&
                request.sigma_deg > 0.0) {
                const double s_lat = request.sigma_deg;
                const double cos_lat =
                    std::max(0.05, std::cos(out_lat_v * M_PI / 180.0));
                const double s_lon = s_lat / cos_lat;
                const double reach = 3.0 * s_lon;
                const int j0 = std::max(0, static_cast<int>(
                    std::floor((lon - reach - lon_lo) / d_lon_out)));
                const int j1 = std::min(out_lon - 1, static_cast<int>(
                    std::ceil((lon + reach - lon_lo) / d_lon_out)));
                const double dla = (lat - out_lat_v) / s_lat;
                for (int j = j0; j <= j1; j++) {
                    const double dlo = (lon - (lon_lo + j * d_lon_out)) / s_lon;
                    const double wgt = std::exp(-0.5 * (dla * dla + dlo * dlo));
                    if (wgt < 1.0e-6) { continue; }
                    const size_t k = static_cast<size_t>(i) * out_lon + j;
                    acc[k] += wgt * v;
                    weight[k] += wgt;
                }
                // Once per file sample, not once per output row it reaches.
                // A Gaussian scatters one reading into every row within three
                // sigma, and counting it there would make `samples_read` a
                // multiple of the file and `samples_per_cell` -- documented as
                // "one or below means no reduction" -- read as heavy averaging
                // where there is none.
                if (i == i_lo) {
                    read_count++;
                    raw_lo = std::min(raw_lo, v);
                    raw_hi = std::max(raw_hi, v);
                }
                continue;
            }

            int j = static_cast<int>(std::lround((lon - lon_lo) / d_lon_out));
            if (j < 0 || j >= out_lon) { continue; }
            const size_t k = static_cast<size_t>(i) * out_lon + j;
            read_count++;
            raw_lo = std::min(raw_lo, v);
            raw_hi = std::max(raw_hi, v);
            switch (request.reduction) {
                case GridReduction::kArea:
                    acc[k] += v;
                    weight[k] += 1.0;
                    break;
                case GridReduction::kMax:
                    acc[k] = std::max(acc[k], v);
                    weight[k] = 1.0;
                    break;
                case GridReduction::kMin:
                    acc[k] = std::min(acc[k], v);
                    weight[k] = 1.0;
                    break;
                case GridReduction::kPoint:
                    acc[k] = v;
                    weight[k] = 1.0;
                    break;
                case GridReduction::kGaussian:
                    break;   // handled above
            }
          }
        }
        }
    }

    std::vector<double> values(acc.size(), 0.0);
    report.raw_min = raw_lo * request.scale;
    report.raw_max = raw_hi * request.scale;

    double lo = 1e30, hi = -1e30;
    for (size_t k = 0; k < acc.size(); k++) {
        double v = 0.0;
        if (weight[k] > 0.0) {
            v = (request.reduction == GridReduction::kArea ||
                 request.reduction == GridReduction::kGaussian)
                    ? acc[k] / weight[k]
                    : acc[k];
        }
        v *= request.scale;
        values[k] = v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }

    report.out_n_lat = out_lat;
    report.out_n_lon = out_lon;
    report.out_d_lat = d_lat_out;
    report.out_d_lon = d_lon_out;
    report.samples_read = read_count;
    report.samples_per_cell =
        acc.empty() ? 0.0 : static_cast<double>(read_count) / acc.size();
    report.relief_min = lo;
    report.relief_max = hi;

    return GriddedSurface(values, out_lat, out_lon, lat_lo, lat_hi, lon_lo, lon_hi,
                          request.nominal_radius);
}

double WidestNodeGap(int geometry_order) {
    const int order = std::max(1, geometry_order);
    const mfem::real_t* gll =
        mfem::poly1d.GetPoints(order, mfem::BasisType::GaussLobatto);
    double max_gap = 0.0;
    for (int i = 1; i <= order; i++) {
        max_gap = std::max(max_gap,
                           static_cast<double>(gll[i] - gll[i - 1]));
    }
    return max_gap > 0.0 ? max_gap : 1.0 / order;
}

double FilterSigmaForNodeSpacing(double node_spacing,
                                 double points_per_wavelength) {
    const double lambda = points_per_wavelength * node_spacing;
    return std::sqrt(std::log(1.0 / kFilterResidual)) /
           (M_PI * std::sqrt(2.0)) * lambda;
}

double TopographyFilterWidth(mfem::Mesh& mesh, double points_per_wavelength,
                             double surface_radius,
                             const Geo::EllipticityModel* ellipticity,
                             double* width_out, double* node_spacing_out) {
    if (mesh.GetNodes() == nullptr) { Fail("the mesh is not curved"); }
    const mfem::FiniteElementSpace& fes = *mesh.GetNodes()->FESpace();

    // The geometry order, which is what carries the surface. Not the order the
    // field is solved at.
    const int order = fes.GetMaxElementOrder();

    // The gap comes from the basis, so changing the geometry order changes the
    // filter with no constant edited anywhere.
    const double max_gap = WidestNodeGap(order);

    // The mean lateral width of the elements touching the surface.
    //
    // Mean rather than widest: taking the widest lets one outlier decide the
    // filter for a whole planet, and smooth away relief the rest of the mesh
    // could have carried. The gnomonic map stretches elements toward a cube
    // face's corners, so the widest is a genuine outlier here in a way it is
    // not on a box.
    //
    // Elements are found by their own radial extent rather than by a boundary
    // attribute, because an internal interface -- a seafloor, a Moho --
    // carries no boundary attribute at all.
    //
    // Read through the element transformation and not from GetVertex: this
    // mesh is curved, so the vertex array still holds the reference cube's own
    // corners -- (-1, -1, -1) and its siblings -- while the shape lives in the
    // Nodes. On a Cartesian box the two agree and the distinction never comes
    // up.
    const double eps = 1.0;   // a shell's corners land on it to round-off
    double width_sum = 0.0;
    int touching = 0;
    double seen_lo = 1.0e30, seen_hi = 0.0;

    for (int e = 0; e < mesh.GetNE(); e++) {
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        const mfem::IntegrationRule& corners =
            *mfem::Geometries.GetVertices(mesh.GetElementBaseGeometry(e));

        std::vector<Geo::Point3> at(corners.GetNPoints());
        double r_lo = 1.0e30, r_hi = 0.0;
        for (int c = 0; c < corners.GetNPoints(); c++) {
            mfem::Vector p(3);
            T->SetIntPoint(&corners.IntPoint(c));
            T->Transform(corners.IntPoint(c), p);
            Geo::Point3 point{p(0), p(1), p(2)};
            if (ellipticity != nullptr) { point = ellipticity->Remove(point); }
            at[c] = point;
            const double r = Geo::Norm(point);
            r_lo = std::min(r_lo, r);
            r_hi = std::max(r_hi, r);
        }
        seen_lo = std::min(seen_lo, r_lo);
        seen_hi = std::max(seen_hi, r_hi);

        if (std::fabs(r_lo - surface_radius) > eps &&
            std::fabs(r_hi - surface_radius) > eps) {
            continue;   // does not touch the surface
        }

        // Lateral width: the longest distance between two corners sharing a
        // radius, which on a hexahedron of a cubed sphere is a diagonal of its
        // outer face. A square's diagonal is sqrt(2) times its edge.
        double widest_pair = 0.0;
        for (std::size_t a = 0; a < at.size(); a++) {
            for (std::size_t b = a + 1; b < at.size(); b++) {
                if (std::fabs(Geo::Norm(at[a]) - Geo::Norm(at[b])) > eps) {
                    continue;   // not a lateral pair
                }
                const double dx = at[a].x - at[b].x;
                const double dy = at[a].y - at[b].y;
                const double dz = at[a].z - at[b].z;
                widest_pair = std::max(widest_pair,
                                       std::sqrt(dx*dx + dy*dy + dz*dz));
            }
        }
        width_sum += widest_pair / std::sqrt(2.0);
        touching++;
    }

    if (touching == 0) {
        std::ostringstream oss;
        oss << "no element touches the surface at " << surface_radius
            << " m; the mesh spans " << seen_lo << " .. " << seen_hi;
        Fail(oss.str());
    }
    const double width = width_sum / touching;
    if (width_out != nullptr) { *width_out = width; }

    // What the geometry's nodes are spaced at, and so the shortest thing they
    // can carry. One criterion: a degree-p patch on elements of width W holds
    // the shape at nodes W * max_gap apart, and everything shorter goes.
    const double spacing = max_gap * width;
    if (node_spacing_out != nullptr) { *node_spacing_out = spacing; }

    return FilterSigmaForNodeSpacing(spacing, points_per_wavelength);
}

std::string FormatGmtGridReport(const GmtGridReport& r) {
    std::ostringstream os;
    char buf[512];
    std::snprintf(buf, sizeof(buf), "Elevation grid %s\n", r.info.source.c_str());
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  file            %d x %d at %.6f deg, %s registered, %s\n",
                  r.info.n_lat, r.info.n_lon, r.info.d_lat,
                  r.info.grid_line_registered ? "grid-line" : "cell",
                  r.info.z_is_float ? "float" : "integer");
    os << buf;
    std::snprintf(buf, sizeof(buf), "  box             %.3f..%.3f N, %.3f..%.3f E\n",
                  r.info.lat_min, r.info.lat_max, r.info.lon_min, r.info.lon_max);
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  used            %d x %d at %.6f x %.6f deg\n",
                  r.out_n_lat, r.out_n_lon, r.out_d_lat, r.out_d_lon);
    os << buf;
    std::snprintf(buf, sizeof(buf),
                  "  reduction       %s, %.1f samples per cell%s\n",
                  GridReductionName(r.reduction), r.samples_per_cell,
                  r.samples_per_cell <= 1.5 ? "  (data and mesh are the same scale)"
                                            : "");
    os << buf;
    std::snprintf(buf, sizeof(buf), "  relief          %.1f to %.1f m\n",
                  r.relief_min, r.relief_max);
    os << buf;
    {
        // What the filter took out. The tool reported only what survived, so a
        // width that flattened a range read exactly like one with nothing to
        // flatten.
        const double raw = r.raw_max - r.raw_min;
        const double kept = r.relief_max - r.relief_min;
        std::snprintf(buf, sizeof(buf),
                      "  before it       %.1f to %.1f m, so %.1f%% of the range "
                      "survived\n", r.raw_min, r.raw_max,
                      raw > 0.0 ? 100.0 * kept / raw : 100.0);
        os << buf;
    }
    std::snprintf(buf, sizeof(buf), "  samples read    %lld\n", r.samples_read);
    os << buf;
    return os.str();
}

}  // namespace mesher::sphere
