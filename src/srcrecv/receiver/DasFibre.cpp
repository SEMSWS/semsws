// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DasFibre.cpp
 * @brief DAS channel layout and the operator of a gauge (see DasFibre.hpp)
 */

#include "srcrecv/DasFibre.hpp"

#include "config/H5Util.hpp"
#include "config/H5Read.hpp"
#include "config/ObservationSchema.hpp"

#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>

namespace SEM {

const char* GaugeAnchorName(GaugeAnchor a) {
    return a == GaugeAnchor::Start ? "start" : "center";
}

GaugeAnchor ParseGaugeAnchor(const std::string& s) {
    if (s == "center") { return GaugeAnchor::Center; }
    if (s == "start") { return GaugeAnchor::Start; }
    MFEM_ABORT("gauge_anchor must be center or start, got '" << s << "'");
    return GaugeAnchor::Center;
}

std::string DasChannelName(const std::string& fibre, int index) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "_%04d", index + 1);
    return fibre + buf;
}

// =============================================================================
// Polyline
// =============================================================================

Polyline MakePolyline(const std::vector<double>& x, int dim) {
    MFEM_VERIFY(dim >= 1 && x.size() % dim == 0, "MakePolyline: " << x.size()
                << " coordinates are not points of dimension " << dim);
    Polyline p;
    p.dim = dim;
    const int n = static_cast<int>(x.size()) / dim;
    for (int i = 0; i < n; ++i) {
        const double* xi = &x[static_cast<size_t>(i) * dim];
        double len = 0.0;
        if (!p.s.empty()) {
            const double* prev = &p.x[p.x.size() - dim];
            for (int d = 0; d < dim; ++d) { len += (xi[d] - prev[d]) * (xi[d] - prev[d]); }
            len = std::sqrt(len);
            if (len == 0.0) { continue; }
        }
        p.x.insert(p.x.end(), xi, xi + dim);
        p.s.push_back(p.s.empty() ? 0.0 : p.s.back() + len);
    }
    return p;
}

int Polyline::PointAt(double t, double* out) const {
    const int n = Size();
    MFEM_VERIFY(n >= 2, "Polyline::PointAt: a line needs two distinct points");
    t = std::min(std::max(t, 0.0), Length());
    // The last segment whose start is at or before t, and never the vertex
    // past the end.
    int k = static_cast<int>(std::upper_bound(s.begin(), s.end(), t) - s.begin()) - 1;
    k = std::min(std::max(k, 0), n - 2);
    const double f = (t - s[k]) / (s[k + 1] - s[k]);
    for (int d = 0; d < dim; ++d) {
        const double a = x[static_cast<size_t>(k) * dim + d];
        const double b = x[static_cast<size_t>(k + 1) * dim + d];
        out[d] = a + f * (b - a);
    }
    return k;
}

void Polyline::Tangent(int k, double* out) const {
    const double len = s[k + 1] - s[k];
    for (int d = 0; d < dim; ++d) {
        out[d] = (x[static_cast<size_t>(k + 1) * dim + d]
                  - x[static_cast<size_t>(k) * dim + d]) / len;
    }
}

std::vector<double> Densify(const std::vector<double>& x, int dim, double step,
                            std::vector<double>* carried) {
    MFEM_VERIFY(step > 0.0, "Densify: the step must be positive, got " << step);
    const int n = static_cast<int>(x.size()) / dim;
    MFEM_VERIFY(!carried || static_cast<int>(carried->size()) == n,
                "Densify: one carried value per point");
    std::vector<double> out, out_carried;
    if (n == 0) { return out; }
    out.insert(out.end(), x.begin(), x.begin() + dim);
    if (carried) { out_carried.push_back((*carried)[0]); }
    for (int i = 1; i < n; ++i) {
        const double* a = &x[static_cast<size_t>(i - 1) * dim];
        const double* b = &x[static_cast<size_t>(i) * dim];
        double len = 0.0;
        for (int d = 0; d < dim; ++d) { len += (b[d] - a[d]) * (b[d] - a[d]); }
        len = std::sqrt(len);
        const int pieces = std::max(1, static_cast<int>(std::ceil(len / step)));
        for (int j = 1; j <= pieces; ++j) {
            const double f = static_cast<double>(j) / pieces;
            for (int d = 0; d < dim; ++d) {
                out.push_back(j == pieces ? b[d] : a[d] + f * (b[d] - a[d]));
            }
            if (carried) {
                const double ca = (*carried)[i - 1], cb = (*carried)[i];
                out_carried.push_back(j == pieces ? cb : ca + f * (cb - ca));
            }
        }
    }
    if (carried) { *carried = std::move(out_carried); }
    return out;
}

// =============================================================================
// The operator of one gauge
// =============================================================================

void GaugeOperator(const Polyline& line, double a, double b, DasChannel& ch) {
    const int dim = line.dim;
    MFEM_VERIFY(b > a, "GaugeOperator: empty gauge [" << a << ", " << b << "]");
    // The gauge's own polyline: its two ends and the vertices strictly inside.
    std::vector<double> pts(dim);
    const int ka = line.PointAt(a, pts.data());
    std::vector<double> end(dim);
    const int kb = line.PointAt(b, end.data());
    for (int k = ka + 1; k <= kb; ++k) {
        if (line.s[k] > a && line.s[k] < b) {
            pts.insert(pts.end(), &line.x[static_cast<size_t>(k) * dim],
                       &line.x[static_cast<size_t>(k + 1) * dim]);
        }
    }
    pts.insert(pts.end(), end.begin(), end.end());
    const Polyline gauge = MakePolyline(pts, dim);
    const int n = gauge.Size();
    MFEM_VERIFY(n >= 2, "GaugeOperator: the gauge [" << a << ", " << b
                << "] has no length");

    // l is the gauge's own arc length: b - a up to rounding, and the one the
    // weights below sum to, so a uniform strain comes back exactly.
    const double l = gauge.Length();
    ch.gauge_length = l;
    // A vertex where the line does not turn has weight zero, and is left
    // out: a straight gauge is its two ends. Points of real_t coordinates on
    // one line turn by their rounding, a few real_t epsilons, which is no
    // turn; an end's weight is a whole unit vector over l.
    const double straight = 16.0 * std::numeric_limits<real_t>::epsilon();
    ch.points.clear();
    ch.weights.clear();
    std::vector<double> e_prev(dim, 0.0), e(dim, 0.0), w(dim);
    for (int m = 0; m < n; ++m) {
        if (m < n - 1) { gauge.Tangent(m, e.data()); }
        else { std::fill(e.begin(), e.end(), 0.0); }
        double turn = 0.0;
        for (int d = 0; d < dim; ++d) {
            w[d] = (e_prev[d] - e[d]) / l;
            turn += (e_prev[d] - e[d]) * (e_prev[d] - e[d]);
        }
        const bool zero = std::sqrt(turn) <= straight;
        e_prev = e;
        if (zero) { continue; }
        for (int d = 0; d < dim; ++d) {
            ch.points.push_back(static_cast<real_t>(gauge.x[static_cast<size_t>(m) * dim + d]));
            ch.weights.push_back(static_cast<real_t>(w[d]));
        }
    }
}

namespace {

/// The position at arc length s, and the fibre's direction over the gauge
/// [a, b]: the length-weighted mean of the unit tangents of its straight
/// pieces, which is (x(b) - x(a)) / |x(b) - x(a)| because the pieces' vectors
/// sum to the chord. It is the direction the channel averages its strain
/// along, so it agrees with the record; on a straight piece it is that piece's
/// tangent, and across a vertex the two sides by length. Interpolating between
/// neighbouring chords instead mixed in a segment beyond a corner a whole
/// chord length away, and extrapolated past the fibre's ends.
void Describe(const Polyline& line, double s, double a, double b, DasChannel& ch) {
    const int dim = line.dim;
    std::vector<double> p(dim), pa(dim), pb(dim), t(dim);
    line.PointAt(s, p.data());
    line.PointAt(a, pa.data());
    const int kb = line.PointAt(b, pb.data());
    double norm = 0.0;
    for (int d = 0; d < dim; ++d) {
        t[d] = pb[d] - pa[d];
        norm += t[d] * t[d];
    }
    norm = std::sqrt(norm);
    if (norm > 1e-12 * (b - a)) {
        for (int d = 0; d < dim; ++d) { t[d] /= norm; }
    } else {
        // A gauge that folds back on itself has no chord; the tangent at its
        // end is the one direction left to give.
        line.Tangent(kb, t.data());
    }
    ch.position.assign(p.begin(), p.end());
    ch.direction.assign(t.begin(), t.end());
    ch.arc_length = s;
}

/// The operator of the channel at arc length @a s whose gauge starts at
/// @a lo, of nominal length @a gl, under @a r (DasResponse): the mean, over
/// the shifts r gives whose channel position is on the line, of each shifted
/// channel's operator, its gauge cut to the line as a channel's is. Points
/// the shifts share are merged.
void ResponseOperator(const Polyline& line, double s, double lo, double gl,
                      const DasResponse& r, DasChannel& ch) {
    const int dim = line.dim;
    const double L = line.Length();
    const int na = std::max(1, r.average_points);
    MFEM_VERIFY(na == 1 || r.average_spacing > 0.0, "fibre '" << ch.fibre
                << "': a moving average over " << na << " channels needs their spacing");
    const int np = r.pulse_length > 0.0
        ? std::max(2, static_cast<int>(std::ceil(16.0 * r.pulse_length / gl))) : 1;
    const double tol = 1e-9 * gl;
    std::vector<double> pts, wts;
    double used = 0.0;
    DasChannel g;
    for (int j = 0; j < na; ++j) {
        const double c = (j - 0.5 * (na - 1)) * r.average_spacing;
        for (int q = 0; q < np; ++q) {
            const double t = np == 1 ? c
                : c + r.pulse_length * ((q + 0.5) / np - 0.5);
            if (s + t < -tol || s + t > L + tol) { continue; }
            const double a = std::max(lo + t, 0.0);
            const double b = std::min(lo + t + gl, L);
            if (b - a <= tol) { continue; }
            GaugeOperator(line, a, b, g);
            used += 1.0;
            for (int m = 0; m < g.NumPoints(dim); ++m) {
                const real_t* x = &g.points[static_cast<size_t>(m) * dim];
                size_t k = 0;
                for (; k < pts.size() / dim; ++k) {
                    double d2 = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        const double e = pts[k * dim + d] - x[d];
                        d2 += e * e;
                    }
                    if (d2 <= tol * tol) { break; }
                }
                if (k == pts.size() / dim) {
                    pts.insert(pts.end(), x, x + dim);
                    wts.insert(wts.end(), dim, 0.0);
                }
                for (int d = 0; d < dim; ++d) {
                    wts[k * dim + d] += g.weights[static_cast<size_t>(m) * dim + d];
                }
            }
        }
    }
    MFEM_VERIFY(used > 0.0, "fibre '" << ch.fibre << "': channel " << ch.name
                << " has no gauge left on the fibre");
    ch.points.assign(pts.begin(), pts.end());
    ch.weights.resize(wts.size());
    for (size_t i = 0; i < wts.size(); ++i) { ch.weights[i] = static_cast<real_t>(wts[i] / used); }
}

}  // namespace

std::vector<DasChannel> LayoutChannels(const Polyline& line, const std::string& fibre,
                                       double spacing, double gauge_length,
                                       GaugeAnchor anchor, const DasResponse& response) {
    MFEM_VERIFY(spacing > 0.0 && gauge_length > 0.0, "fibre '" << fibre
                << "': channel_spacing and gauge_length must be positive");
    MFEM_VERIFY(line.Size() >= 2, "fibre '" << fibre << "' has no length: its "
                "path needs two distinct points");
    const double L = line.Length();
    // Channels on the fibre, ends included, without losing the last one to
    // the rounding of L / spacing.
    const int n = static_cast<int>(std::floor(L / spacing * (1.0 + 1e-12))) + 1;
    std::vector<double> at(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) { at[c] = std::min(c * spacing, L); }
    return ChannelsAt(line, fibre, at, gauge_length, anchor, response);
}

std::vector<DasChannel> ChannelsAt(const Polyline& line, const std::string& fibre,
                                   const std::vector<double>& at, double gauge_length,
                                   GaugeAnchor anchor, const DasResponse& response) {
    MFEM_VERIFY(gauge_length > 0.0, "fibre '" << fibre << "': gauge_length must be"
                " positive");
    MFEM_VERIFY(line.Size() >= 2, "fibre '" << fibre << "' has no length: its "
                "channels need two distinct positions");
    const double L = line.Length();
    std::vector<DasChannel> out;
    for (const double s : at) {
        const double lo = anchor == GaugeAnchor::Center ? s - 0.5 * gauge_length : s;
        const double a = std::max(lo, 0.0);
        const double b = std::min(lo + gauge_length, L);
        if (b - a <= 1e-9 * gauge_length) { continue; }
        DasChannel ch;
        ch.fibre = fibre;
        ch.name = DasChannelName(fibre, static_cast<int>(out.size()));
        ch.anchor = anchor;
        ch.gauge_length_nominal = gauge_length;
        ch.gauge_offset = a - s;
        Describe(line, s, a, b, ch);
        GaugeOperator(line, a, b, ch);
        if (!response.Plain()) { ResponseOperator(line, s, lo, gauge_length, response, ch); }
        out.push_back(std::move(ch));
    }
    return out;
}

DasChannel StraightChannel(const std::string& fibre, int index,
                           const std::vector<double>& position,
                           const std::vector<double>& tangent,
                           double gauge_length, GaugeAnchor anchor) {
    const int dim = static_cast<int>(position.size());
    MFEM_VERIFY(static_cast<int>(tangent.size()) == dim && gauge_length > 0.0,
                "fibre '" << fibre << "': a channel needs a direction of its "
                "position's dimension and a positive gauge_length");
    double norm = 0.0;
    for (double t : tangent) { norm += t * t; }
    norm = std::sqrt(norm);
    MFEM_VERIFY(norm > 0.0, "fibre '" << fibre << "': channel " << index + 1
                << " has a zero direction");
    const double a = anchor == GaugeAnchor::Center ? -0.5 * gauge_length : 0.0;
    const double b = a + gauge_length;
    std::vector<double> x(2 * dim);
    for (int d = 0; d < dim; ++d) {
        x[d] = position[d] + a * tangent[d] / norm;
        x[dim + d] = position[d] + b * tangent[d] / norm;
    }
    const Polyline line = MakePolyline(x, dim);
    DasChannel ch;
    ch.fibre = fibre;
    ch.name = DasChannelName(fibre, index);
    ch.anchor = anchor;
    ch.gauge_length_nominal = gauge_length;
    ch.gauge_offset = a;
    ch.arc_length = 0.0;
    ch.position.assign(position.begin(), position.end());
    ch.direction.resize(dim);
    for (int d = 0; d < dim; ++d) { ch.direction[d] = static_cast<real_t>(tangent[d] / norm); }
    GaugeOperator(line, 0.0, line.Length(), ch);
    return ch;
}

// =============================================================================
// Reading the channels a run wrote
// =============================================================================

namespace {

bool HasAttr(hid_t loc, const char* name) { return H5Aexists(loc, name) > 0; }

std::vector<double> ReadDoubles(hid_t loc, const char* name, const std::string& where) {
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    MFEM_VERIFY(a.id >= 0, where << ": no attribute '" << name << "'");
    H5Id sp(H5Aget_space(a), H5Id::Space);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    std::vector<double> v(static_cast<size_t>(std::max<hssize_t>(n, 0)));
    MFEM_VERIFY(H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) >= 0,
                where << ": cannot read attribute '" << name << "'");
    return v;
}

std::string ReadText(hid_t loc, const char* name, const std::string& where) {
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    MFEM_VERIFY(a.id >= 0, where << ": no attribute '" << name << "'");
    H5Id t(H5Aget_type(a), H5Id::Type);
    if (H5Tis_variable_str(t) > 0) {
        char* s = nullptr;
        H5Id mem = H5StringType(a, where);
        MFEM_VERIFY(H5Aread(a, mem, &s) >= 0, where << ": cannot read '" << name << "'");
        std::string out = s ? s : "";
        H5free_memory(s);
        return out;
    }
    std::string out(H5Tget_size(t), '\0');
    MFEM_VERIFY(H5Aread(a, t, &out[0]) >= 0, where << ": cannot read '" << name << "'");
    out.erase(std::find(out.begin(), out.end(), '\0'), out.end());
    return out;
}

}  // namespace

std::vector<DasChannel> ReadDasChannels(const std::string& path, int dim,
                                        const std::string& fibre) {
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    MFEM_VERIFY(file.id >= 0, "fibre '" << fibre << "': cannot open " << path);
    MFEM_VERIFY(H5Read::HasAttr(file, ObservationSchema::kAttrFormatVersion)
                && H5Read::AttrText(file, ObservationSchema::kAttrFormatVersion).substr(0, 1)
                       == ObservationSchema::kFormatVersionMajor,
                "fibre '" << fibre << "': " << path << " is not an observation file ("
                << ObservationSchema::kFormatVersion << ")");
    // An observation file (a run's output): its channels, in fibre order,
    // renamed to this fibre's.
    std::vector<DasChannel> out;
    for (auto& [row, ch] : ReadObservationDas(file, dim)) {
        (void)row;
        ch.name = DasChannelName(fibre, static_cast<int>(out.size()));
        ch.fibre = fibre;
        out.push_back(std::move(ch));
    }
    MFEM_VERIFY(!out.empty(), "fibre '" << fibre << "': " << path << " holds no DAS channel");
    return out;
}

std::map<long long, DasChannel> ReadObservationDas(hid_t file, int dim) {
    namespace OS = ObservationSchema;
    using namespace H5Read;
    std::map<long long, DasChannel> out;
    if (!Has(file, OS::kGroupReceivers)) { return out; }
    H5Id rg(H5Gopen2(file, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
    if (!Has(rg, OS::kGroupDas)) { return out; }
    const auto names = Texts(rg, OS::kDatasetName);
    const auto chan = Longs(rg, OS::kDatasetChannel);
    const auto pos = Doubles(rg, OS::kDatasetPosition);
    H5Id dg(H5Gopen2(rg, OS::kGroupDas, H5P_DEFAULT), H5Id::Group);
    const auto row = Longs(dg, OS::kDatasetRow);
    const auto ptr = Longs(dg, OS::kDatasetGaugePtr);
    const auto pts = Doubles(dg, OS::kDatasetGaugePoints);
    const auto w = Doubles(dg, OS::kDatasetGaugeWeights);
    const auto dir = Doubles(dg, OS::kDatasetDirection);
    const auto arc = Doubles(dg, OS::kDatasetArcLength);
    const auto len = Doubles(dg, OS::kDatasetGaugeLength);
    const auto nominal = Doubles(dg, OS::kDatasetGaugeLengthNominal);
    const auto offset = Doubles(dg, OS::kDatasetGaugeOffset);
    MFEM_VERIFY(ptr.size() == row.size() + 1 && dir.size() == row.size() * dim
                && arc.size() == row.size() && pts.size() == w.size()
                && static_cast<long long>(pts.size()) == ptr.back() * dim,
                "observation file: /receivers/das has unequal columns");
    for (size_t m = 0; m < row.size(); m++) {
        const auto r = static_cast<size_t>(row[m]);
        DasChannel ch;
        ch.fibre = names[r];
        ch.name = names[r] + ":" + std::to_string(chan[r]);
        ch.position.assign(pos.begin() + static_cast<long>(r * dim),
                           pos.begin() + static_cast<long>((r + 1) * dim));
        ch.direction.assign(dir.begin() + static_cast<long>(m * dim),
                            dir.begin() + static_cast<long>((m + 1) * dim));
        ch.arc_length = arc[m];
        ch.gauge_length = len[m];
        ch.gauge_length_nominal = nominal[m];
        ch.gauge_offset = offset[m];
        ch.points.assign(pts.begin() + ptr[m] * dim, pts.begin() + ptr[m + 1] * dim);
        ch.weights.assign(w.begin() + ptr[m] * dim, w.begin() + ptr[m + 1] * dim);
        out.emplace(row[m], std::move(ch));
    }
    return out;
}

void BroadcastDasChannels(std::vector<std::shared_ptr<const DasChannel>>& channels,
                          int dim, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int n = static_cast<int>(channels.size());
    MPI_Bcast(&n, 1, MPI_INT, 0, comm);
    if (rank != 0) { channels.assign(static_cast<size_t>(n), nullptr); }
    // Per entry: whether it is a channel, its point count, its anchor and the
    // lengths of its two names; then the numbers and the names, packed.
    constexpr int kInts = 5;
    std::vector<int> ints(static_cast<size_t>(n) * kInts, 0);
    std::vector<double> reals;
    std::string text;
    if (rank == 0) {
        for (int i = 0; i < n; ++i) {
            const DasChannel* ch = channels[i].get();
            if (!ch) { continue; }
            int* v = &ints[static_cast<size_t>(i) * kInts];
            v[0] = 1;
            v[1] = ch->NumPoints(dim);
            v[2] = static_cast<int>(ch->anchor);
            v[3] = static_cast<int>(ch->name.size());
            v[4] = static_cast<int>(ch->fibre.size());
            reals.insert(reals.end(), ch->position.begin(), ch->position.end());
            reals.insert(reals.end(), ch->direction.begin(), ch->direction.end());
            reals.insert(reals.end(), ch->points.begin(), ch->points.end());
            reals.insert(reals.end(), ch->weights.begin(), ch->weights.end());
            reals.insert(reals.end(), {ch->arc_length, ch->gauge_length_nominal,
                                       ch->gauge_length, ch->gauge_offset});
            text += ch->name + ch->fibre;
        }
    }
    if (n == 0) { return; }
    MPI_Bcast(ints.data(), n * kInts, MPI_INT, 0, comm);
    int sizes[2] = {static_cast<int>(reals.size()), static_cast<int>(text.size())};
    MPI_Bcast(sizes, 2, MPI_INT, 0, comm);
    reals.resize(static_cast<size_t>(sizes[0]));
    text.resize(static_cast<size_t>(sizes[1]));
    if (sizes[0] > 0) { MPI_Bcast(reals.data(), sizes[0], MPI_DOUBLE, 0, comm); }
    if (sizes[1] > 0) { MPI_Bcast(&text[0], sizes[1], MPI_CHAR, 0, comm); }
    if (rank == 0) { return; }
    size_t r = 0, t = 0;
    auto take = [&](size_t k) {
        std::vector<real_t> v(reals.begin() + r, reals.begin() + r + k);
        r += k;
        return v;
    };
    for (int i = 0; i < n; ++i) {
        const int* v = &ints[static_cast<size_t>(i) * kInts];
        if (v[0] == 0) { continue; }
        auto ch = std::make_shared<DasChannel>();
        const size_t np = static_cast<size_t>(v[1]) * dim;
        ch->anchor = static_cast<GaugeAnchor>(v[2]);
        ch->position = take(dim);
        ch->direction = take(dim);
        ch->points = take(np);
        ch->weights = take(np);
        ch->arc_length = reals[r++];
        ch->gauge_length_nominal = reals[r++];
        ch->gauge_length = reals[r++];
        ch->gauge_offset = reals[r++];
        ch->name = text.substr(t, static_cast<size_t>(v[3]));
        t += static_cast<size_t>(v[3]);
        ch->fibre = text.substr(t, static_cast<size_t>(v[4]));
        t += static_cast<size_t>(v[4]);
        channels[i] = std::move(ch);
    }
}

}  // namespace SEM
