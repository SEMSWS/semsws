// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FibreLayout.cpp
 * @brief Laying DAS fibres on a mesh; see FibreLayout.hpp.
 */

#include "srcrecv/FibreLayout.hpp"

#include "srcrecv/DatumPlacement.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace SEM {

using mfem::Vector;

double FibreStep(mfem::ParMesh& mesh, MPI_Comm comm) {
    double h = std::numeric_limits<double>::max();
    for (int e = 0; e < mesh.GetNE(); e++) {
        h = std::min(h, static_cast<double>(mesh.GetElementSize(e)));
    }
    double h_all = h;
    MPI_Allreduce(&h, &h_all, 1, MPI_DOUBLE, MPI_MIN, comm);
    const mfem::GridFunction* nodes = mesh.GetNodes();
    const int order = nodes ? std::max(1, nodes->FESpace()->GetMaxElementOrder()) : 1;
    return h_all / order;
}

namespace {

/// One point of a fibre as drawn: where it is, what places it, and which given
/// point it is (-1 for a point drawn between two).
struct Drawn {
    Vector pos;
    real_t height = 0.0;
    const VerticalReference* datum = nullptr;
    int given = -1;
};

bool SameDatum(const VerticalReference& a, const VerticalReference& b) {
    return a.IsProjected() && b.IsProjected() && a.datum == b.datum && a.text == b.text;
}

Vector ToVector(const std::vector<real_t>& x, int dim) {
    Vector v(dim);
    for (int d = 0; d < dim; d++) { v(d) = x[static_cast<size_t>(d)]; }
    return v;
}

/// The distance from `p` to the segment [a, b].
double DistanceToSegment(const Vector& p, const Vector& a, const Vector& b) {
    double ab = 0.0, ap = 0.0;
    for (int d = 0; d < p.Size(); d++) {
        ab += (b(d) - a(d)) * (b(d) - a(d));
        ap += (p(d) - a(d)) * (b(d) - a(d));
    }
    const double t = ab > 0.0 ? std::clamp(ap / ab, 0.0, 1.0) : 0.0;
    double dist = 0.0;
    for (int d = 0; d < p.Size(); d++) {
        const double q = p(d) - (a(d) + t * (b(d) - a(d)));
        dist += q * q;
    }
    return std::sqrt(dist);
}

/// The point of the datum `datum` at height `height` over the horizontal
/// position of `pos`, unplaced: in a box the vertical coordinate is the
/// height itself until PlaceOnDatum replaces it.
Drawn Unplaced(const Vector& pos, real_t height, const VerticalReference* datum) {
    Drawn p;
    p.pos = pos;
    p.pos(pos.Size() - 1) = height;
    p.height = height;
    p.datum = datum;
    return p;
}

/**
 * @brief Halve every chord on a datum until it is no further from the datum's
 *        surface than a hundredth of its fibre's gauge.
 *
 * The test is the chord's midpoint in plan view, placed: its distance from the
 * chord is the chord's sagitta, chord^2 / (8 R) on a curve of radius R. The
 * channel's strain along a chord differs from the curve's by (chord / R)^2,
 * which this keeps about as small as the wavefield's own error. One collective
 * per round, every fibre's chords at once.
 */
void RefineOnDatum(const std::vector<FibreGeometry>& fibres, int dim,
                   std::vector<std::vector<Drawn>>& drawn, mfem::ParMesh& names_on,
                   std::map<std::string, std::unique_ptr<SurfaceProjector>>& projectors) {
    for (int round = 0; round < 40; round++) {
        // Each chord on a datum gets a midpoint to try.
        std::vector<std::vector<Drawn>> mid(drawn.size());
        std::vector<DatumRequest> requests;
        for (size_t f = 0; f < drawn.size(); f++) {
            const auto& line = drawn[f];
            mid[f].resize(line.size() > 0 ? line.size() - 1 : 0);
            for (size_t i = 0; i + 1 < line.size(); i++) {
                if (!SameDatum(*line[i].datum, *line[i + 1].datum)) { continue; }
                Vector c(dim);
                add(0.5, line[i].pos, 0.5, line[i + 1].pos, c);
                mid[f][i] = Unplaced(c, static_cast<real_t>(0.5 * (line[i].height
                                     + line[i + 1].height)), line[i].datum);
            }
        }
        for (size_t f = 0; f < drawn.size(); f++) {
            for (Drawn& m : mid[f]) {
                if (m.datum) {
                    requests.push_back({&m.pos, m.datum, "fibre '" + fibres[f].name + "'"});
                }
            }
        }
        if (requests.empty()) { return; }
        PlaceOnDatum(requests, names_on, projectors, Ray::LastAxis);
        bool split = false;
        for (size_t f = 0; f < drawn.size(); f++) {
            const double tol = fibres[f].gauge_length / 100.0;
            std::vector<Drawn> line;
            line.reserve(drawn[f].size());
            for (size_t i = 0; i < drawn[f].size(); i++) {
                line.push_back(drawn[f][i]);
                if (i + 1 == drawn[f].size() || !mid[f][i].datum) { continue; }
                if (DistanceToSegment(mid[f][i].pos, drawn[f][i].pos,
                                      drawn[f][i + 1].pos) > tol) {
                    line.push_back(mid[f][i]);
                    split = true;
                }
            }
            drawn[f] = std::move(line);
        }
        if (!split) { return; }
    }
    MFEM_ABORT("a fibre's chords did not come within a hundredth of its gauge of the "
               "surface after 40 halvings: the surface is not smooth there");
}

/**
 * @brief Move the points a channel samples that fall between two drawn points
 *        of a datum onto the datum, across the fibre.
 *
 * A chord between two placed points runs inside a crest and above a hollow,
 * by up to its sagitta (RefineOnDatum keeps that within a hundredth of the
 * gauge). A gauge's ends and a response's shifts land anywhere along a chord,
 * so above a hollow they would be in the air. Each such point -- and the
 * channel's position -- is moved along the normal to its chord in the chord's
 * vertical plane until it is at the height above the datum its chord's ends
 * are, interpolated. That direction is across the fibre, so the weight a point
 * carries, a combination of the chords' tangents, sees the move only at second
 * order. A few Newton steps on the height, each one collective over every
 * point.
 */
void OntoDatum(const std::vector<FibreGeometry>& fibres, int dim,
               const std::vector<std::vector<Drawn>>& drawn,
               std::vector<std::vector<DasChannel>>& channels, mfem::ParMesh& names_on,
               std::map<std::string, std::unique_ptr<SurfaceProjector>>& projectors) {
    struct Move {
        real_t* x;            ///< the point, dim coordinates
        Vector start, n;      ///< where it was, and the direction it moves along
        double t = 0.0;       ///< how far along n it is
        real_t height = 0.0;  ///< its chord's height above the datum
        const VerticalReference* datum = nullptr;
    };
    std::vector<Move> moves;
    for (size_t f = 0; f < fibres.size(); f++) {
        const auto& line = drawn[f];
        std::vector<double> arc(line.size(), 0.0);
        for (size_t i = 1; i < line.size(); i++) {
            arc[i] = arc[i - 1] + line[i].pos.DistanceTo(line[i - 1].pos);
        }
        const FibreGeometry& fib = fibres[f];
        const double reach = fib.gauge_length + fib.response.pulse_length
            + fib.response.average_points * fib.response.average_spacing + 1e-9;
        auto consider = [&](real_t* x, double s) {
            Vector p(dim);
            for (int d = 0; d < dim; d++) { p(d) = x[d]; }
            const size_t lo = static_cast<size_t>(std::max<std::ptrdiff_t>(0,
                std::lower_bound(arc.begin(), arc.end(), s - reach) - arc.begin() - 1));
            const size_t hi = std::min(line.size() - 1, static_cast<size_t>(
                std::upper_bound(arc.begin(), arc.end(), s + reach) - arc.begin()));
            size_t best = line.size();
            double best_dist = std::numeric_limits<double>::max();
            for (size_t i = lo; i < hi; i++) {
                const double dist = DistanceToSegment(p, line[i].pos, line[i + 1].pos);
                if (dist < best_dist) { best_dist = dist; best = i; }
            }
            if (best == line.size() || !SameDatum(*line[best].datum, *line[best + 1].datum)) {
                return;
            }
            const Vector& a = line[best].pos;
            const Vector& b = line[best + 1].pos;
            const double len = a.DistanceTo(b);
            const double u = (p.DistanceTo(a)) / len;
            // A drawn point is placed already.
            const double end = 1e-9 * std::max(1.0, len);
            if (p.DistanceTo(a) <= end || p.DistanceTo(b) <= end) { return; }
            Move m;
            m.x = x;
            m.start = p;
            m.n.SetSize(dim);
            // Up, less its part along the chord.
            double along = (b(dim - 1) - a(dim - 1)) / len;
            for (int d = 0; d < dim; d++) {
                m.n(d) = (d == dim - 1 ? 1.0 : 0.0) - along * (b(d) - a(d)) / len;
            }
            const double norm = m.n.Norml2();
            if (norm < 1e-6) { return; }
            m.n /= norm;
            m.height = static_cast<real_t>(line[best].height
                                           + u * (line[best + 1].height - line[best].height));
            m.datum = line[best].datum;
            moves.push_back(std::move(m));
        };
        for (DasChannel& ch : channels[f]) {
            for (int j = 0; j < ch.NumPoints(dim); j++) {
                consider(&ch.points[static_cast<size_t>(j) * dim], ch.arc_length);
            }
            consider(ch.position.data(), ch.arc_length);
        }
    }
    int any = moves.empty() ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, names_on.GetComm());
    if (!any) { return; }
    // Newton on g(t) = height of start + t n above the datum - its chord's
    // height; dg/dt is n's vertical part less the surface's slope along n,
    // taken as n's vertical part: the sagitta is small, so a few steps do.
    for (int iter = 0; iter < 4; iter++) {
        std::vector<Drawn> under(moves.size());
        std::vector<DatumRequest> requests;
        requests.reserve(moves.size());
        for (size_t k = 0; k < moves.size(); k++) {
            Vector q(moves[k].start);
            q.Add(moves[k].t, moves[k].n);
            under[k] = Unplaced(q, moves[k].height, moves[k].datum);
            requests.push_back({&under[k].pos, under[k].datum, "a DAS gauge point"});
        }
        PlaceOnDatum(requests, names_on, projectors, Ray::LastAxis);
        for (size_t k = 0; k < moves.size(); k++) {
            const double z = moves[k].start(dim - 1) + moves[k].t * moves[k].n(dim - 1);
            moves[k].t -= (z - under[k].pos(dim - 1)) / moves[k].n(dim - 1);
        }
    }
    for (Move& m : moves) {
        for (int d = 0; d < dim; d++) {
            m.x[d] = static_cast<real_t>(m.start(d) + m.t * m.n(d));
        }
    }
}

}  // namespace

std::vector<std::vector<DasChannel>> LayFibres(
    const std::vector<FibreGeometry>& fibres, int dim, double step,
    mfem::ParMesh& names_on,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& projectors, Ray ray) {
    static const VerticalReference kAbsolute{};
    // A placed point's offset from its datum, as the config parsed it.
    auto height_of = [](const Placed& p) { return p.height_above_boundary; };
    auto request = [&](Vector& pos, real_t& height, const VerticalReference& datum,
                       const std::string& what) {
        // In a box the vertical coordinate is the offset itself; the height
        // is stated apart only where it is a number of its own.
        const bool own = ray == Ray::Radial || height != pos(dim - 1);
        return DatumRequest{&pos, &datum, what, own ? &height : nullptr};
    };

    // The origins first: the points of a fibre that has one hang from it.
    std::vector<Vector> origins(fibres.size());
    std::vector<real_t> origin_heights(fibres.size(), 0.0);
    std::vector<DatumRequest> requests;
    for (size_t f = 0; f < fibres.size(); f++) {
        if (!fibres[f].has_origin) { continue; }
        origins[f] = ToVector(fibres[f].origin.location, dim);
        origin_heights[f] = height_of(fibres[f].origin);
        if (fibres[f].origin.relative_to.IsProjected()) {
            requests.push_back(request(origins[f], origin_heights[f],
                                       fibres[f].origin.relative_to,
                                       "fibre '" + fibres[f].name + "' origin"));
        }
    }
    PlaceOnDatum(requests, names_on, projectors, ray);

    // Every fibre drawn, and every point on a datum placed in one collective.
    std::vector<std::vector<Drawn>> drawn(fibres.size());
    for (size_t f = 0; f < fibres.size(); f++) {
        const FibreGeometry& fib = fibres[f];
        MFEM_VERIFY(fib.points.size() >= 2, "fibre '" << fib.name
                    << "' needs two or more points");
        std::vector<Drawn> given(fib.points.size());
        for (size_t i = 0; i < fib.points.size(); i++) {
            Drawn& g = given[i];
            g.pos = ToVector(fib.points[i].location, dim);
            g.given = static_cast<int>(i);
            if (fib.has_origin) {
                // An offset from the placed origin: an absolute point.
                MFEM_VERIFY(!fib.points[i].relative_to.IsProjected(), "fibre '" << fib.name
                            << "': with an origin, its points are offsets from it, and "
                            "point " << i + 1 << " names a datum");
                g.pos += origins[f];
                g.datum = &kAbsolute;
            } else {
                g.datum = &fib.points[i].relative_to;
                g.height = height_of(fib.points[i]);
                // Above the top of the mesh or of the solid a point is in the
                // air or the water: no strain there for a fibre to take. (A
                // named boundary can have material above it, so its heights
                // are left to the location.)
                const VerticalDatum top = g.datum->datum;
                MFEM_VERIFY(g.height <= 0.0 || (top != VerticalDatum::Surface
                            && top != VerticalDatum::Ground && top != VerticalDatum::Seafloor),
                            "fibre '" << fib.name << "': point " << i + 1 << " is "
                            << g.height << " m above its datum '" << g.datum->text << "', "
                            << (top == VerticalDatum::Seafloor ? "in the water"
                                : top == VerticalDatum::Ground ? "in the air or the water"
                                : "in the air")
                            << ". A fibre records the strain of the solid around it, "
                            "so it lies on or below its datum: give a height <= 0.");
            }
        }
        auto& out = drawn[f];
        for (size_t i = 0; i < given.size(); i++) {
            out.push_back(given[i]);
            if (i + 1 == given.size() || !SameDatum(*given[i].datum, *given[i + 1].datum)) {
                continue;
            }
            // Along the boundary: chords of FibreStep between the two, each
            // point placed at the height interpolated between theirs.
            const Drawn& a = given[i];
            const Drawn& b = given[i + 1];
            double len = 0.0;
            for (int d = 0; d < dim; d++) { len += (b.pos(d) - a.pos(d)) * (b.pos(d) - a.pos(d)); }
            const int pieces = std::max(1, static_cast<int>(std::ceil(std::sqrt(len) / step)));
            for (int j = 1; j < pieces; j++) {
                const double t = static_cast<double>(j) / pieces;
                Drawn p;
                p.pos.SetSize(dim);
                for (int d = 0; d < dim; d++) { p.pos(d) = a.pos(d) + t * (b.pos(d) - a.pos(d)); }
                p.height = static_cast<real_t>(a.height + t * (b.height - a.height));
                p.datum = a.datum;
                out.push_back(std::move(p));
            }
        }
    }
    requests.clear();
    for (size_t f = 0; f < fibres.size(); f++) {
        for (Drawn& p : drawn[f]) {
            if (p.datum->IsProjected()) {
                requests.push_back(request(p.pos, p.height, *p.datum,
                                           "fibre '" + fibres[f].name + "'"));
            }
        }
    }
    PlaceOnDatum(requests, names_on, projectors, ray);
    if (ray == Ray::LastAxis) { RefineOnDatum(fibres, dim, drawn, names_on, projectors); }

    // The channels along each placed curve.
    std::vector<std::vector<DasChannel>> out(fibres.size());
    for (size_t f = 0; f < fibres.size(); f++) {
        const FibreGeometry& fib = fibres[f];
        std::vector<double> x;
        std::vector<double> at;          // arc length of each given point
        double s = 0.0;
        for (size_t i = 0; i < drawn[f].size(); i++) {
            const Vector& p = drawn[f][i].pos;
            if (i > 0) {
                const Vector& q = drawn[f][i - 1].pos;
                double len = 0.0;
                for (int d = 0; d < dim; d++) { len += (p(d) - q(d)) * (p(d) - q(d)); }
                s += std::sqrt(len);
            }
            if (drawn[f][i].given >= 0) { at.push_back(s); }
            for (int d = 0; d < dim; d++) { x.push_back(p(d)); }
        }
        const Polyline line = MakePolyline(x, dim);
        MFEM_VERIFY(line.Size() >= 2, "fibre '" << fib.name << "' has no length once placed");
        const double L = line.Length();
        if (fib.channels_at_points) {
            // MakePolyline's arc lengths are these, up to rounding.
            for (double& a : at) { a = std::min(a, L); }
        } else {
            MFEM_VERIFY(fib.channel_spacing > 0.0 && fib.first_channel_at >= 0.0, "fibre '"
                        << fib.name << "': channel_spacing > 0 and first_channel_at >= 0");
            // The placed points are real_t: in single a 600 m fibre comes back
            // 599.99998 m long, and a channel at its end would not fit.
            const double slack = std::max(1e-12, 64.0 * std::numeric_limits<real_t>::epsilon());
            const double room = (L - fib.first_channel_at) / fib.channel_spacing;
            const int fit = room < 0.0 ? 0
                : static_cast<int>(std::floor(room * (1.0 + slack))) + 1;
            const int n = fib.n_channels < 0 ? fit : fib.n_channels;
            MFEM_VERIFY(n <= fit, "fibre '" << fib.name << "': " << n << " channels "
                        << fib.channel_spacing << " m apart from " << fib.first_channel_at
                        << " m do not fit on it: it is " << L << " m long once placed, "
                        "room for " << fit);
            at.resize(static_cast<size_t>(n));
            for (int k = 0; k < n; k++) {
                at[static_cast<size_t>(k)] = std::min(fib.first_channel_at + k * fib.channel_spacing, L);
            }
        }
        out[f] = ChannelsAt(line, fib.name, at, fib.gauge_length, fib.anchor, fib.response);
        // A path cut into as many as fit loses a start-anchored channel at
        // its far end, which has no gauge; counted channels lose none.
        const bool counted = fib.channels_at_points || fib.n_channels >= 0;
        MFEM_VERIFY(!counted || out[f].size() == at.size(), "fibre '" << fib.name << "': "
                    << at.size() - out[f].size() << " of its " << at.size()
                    << " channels have no gauge on it (gauge_anchor: start at the far end)");
    }
    if (ray == Ray::LastAxis) { OntoDatum(fibres, dim, drawn, out, names_on, projectors); }
    return out;
}

}  // namespace SEM
