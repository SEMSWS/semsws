// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ChunkMap.cpp
 * @brief Implementation of the cubed-sphere chunk map
 */

#include "geo/ChunkMap.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace SEM {
namespace Geo {

namespace {

/**
 * @brief The Cartesian axes of each chunk.
 *
 * A chunk's map is `u*e0 + v*e1 + e2` with u = tan(xi), v = tan(eta), scaled
 * onto the shell. So @a e2 is the chunk's centre direction and @a e0 / @a e1
 * are the directions the xi / eta axes run in at that centre.
 *
 * Every triple is a signed permutation of the identity with determinant +1.
 * That is not cosmetic: a determinant of -1 would mirror the chunk, and its
 * hexahedra would come out of the mesher inverted.
 */
struct ChunkAxes {
    Point3 e0;
    Point3 e1;
    Point3 e2;
};

const ChunkAxes kAxes[kNumChunks] = {
    // AB — centred on +z
    {{0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}},
    // AC — centred on -y
    {{0.0, 0.0, 1.0}, {-1.0, 0.0, 0.0}, {0.0, -1.0, 0.0}},
    // BC — centred on -x
    {{0.0, 0.0, 1.0}, {0.0, 1.0, 0.0}, {-1.0, 0.0, 0.0}},
    // AB_ANTIPODE — centred on -z
    {{0.0, -1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}},
    // AC_ANTIPODE — centred on +y
    {{0.0, 0.0, -1.0}, {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
    // BC_ANTIPODE — centred on +x
    {{0.0, 0.0, 1.0}, {0.0, -1.0, 0.0}, {1.0, 0.0, 0.0}}
};

const ChunkAxes& AxesOf(Chunk c) {
    return kAxes[static_cast<int>(c)];
}

}  // namespace

Point3 ChunkCentre(Chunk c) {
    return AxesOf(c).e2;
}

Point3 ChunkToCartesian(Chunk c, double xi, double eta, double r) {
    const ChunkAxes& ax = AxesOf(c);

    const double u = std::tan(xi);
    const double v = std::tan(eta);
    // gamma normalises (u, v, 1) onto the unit sphere; the whole point of the
    // gnomonic map is that this is the *only* place r enters.
    const double gamma = 1.0 / std::sqrt(1.0 + u * u + v * v);
    const double s = r * gamma;

    return Point3{s * (u * ax.e0.x + v * ax.e1.x + ax.e2.x),
                  s * (u * ax.e0.y + v * ax.e1.y + ax.e2.y),
                  s * (u * ax.e0.z + v * ax.e1.z + ax.e2.z)};
}

bool CartesianToChunk(const Point3& p, Chunk& c,
                      double& xi, double& eta, double& r) {
    r = Norm(p);
    if (r <= 0.0) { return false; }

    const Point3 d{p.x / r, p.y / r, p.z / r};

    // The chunk a direction belongs to is the one whose centre it is closest
    // to, and `d . e2` is exactly that closeness. It is also the third
    // component of d in the chunk's own axes, so the winner is guaranteed to
    // have the positive denominator the next step needs.
    int best = 0;
    double best_w = -2.0;
    for (int i = 0; i < kNumChunks; i++) {
        const double w = Dot(d, kAxes[i].e2);
        if (w > best_w) {
            best_w = w;
            best = i;
        }
    }

    c = static_cast<Chunk>(best);
    const ChunkAxes& ax = kAxes[best];

    const double w = Dot(d, ax.e2);
    xi = std::atan2(Dot(d, ax.e0), w);
    eta = std::atan2(Dot(d, ax.e1), w);
    return true;
}

bool IsInsideChunk(const Point3& p, Chunk c,
                   double half_width_xi, double half_width_eta,
                   double margin) {
    const double r = Norm(p);
    if (r <= 0.0) { return false; }

    const ChunkAxes& ax = AxesOf(c);
    const Point3 d{p.x / r, p.y / r, p.z / r};
    const double w = Dot(d, ax.e2);
    if (w <= 0.0) { return false; }  // on or beyond the horizon of this face

    const double xi = std::atan2(Dot(d, ax.e0), w);
    const double eta = std::atan2(Dot(d, ax.e1), w);
    return std::fabs(xi) <= half_width_xi + margin &&
           std::fabs(eta) <= half_width_eta + margin;
}

// =============================================================================
// Rotation3
// =============================================================================

Rotation3::Rotation3() {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) { m_[i][j] = (i == j) ? 1.0 : 0.0; }
    }
}

Rotation3 Rotation3::Euler(double center_lat_deg, double center_lon_deg,
                           double azimuth_deg) {
    // R_z(alpha) R_y(beta) R_z(gamma) with alpha = longitude,
    // beta = colatitude, gamma = azimuth. Its third column is the unit vector
    // at (colatitude beta, longitude alpha), so the chunk centre — which sits
    // at +z before rotation — lands exactly where it was asked to.
    const double alpha = center_lon_deg * kDegToRad;
    const double beta = (90.0 - center_lat_deg) * kDegToRad;
    const double gamma = azimuth_deg * kDegToRad;

    const double sa = std::sin(alpha), ca = std::cos(alpha);
    const double sb = std::sin(beta), cb = std::cos(beta);
    const double sg = std::sin(gamma), cg = std::cos(gamma);

    Rotation3 rot;
    rot.m_[0][0] = cg * cb * ca - sg * sa;
    rot.m_[0][1] = -sg * cb * ca - cg * sa;
    rot.m_[0][2] = sb * ca;
    rot.m_[1][0] = cg * cb * sa + sg * ca;
    rot.m_[1][1] = -sg * cb * sa + cg * ca;
    rot.m_[1][2] = sb * sa;
    rot.m_[2][0] = -cg * sb;
    rot.m_[2][1] = sg * sb;
    rot.m_[2][2] = cb;
    return rot;
}

Point3 Rotation3::Apply(const Point3& p) const {
    return Point3{m_[0][0] * p.x + m_[0][1] * p.y + m_[0][2] * p.z,
                  m_[1][0] * p.x + m_[1][1] * p.y + m_[1][2] * p.z,
                  m_[2][0] * p.x + m_[2][1] * p.y + m_[2][2] * p.z};
}

Point3 Rotation3::ApplyTranspose(const Point3& p) const {
    return Point3{m_[0][0] * p.x + m_[1][0] * p.y + m_[2][0] * p.z,
                  m_[0][1] * p.x + m_[1][1] * p.y + m_[2][1] * p.z,
                  m_[0][2] * p.x + m_[1][2] * p.y + m_[2][2] * p.z};
}

namespace {

/// Unwrap so the box spans a positive longitude range, dateline included.
void UnwrapLongitudes(const GeoBox& box, double& lon_lo, double& lon_hi) {
    lon_lo = box.lon_min_deg;
    lon_hi = box.lon_max_deg;
    while (lon_hi < lon_lo) { lon_hi += 360.0; }
}

/// A point on the box boundary, as a geocentric unit vector.
Point3 BoxPoint(double lat_geographic, double lon) {
    Spherical s;
    s.r = 1.0;
    s.theta = (90.0 - GeographicToGeocentricLatitude(lat_geographic)) * kDegToRad;
    s.phi = lon * kDegToRad;
    return SphericalToCartesian(s);
}

/// Sample the box: its whole boundary plus its interior, since the widest
/// point in chunk coordinates need not lie on the edge.
void SampleBox(const GeoBox& box, int n, std::vector<Point3>& out) {
    double lon_lo, lon_hi;
    UnwrapLongitudes(box, lon_lo, lon_hi);
    out.clear();
    for (int i = 0; i <= n; i++) {
        const double u = static_cast<double>(i) / n;
        const double lat = box.lat_min_deg +
                           u * (box.lat_max_deg - box.lat_min_deg);
        for (int j = 0; j <= n; j++) {
            const double v = static_cast<double>(j) / n;
            out.push_back(BoxPoint(lat, lon_lo + v * (lon_hi - lon_lo)));
        }
    }
}

/// Is a geocentric direction inside the box?
bool InsideBox(const GeoBox& box, const Point3& p) {
    const Spherical s = CartesianToSpherical(p);
    const double lat =
        GeocentricToGeographicLatitude(90.0 - s.theta * kRadToDeg);
    if (lat < box.lat_min_deg || lat > box.lat_max_deg) { return false; }

    double lon_lo, lon_hi;
    UnwrapLongitudes(box, lon_lo, lon_hi);
    double lon = s.phi * kRadToDeg;
    while (lon < lon_lo) { lon += 360.0; }
    return lon <= lon_hi;
}

}  // namespace

ChunkCover CoverGeoBox(const GeoBox& box, double margin_deg,
                       double azimuth_deg) {
    double lon_lo, lon_hi;
    UnwrapLongitudes(box, lon_lo, lon_hi);

    ChunkCover cover;
    cover.azimuth_deg = azimuth_deg;
    cover.center_lat_deg = 0.5 * (box.lat_min_deg + box.lat_max_deg);
    cover.center_lon_deg = NormalizeLongitude(0.5 * (lon_lo + lon_hi));

    std::vector<Point3> samples;
    SampleBox(box, 48, samples);

    // The box centre in latitude and longitude is not the centre of the box in
    // chunk coordinates, so size, re-centre on the midpoint of the range that
    // produced, and repeat. Two passes is already at the round-off of the
    // sampling; a third changes nothing.
    double half_xi = 0.0, half_eta = 0.0;
    for (int pass = 0; pass < 3; pass++) {
        const double lat_c =
            GeographicToGeocentricLatitude(cover.center_lat_deg);
        const Rotation3 rot =
            Rotation3::Euler(lat_c, cover.center_lon_deg, azimuth_deg);

        double xi_lo = 1.0e30, xi_hi = -1.0e30;
        double eta_lo = 1.0e30, eta_hi = -1.0e30;
        for (const Point3& p : samples) {
            const Point3 local = rot.ApplyTranspose(p);
            Chunk c = Chunk::AB;
            double xi = 0.0, eta = 0.0, r = 0.0;
            if (!CartesianToChunk(local, c, xi, eta, r)) { continue; }
            if (c != Chunk::AB) { continue; }  // beyond this face's horizon
            xi_lo = std::min(xi_lo, xi);
            xi_hi = std::max(xi_hi, xi);
            eta_lo = std::min(eta_lo, eta);
            eta_hi = std::max(eta_hi, eta);
        }
        if (xi_hi < xi_lo) { break; }

        half_xi = 0.5 * (xi_hi - xi_lo);
        half_eta = 0.5 * (eta_hi - eta_lo);

        if (pass + 1 < 3) {
            // Re-centre: move the chunk centre onto the midpoint of the range.
            const Point3 mid = rot.Apply(ChunkToCartesian(
                Chunk::AB, 0.5 * (xi_lo + xi_hi), 0.5 * (eta_lo + eta_hi), 1.0));
            const Spherical s = CartesianToSpherical(mid);
            cover.center_lat_deg =
                GeocentricToGeographicLatitude(90.0 - s.theta * kRadToDeg);
            cover.center_lon_deg = NormalizeLongitude(s.phi * kRadToDeg);
        }
    }

    cover.angular_width_xi_deg = 2.0 * half_xi * kRadToDeg + margin_deg;
    cover.angular_width_eta_deg = 2.0 * half_eta * kRadToDeg + margin_deg;

    // Overhang, by area on the sphere rather than in the (xi, eta) parameters,
    // which are not area-preserving. The weight is the local area element,
    // taken as the cross product of the two tangents.
    {
        const double lat_c =
            GeographicToGeocentricLatitude(cover.center_lat_deg);
        const Rotation3 rot =
            Rotation3::Euler(lat_c, cover.center_lon_deg, azimuth_deg);
        const double hx = 0.5 * cover.angular_width_xi_deg * kDegToRad;
        const double he = 0.5 * cover.angular_width_eta_deg * kDegToRad;

        const int n = 80;
        const double h = 1.0e-6;
        double total = 0.0, outside = 0.0;
        for (int i = 0; i < n; i++) {
            const double xi = -hx + (i + 0.5) * 2.0 * hx / n;
            for (int j = 0; j < n; j++) {
                const double eta = -he + (j + 0.5) * 2.0 * he / n;

                const Point3 a = ChunkToCartesian(Chunk::AB, xi + h, eta, 1.0);
                const Point3 b = ChunkToCartesian(Chunk::AB, xi - h, eta, 1.0);
                const Point3 c = ChunkToCartesian(Chunk::AB, xi, eta + h, 1.0);
                const Point3 d = ChunkToCartesian(Chunk::AB, xi, eta - h, 1.0);
                const Point3 tx{(a.x - b.x), (a.y - b.y), (a.z - b.z)};
                const Point3 ty{(c.x - d.x), (c.y - d.y), (c.z - d.z)};
                const double weight = Norm(Cross(tx, ty));

                total += weight;
                const Point3 p =
                    rot.Apply(ChunkToCartesian(Chunk::AB, xi, eta, 1.0));
                if (!InsideBox(box, p)) { outside += weight; }
            }
        }
        cover.overhang = total > 0.0 ? outside / total : 0.0;

        // And the other direction. Samples beyond the face's horizon are
        // dropped when the widths are measured, so a box too large for one
        // face would produce a chunk sized by whatever fitted.
        double box_total = 0.0, box_missed = 0.0;
        const int m = 80;
        for (int i = 0; i < m; i++) {
            const double lat = box.lat_min_deg +
                (i + 0.5) * (box.lat_max_deg - box.lat_min_deg) / m;
            const double weight = std::cos(lat * kDegToRad);
            for (int j = 0; j < m; j++) {
                const double lon = lon_lo + (j + 0.5) * (lon_hi - lon_lo) / m;
                box_total += weight;

                const Point3 p = SphericalToCartesian(
                    Spherical{1.0,
                              (90.0 - GeographicToGeocentricLatitude(lat)) *
                                  kDegToRad,
                              lon * kDegToRad});
                const Point3 local = rot.ApplyTranspose(p);
                Chunk c = Chunk::AB;
                double xi = 0.0, eta = 0.0, r = 0.0;
                if (!CartesianToChunk(local, c, xi, eta, r) ||
                    c != Chunk::AB || std::fabs(xi) > hx ||
                    std::fabs(eta) > he) {
                    box_missed += weight;
                }
            }
        }
        cover.shortfall = box_total > 0.0 ? box_missed / box_total : 1.0;
    }

    return cover;
}

}  // namespace Geo
}  // namespace SEM
