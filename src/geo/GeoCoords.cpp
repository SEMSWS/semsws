// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoCoords.cpp
 * @brief Implementation of the geographic / spherical / Cartesian conversions
 */

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>

namespace SEM {
namespace Geo {

namespace {

/// Guard against 0/0 in the latitude conversions exactly at the poles.
constexpr double kTiny = 1.0e-30;

}  // namespace

// =============================================================================
// Vector helpers
// =============================================================================

double Dot(const Point3& a, const Point3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Point3 Cross(const Point3& a, const Point3& b) {
    return Point3{a.y * b.z - a.z * b.y,
                  a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x};
}

double Norm(const Point3& p) {
    return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
}

Point3 Normalized(const Point3& p) {
    const double n = Norm(p);
    if (n <= 0.0) { return Point3{0.0, 0.0, 1.0}; }
    return Point3{p.x / n, p.y / n, p.z / n};
}

// =============================================================================
// Spherical <-> Cartesian
// =============================================================================

Point3 SphericalToCartesian(const Spherical& s) {
    const double st = std::sin(s.theta);
    return Point3{s.r * st * std::cos(s.phi),
                  s.r * st * std::sin(s.phi),
                  s.r * std::cos(s.theta)};
}

Spherical CartesianToSpherical(const Point3& p) {
    Spherical s;
    s.r = Norm(p);
    if (s.r <= 0.0) { return s; }
    // acos of a clamped ratio rather than atan2(hypot(x,y), z): both are stable,
    // but clamping also absorbs the round-off that pushes |z|/r just past one.
    s.theta = std::acos(std::max(-1.0, std::min(1.0, p.z / s.r)));
    s.phi = std::atan2(p.y, p.x);
    return s;
}

// =============================================================================
// Geographic <-> geocentric latitude
// =============================================================================

double GeographicToGeocentricLatitude(double lat_deg, double one_minus_f_sq) {
    const double lat = lat_deg * kDegToRad;
    // tan(lat_c) = (1-e^2) tan(lat_g), written with sin/cos so that the poles
    // (where tan diverges) come out exactly +-90 deg instead of NaN.
    const double s = std::sin(lat);
    const double c = std::cos(lat);
    return std::atan2(one_minus_f_sq * s, std::max(kTiny, c)) * kRadToDeg;
}

double GeocentricToGeographicLatitude(double lat_deg, double one_minus_f_sq) {
    const double lat = lat_deg * kDegToRad;
    const double s = std::sin(lat);
    const double c = std::cos(lat);
    return std::atan2(s, std::max(kTiny, one_minus_f_sq * c)) * kRadToDeg;
}

double NormalizeLongitude(double lon_deg) {
    double lon = std::fmod(lon_deg, 360.0);
    if (lon > 180.0) { lon -= 360.0; }
    if (lon <= -180.0) { lon += 360.0; }
    return lon;
}

// =============================================================================
// Local frame and tensor rotation
// =============================================================================

LocalFrame FrameAt(double theta, double phi) {
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    const double sp = std::sin(phi);
    const double cp = std::cos(phi);

    LocalFrame f;
    f.up = Point3{st * cp, st * sp, ct};             // e_r
    f.north = Point3{-ct * cp, -ct * sp, st};        // -e_theta
    f.east = Point3{-sp, cp, 0.0};                   // e_phi
    return f;
}

LocalFrame FrameAt(const Point3& p) {
    const Spherical s = CartesianToSpherical(p);
    return FrameAt(s.theta, s.phi);
}

SymTensor3 MomentTensorToCartesian(const MomentTensorRTP& m,
                                   double theta, double phi) {
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    const double sp = std::sin(phi);
    const double cp = std::cos(phi);

    // Columns of A: e_r, e_theta, e_phi.
    const double a[3][3] = {
        {st * cp, ct * cp, -sp},
        {st * sp, ct * sp, cp},
        {ct, -st, 0.0}
    };
    const double s[3][3] = {
        {m.rr, m.rt, m.rp},
        {m.rt, m.tt, m.tp},
        {m.rp, m.tp, m.pp}
    };

    // C = A S A^T
    double as[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) { sum += a[i][k] * s[k][j]; }
            as[i][j] = sum;
        }
    }
    double c[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) { sum += as[i][k] * a[j][k]; }
            c[i][j] = sum;
        }
    }

    SymTensor3 out;
    out.xx = c[0][0];
    out.yy = c[1][1];
    out.zz = c[2][2];
    out.xy = c[0][1];
    out.xz = c[0][2];
    out.yz = c[1][2];
    return out;
}

MomentTensorRTP MomentTensorToSpherical(const SymTensor3& m,
                                        double theta, double phi) {
    const double st = std::sin(theta);
    const double ct = std::cos(theta);
    const double sp = std::sin(phi);
    const double cp = std::cos(phi);

    const double a[3][3] = {
        {st * cp, ct * cp, -sp},
        {st * sp, ct * sp, cp},
        {ct, -st, 0.0}
    };
    const double s[3][3] = {
        {m.xx, m.xy, m.xz},
        {m.xy, m.yy, m.yz},
        {m.xz, m.yz, m.zz}
    };

    // C = A^T S A — the transpose of the forward rotation, since A is orthogonal.
    double ats[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) { sum += a[k][i] * s[k][j]; }
            ats[i][j] = sum;
        }
    }
    double c[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++) { sum += ats[i][k] * a[k][j]; }
            c[i][j] = sum;
        }
    }

    MomentTensorRTP out;
    out.rr = c[0][0];
    out.tt = c[1][1];
    out.pp = c[2][2];
    out.rt = c[0][1];
    out.rp = c[0][2];
    out.tp = c[1][2];
    return out;
}

void CartesianToZNE(const Point3& v, const LocalFrame& frame,
                    double& z, double& n, double& e) {
    z = Dot(v, frame.up);
    n = Dot(v, frame.north);
    e = Dot(v, frame.east);
}

Point3 ZNEToCartesian(double z, double n, double e, const LocalFrame& frame) {
    return Point3{z * frame.up.x + n * frame.north.x + e * frame.east.x,
                  z * frame.up.y + n * frame.north.y + e * frame.east.y,
                  z * frame.up.z + n * frame.north.z + e * frame.east.z};
}

}  // namespace Geo
}  // namespace SEM
