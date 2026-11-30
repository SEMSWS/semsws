// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoCoords.hpp
 * @brief Conversions between geographic, geocentric spherical and Cartesian frames
 *
 * The solver works exclusively in the Cartesian frame defined here; everything
 * a user writes in a config file (lat/lon/depth, moment tensors in r/theta/phi,
 * Z/N/E component names) is translated through this header.
 *
 * Cartesian frame: right-handed, origin at the centre of the planet,
 *   +x through (0 deg N, 0 deg E), +y through (0 deg N, 90 deg E),
 *   +z through the north pole.
 *
 * Two latitudes are in play and mixing them up is a ~0.19 deg error at
 * mid-latitudes, i.e. ~21 km on the surface:
 *
 * - *geographic* (map) latitude — the angle between the local ellipsoid normal
 *   and the equatorial plane. This is what bulletins, CMT catalogues and
 *   station files report, so it is what config files take.
 * - *geocentric* latitude — the angle between the radius vector and the
 *   equatorial plane. This is what the geometry is built in.
 */

#ifndef SEM_GEO_COORDS_HPP
#define SEM_GEO_COORDS_HPP

#include "geo/GeoConstants.hpp"

#include <cmath>

namespace SEM {
namespace Geo {

// =============================================================================
// Basic types
// =============================================================================

/// A point or vector in the Cartesian frame described above [m].
struct Point3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

/**
 * @brief Geocentric spherical coordinates.
 *
 * @a theta is colatitude in [0, pi] measured from the north pole, @a phi is
 * longitude in radians. Angles are in radians, @a r in metres.
 */
struct Spherical {
    double r = 0.0;
    double theta = 0.0;
    double phi = 0.0;
};

/**
 * @brief The local orthonormal frame at a point on the sphere.
 *
 * All three are unit vectors in the Cartesian frame. `up` is the radial
 * direction (not the ellipsoid normal), so `up`/`north`/`east` form the
 * geocentric Z/N/E triad that seismogram components are reported in.
 */
struct LocalFrame {
    Point3 up;
    Point3 north;
    Point3 east;
};

/// Symmetric 3x3 tensor in the Cartesian frame.
struct SymTensor3 {
    double xx = 0.0;
    double yy = 0.0;
    double zz = 0.0;
    double xy = 0.0;
    double xz = 0.0;
    double yz = 0.0;
};

/**
 * @brief Symmetric moment tensor in spherical components.
 *
 * The CMTSOLUTION / Global CMT convention: r is up, t (theta) is *south*,
 * p (phi) is east.
 */
struct MomentTensorRTP {
    double rr = 0.0;
    double tt = 0.0;
    double pp = 0.0;
    double rt = 0.0;
    double rp = 0.0;
    double tp = 0.0;
};

// =============================================================================
// Vector helpers
// =============================================================================

double Dot(const Point3& a, const Point3& b);
Point3 Cross(const Point3& a, const Point3& b);
double Norm(const Point3& p);
/// Scale @a p to unit length. Returns (0,0,1) for a zero-length input.
Point3 Normalized(const Point3& p);

// =============================================================================
// Spherical <-> Cartesian
// =============================================================================

Point3 SphericalToCartesian(const Spherical& s);

/// Inverse of SphericalToCartesian. @a phi is returned in (-pi, pi].
Spherical CartesianToSpherical(const Point3& p);

// =============================================================================
// Geographic <-> geocentric latitude
// =============================================================================

/**
 * @brief Convert a geographic (map) latitude to a geocentric latitude.
 *
 * tan(lat_geocentric) = (1 - e^2) tan(lat_geographic), with
 * 1 - e^2 = (1-f)^2 (Dahlen & Tromp 1998, eq. 14.32). Both in degrees.
 *
 * @param lat_deg           geographic latitude [deg], in [-90, 90]
 * @param one_minus_f_sq    (1-f)^2 of the reference ellipsoid; pass 1.0 to
 *                          treat the input as already geocentric
 */
double GeographicToGeocentricLatitude(
    double lat_deg, double one_minus_f_sq = kEarthOneMinusFSquared);

/// Inverse of GeographicToGeocentricLatitude.
double GeocentricToGeographicLatitude(
    double lat_deg, double one_minus_f_sq = kEarthOneMinusFSquared);

/**
 * @class Latitude
 * @brief A latitude that knows which frame it is in.
 *
 * The two frames differ by up to 0.1924 degrees at latitude 45 -- 21.4 km on
 * the ground, always towards the equator -- and a `double` cannot tell them
 * apart.
 *
 * A mesh node gives a geocentric latitude, because it is a direction from the
 * centre. A dataset drawn on a map is indexed geographically. Neither is the
 * default: both constructors are named, and reading it back names the frame
 * too, so a conversion cannot be forgotten silently -- only refused loudly.
 */
class Latitude {
public:
    static Latitude Geocentric(double deg) { return Latitude(deg); }
    static Latitude Geographic(double deg) {
        return Latitude(GeographicToGeocentricLatitude(deg));
    }

    /// The angle a direction from the centre makes with the equatorial plane.
    double Geocentric() const { return geocentric_deg_; }

    /// The angle the local vertical makes with it, which is what a map uses.
    double Geographic() const {
        return GeocentricToGeographicLatitude(geocentric_deg_);
    }

private:
    explicit Latitude(double geocentric_deg)
        : geocentric_deg_(geocentric_deg) {}
    double geocentric_deg_;
};

/// Fold a longitude into (-180, 180].
double NormalizeLongitude(double lon_deg);

// =============================================================================
// Local frame and tensor rotation
// =============================================================================

/**
 * @brief The Z/N/E unit vectors at geocentric colatitude/longitude.
 *
 * north = -e_theta and east = e_phi, so a vector field sampled in Cartesian
 * components projects onto (up, north, east) by three dot products.
 */
LocalFrame FrameAt(double theta, double phi);

/// Local frame at the direction of @a p (its length is irrelevant).
LocalFrame FrameAt(const Point3& p);

/**
 * @brief Rotate a moment tensor from spherical to Cartesian components.
 *
 * M_xyz = A M_rtp A^T with A = [e_r, e_theta, e_phi] as columns. @a theta must
 * be the *geocentric* colatitude of the source.
 */
SymTensor3 MomentTensorToCartesian(const MomentTensorRTP& m,
                                   double theta, double phi);

/// Inverse of MomentTensorToCartesian.
MomentTensorRTP MomentTensorToSpherical(const SymTensor3& m,
                                        double theta, double phi);

/// A longitude in degrees, wrapped into [-180, 180).
inline double WrapLongitude(double lon) {
    double x = std::fmod(lon + 180.0, 360.0);
    if (x < 0.0) { x += 360.0; }
    return x - 180.0;
}

/// Project a Cartesian vector onto the local (up, north, east) triad.
void CartesianToZNE(const Point3& v, const LocalFrame& frame,
                    double& z, double& n, double& e);

/// Expand a (up, north, east) triple back into Cartesian components.
Point3 ZNEToCartesian(double z, double n, double e, const LocalFrame& frame);

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_COORDS_HPP
