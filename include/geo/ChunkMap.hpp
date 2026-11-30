// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ChunkMap.hpp
 * @brief The cubed-sphere (gnomonic) chunk map and chunk rotation
 *
 * A cubed sphere covers the sphere with six curvilinear squares — "chunks" —
 * obtained by projecting the faces of an inscribed cube outward from the
 * centre. Each chunk carries coordinates (xi, eta), the two angles subtended
 * at the centre along the face's own axes, so a chunk of angular width
 * `w` spans xi, eta in [-w/2, w/2] and a full face has w = pi/2.
 *
 * The gnomonic projection is what makes this useful for wave propagation: the
 * point at (xi, eta) on the shell of radius r is
 *
 *     r * gamma * (permutation of (-tan eta, tan xi, 1)),
 *     gamma = 1 / sqrt(1 + tan^2 xi + tan^2 eta)
 *
 * The `tan` — rather than a naive linear-in-angle map — is what keeps element
 * size roughly uniform across a chunk. The largest-to-smallest edge ratio over
 * a full face is about 1.41; without it the corners of a face would be badly
 * stretched relative to its centre.
 *
 * A regional simulation uses one chunk (or two/three adjacent ones) rotated so
 * that its centre lands on a chosen latitude/longitude; a global simulation
 * uses all six unrotated. That is the only structural difference between the
 * two cases.
 */

#ifndef SEM_GEO_CHUNK_MAP_HPP
#define SEM_GEO_CHUNK_MAP_HPP

#include "geo/GeoCoords.hpp"

namespace SEM {
namespace Geo {

/**
 * @brief The six chunks of the cubed sphere.
 *
 * Named after the cube faces they project from. AB is the chunk centred on the
 * north pole; the numbering and the axis assignment below are chosen to match
 * SPECFEM3D_GLOBE so that a mesh built here can be compared element by element
 * with one built there.
 */
enum class Chunk {
    AB = 0,           ///< centred on (+z): the north pole
    AC,               ///< centred on (-y)
    BC,               ///< centred on (-x)
    AB_ANTIPODE,      ///< centred on (-z): the south pole
    AC_ANTIPODE,      ///< centred on (+y)
    BC_ANTIPODE       ///< centred on (+x)
};

/// Number of chunks in a closed cubed sphere.
constexpr int kNumChunks = 6;

/// The centre direction of a chunk, as a unit vector.
Point3 ChunkCentre(Chunk c);

/**
 * @brief Map chunk coordinates to a Cartesian point.
 *
 * @param c    which chunk
 * @param xi   angle along the chunk's first axis [rad]
 * @param eta  angle along the chunk's second axis [rad]
 * @param r    radius [m]
 *
 * Every chunk's map is a rotation of the AB map by a signed axis permutation
 * with determinant +1, so element orientation is consistent across chunks and
 * the resulting hexahedra all have positive Jacobians.
 */
Point3 ChunkToCartesian(Chunk c, double xi, double eta, double r);

/**
 * @brief Invert ChunkToCartesian.
 *
 * Finds the chunk whose face the direction of @a p projects onto (the one
 * whose centre it is closest to) and recovers (xi, eta, r).
 *
 * @return false if @a p is at the origin, where the direction is undefined.
 */
bool CartesianToChunk(const Point3& p, Chunk& c,
                      double& xi, double& eta, double& r);

/**
 * @brief Test whether a direction falls inside a chunk of a given angular size.
 *
 * @param half_width_xi   half of the chunk's angular width in xi [rad]
 * @param half_width_eta  half of the chunk's angular width in eta [rad]
 * @param margin          tolerance added to both half-widths [rad]
 */
bool IsInsideChunk(const Point3& p, Chunk c,
                   double half_width_xi, double half_width_eta,
                   double margin = 0.0);

/**
 * @brief A 3x3 rotation, stored row-major.
 *
 * Used to carry a regional chunk from its canonical position to the requested
 * centre. Kept as a plain struct rather than an mfem::DenseMatrix so that geo/
 * stays usable without an MFEM device context.
 */
class Rotation3 {
public:
    /// Identity rotation — what a global (six-chunk) mesh uses.
    Rotation3();

    /**
     * @brief The rotation that carries the AB chunk centre to (lat, lon).
     *
     * Composed as R_z(lon) R_y(90 - lat) R_z(azimuth): the chunk centre lands
     * on the requested point and @a azimuth_deg then spins the chunk about its
     * own centre, so that the xi axis can be aligned with, say, a trench or a
     * great-circle path.
     *
     * @param center_lat_deg  *geocentric* latitude of the chunk centre [deg]
     * @param center_lon_deg  longitude of the chunk centre [deg]
     * @param azimuth_deg     rotation about the chunk centre [deg]
     */
    static Rotation3 Euler(double center_lat_deg, double center_lon_deg,
                           double azimuth_deg);

    Point3 Apply(const Point3& p) const;
    Point3 ApplyTranspose(const Point3& p) const;

    double operator()(int i, int j) const { return m_[i][j]; }

private:
    double m_[3][3];
};

/**
 * @brief A geographic bounding box, the way a user thinks about a region.
 *
 * Longitudes may wrap: `lon_min = 170, lon_max = -170` is the twenty degrees
 * across the dateline, not the three hundred and forty the other way.
 */
struct GeoBox {
    double lat_min_deg = 0.0;
    double lat_max_deg = 0.0;
    double lon_min_deg = 0.0;
    double lon_max_deg = 0.0;
};

/// Chunk parameters that cover a box, and how much they overshoot it.
struct ChunkCover {
    double center_lat_deg = 0.0;   ///< geographic
    double center_lon_deg = 0.0;
    double azimuth_deg = 0.0;
    double angular_width_xi_deg = 0.0;
    double angular_width_eta_deg = 0.0;

    /// Fraction of the chunk's area that lies outside the requested box.
    /// Never zero: a chunk is bounded by great circles and a box by parallels,
    /// so the two shapes cannot coincide.
    /// Chunk area that falls outside the box: what the mesh pays for and the
    /// user did not ask for.
    double overhang = 0.0;

    /// Box area that falls outside the chunk: what the user asked for and does
    /// not get. Non-zero only when the box is larger than one face of the cubed
    /// sphere can hold, and it is a different question from `overhang` -- a box
    /// spanning the whole sphere leaves a 90 degree chunk entirely inside it,
    /// so the overhang is exactly zero at the moment the cover fails.
    double shortfall = 0.0;
};

/**
 * @brief Smallest chunk covering a geographic box.
 *
 * There is no chunk that *is* a latitude/longitude box — a chunk is a gnomonic
 * square bounded by great circles, while a box is bounded by parallels, and a
 * parallel is not a great circle anywhere but the equator. So the question can
 * only be answered as "cover it and overshoot", which is what SPECFEM users do
 * by hand: its Par_file takes the same centre, widths and azimuth, and it
 * reports the corners afterwards so you can check what you got.
 *
 * The box edges are sampled, not just its corners: in chunk coordinates the
 * edges bow outward, so corner-only sizing leaves the middle of an edge
 * outside.
 *
 * @param margin_deg  added to both widths, for a working margin at the sides
 * @param azimuth_deg rotation of the chunk about its own centre; a non-zero
 *                    value can cover an obliquely-oriented region more tightly
 */
ChunkCover CoverGeoBox(const GeoBox& box, double margin_deg = 0.0,
                       double azimuth_deg = 0.0);

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_CHUNK_MAP_HPP
