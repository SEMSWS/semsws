// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SurfaceProjector.hpp
 * @brief Put a point on a boundary of the mesh, at a given depth below it
 *
 * A station is written at a depth, and a depth is measured from something. The
 * something has always been the coordinate system: `z = 0` is z = 0, whatever
 * the mesh's top is doing there. That is right for a box and wrong for every
 * mesh whose surface is not flat — a fitted topography, a spherical shell, or
 * a box whose top was deformed. On those, a station written at the surface is
 * not on the surface: it is wherever the coordinate says, which may be inside
 * the rock, in the air, or outside the mesh altogether — and a receiver
 * outside the mesh is dropped and the run continues.
 *
 * So this answers the other question: where is the mesh's own surface, under
 * this station, and what point is `depth` below it.
 *
 * ---- Why not InverseElementTransformation --------------------------------
 *
 * MFEM has a Gauss-Newton inverse map, and it solves a different problem. It
 * minimises the whole distance |pt - F(r)|, so it returns the *nearest* point
 * of the surface. The nearest point and the point directly below are the same
 * thing only where the surface is level; on a slope they differ by the slope
 * times the offset, and the station moves sideways. It also reports `Inside`
 * for a query that is nowhere near the surface, because it converges in the
 * reference space, so the miss is silent.
 *
 * What is wanted is the vertical foot: hold the horizontal coordinates, solve
 * for the two reference coordinates that reproduce them. That is a square
 * 2x2 system in 3D (1x1 in 2D) and MFEM hands over exactly the pieces —
 * `ElementTransformation::Jacobian()` on a boundary element is
 * space-dim x reference-dim with physical components in the rows, so its
 * leading block is the horizontal-to-reference derivative.
 *
 * The block is singular exactly where the surface stands vertically over the
 * query, which is where "the surface, under this point" has no answer. That
 * is reported rather than nudged.
 *
 * ---- What it is built on --------------------------------------------------
 *
 * `ParSubMesh::CreateFromBoundary` turns the chosen boundary attributes into a
 * mesh of their own — dimension one less, the same space, curvature carried
 * across — so the search is over elements rather than over faces of elements.
 * The only thing written here is the two-by-two solve MFEM does not provide.
 *
 * `BBoxTensorGridMap` indexes them, so a query touches a handful of elements
 * rather than the whole boundary. Both are MFEM's.
 */

#ifndef SEM_UTIL_SURFACE_PROJECTOR_HPP
#define SEM_UTIL_SURFACE_PROJECTOR_HPP

#include <mfem.hpp>

#include <memory>
#include <vector>
#include <string>

namespace SEM {

using mfem::Array;
using mfem::ParMesh;
using mfem::real_t;
using mfem::Vector;

/// What happened to one projection.
enum class ProjectionResult {
    Placed,        ///< found the surface and moved the point onto it
    NotUnder,      ///< no element of that boundary lies over this position
    Vertical,      ///< the surface stands on end here; "below it" has no meaning

    /// The solve for the crossing point ran out of steps. Not the same as
    /// NotUnder: the boundary may well be over the station, and the search
    /// simply failed to find where.
    NotConverged
};

/// Which line a station is dropped along.
enum class Ray {
    /// The last axis: z in 3D, y in 2D. What a box means by vertical.
    LastAxis,
    /// Out from the origin through the station. What a sphere means by it --
    /// on a globe "vertical" is radial, and it is a different direction at
    /// every station, so it cannot be an axis.
    Radial
};

/**
 * @class SurfaceProjector
 * @brief The mesh's boundary, as something a line can be dropped onto.
 *
 * Built once per (mesh, boundary) and queried per station. The submesh and its
 * index cost one pass over the boundary; a query is a handful of candidate
 * elements and a Newton solve each.
 *
 * The two rays are one solve. Finding where a surface crosses a line means
 * matching the components *transverse* to that line and solving for the one
 * along it; which components those are is the only thing the ray decides. On
 * `LastAxis` they are the horizontals, and the answer is a height. On `Radial`
 * they are the two directions across the ray, and the answer is a radius.
 */
class SurfaceProjector {
public:
    /**
     * @param parent      the mesh the stations live in
     * @param attributes  boundary attributes making up the surface. Several is
     *                    allowed: a free surface can be more than one
     *                    attribute, and a fluid-solid interface is one number
     *                    on each side.
     * @param ray         which line to drop the station along
     * @throws std::invalid_argument when no boundary element carries any of
     *         them -- a surface nobody is on cannot be projected onto, and
     *         returning "not under" for every station would read as the
     *         stations being in the wrong place
     */
    SurfaceProjector(const ParMesh& parent, const Array<int>& attributes,
                     Ray ray = Ray::LastAxis);

    ~SurfaceProjector();

    /**
     * @brief Move a point to `depth` below the surface above or below it.
     *
     * The horizontal coordinates are kept; the vertical one is replaced. Depth
     * is measured downward from the surface whatever the sign convention of
     * the coordinate is: `depth = 0` lands on it, positive goes into the
     * material below it, negative goes above it.
     *
     * @param position  in and out; the vertical component is overwritten
     * @param depth     [m] below the surface
     * @param moved     if given, receives how far the point travelled
     *
     * Collective: every rank must call it with the same arguments, and all of
     * them get the same answer. A station is normally on one rank's piece of
     * the surface and on no other's, so an answer found anywhere has to be
     * shared, and a station that no rank can place has to be refused by all of
     * them at once rather than by some.
     */
    ProjectionResult Project(Vector& position, real_t depth,
                             real_t* moved = nullptr) const;

    /**
     * @brief Project every point at once: Project for each, one collective.
     *
     * Same answer as calling Project on each point in turn, with one
     * reduction over all of them instead of two per point. Collective with
     * the same points on every rank.
     *
     * @param positions  in and out, as Project's `position`
     * @param depths     one per position
     * @param moved      if given, resized to and filled one per position
     */
    std::vector<ProjectionResult> ProjectAll(
        const std::vector<Vector*>& positions,
        const std::vector<real_t>& depths,
        std::vector<real_t>* moved = nullptr) const;

    /**
     * @brief Project, onto the given faces only, on this rank alone.
     *
     * Project for a caller that already knows which faces a point is under --
     * the surface faces of the element it is in -- and so needs neither the
     * search over the surface nor the reduction over the ranks. Local.
     *
     * @param faces  boundary elements of the parent; those not on this surface
     *               are passed over
     * @return Placed with `position` moved as Project moves it, or NotUnder
     *         with it unchanged
     */
    ProjectionResult ProjectOntoFaces(Vector& position, real_t depth,
                                      const Array<int>& faces) const;

    /// Which axis the depth is measured along, when it is an axis at all: the
    /// last one, z in 3D and y in 2D. Meaningless for a radial ray, where the
    /// direction is the station's own.
    int VerticalAxis() const { return space_dim_ - 1; }

    /// Which line stations are dropped along.
    Ray RayKind() const { return ray_; }

    /// How far the surface wanders along the ray, over every rank -- its
    /// relief. The scale a move is judged far or near against: a station
    /// measured from this boundary can be out by the relief and no more.
    real_t Relief() const { return relief_; }

    /// Boundary elements making up the surface, summed over ranks. Reported so
    /// that "the surface has three faces" is visible rather than inferred from
    /// stations landing oddly.
    long long SurfaceElements() const { return surface_elements_; }

private:
    /// This rank's part of Project: the status its elements give the station
    /// (0 placed, 1 vertical, 2 not under, 3 not converged) and, if placed,
    /// the distance along the ray where the surface crosses it.
    int LocalCrossing(const Vector& position, double& height) const;

    /// The ray through `target`: its unit direction, and the base point the
    /// distance along it is measured from. For an axis the base is the
    /// station's own transverse position; for a radial ray it is the origin.
    void RayThrough(const Vector& target, Vector& dir, Vector& base) const;

    /// Solve for the reference point of `element` whose components transverse
    /// to the ray match `target`, and give back the physical point there.
    ProjectionResult FootOnElement(int element, const Vector& target,
                                   Vector& foot) const;

    Ray ray_ = Ray::LastAxis;
    int space_dim_ = 0;
    long long surface_elements_ = 0;
    MPI_Comm comm_ = MPI_COMM_NULL;

    std::unique_ptr<mfem::ParSubMesh> surface_;
    /// The surface element of each boundary element of the parent, or -1.
    std::vector<int> surface_of_bdr_;
    std::unique_ptr<mfem::BBoxTensorGridMap> index_;

    /// Horizontal bounding box per surface element. The index tests every
    /// direction including the vertical, and the vertical is the unknown, so
    /// what it returns is narrowed by this rather than trusted.
    std::vector<real_t> box_min_, box_max_;

    /// The vertical extent of the surface, so the index can be asked at
    /// heights the surface actually reaches.
    /// The surface's relief along the ray; see Relief().
    real_t relief_ = 0.0;

    real_t vertical_min_ = 0.0;
    real_t vertical_max_ = 0.0;
};

}  // namespace SEM

#endif  // SEM_UTIL_SURFACE_PROJECTOR_HPP
