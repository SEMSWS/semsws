// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ChunkMesh.hpp
 * @brief Builds one rotated chunk of the sphere as a curved hexahedral mesh
 *
 * A regional simulation is one chunk of a cubed sphere, rotated so its centre
 * lands on a chosen point and truncated at some depth. This file turns a
 * ChunkMeshOptions plus a RadialLayering into an `mfem::Mesh`.
 *
 * The topology comes from BuildLayeredBox, which reduces to a plain Cartesian
 * grid when no doubling is asked for. Either way the boundary numbering is
 * MFEM's Cartesian one, and that is a deliberate choice rather than a
 * convenience:
 *
 *     1 = bottom (z_min)   2 = front (y_min)   3 = right (x_max)
 *     4 = back   (y_max)   5 = left  (x_min)   6 = top   (z_max)
 *
 * so taking `z` as the radial direction makes `1` the inner shell and `6` the
 * free surface without any renumbering, and semsws's existing named-side
 * absorbing-boundary config (`boundary.absorbing.sides: [bottom, left, ...]`)
 * keeps working on a spherical mesh unchanged.
 *
 * The mesh is curved at the SEM order, so the high-order nodes lie on the true
 * spherical (or elliptical) shells rather than on a piecewise-trilinear
 * approximation of them.
 */

#ifndef SEM_MESH_CUBED_SPHERE_MESH_HPP
#define SEM_MESH_CUBED_SPHERE_MESH_HPP

#include "geo/ChunkMap.hpp"
#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ReferenceBlock.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <mfem.hpp>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

using namespace mfem;

/**
 * @brief Boundary attributes of a chunk mesh.
 *
 * Identical to MFEM's `MakeCartesian3D` numbering by construction — see the
 * file comment. Named here so that call sites stop using bare integers.
 */
enum ChunkBoundary {
    kChunkInner = 1,    ///< r = r_bottom; absent from a mesh closed at the centre
    kChunkEtaMin = 2,   ///< "front"
    kChunkXiMax = 3,    ///< "right"
    kChunkEtaMax = 4,   ///< "back"
    kChunkXiMin = 5,    ///< "left"
    kChunkSurface = 6   ///< r = r_top, the free surface
};

/// How the chunk is placed, sized and discretised laterally.
struct ChunkMeshOptions {
    /// Which face of the cubed sphere to carve the chunk from. For a rotated
    /// regional chunk this is immaterial — the rotation puts the centre where
    /// it is asked for — so the default is fine unless several chunks of one
    /// global mesh are being built.
    Geo::Chunk chunk = Geo::Chunk::AB;

    double angular_width_xi_deg = 20.0;
    double angular_width_eta_deg = 20.0;

    /// Centre of the chunk. Latitude is *geographic* (what catalogues and maps
    /// report) unless `geocentric_latitude` says otherwise; it is converted
    /// internally, because the geometry is built in geocentric coordinates and
    /// confusing the two misplaces the chunk by up to 21 km.
    double center_lat_deg = 0.0;
    double center_lon_deg = 0.0;
    bool geocentric_latitude = false;

    /// Rotation of the chunk about its own centre, so the xi axis can be
    /// aligned with a trench or a great-circle path.
    double azimuth_deg = 0.0;

    /// Lateral elements at the *free surface* — the finest level. With
    /// doubling requested, each must be divisible by 2^(number of doublings),
    /// since the deeper levels are these counts halved.
    int n_xi = 16;
    int n_eta = 16;

    /**
     * @brief Radii at which the lateral resolution doubles going outward [m].
     *
     * Each entry turns a RUN of consecutive radial elements into one conforming
     * transition slab -- as many as it takes to reach the thickness the block
     * wants, which is about `cell_xi + cell_eta` of radius. The shell radii are
     * preserved exactly; only which elements those shells bound changes.
     *
     * Not one element: the estimate that assumed one was out by up to 83 per
     * cent on a chunk. `BuildChunkMesh` reports the run back, first element and
     * count, so a caller does not have to guess.
     *
     * Nor is the element chosen the one nearest the requested radius. That was
     * tried and abandoned: a doubling is normally asked for at a material
     * boundary, the two candidates either side have nearly tied midpoints, and
     * they are not interchangeable -- the slab cannot cross the boundary, so
     * each can grow one way only and one of the two runs into rapidly growing
     * cells. Distance alone picked the wrong side of the inner core boundary
     * and cost 46 to 66 degrees of skew. Candidates within half an element of
     * the requested radius are scored on the shape the run actually reaches,
     * with distance as a light tie-break.
     *
     * Empty means a uniform lateral resolution, which is what the mesher did
     * before doubling existed.
     */
    std::vector<double> doubling_radii;

    /**
     * @brief Degree of the polynomial the element shape is written in.
     *
     * This is the geometry alone and has nothing to do with the order the
     * fields are solved at; the mesh carries (order+1)^3 control points per
     * element and the solver puts its own GLL nodes wherever it likes.
     *
     * Two by default. A circle is even, so the quadratic interpolant gets the
     * cubic term for nothing and the error falls as the fourth power of the
     * element's angle (about 1 m on a 625 km edge). Memory grows as the cube.
     *
     * Higher degree also works against the integration: GLL quadrature with
     * N+1 points is exact to degree 2N-1, and curving at degree q makes detJ a
     * polynomial of degree about 3(q-1) and J^-1 a rational function, so the
     * quadrature error grows with q while the geometric error falls.
     */
    int geometry_order = 2;

    /**
     * @brief Relaxing the reference lattice before the map is not offered.
     *
     * The box's third axis is a radial index, not a length, so a cube in the
     * box is not one after the map; the template's node positions are chosen
     * for the far side of the map, and relaxing towards a cube undoes that.
     */
};

/**
 * @brief Build the chunk.
 *
 * @param options     placement and lateral discretisation
 * @param layering    radial element structure; supplies the element count in
 *                    the radial direction and the element attributes
 * @param ellipticity applied last as a radial stretch; pass nullptr for a
 *                    perfectly spherical mesh
 *
 * Element attributes come from the layering's bands, assigned from each
 * element's radial position rather than from its index, so the result does not
 * depend on how MFEM happens to order elements. The mesh also carries named
 * attribute sets — `"free_surface"`, `"inner_boundary"`, `"lateral"` on the
 * boundary and `"fluid"` / `"solid"` on the elements — which survive being
 * written to a file and repartitioned.
 *
 * @throws std::invalid_argument if the options are inconsistent
 */
Mesh BuildChunkMesh(const ChunkMeshOptions& options,
                    const RadialLayering& layering,
                    const Geo::EllipticityModel* ellipticity = nullptr);

/**
 * @brief Where a doubling actually landed, and how well it is shaped.
 *
 * The transition template is at its best when each of its two half-slabs is as
 * tall as one coarse lateral cell — that is the aspect at which its worst
 * corner angle bottoms out at 45 degrees, and it degrades fast either side
 * (0.1 of it gives 84 degrees). So a doubling needs a radial thickness of
 * about `cell_xi + cell_eta`, and it consumes however many radial elements
 * that takes. It is 32 elements over a 2x2 block of coarse cells, as SPECFEM's
 * superbrick.
 */
struct DoublingPlacement {
    int first_element = 0;    ///< first radial element consumed
    int n_elements = 1;       ///< how many it consumed
    double radius = 0.0;      ///< radius at the middle of the slab [m]
    double thickness = 0.0;   ///< radial thickness achieved [m]
    double ideal_thickness = 0.0;  ///< cell_xi + cell_eta at that radius [m]
    int n_xi_below = 0;       ///< lateral counts on the coarse side
    int n_eta_below = 0;

    /// achieved / ideal. One is best; far from one means a distorted slab.
    double ShapeRatio() const {
        return ideal_thickness > 0.0 ? thickness / ideal_thickness : 0.0;
    }
};

/// A box layering plus where its doublings ended up.
struct BoxLayerPlan {
    std::vector<BoxLayer> layers;
    std::vector<DoublingPlacement> doublings;
};

/// One doubling the model asks for, and the numbers that justify it.
struct DoublingSuggestion {
    double radius = 0.0;        ///< [m]
    double lateral_have = 0.0;  ///< lateral element size there now [m]
    double lateral_need = 0.0;  ///< what the resolution target asks for [m]
    int n_xi_above = 0;         ///< lateral counts immediately outside it
    int n_eta_above = 0;
    double band_thickness = 0.0;   ///< room the band offers [m]
    double ideal_thickness = 0.0;  ///< room a well-shaped slab wants [m]
};

/**
 * @brief Choose doubling radii from the model rather than asking for them.
 *
 * Going inward, a chunk's lateral element size falls with radius while the
 * velocity rises, so the resolution actually needed falls faster still. Once
 * the elements are less than half the size the target asks for, the lateral
 * count can be halved and nothing is lost:
 *
 *     have(r) = r * width_xi / n_xi(r)
 *     need(r) = (N+1) * v_min(r) / (f_max * ppw)
 *     halve when have < need / 2
 *
 * Successive doublings are kept far enough apart that their slabs cannot claim
 * the same radial elements, and the count is capped by how many times the
 * surface counts divide by two.
 */
std::vector<DoublingSuggestion> SuggestDoublingRadii(
    const Geo::RadialModel1D& model,
    const RadialLayering& layering,
    const ChunkMeshOptions& options,
    const ResolutionTarget& target,
    int max_doublings = 5);

/**
 * @brief Turn a radial layering plus requested doubling radii into box layers.
 *
 * One box layer per radial element, except where a doubling takes over: there
 * a contiguous run of elements is replaced by a single transition slab, sized
 * to the ideal thickness above and clipped so that it never spans a material
 * discontinuity. Every shell radius in the layering survives untouched.
 *
 * @throws std::invalid_argument if a doubling radius is outside the layering
 *         or two of them would claim overlapping elements
 */
BoxLayerPlan PlanBoxLayers(const ChunkMeshOptions& options,
                           const RadialLayering& layering);

/**
 * @brief What the mesher measured about the mesh it produced.
 *
 * Aspect ratio and skewness are taken from the Jacobian's columns directly,
 * and are *not* MFEM's `GetGeometricParametersFromJacobian`. That routine is
 * the natural one to call and cannot be: it aborts on a half-turn, which
 * every axis-aligned reference box produces.
 *
 * So `max_aspect_ratio` is the largest ratio over the three pairs of column
 * norms and `max_skew_deviation` the largest departure from a right angle over
 * the same three pairs. Both are dimensionless and comparable across elements;
 * neither is the vector TMOP optimises against, and a number from here should
 * not be compared with one from TMOP.
 */
struct ChunkMeshQuality {
    double min_jacobian = 0.0;      ///< smallest det(J); must be positive
    double max_aspect_ratio = 0.0;
    double max_skew_deviation = 0.0;///< largest departure from a right angle [rad]
    double min_radius = 0.0;        ///< [m]
    double max_radius = 0.0;        ///< [m]
    double volume = 0.0;            ///< summed element volume [m^3]
    /// Elements with a non-positive Jacobian anywhere in them.
    int inverted_elements = 0;
    int inverted_points = 0;

    /**
     * @brief Radial and lateral element size, and how often one exceeds the
     *        other [m].
     *
     * An element taller than it is wide loses on both counts: points per
     * wavelength is set by the
     * element's *longest* dimension, so the tall direction wastes the lateral
     * resolution that was paid for; the time step is set by its *shortest*, so
     * nothing is won back. A ratio of one is where the two agree, which is
     * why both RegSEM and SPECFEM's `auto_optimal_ner` target it.
     */
    double min_radial_size = 0.0;
    double max_radial_size = 0.0;
    double min_lateral_size = 0.0;
    double max_lateral_size = 0.0;
    /// Elements whose radial edge is longer than the shorter lateral one,
    /// measured at the element centre on both the cheap and the full pass --
    /// it counts elements, so it cannot be a per-quadrature-point test.
    int taller_than_wide = 0;
    int n_elements = 0;

    /**
     * @brief Where the time step comes from.
     *
     * The step is set by the smallest dimension of the worst single element, so
     * the number alone says nothing about whether that element is one of a
     * handful or one of a hundred thousand. On a mesh fitted to CRUST1.0's Moho
     * the crust thins under the oceans and thickens under the mountains, so the
     * binding element can be a sliver of the sphere paying for the whole run --
     * which is a thing to know before deciding it is worth it, and a thing the
     * mesher had no way of saying.
     */
    double smallest_size = 0.0;      ///< [m], over every dimension
    double smallest_lat_deg = 0.0;
    double smallest_lon_deg = 0.0;
    double smallest_radius = 0.0;    ///< [m]
    int near_smallest = 0;           ///< elements within 10 per cent of it

    /// max_radial_size / min_lateral_size; RegSEM warns above one.
    double RadialToLateral() const {
        return min_lateral_size > 0.0 ? max_radial_size / min_lateral_size : 0.0;
    }
};

/**
 * @brief Measure @a mesh.
 *
 * Sampling is at element centres unless @a full is set, in which case every
 * quadrature point of every element is visited -- except the two per-element
 * numbers, `smallest_size` and `taller_than_wide`, which are taken at the
 * centre either way. Only the full pass can be
 * trusted for `inverted_elements`: the centre of a folded element is often
 * fine, and the cheap pass reported zero on a mesh with 1674 inverted, and a
 * positive minimum Jacobian on one with 5056. sphere_mesh always asks for the full
 * pass, which costs 7.4 seconds against 2.9 on a 19264-element ball.
 */
ChunkMeshQuality InspectChunkMesh(Mesh& mesh, bool full = false);

/**
 * @brief Where a material interface actually sits in a built mesh.
 *
 * Found by walking the faces and keeping the ones whose two elements carry
 * different attributes, so it measures the interface the *mesh* has rather
 * than the one the layering was asked for. That distinction is the point: a
 * band lost while planning leaves no such face, and the two bugs that produced
 * inverted elements here — a doubling window overwriting a band's lower bound,
 * and a slab confined by band index rather than by material — both showed up
 * first as an interface that had stopped existing.
 *
 * A radial band cut into several pieces for shape keeps its attribute, so a
 * change of attribute is a change of material and nothing else.
 */
struct InterfaceReport {
    int attribute_below = 0;   ///< the smaller of the two attributes
    int attribute_above = 0;
    int faces = 0;             ///< element faces lying on it
    double min_radius = 0.0;   ///< [m]
    double max_radius = 0.0;   ///< [m]

    /// How far the interface departs from a sphere [m]. Zero on a mesh with no
    /// topography; the taper's doing above that.
    double Spread() const { return max_radius - min_radius; }
};

/**
 * @brief Every face where the element attribute changes, grouped by the pair.
 *
 * @param ellipticity removed before measuring, so the radii come back as the
 *        shells were built rather than as they lie. Over a chunk the spheroid
 *        departs from the sphere by about 2 km, which is the size of the
 *        features being looked for, so leaving it in would drown them.
 *
 * Ordered outward by radius.
 */
std::vector<InterfaceReport> InspectInterfaces(
    Mesh& mesh, const Geo::EllipticityModel* ellipticity = nullptr);

}  // namespace mesher::sphere

#endif  // SEM_MESH_CUBED_SPHERE_MESH_HPP
