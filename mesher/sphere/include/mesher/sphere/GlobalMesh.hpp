// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GlobalMesh.hpp
 * @brief The whole Earth as one conforming hexahedral mesh
 *
 * A cubed sphere degenerates at the centre: the six chunks meet at r = 0 with
 * zero volume, so a mesh made of shells alone cannot be closed. The standard
 * cure, and the one used here, is to stop the shells at a small radius and fill
 * what is left with a cube — seven blocks in all, one cube and six shells over
 * its faces.
 *
 * MFEM ships that topology as `data/ball-nurbs.mesh`, but it cannot be used
 * for this: its seven patches share four knot vectors, so refining it gives one
 * lateral resolution for the entire ball at every radius and a lateral doubling
 * cannot be expressed. See docs/gr/GR_PLAN.md. The blocks are therefore built here.
 *
 * The construction is the one the chunk mesher already uses — assemble a
 * reference solid, then push every node, including the high-order ones, through
 * one map. The reference solid is the cube [-M, M]^3 with M = 1 + n_radial, and
 * a point's `max(|x1|, |x2|, |x3|)` is what carries the radial coordinate:
 *
 *     m <= 1   the central block, a Cartesian grid at its centre opening out
 *              to a slightly rounded cube with its corners on the sphere of
 *              radius r_cube
 *     m >  1   shell number m - 1, at the radius the layering puts there
 *
 * A cube cannot become a sphere in one step without wrecking the elements that
 * have to do it: inflating the central block straight onto its bounding sphere
 * leaves corner angles of two degrees. The step is therefore shared out, partly
 * across the shells of the innermost band and partly into the block itself, and
 * the mesh is exactly spherical from the top of that band outward. Since that
 * band is one material, nothing is lost by its shells not being spheres — and
 * every interface that matters, starting with the inner core boundary, is one
 * exactly. Shared out in the right proportion the transition costs nothing at
 * all: the worst element in the whole Earth is then no worse than the worst the
 * gnomonic map produces on its own, at a chunk corner.
 *
 * Keying the reference vertices on exact integers is what welds the six shells
 * to each other and to the cube. A vertex of the cubed sphere is a grid point
 * of the cube [0, N]^3, and that index is the same whichever face reaches it,
 * so chunk seams and cube edges close with no tolerance to choose.
 */

#ifndef SEM_MESH_GLOBAL_MESH_HPP
#define SEM_MESH_GLOBAL_MESH_HPP

#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <mfem.hpp>

#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

using namespace mfem;

/**
 * @brief Boundary attribute of a global mesh.
 *
 * There is only one boundary. It keeps the number the chunk mesher gives the
 * free surface, so a config that names `free_surface` means the same thing on
 * either mesh.
 */
enum GlobalBoundary { kGlobalSurface = 6 };

/**
 * There are six faces or there is one, and there will not be two or three.
 *
 * SPECFEM's NCHUNKS takes 1, 2, 3 or 6, and a subset would reach the paths a
 * single face cannot: one gnomonic face stops at 90 degrees, so a Chile-to-Japan
 * corridor at 155 degrees needs the whole sphere here, about three times the
 * elements a two-face domain would take. That is a real cost and it was put to
 * the person paying it, who ruled against building the subset.
 *
 * Worth knowing before proposing it again: RegSEM has the same 90 degree limit
 * for each edge of its chunk, so SPECFEM is alone in having this, not two codes
 * out of three.
 * And the subset is not a small change: the ball welds its faces and its central
 * cube on integer grid keys, while a partial sphere does not reach the centre
 * and exposes its sides, so it needs the cube dropped for an inner radius,
 * boundary attributes assigned by position, and the check that every exposed
 * face is the free surface relaxed. Seam bugs there are silent.
 */
struct GlobalMeshOptions {
    /**
     * @brief Lateral elements along one edge of one chunk.
     *
     * Six chunks of `n_lateral x n_lateral` cover the sphere, and the central
     * cube is `n_lateral^3`, so the count is what sets the resolution
     * everywhere. Its element size at the surface is about
     * `R * (pi/2) / n_lateral`.
     */
    int n_lateral = 8;

    /// Degree the element shape is written in; see ChunkOptions for why the
    /// default is two and not the order the fields are solved at.
    int geometry_order = 2;

    /**
     * @brief Radii at which the lateral resolution doubles going outward [m].
     *
     * Each entry turns one radial element into a transition, so every shell
     * radius is preserved exactly; only that element is replaced. Deeper
     * shells then carry half the lateral count for each doubling below them,
     * and so does the central cube.
     *
     * What that buys is element count, and — depending on the resolution —
     * possibly the time step. Measured on a whole Earth at n_lateral 8 with
     * two doublings, the count fell from 5824 to 4472 while the time step did
     * not move at all: it was set by a nine-kilometre crustal layer, which a
     * lateral doubling does not touch. Deep elements bind only once the mesh
     * is fine enough that they become the smallest, so run evaluate_mesh
     * rather than assuming either way.
     *
     * `n_lateral` must divide by two once per doubling, with at least two
     * left.
     */
    std::vector<double> doubling_radii;
};

/**
 * @brief Build the whole Earth.
 *
 * @param options     lateral discretisation and geometry order
 * @param layering    radial element structure from the corners of the central
 *                    cube to the surface; `layering.RadiusBottom()` *is* the
 *                    radius of the sphere those corners sit on
 * @param ellipticity applied last as a radial stretch; pass nullptr for a
 *                    perfectly spherical mesh
 *
 * The central cube takes the attribute of the innermost band, and that band's
 * shells are the ones that carry the cube-to-sphere blend, so the layering must
 * not start inside a discontinuity — `SuggestCubeRadius` picks a radius that
 * satisfies this. Give the band a few elements: the blend is spread over them,
 * and one element has to do all of it alone.
 *
 * @throws std::invalid_argument if the options or the layering are inconsistent
 */
/**
 * @brief How many elements BuildGlobalMesh will produce, without building it.
 *
 * Walks the same shells with the same rule for which one carries a doubling,
 * so it cannot drift from the builder. Deriving it independently did: the
 * derivation used containment to decide which radial element a doubling lands
 * in while the builder takes the one whose *midpoint* is nearest, and on a ball
 * at n=8 the two picked different shells and the plan came out 288 elements
 * short of the mesh.
 */
/**
 * @brief Everything about a ball that can be checked without building it.
 *
 * Run before BuildGlobalMesh, so `-planonly` refuses a mesh that could never
 * be assembled before the memory is spent.
 *
 * @throws std::invalid_argument with what is wrong
 */
void ValidateGlobalMesh(const GlobalMeshOptions& options,
                        const RadialLayering& layering);

long long GlobalMeshElementCount(const GlobalMeshOptions& options,
                                 const RadialLayering& layering);

Mesh BuildGlobalMesh(const GlobalMeshOptions& options,
                     const RadialLayering& layering,
                     const Geo::EllipticityModel* ellipticity = nullptr);

/**
 * @brief A radius for the top of the central cube.
 *
 * The cube has to sit inside the innermost band, because it carries a single
 * attribute, and it should not be so small that its elements are much finer
 * than the shell above it: the time step is set by the smallest element in the
 * mesh, wherever it is. Half the innermost interface radius satisfies both —
 * the cube's element size is then within about 30 percent of the first shell's.
 */
double SuggestCubeRadius(const Geo::RadialModel1D& model);

/// What the mesh came out like, for reporting and for tests.
struct GlobalMeshQuality {
    long long n_elements = 0;
    long long n_cube_elements = 0;
    double min_element_size = 0.0;  ///< [m]
    double max_element_size = 0.0;  ///< [m]
    double min_jacobian = 0.0;      ///< smallest determinant over all nodes
    double max_skew_deg = 0.0;      ///< worst corner angle away from 90 degrees
    double surface_radius_error = 0.0;  ///< max |r - R| on the free surface [m]
};

/**
 * @brief Shells the cube-to-sphere blend is spread over.
 *
 * The roundness fades from the central block to a sphere over the shells of the
 * innermost MATERIAL band, which is why the header above asks for a band with a
 * few elements: one element has to do all of it alone.
 *
 * Counted across the leading run of bands that share the innermost attribute,
 * not off `Bands().front().n_elements`. `RadialLayering::WithCubicElements`
 * re-cuts every band into one sub-band per radial element and gives them the
 * band's own attribute, so that count is 1 on every mesh that has been through
 * it -- which is every ball `sphere_mesh` builds. Read that way the blend was
 * always done in a single shell, on every production mesh, with the mesh still
 * valid and the quality report still reading well.
 */
int BlendShells(const RadialLayering& layering);

/**
 * @brief Measure a global mesh.
 *
 * @param n_cube_lateral  the lateral count *of the central block*, which is the
 *                        surface count halved once per doubling. Passing the
 *                        surface count instead reports a central block larger
 *                        than the whole mesh, which is how this was found.
 */
GlobalMeshQuality InspectGlobalMesh(Mesh& mesh, int n_cube_lateral);

}  // namespace mesher::sphere

#endif  // SEM_MESH_GLOBAL_MESH_HPP
