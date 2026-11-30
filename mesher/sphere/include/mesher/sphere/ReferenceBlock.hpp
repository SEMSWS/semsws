// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReferenceBlock.hpp
 * @brief A hexahedral box whose lateral resolution doubles with height
 *
 * This is the topology behind mesh doubling. A spherical chunk narrows with
 * depth, so a mesh with one lateral resolution throughout wastes an order of
 * magnitude in element count near the centre and pays for it again in the time
 * step. The fix is to carry fewer lateral elements at depth and double them on
 * the way out — but the mesh has to stay *conforming*, because the spectral
 * element method's diagonal mass matrix depends on it.
 *
 * A 2:1 transition cannot be built inside a single coarse cell. Quadrangulating
 * a topological disk needs an even number of boundary edges (4F = 2E_int +
 * E_bdy), and a strip going from one edge below to two above has five:
 *
 *     1 coarse cell,  1 -> 2 :  1 + 2 + 1 + 1 = 5   impossible
 *     1 coarse cell,  1 -> 3 :  1 + 3 + 1 + 1 = 6   possible  (MFEM's 3:1)
 *     2 coarse cells, 2 -> 4 :  2 + 4 + 1 + 1 = 8   possible  (used here)
 *
 * So the transition is built over *pairs* of coarse cells, which is also why
 * it holds 32 elements: eight per quadrant, mirrored into the other three.
 *
 * Doing that one lateral direction at a time -- a slab that halves the cell
 * size in xi, then one that halves it in eta -- is simpler and comes out
 * better shaped, but it cannot wrap a sphere: the two slabs sit at different
 * heights, so the pattern the layer cuts on a xi-normal face is not the one it
 * cuts on an eta-normal face, and the six chunks of a cubed sphere meet along
 * seams where those two are the same face seen from either side. So the
 * transition here is a single three-dimensional block, whose four lateral
 * faces cut the same pattern.
 *
 * Everything here happens in the reference box [0,1]^3. ChunkMesh maps it
 * onto the sphere afterwards, exactly as it already does for a uniform box.
 */

#ifndef SEM_MESH_LAYERED_BOX_HPP
#define SEM_MESH_LAYERED_BOX_HPP

#include <mfem.hpp>

#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

using namespace mfem;

/// One layer of the box, ordered from z = 0 upward.
struct BoxLayer {
    /// Relative thickness; the layer thicknesses are normalised to fill [0,1].
    double thickness = 1.0;

    /// Element attribute for every element of this layer.
    int attribute = 1;

    /**
     * @brief Double the lateral resolution across this layer.
     *
     * A doubling layer contains no plain elements: it is entirely transition,
     * one block of eight elements per coarse cell, and it reduces the lateral
     * element count of every layer below it by four.
     *
     * Both lateral counts must be even at this point: the blocks are placed as
     * mirror images of one another and so come in pairs.
     */
    bool doubling = false;
};

/**
 * @brief Build the reference box with the given layering.
 *
 * @param n_xi   lateral elements in xi on the z = 0 face — the *coarsest*
 * @param n_eta  lateral elements in eta on the z = 0 face
 * @param layers ordered from z = 0 upward; a non-doubling layer contributes one
 *               element in z at the current resolution
 *
 * Boundary attributes follow `Mesh::MakeCartesian3D` exactly — `1 = z_min`,
 * `2 = y_min`, `3 = x_max`, `4 = y_max`, `5 = x_min`, `6 = z_max` — so a box
 * built here is interchangeable with one built there.
 *
 * @throws std::invalid_argument if a doubling is asked for when a lateral
 *         count is odd, or if the inputs are otherwise inconsistent
 */
Mesh BuildLayeredBox(int n_xi, int n_eta, const std::vector<BoxLayer>& layers);

/// Lateral element counts on the z = 1 face implied by a layering.
void ReferenceBlockTopResolution(int n_xi, int n_eta,
                             const std::vector<BoxLayer>& layers,
                             int& n_xi_top, int& n_eta_top);

/// Number of elements a layering produces, without building it.
long long ReferenceBlockElementCount(int n_xi, int n_eta,
                                 const std::vector<BoxLayer>& layers);

}  // namespace mesher::sphere

#endif  // SEM_MESH_LAYERED_BOX_HPP
