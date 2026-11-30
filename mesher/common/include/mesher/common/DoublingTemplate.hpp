// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DoublingTemplate.hpp
 * @brief The hexahedral block that halves the lateral cell size, for both meshers
 *
 * A spectral element mesh has to be conforming — the diagonal mass matrix the
 * whole solver is built around depends on it — so lateral resolution cannot
 * simply be dropped at depth. It has to be handed over by a transition region,
 * and this is the piece that region is made of: eight hexahedra taking one
 * coarse cell on the bottom to four fine ones on top.
 *
 * Four copies, mirrored in each lateral direction, cover a two-by-two patch of
 * coarse cells. Mirroring is the point of the arrangement: a block's face and
 * its neighbour's are reflections of one another, so they match with nothing
 * to fit.
 *
 * **The condition that lets it wrap a sphere.** The six chunks of a cubed
 * sphere meet along twelve seams, and at every one of them the two sides
 * disagree about which lateral direction is which — there is no assignment of
 * xi and eta to the six that avoids it. A slab therefore welds across a seam
 * only if the pattern it cuts on a xi-normal face is the pattern it cuts on an
 * eta-normal face. Refining one direction and then the other, which is simpler
 * and comes out better shaped, fails exactly here.
 *
 * **The arrangement is not a choice.** mesher/box/test/
 * doubling_enumeration_test.cpp finds every conforming filling of the block by
 * convex hexahedra with planar faces and corners on the 3 x 3 x 5 integer
 * lattice, one quadrilateral on the bottom and four unit ones on the top. With
 * eight elements and the sides at u = 0 and v = 0 cut alike there are two, and
 * they are mirror images of each other in u = v; with the sides cut in any way
 * there are the eight images of this one under the symmetries of the square.
 * Nothing with nine elements meets the seam condition, which is worth knowing,
 * because a two-pass slab spends nine and reaches 31.6 degrees of skew against
 * this block's 38.9; that gain is not available to anything that has to tile a
 * sphere. Seven elements are the fewest, and with the seam condition those are
 * two again: the block without its flat bottom layer, the heights of the rest
 * moved. Three further properties are forced rather than designed:
 *
 * - The pattern on a lateral face cannot be mirror-symmetric. It is a
 *   one-to-two transition on a strip, so its boundary carries
 *   `1 + 2 + left + right` edges, and Euler's formula wants that even.
 * - Elements whose top and bottom faces are all horizontal cannot do it, with
 *   eight elements or fewer.
 * - Neither can a block symmetric about its own diagonal, which would have
 *   made the seam condition automatic.
 *
 * This is the same block as the superbrick of SPECFEM3D_GLOBE (Komatitsch &
 * Tromp; define_superbrick.f90); doubling_enumeration_test shows it is the
 * only one under these conditions.
 *
 * What is *not* forced is where the nodes sit. Both meshers put them on the
 * plain integer lattice below; relaxing them improves the block alone but not
 * the mapped mesh.
 *
 * The box mesher stacks the block on a Cartesian lattice and the sphere mesher
 * on the reference cube it maps onto the sphere; the table is the same, so it
 * is written once, here. (The box's 2D block is its own, in
 * mesher/box/DoublingTemplate.hpp.)
 */

#ifndef SEM_MESHER_COMMON_DOUBLING_TEMPLATE_HPP
#define SEM_MESHER_COMMON_DOUBLING_TEMPLATE_HPP

namespace mesher::common {

/**
 * One hexahedron of the block. Lateral positions run 0..2 across the coarse
 * cell the block sits on, so 1 is the new fine cell boundary; heights index the
 * five levels the transition spans.
 *
 * The block sits on a *single* coarse cell and makes a 2x2 patch of fine ones.
 * The parity obstruction that forces pairs in 2D does not arise here, and
 * instead the pairing shows up as mirroring: neighbouring blocks are
 * reflections of each other, and that is what makes their shared lateral
 * faces agree.
 *
 * What the table has to satisfy to be usable is checked in
 * mesher/box/test/doubling_template_test.cpp -- that every interior face is
 * shared by exactly two hexahedra, that four mirrored blocks tile a 2x2 patch
 * without a crack, that the bottom is one coarse quadrilateral and the top
 * four fine ones, and that no element is inverted.
 */
struct BlockHex3D {
    int u[8];   ///< lateral, first direction, 0..2
    int v[8];   ///< lateral, second direction, 0..2
    int h[8];   ///< level, 0..4
};

inline constexpr int kBlockHexes3D  = 8;
inline constexpr int kBlockLevels3D = 5;
inline constexpr int kBlockWidth3D  = 2;   ///< fine cells across, per direction

inline constexpr BlockHex3D kDoublingBlock3D[kBlockHexes3D] = {
    {{0, 2, 2, 0, 0, 2, 2, 0}, {0, 0, 2, 2, 0, 0, 2, 2}, {0, 0, 0, 0, 1, 1, 1, 1}},
    {{0, 2, 2, 0, 1, 2, 2, 1}, {0, 0, 2, 2, 0, 0, 2, 2}, {1, 1, 1, 1, 2, 2, 2, 2}},
    {{0, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 2, 2, 1, 1, 2, 2}, {1, 2, 2, 1, 2, 3, 3, 2}},
    {{1, 2, 2, 1, 1, 2, 2, 1}, {0, 0, 2, 2, 1, 1, 2, 2}, {2, 2, 2, 2, 3, 3, 3, 3}},
    {{0, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 1, 1, 0, 0, 1, 1}, {1, 2, 3, 2, 4, 4, 4, 4}},
    {{1, 2, 2, 1, 1, 2, 2, 1}, {0, 0, 1, 1, 0, 0, 1, 1}, {2, 2, 3, 3, 4, 4, 4, 4}},
    {{0, 1, 1, 0, 0, 1, 1, 0}, {1, 1, 2, 2, 1, 1, 2, 2}, {2, 3, 3, 2, 4, 4, 4, 4}},
    {{1, 2, 2, 1, 1, 2, 2, 1}, {1, 1, 2, 2, 1, 1, 2, 2}, {3, 3, 3, 3, 4, 4, 4, 4}},
};

/**
 * @brief Read a block vertex through the mirrors, keeping the orientation.
 *
 * A single reflection turns a hexahedron inside out, so when exactly one of the
 * two mirrors is on, the vertex list is read with each of its halves reversed.
 * Which block is mirrored follows the parity of its lateral index, and that is
 * what makes two neighbours agree on the face between them.
 */
inline void BlockVertex3D(const BlockHex3D& hex, int corner,
                          bool flip_u, bool flip_v,
                          int& u, int& v, int& level) {
    constexpr int kReversed[8] = {0, 3, 2, 1, 4, 7, 6, 5};
    const int src = (flip_u != flip_v) ? kReversed[corner] : corner;
    u = flip_u ? kBlockWidth3D - hex.u[src] : hex.u[src];
    v = flip_v ? kBlockWidth3D - hex.v[src] : hex.v[src];
    level = hex.h[src];
}

/// The six faces of a hexahedron, as indices into its vertex list, in MFEM's
/// ordering: 0-3 the bottom counter-clockwise, 4-7 the top above them.
inline constexpr int kHexFaces[6][4] = {
    {0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4},
    {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7},
};

}  // namespace mesher::common

#endif  // SEM_MESHER_COMMON_DOUBLING_TEMPLATE_HPP
