// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DoublingTemplate.hpp
 * @brief The element block that turns a coarse row into a fine one
 *
 * Element size that stays constant with depth spends most of a run resolving
 * fast deep material far past what it needs. A doubling layer is the transition
 * that lets it change: below it the lateral cells are twice as wide, above them
 * half as wide, and in between sits a block of elements that connects the two
 * conformingly -- no hanging nodes, every interior face shared by exactly two
 * elements.
 *
 * ---- Why a pair of cells and not one ---------------------------------------
 *
 * Count the boundary edges a filling would have to close, in 2D. A block over
 * one coarse cell refining 1 -> 2 has 1 coarse edge below, 2 fine edges above
 * and one edge on each side: 1 + 2 + 1 + 1 = 5, which is odd, and a
 * quadrilateral filling of a region with an odd number of boundary edges does
 * not exist. Over a pair of cells, 2 -> 4 gives 2 + 4 + 1 + 1 = 8 and a filling
 * can exist. So the transition consumes coarse cells in pairs, and the lateral
 * count must be even where a doubling sits.
 *
 * ---- The 2D block ----------------------------------------------------------
 *
 *     top     t0---t1---t2---t3---t4     u = 0  1  2  3  4    4 fine cells
 *              | \   |    |    | / |
 *     mid      |  A--+-B--+-C  |             1  2  3
 *              | /   |    |   \|
 *     bottom  b0-----b1-----b2               0     2     4    2 coarse cells
 *
 * Eleven vertices, six quadrilaterals, three levels. `u` is in units of the
 * *fine* cell, so a coarse cell spans two and the block spans four.
 *
 * The left and right faces are each a single edge running the full height, with
 * no node at the mid level. That is what lets one block sit against the next
 * with nothing to match up: block k ends at u = 4 and block k+1 begins there,
 * and they share exactly two vertices.
 *
 * Node positions here are the plain integer lattice. The block is conforming at
 * these positions; whether the shapes are as good as they could be is a
 * separate question, and relaxing them is a refinement to make after the
 * conforming version is verified, not before.
 */

#ifndef SEM_MESHER_DOUBLING_BLOCK_HPP
#define SEM_MESHER_DOUBLING_BLOCK_HPP

#include "mesher/common/DoublingTemplate.hpp"

namespace mesher::box {

/// One quadrilateral of the 2D block, as four (u, h) lattice positions,
/// counter-clockwise so the element is positively oriented.
struct BlockQuad2D {
    int u[4];
    int h[4];
};

/// Fine cells the block spans laterally, i.e. its width in `u`.
inline constexpr int kBlockWidth2D = 4;

/// Levels the block occupies, i.e. its height in `h`. Two element rows.
inline constexpr int kBlockLevels2D = 3;

inline constexpr int kBlockQuads2D = 6;

/// The filling. Read against the picture above:
///   b0 (0,0)  b1 (2,0)  b2 (4,0)
///   A  (1,1)  B  (2,1)  C  (3,1)
///   t0 (0,2)  t1 (1,2)  t2 (2,2)  t3 (3,2)  t4 (4,2)
inline constexpr BlockQuad2D kDoublingBlock2D[kBlockQuads2D] = {
    {{0, 2, 2, 1}, {0, 0, 1, 1}},   // b0 b1 B  A
    {{2, 4, 3, 2}, {0, 0, 1, 1}},   // b1 b2 C  B
    {{0, 1, 1, 0}, {0, 1, 2, 2}},   // b0 A  t1 t0
    {{1, 2, 2, 1}, {1, 1, 2, 2}},   // A  B  t2 t1
    {{2, 3, 3, 2}, {1, 1, 2, 2}},   // B  C  t3 t2
    {{3, 4, 4, 3}, {1, 0, 2, 2}},   // C  b2 t4 t3
};

// ---------------------------------------------------------------------------
// 3D: the block both meshers share
// ---------------------------------------------------------------------------

using mesher::common::BlockHex3D;
using mesher::common::BlockVertex3D;
using mesher::common::kBlockHexes3D;
using mesher::common::kBlockLevels3D;
using mesher::common::kBlockWidth3D;
using mesher::common::kDoublingBlock3D;
using mesher::common::kHexFaces;

}  // namespace mesher::box

#endif  // SEM_MESHER_DOUBLING_BLOCK_HPP
