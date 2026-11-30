// SPDX-License-Identifier: GPL-3.0-or-later
// doubling_template_test — the transition block, checked rather than asserted.
//
// The block was derived on paper and the paper said: eleven vertices, six
// quadrilaterals, eight boundary edges, every interior edge shared by exactly
// two elements. None of that is worth anything as a claim. This counts it.
//
// The parity argument is the part most worth pinning, because it is the reason
// the block spans a *pair* of coarse cells rather than one. A quadrilateral
// filling of a region with an odd number of boundary edges does not exist: each
// quad contributes four edge-slots, interior edges take two slots each, so
// 4 * quads = 2 * interior + boundary, and the boundary count must be even. One
// coarse cell refining 1 -> 2 needs 1 + 2 + 1 + 1 = 5. A pair needs 8.
//
// Two blocks side by side are checked as well, since a block that is conforming
// alone but leaves a crack against its neighbour is no use. The left and right
// faces carry no mid-level node, which is what makes that work.

#include "mesher/box/DoublingTemplate.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <utility>
#include <vector>

using mesher::box::BlockQuad2D;

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

namespace {

using Node = std::pair<int, int>;          // (u, h)
using Edge = std::pair<Node, Node>;        // ordered so it is undirected

Edge MakeEdge(Node a, Node b) {
    return (a < b) ? Edge{a, b} : Edge{b, a};
}

/// The quads of `n` blocks laid side by side, in global lattice coordinates.
std::vector<std::vector<Node>> Tile(int n) {
    std::vector<std::vector<Node>> quads;
    for (int blk = 0; blk < n; ++blk) {
        const int u0 = blk * mesher::box::kBlockWidth2D;
        for (const BlockQuad2D& q : mesher::box::kDoublingBlock2D) {
            std::vector<Node> corners;
            for (int c = 0; c < 4; ++c) {
                corners.push_back({u0 + q.u[c], q.h[c]});
            }
            quads.push_back(corners);
        }
    }
    return quads;
}

/// Twice the signed area, on the integer lattice. Positive means the corners
/// wind counter-clockwise, which is the orientation MFEM wants.
int TwiceSignedArea(const std::vector<Node>& q) {
    int s = 0;
    for (int i = 0; i < 4; ++i) {
        const Node& a = q[i];
        const Node& b = q[(i + 1) % 4];
        s += a.first * b.second - b.first * a.second;
    }
    return s;
}

void TestOneBlock() {
    const auto quads = Tile(1);
    REQUIRE(static_cast<int>(quads.size()) == mesher::box::kBlockQuads2D);

    std::set<Node> nodes;
    std::map<Edge, int> edge_use;
    for (const auto& q : quads) {
        for (int c = 0; c < 4; ++c) {
            nodes.insert(q[c]);
            edge_use[MakeEdge(q[c], q[(c + 1) % 4])]++;
        }
    }

    int boundary = 0, interior = 0;
    for (const auto& [e, n] : edge_use) {
        if (n == 1) {
            ++boundary;
        } else if (n == 2) {
            ++interior;
        } else {
            std::fprintf(stderr,
                         "FAIL edge (%d,%d)-(%d,%d) used by %d quads\n",
                         e.first.first, e.first.second,
                         e.second.first, e.second.second, n);
            std::exit(1);
        }
    }

    // Euler, for a filling of a disc.
    const int V = static_cast<int>(nodes.size());
    const int E = boundary + interior;
    const int F = static_cast<int>(quads.size());
    std::printf("  one block: V=%d E=%d F=%d, %d boundary edges, "
                "V-E+F=%d\n", V, E, F, boundary, V - E + F);
    REQUIRE(V == 11);
    REQUIRE(F == 6);
    REQUIRE(V - E + F == 1);

    // Two coarse below, four fine above, one edge each side.
    REQUIRE(boundary == 8);
    REQUIRE(boundary % 2 == 0);

    int coarse = 0, fine = 0, side = 0;
    for (const auto& [e, n] : edge_use) {
        if (n != 1) continue;
        const Node& a = e.first;
        const Node& b = e.second;
        if (a.second == 0 && b.second == 0) ++coarse;
        else if (a.second == 2 && b.second == 2) ++fine;
        else ++side;
    }
    REQUIRE(coarse == 2);
    REQUIRE(fine == 4);
    REQUIRE(side == 2);
    std::printf("  one block: %d coarse below, %d fine above, %d side -- "
                "the 2 -> 4 transition\n", coarse, fine, side);
}

void TestOrientation() {
    for (const auto& q : Tile(1)) {
        const int a2 = TwiceSignedArea(q);
        if (a2 <= 0) {
            std::fprintf(stderr,
                         "FAIL quad (%d,%d)(%d,%d)(%d,%d)(%d,%d) has twice-area "
                         "%d; corners must wind counter-clockwise\n",
                         q[0].first, q[0].second, q[1].first, q[1].second,
                         q[2].first, q[2].second, q[3].first, q[3].second, a2);
            std::exit(1);
        }
    }
    std::printf("  every quad winds counter-clockwise\n");
}

/// A block conforming on its own but leaving a crack against its neighbour
/// would be no use. Tiling three of them must stay conforming, and the join
/// must add no boundary edge beyond the outer ones.
void TestBlocksTile() {
    const int n = 3;
    const auto quads = Tile(n);

    std::set<Node> nodes;
    std::map<Edge, int> edge_use;
    for (const auto& q : quads) {
        for (int c = 0; c < 4; ++c) {
            nodes.insert(q[c]);
            edge_use[MakeEdge(q[c], q[(c + 1) % 4])]++;
        }
    }
    int boundary = 0;
    for (const auto& [e, u] : edge_use) {
        REQUIRE(u == 1 || u == 2);
        if (u == 1) ++boundary;
    }

    // 2n coarse below, 4n fine above, one edge on the far left and right.
    REQUIRE(boundary == 2 * n + 4 * n + 2);

    const int V = static_cast<int>(nodes.size());
    const int E = static_cast<int>(edge_use.size());
    const int F = static_cast<int>(quads.size());
    REQUIRE(V - E + F == 1);
    std::printf("  %d blocks tiled: V=%d E=%d F=%d, %d boundary edges, "
                "no crack at the joins\n", n, V, E, F, boundary);
}

/// The join carries no mid-level node, which is why neighbours meet with
/// nothing to match. If a later change adds one, the blocks stop tiling and
/// this says so directly rather than through an edge count.
void TestJoinHasNoMidNode() {
    std::set<Node> nodes;
    for (const auto& q : Tile(2)) {
        for (int c = 0; c < 4; ++c) nodes.insert(q[c]);
    }
    REQUIRE(nodes.count({mesher::box::kBlockWidth2D, 0}) == 1);   // shared corner
    REQUIRE(nodes.count({mesher::box::kBlockWidth2D, 2}) == 1);   // shared corner
    REQUIRE(nodes.count({mesher::box::kBlockWidth2D, 1}) == 0);   // and nothing between
    std::printf("  the join has its two corners and no node between them\n");
}

// ---------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------

using Node3 = std::array<int, 3>;              // (u, v, h)
using Face3 = std::array<Node3, 4>;            // sorted, so it is unordered

Face3 MakeFace(const std::array<Node3, 4>& c) {
    Face3 f = c;
    std::sort(f.begin(), f.end());
    return f;
}

/// The hexahedra of a `n x n` patch of blocks, mirrored by index parity, in
/// global lattice coordinates.
std::vector<std::array<Node3, 8>> Tile3D(int n) {
    std::vector<std::array<Node3, 8>> hexes;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const bool flip_u = (i % 2) != 0;
            const bool flip_v = (j % 2) != 0;
            for (const auto& hex : mesher::box::kDoublingBlock3D) {
                std::array<Node3, 8> corners{};
                for (int c = 0; c < 8; ++c) {
                    int u, v, h;
                    mesher::box::BlockVertex3D(hex, c, flip_u, flip_v, u, v, h);
                    corners[c] = {i * mesher::box::kBlockWidth3D + u,
                                  j * mesher::box::kBlockWidth3D + v, h};
                }
                hexes.push_back(corners);
            }
        }
    }
    return hexes;
}

/// Six times the signed volume of the trilinear hexahedron, on the lattice.
/// Positive means the vertex list is wound the way MFEM expects. A degenerate
/// face makes this zero, which is also a failure.
long long TwiceSignedVolume(const std::array<Node3, 8>& H) {
    auto sub = [](const Node3& a, const Node3& b) {
        return Node3{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    auto triple = [](const Node3& a, const Node3& b, const Node3& c) -> long long {
        return static_cast<long long>(a[0]) * (b[1] * c[2] - b[2] * c[1])
             - static_cast<long long>(a[1]) * (b[0] * c[2] - b[2] * c[0])
             + static_cast<long long>(a[2]) * (b[0] * c[1] - b[1] * c[0]);
    };
    // Split into the six tetrahedra of the standard hex decomposition.
    static const int kTets[6][4] = {
        {0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6},
        {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6},
    };
    long long vol = 0;
    for (const auto& t : kTets) {
        vol += triple(sub(H[t[1]], H[t[0]]), sub(H[t[2]], H[t[0]]),
                      sub(H[t[3]], H[t[0]]));
    }
    return vol;
}

void CheckPatch3D(int n, const char* what) {
    const auto hexes = Tile3D(n);
    REQUIRE(static_cast<int>(hexes.size()) == n * n * mesher::box::kBlockHexes3D);

    std::set<Node3> nodes;
    std::map<Face3, int> face_use;
    for (const auto& H : hexes) {
        for (const auto& c : H) nodes.insert(c);
        for (const auto& f : mesher::box::kHexFaces) {
            face_use[MakeFace({H[f[0]], H[f[1]], H[f[2]], H[f[3]]})]++;
        }
        const long long vol = TwiceSignedVolume(H);
        if (vol <= 0) {
            std::fprintf(stderr, "FAIL %s: a hexahedron has signed volume %lld; "
                         "it is inverted or degenerate\n", what, vol);
            std::exit(1);
        }
    }

    int boundary = 0;
    for (const auto& [f, u] : face_use) {
        if (u == 1) {
            ++boundary;
        } else if (u != 2) {
            std::fprintf(stderr, "FAIL %s: a face is shared by %d hexahedra\n",
                         what, u);
            std::exit(1);
        }
    }

    // Bottom: one coarse quad per block. Top: 2x2 fine quads per block.
    int coarse = 0, fine = 0;
    for (const auto& [f, u] : face_use) {
        if (u != 1) continue;
        const bool all_bottom = f[0][2] == 0 && f[3][2] == 0;
        const bool all_top = f[0][2] == 4 && f[3][2] == 4;
        if (all_bottom) ++coarse;
        else if (all_top) ++fine;
    }
    REQUIRE(coarse == n * n);
    REQUIRE(fine == 4 * n * n);

    std::printf("  %s: %zu hexahedra, %zu vertices, %d boundary faces "
                "(%d coarse below, %d fine above), every interior face shared "
                "by exactly two\n",
                what, hexes.size(), nodes.size(), boundary, coarse, fine);
}

void TestBlock3D() {
    CheckPatch3D(1, "3D one block");
}

/// Mirroring is the whole reason neighbouring blocks agree. Tiling 2x2 exercises
/// all four combinations of the two flips at once; without the reversal that
/// keeps the orientation, half of them would be inside out, and without the
/// mirroring at all the shared lateral faces would not match and the interior
/// face count would break.
void TestBlocks3DTile() {
    CheckPatch3D(2, "3D 2x2 patch");
    // Odd, and with neighbours on both sides of the middle block, so the flips
    // run F T F rather than closing on themselves. semsws-GR requires an even
    // count at a doubling; a block here sits on one coarse cell rather than a
    // pair, so whether that requirement carries over is a question to settle by
    // tiling an odd patch instead of assuming either way.
    CheckPatch3D(3, "3D 3x3 patch");
    CheckPatch3D(4, "3D 4x4 patch");
}

/// A single reflection inverts a hexahedron. The reversal in BlockVertex3D is
/// what puts it back, so reading a mirrored block without it must fail -- if it
/// did not, the reversal would be doing nothing and could be dropped.
void TestTheReversalIsLoadBearing() {
    int inverted = 0;
    for (const auto& hex : mesher::box::kDoublingBlock3D) {
        std::array<Node3, 8> naive{};
        for (int c = 0; c < 8; ++c) {
            naive[c] = {mesher::box::kBlockWidth3D - hex.u[c], hex.v[c], hex.h[c]};
        }
        if (TwiceSignedVolume(naive) <= 0) ++inverted;
    }
    REQUIRE(inverted == mesher::box::kBlockHexes3D);
    std::printf("  mirroring without the reversal inverts all %d hexahedra, "
                "so the reversal is doing work\n", inverted);
}

}  // namespace

int main() {
    std::printf("doubling_template_test\n");
    TestOneBlock();
    TestOrientation();
    TestBlocksTile();
    TestJoinHasNoMidNode();
    TestBlock3D();
    TestBlocks3DTile();
    TestTheReversalIsLoadBearing();
    std::printf("  all passed\n");
    return 0;
}
