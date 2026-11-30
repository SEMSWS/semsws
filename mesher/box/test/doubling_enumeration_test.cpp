// SPDX-License-Identifier: GPL-3.0-or-later
// doubling_enumeration_test — every block there is, found by search.
//
// DoublingTemplate.hpp says that its block is not a choice. This is the search
// it says so from: all fillings of [0, 2] x [0, 2] x [0, 4] by convex
// hexahedra with planar faces and corners on the integer lattice (3 x 3 x 5),
// conforming inside, with one quadrilateral on the bottom and four unit ones on
// the top. The sides are free; the seam condition is that they be cut alike at
// u = 0 and at v = 0.
//
// The front. A face of an element that is not on the surface of the block
// needs the element on its other side. Starting from the five given faces, the
// open face with the fewest elements that fit is filled with each in turn. An
// element fits if its inside is free (compared at sample points, which only
// prunes) and its faces are open ones, new ones or on the surface. When no face
// is open, every inner face has an element on both sides, so the number of
// elements over a point is the same throughout the block, and one if the
// volumes add up to the block's: no filling is missed, none is counted that
// overlaps.

#include "mesher/common/DoublingTemplate.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
#include <vector>

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int kTop = mesher::common::kBlockLevels3D - 1;
constexpr int kPoints = 9 * (kTop + 1);

struct Vec { int x, y, z; };
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec Cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
int Dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

/// Lattice points are numbered.
int Id(int x, int y, int z) { return x + 3 * y + 9 * z; }
Vec At(int p) { return {p % 3, p / 3 % 3, p / 9}; }

/// A quadrilateral seen counter-clockwise from outside its element, its
/// smallest point first.
using Quad = std::array<int, 4>;
using Hex = std::array<int, 8>;   ///< 0-3 counter-clockwise from above, 4-7 over them

Quad Sorted(Quad q) {
    std::rotate(q.begin(), std::min_element(q.begin(), q.end()), q.end());
    return q;
}
Quad Reversed(const Quad& q) { return Sorted({q[0], q[3], q[2], q[1]}); }

/// The same face of the block with u and v exchanged.
Quad Exchanged(Quad q) {
    for (int& p : q) { p = Id(At(p).y, At(p).x, At(p).z); }
    return Reversed(q);
}

Vec Normal(const Quad& q) { return Cross(At(q[1]) - At(q[0]), At(q[3]) - At(q[0])); }
int Height(const Quad& q, int p) { return Dot(Normal(q), At(p) - At(q[0])); }

bool PlanarConvex(const Quad& q) {
    const Vec n = Normal(q);
    for (int i = 0; i < 4; ++i) {
        const Vec a = At(q[(i + 1) % 4]) - At(q[i]), b = At(q[(i + 3) % 4]) - At(q[i]);
        if (Dot(n, Cross(a, b)) <= 0) { return false; }
    }
    return Height(q, q[2]) == 0;
}

/// Outward faces of a hexahedron.
constexpr int kOut[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                            {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};

enum Side { kInside, kU0, kU2, kV0, kV2, kBottom, kTopSide };

Side SideOf(const Quad& q) {
    auto all = [&](int Vec::*c, int value) {
        return std::all_of(q.begin(), q.end(), [&](int p) { return At(p).*c == value; });
    };
    if (all(&Vec::x, 0)) { return kU0; }
    if (all(&Vec::x, 2)) { return kU2; }
    if (all(&Vec::y, 0)) { return kV0; }
    if (all(&Vec::y, 2)) { return kV2; }
    if (all(&Vec::z, 0)) { return kBottom; }
    return all(&Vec::z, kTop) ? kTopSide : kInside;
}

constexpr int kSamples = 512;
using Samples = std::bitset<kSamples>;

struct Element {
    Hex v;
    std::array<Quad, 6> faces;
    int volume;       ///< times six
    Samples inside;
};

using Block = std::set<std::set<int>>;   ///< its elements, as sets of points

class Search {
public:
    Search(int max_elements, bool seam) : max_elements_(max_elements), seam_(seam) {
        std::mt19937 gen(7);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (auto& s : samples_) { s = {2 * unit(gen), 2 * unit(gen), kTop * unit(gen)}; }
        given_.insert(Sorted({Id(0, 0, 0), Id(0, 2, 0), Id(2, 2, 0), Id(2, 0, 0)}));
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                given_.insert(Sorted({Id(i, j, kTop), Id(i + 1, j, kTop),
                                      Id(i + 1, j + 1, kTop), Id(i, j + 1, kTop)}));
            }
        }
        // A given face is wanted as it is, so the face across it is what is open.
        for (const Quad& q : given_) { open_.insert(Reversed(q)); }
        Fill(Samples(), 0);
    }

    std::vector<std::vector<Hex>> found;

private:
    /// Every element with `q` among its faces, its neighbours aside.
    const std::vector<Element>& With(const Quad& q) {
        auto [it, fresh] = with_.try_emplace(q);
        if (!fresh) { return it->second; }
        const int a = q[0], b = q[3], c = q[2], d = q[1];   // seen from inside
        std::vector<int> above;
        for (int p = 0; p < kPoints; ++p) {
            if (Height(q, p) < 0) { above.push_back(p); }
        }
        for (int e : above) {
            for (int f : above) {
                if (!PlanarConvex({a, b, f, e})) { continue; }
                for (int g : above) {
                    if (!PlanarConvex({b, c, g, f})) { continue; }
                    for (int h : above) {
                        Element el;
                        el.v = {a, b, c, d, e, f, g, h};
                        if (Complete(el)) { it->second.push_back(el); }
                    }
                }
            }
        }
        return it->second;
    }

    /// Whether el.v is a convex hexahedron that may touch the surface where it
    /// does; fills in the rest.
    bool Complete(Element& el) const {
        for (int k = 0; k < 6; ++k) {
            Quad& q = el.faces[k];
            for (int i = 0; i < 4; ++i) { q[i] = el.v[kOut[k][i]]; }
            if (!PlanarConvex(q)) { return false; }
            for (int p : el.v) {
                if (std::find(q.begin(), q.end(), p) == q.end() && Height(q, p) >= 0) {
                    return false;
                }
            }
            q = Sorted(q);
            const Side s = SideOf(q);
            if ((s == kBottom || s == kTopSide) && !given_.count(q)) { return false; }
        }
        el.volume = 0;
        for (const Quad& q : el.faces) {
            for (int t = 1; t < 3; ++t) {
                el.volume += Dot(At(q[0]), Cross(At(q[t]), At(q[t + 1])));
            }
        }
        for (int s = 0; s < kSamples; ++s) {
            el.inside[s] = std::all_of(el.faces.begin(), el.faces.end(), [&](const Quad& q) {
                const Vec n = Normal(q), o = At(q[0]);
                return n.x * (samples_[s][0] - o.x) + n.y * (samples_[s][1] - o.y)
                       + n.z * (samples_[s][2] - o.z) <= 0;
            });
        }
        return true;
    }

    bool Fits(const Element& el, const Samples& taken, int volume) const {
        if ((el.inside & taken).any() || volume + el.volume > 24 * kTop) { return false; }
        return std::all_of(el.faces.begin(), el.faces.end(), [&](const Quad& q) {
            return SideOf(q) != kInside || !open_.count(q);
        });
    }

    void Fill(const Samples& taken, int volume) {
        if (open_.empty()) {
            if (volume == 24 * kTop && (!seam_ || SeamsAgree())) {
                found.emplace_back();
                for (const Element* el : placed_) { found.back().push_back(el->v); }
            }
            return;
        }
        // An element closes six faces at most.
        const int left = max_elements_ - static_cast<int>(placed_.size());
        if (static_cast<int>(open_.size()) > 6 * left) { return; }

        std::vector<const Element*> fewest;
        bool first = true;
        for (const Quad& q : open_) {
            std::vector<const Element*> fit;
            for (const Element& el : With(Reversed(q))) {
                if (Fits(el, taken, volume)) { fit.push_back(&el); }
            }
            if (first || fit.size() < fewest.size()) { fewest = std::move(fit); }
            first = false;
            if (fewest.empty()) { return; }
        }
        for (const Element* el : fewest) {
            const std::set<Quad> before = open_;
            for (const Quad& q : el->faces) {
                if (open_.erase(Reversed(q)) == 0 && SideOf(q) == kInside) { open_.insert(q); }
            }
            placed_.push_back(el);
            Fill(taken | el->inside, volume + el->volume);
            placed_.pop_back();
            open_ = before;
        }
    }

    bool SeamsAgree() const {
        std::set<Quad> u, v;
        for (const Element* el : placed_) {
            for (const Quad& q : el->faces) {
                if (SideOf(q) == kU0) { u.insert(q); }
                if (SideOf(q) == kV0) { v.insert(Exchanged(q)); }
            }
        }
        return u == v;
    }

    int max_elements_;
    bool seam_;
    std::array<std::array<double, 3>, kSamples> samples_;
    std::set<Quad> given_, open_;
    std::vector<const Element*> placed_;
    std::map<Quad, std::vector<Element>> with_;
};

/// The distinct fillings of exactly `n` elements.
std::set<Block> Fillings(const Search& search, size_t n) {
    std::set<Block> blocks;
    for (const std::vector<Hex>& hexes : search.found) {
        if (hexes.size() != n) { continue; }
        Block b;
        for (const Hex& h : hexes) { b.insert(std::set<int>(h.begin(), h.end())); }
        blocks.insert(b);
    }
    return blocks;
}

Block Mapped(const Block& b, int image) {
    Block out;
    for (const std::set<int>& hex : b) {
        std::set<int> h;
        for (int p : hex) {
            Vec v = At(p);
            if (image & 1) { std::swap(v.x, v.y); }
            if (image & 2) { v.x = 2 - v.x; }
            if (image & 4) { v.y = 2 - v.y; }
            h.insert(Id(v.x, v.y, v.z));
        }
        out.insert(h);
    }
    return out;
}

std::set<Block> Images(const Block& b) {
    std::set<Block> images;
    for (int i = 0; i < 8; ++i) { images.insert(Mapped(b, i)); }
    return images;
}

}  // namespace

int main() {
    Block table;
    for (const auto& hex : mesher::common::kDoublingBlock3D) {
        std::set<int> h;
        for (int c = 0; c < 8; ++c) { h.insert(Id(hex.u[c], hex.v[c], hex.h[c])); }
        table.insert(h);
    }
    const Block mirror = Mapped(table, 1);   // in the diagonal u = v

    // Sides that match across a seam: the table and its mirror image, and
    // nothing with nine elements.
    const Search seam(9, true);
    REQUIRE((Fillings(seam, 8) == std::set<Block>{table, mirror}));
    REQUIRE(table != mirror);
    REQUIRE(Fillings(seam, 9).empty());
    // Seven are the fewest: the block with its flat bottom layer taken away and
    // what is above it moved, one way round and the other.
    REQUIRE(Fillings(seam, 7).size() == 2);

    // Sides of any kind: the images of the table under the square's symmetries,
    // all eight different.
    const Search any(8, false);
    REQUIRE(Images(table).size() == 8);
    REQUIRE(Fillings(any, 8) == Images(table));
    REQUIRE(Fillings(any, 7).size() == 40);
    for (size_t n = 1; n <= 6; ++n) { REQUIRE(Fillings(any, n).empty()); }

    // None of them has all its elements between two horizontal faces.
    for (const std::vector<Hex>& hexes : any.found) {
        REQUIRE(std::any_of(hexes.begin(), hexes.end(), [](const Hex& h) {
            std::set<int> z;
            for (int p : h) { z.insert(At(p).z); }
            return z.size() > 2;
        }));
    }

    std::printf("doubling_enumeration_test: all checks passed\n");
    return 0;
}
