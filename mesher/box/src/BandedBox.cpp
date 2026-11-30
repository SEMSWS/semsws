// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/box/BandedBox.hpp"

#include "mesher/box/DoublingTemplate.hpp"
#include "mesher/common/BoxRules.hpp"
#include "mesher/common/InterfaceMarking.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace mesher::box {

using mfem::Element;
using mfem::Mesh;

int BoxSpec::TotalVerticalElements() const {
    int n = 0;
    for (const BoxBand& b : bands) n += b.elements;
    return n;
}

real_t BoxSpec::TotalThickness() const {
    real_t t = 0.0;
    for (const BoxBand& b : bands) t += b.thickness;
    return t;
}

namespace {

/// Vertical coordinate of node row `j`, counted upward from the bottom.
///
/// Walks the bands rather than interpolating over the whole height, so an
/// interface between two bands is placed exactly at the sum of the thicknesses
/// below it, whatever the element counts are. The last row of a band and the
/// first of the one above are the same row and get the same number once.
///
/// Within a band the node is placed as `z_base + (k / n) * thickness`, dividing
/// before multiplying -- the order MakeCartesian2D/3D uses. Reordering these two
/// operations changes the last bit, and with it whether a single-band box is
/// bit-identical to the mesh MFEM would have built.
std::vector<real_t> NodeHeights(const BoxSpec& spec) {
    std::vector<real_t> z;
    z.reserve(spec.TotalVerticalElements() + 1);

    const real_t z0 = spec.origin.back();
    z.push_back(z0);

    // bands are listed downward from the surface; stack them upward.
    real_t base = z0;
    for (auto it = spec.bands.rbegin(); it != spec.bands.rend(); ++it) {
        const int n = it->elements;
        for (int k = 1; k <= n; ++k) {
            z.push_back(base + (static_cast<real_t>(k) / n) * it->thickness);
        }
        base += it->thickness;
    }
    return z;
}

/// Element attribute of vertical element row `e`, counted upward from the
/// bottom. The band an element belongs to is decided when the row is laid down,
/// so no element can span an interface: that is the point of the whole layout.
std::vector<int> RowAttributes(const BoxSpec& spec) {
    std::vector<int> attr;
    attr.reserve(spec.TotalVerticalElements());
    for (auto it = spec.bands.rbegin(); it != spec.bands.rend(); ++it) {
        for (int k = 0; k < it->elements; ++k) attr.push_back(it->attribute);
    }
    return attr;
}

/// The bands as the rules shared with the solver's config see them.
BoxShape ShapeOf(const BoxSpec& spec) {
    BoxShape shape;
    shape.dim = spec.dim;
    shape.elements = {spec.nx};
    if (spec.dim == 3) { shape.elements.push_back(spec.ny); }
    for (const BoxBand& b : spec.bands) {
        shape.bands.push_back({b.name, static_cast<double>(b.thickness), b.elements, b.attribute,
                               b.is_fluid, b.double_below, !b.dry.empty(), b.dry_attribute});
    }
    return shape;
}

/// One stretch of the vertical axis with a single lateral resolution, or a
/// doubling slab. Produced bottom-up, which is the order the mesh is laid down
/// in; the spec lists bands the other way.
struct VSegment {
    bool is_slab = false;
    int  rows = 1;        ///< element rows; a slab is always two
    int  unit = 1;        ///< cell width above the segment, in fine units
    int  unit_below = 1;  ///< cell width below it; equals `unit` unless a slab
    int  attribute = 1;
    int  level0 = 0;      ///< index of the segment's lowest level
    const BoxBand* band = nullptr;   ///< the band it belongs to
};

/// Attribute of the element in lateral column `u` of segment `s`: the band's
/// own, unless the band runs dry there.
int ColumnAttribute(const VSegment& s, int u) {
    if (s.band && !s.band->dry.empty() && s.band->dry[u]) {
        return s.band->dry_attribute;
    }
    return s.attribute;
}

std::vector<VSegment> VerticalPlan(const BoxSpec& spec) {
    const std::vector<int> unit = BandUnits(ShapeOf(spec).bands);
    const int slab_rows = SlabRows(spec.dim);
    std::vector<VSegment> segs;
    int level = 0;
    // Bottom-up: the last band in the spec sits on the origin.
    for (int b = static_cast<int>(spec.bands.size()) - 1; b >= 0; --b) {
        const BoxBand& band = spec.bands[b];
        // The transition sits at the bottom of the band and costs its rows.
        if (band.double_below) {
            VSegment s;
            s.is_slab = true;
            s.rows = slab_rows;
            s.unit = unit[b];
            s.unit_below = unit[b] * 2;
            s.attribute = band.attribute;
            s.level0 = level;
            segs.push_back(s);
            level += slab_rows;
        }
        const int uniform_rows =
            band.elements - (band.double_below ? slab_rows : 0);
        if (uniform_rows > 0) {
            VSegment s;
            s.rows = uniform_rows;
            s.unit = unit[b];
            s.unit_below = unit[b];
            s.attribute = band.attribute;
            s.level0 = level;
            s.band = &band;
            segs.push_back(s);
            level += uniform_rows;
        }
    }
    return segs;
}

/// Lattice positions carrying a node at each level, and the elements between
/// them. Positions are integers in units of the finest cell, so a node is
/// identified exactly and never matched by coordinate tolerance -- there is no
/// tolerance to choose and no near-miss that could leave a crack.
Mesh Build2D(const BoxSpec& spec) {
    const int nx = spec.nx;
    const int nz = spec.TotalVerticalElements();
    const std::vector<real_t> z = NodeHeights(spec);
    const std::vector<VSegment> segs = VerticalPlan(spec);

    // --- which lattice positions exist at each level ----------------------
    std::vector<std::set<int>> level_nodes(nz + 1);
    auto add_uniform_level = [&](int level, int unit) {
        for (int u = 0; u <= nx; u += unit) level_nodes[level].insert(u);
    };

    for (const VSegment& s : segs) {
        if (s.is_slab) {
            add_uniform_level(s.level0, s.unit_below);      // coarse, below
            add_uniform_level(s.level0 + 2, s.unit);        // fine, above
            // Mid level: three nodes per block, none on the block join.
            const int w = s.unit;
            for (int u0 = 0; u0 < nx; u0 += 4 * w) {
                for (int k = 1; k <= 3; ++k) level_nodes[s.level0 + 1].insert(u0 + k * w);
            }
        } else {
            for (int r = 0; r <= s.rows; ++r) add_uniform_level(s.level0 + r, s.unit);
        }
    }

    // --- number them, levels ascending and left to right within a level ---
    // With no doubling every level holds the same nx + 1 positions, so this is
    // MakeCartesian2D's numbering, i + j * (nx + 1). The control test depends
    // on that and would notice if the order here changed.
    std::map<std::pair<int, int>, int> id;   // (level, u) -> vertex
    int nv = 0;
    for (int j = 0; j <= nz; ++j) nv += static_cast<int>(level_nodes[j].size());

    int ne = 0, nbe = 0;
    for (const VSegment& s : segs) {
        if (s.is_slab) {
            ne += (nx / (4 * s.unit)) * kBlockQuads2D;
            nbe += 2;              // one full-height edge on each side
        } else {
            ne += (nx / s.unit) * s.rows;
            nbe += 2 * s.rows;
        }
    }
    nbe += static_cast<int>(level_nodes[0].size()) - 1;    // bottom
    nbe += static_cast<int>(level_nodes[nz].size()) - 1;   // top

    Mesh mesh(2, nv, ne, nbe, 2);
    for (int j = 0; j <= nz; ++j) {
        for (int u : level_nodes[j]) {
            id[{j, u}] = mesh.AddVertex(
                spec.origin[0] + (static_cast<real_t>(u) / nx) * spec.sx, z[j]);
        }
    }
    auto vtx = [&](int u, int j) {
        auto it = id.find({j, u});
        MFEM_VERIFY(it != id.end(),
                    "no node at lattice position u=" << u << " level=" << j);
        return it->second;
    };

    // --- elements ---------------------------------------------------------
    for (const VSegment& s : segs) {
        if (s.is_slab) {
            const int w = s.unit;
            for (int u0 = 0; u0 < nx; u0 += 4 * w) {
                for (const BlockQuad2D& q : kDoublingBlock2D) {
                    const int ind[4] = {
                        vtx(u0 + q.u[0] * w, s.level0 + q.h[0]),
                        vtx(u0 + q.u[1] * w, s.level0 + q.h[1]),
                        vtx(u0 + q.u[2] * w, s.level0 + q.h[2]),
                        vtx(u0 + q.u[3] * w, s.level0 + q.h[3])};
                    mesh.AddQuad(ind, s.attribute);
                }
            }
        } else {
            for (int r = 0; r < s.rows; ++r) {
                const int j = s.level0 + r;
                for (int u = 0; u < nx; u += s.unit) {
                    const int ind[4] = {vtx(u, j), vtx(u + s.unit, j),
                                        vtx(u + s.unit, j + 1), vtx(u, j + 1)};
                    mesh.AddQuad(ind, ColumnAttribute(s, u));
                }
            }
        }
    }

    // Boundary, in MakeCartesian2D's order and with its attributes. MFEM writes
    // bottom and top from one loop but into boundary[i] and boundary[nx + i],
    // so they are four consecutive blocks -- bottom, top, left, right -- not
    // two interleaved pairs. The segment orientations are MFEM's too: they wind
    // counter-clockwise around the domain, which is what points the outward
    // normals outward.
    //
    // The sides do not simply follow the element rows. A doubling slab presents
    // one edge running its full height, because the block carries no node at
    // the mid level on its outer faces -- that absence is what lets blocks meet
    // each other, and it applies at the ends of the row too. Emitting two
    // segments there would put a vertex on the face that no element has, and
    // the face would not close.
    auto span = [&](const std::set<int>& s) {
        std::vector<int> v(s.begin(), s.end());
        return v;
    };

    const std::vector<int> bottom = span(level_nodes[0]);
    for (std::size_t i = 0; i + 1 < bottom.size(); ++i) {
        mesh.AddBdrSegment(vtx(bottom[i], 0), vtx(bottom[i + 1], 0), 1);
    }
    const std::vector<int> top = span(level_nodes[nz]);
    for (std::size_t i = 0; i + 1 < top.size(); ++i) {
        mesh.AddBdrSegment(vtx(top[i + 1], nz), vtx(top[i], nz), 3);
    }
    for (const VSegment& s : segs) {
        if (s.is_slab) {
            mesh.AddBdrSegment(vtx(0, s.level0 + 2), vtx(0, s.level0), 4);
        } else {
            for (int r = 0; r < s.rows; ++r) {
                const int j = s.level0 + r;
                mesh.AddBdrSegment(vtx(0, j + 1), vtx(0, j), 4);
            }
        }
    }
    for (const VSegment& s : segs) {
        if (s.is_slab) {
            mesh.AddBdrSegment(vtx(nx, s.level0), vtx(nx, s.level0 + 2), 2);
        } else {
            for (int r = 0; r < s.rows; ++r) {
                const int j = s.level0 + r;
                mesh.AddBdrSegment(vtx(nx, j), vtx(nx, j + 1), 2);
            }
        }
    }

    mesh.FinalizeTopology();
    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    return mesh;
}

/// Lattice node, (u, v, level), all integers in units of the finest cell.
using Node3 = std::array<int, 3>;

Mesh Build3D(const BoxSpec& spec) {
    const int nx = spec.nx;
    const int ny = spec.ny;
    const int nz = spec.TotalVerticalElements();
    const std::vector<real_t> z = NodeHeights(spec);
    const std::vector<VSegment> segs = VerticalPlan(spec);

    bool any_doubling = false;
    for (const BoxBand& b : spec.bands) any_doubling |= b.double_below;

    // --- the elements, as lattice nodes, before anything is numbered --------
    // Collected first so the node set is exactly what the elements use. On a
    // slab that is the honest way round: deriving which positions a mirrored
    // block leaves behind, and then trusting the derivation to agree with the
    // block table, is how a face ends up with a vertex no element has.
    std::vector<std::pair<std::array<Node3, 8>, int>> elems;

    for (const VSegment& s : segs) {
        if (s.is_slab) {
            const int w = s.unit;                 // fine cell width
            const int cw = s.unit_below;          // coarse cell width
            for (int j = 0; j * cw < ny; ++j) {
                for (int i = 0; i * cw < nx; ++i) {
                    const bool flip_u = (i % 2) != 0;
                    const bool flip_v = (j % 2) != 0;
                    for (const BlockHex3D& hex : kDoublingBlock3D) {
                        std::array<Node3, 8> corners{};
                        for (int c = 0; c < 8; ++c) {
                            int bu, bv, bh;
                            BlockVertex3D(hex, c, flip_u, flip_v, bu, bv, bh);
                            corners[c] = {i * cw + bu * w, j * cw + bv * w,
                                          s.level0 + bh};
                        }
                        elems.push_back({corners, s.attribute});
                    }
                }
            }
        } else {
            const int w = s.unit;
            for (int r = 0; r < s.rows; ++r) {
                const int k = s.level0 + r;
                for (int j = 0; j < ny; j += w) {
                    for (int i = 0; i < nx; i += w) {
                        const std::array<Node3, 8> c = {{
                            {i,     j,     k},     {i + w, j,     k},
                            {i + w, j + w, k},     {i,     j + w, k},
                            {i,     j,     k + 1}, {i + w, j,     k + 1},
                            {i + w, j + w, k + 1}, {i,     j + w, k + 1}}};
                        elems.push_back({c, s.attribute});
                    }
                }
            }
        }
    }

    // --- number the nodes, levels ascending then v then u -------------------
    // With no doubling every level carries the same (nx+1)(ny+1) positions, so
    // this is MakeCartesian3D's numbering, i + (j + k(ny+1))(nx+1). The control
    // test rests on that and would notice a change here.
    std::set<Node3> all;
    for (const auto& [c, a] : elems) for (const Node3& n : c) all.insert(n);

    std::map<Node3, int> id;
    Mesh mesh(3, static_cast<int>(all.size()), static_cast<int>(elems.size()),
              /*NBdrElem=*/0, 3);
    {
        // std::set orders by (u, v, level); we want level outermost.
        std::vector<Node3> sorted(all.begin(), all.end());
        std::sort(sorted.begin(), sorted.end(),
                  [](const Node3& a, const Node3& b) {
                      if (a[2] != b[2]) return a[2] < b[2];
                      if (a[1] != b[1]) return a[1] < b[1];
                      return a[0] < b[0];
                  });
        for (const Node3& n : sorted) {
            id[n] = mesh.AddVertex(
                spec.origin[0] + (static_cast<real_t>(n[0]) / nx) * spec.sx,
                spec.origin[1] + (static_cast<real_t>(n[1]) / ny) * spec.sy,
                z[n[2]]);
        }
    }
    auto vtx = [&](int i, int j, int k) {
        auto it = id.find(Node3{i, j, k});
        MFEM_VERIFY(it != id.end(), "no node at lattice position ("
                    << i << ", " << j << ", " << k << ")");
        return it->second;
    };

    for (const auto& [c, attr] : elems) {
        int ind[8];
        for (int n = 0; n < 8; ++n) ind[n] = vtx(c[n][0], c[n][1], c[n][2]);
        mesh.AddHex(ind, attr);
    }

    if (!any_doubling) {
        // Faces in MakeCartesian3D's order -- bottom, top, left, right, front,
        // back -- with its attributes and its vertex windings, so a box with no
        // transition is that mesh exactly.
        for (int j = 0; j < ny; ++j) {           // bottom, 1
            for (int i = 0; i < nx; ++i) {
                const int ind[4] = {vtx(i, j, 0), vtx(i, j + 1, 0),
                                    vtx(i + 1, j + 1, 0), vtx(i + 1, j, 0)};
                mesh.AddBdrQuad(ind, 1);
            }
        }
        for (int j = 0; j < ny; ++j) {           // top, 6
            for (int i = 0; i < nx; ++i) {
                const int ind[4] = {vtx(i, j, nz), vtx(i + 1, j, nz),
                                    vtx(i + 1, j + 1, nz), vtx(i, j + 1, nz)};
                mesh.AddBdrQuad(ind, 6);
            }
        }
        for (int k = 0; k < nz; ++k) {           // left, 5
            for (int j = 0; j < ny; ++j) {
                const int ind[4] = {vtx(0, j, k), vtx(0, j, k + 1),
                                    vtx(0, j + 1, k + 1), vtx(0, j + 1, k)};
                mesh.AddBdrQuad(ind, 5);
            }
        }
        for (int k = 0; k < nz; ++k) {           // right, 3
            for (int j = 0; j < ny; ++j) {
                const int ind[4] = {vtx(nx, j, k), vtx(nx, j + 1, k),
                                    vtx(nx, j + 1, k + 1), vtx(nx, j, k + 1)};
                mesh.AddBdrQuad(ind, 3);
            }
        }
        for (int i = 0; i < nx; ++i) {           // front, 2
            for (int k = 0; k < nz; ++k) {
                const int ind[4] = {vtx(i, 0, k), vtx(i + 1, 0, k),
                                    vtx(i + 1, 0, k + 1), vtx(i, 0, k + 1)};
                mesh.AddBdrQuad(ind, 2);
            }
        }
        for (int i = 0; i < nx; ++i) {           // back, 4
            for (int k = 0; k < nz; ++k) {
                const int ind[4] = {vtx(i, ny, k), vtx(i, ny, k + 1),
                                    vtx(i + 1, ny, k + 1), vtx(i + 1, ny, k)};
                mesh.AddBdrQuad(ind, 4);
            }
        }
    } else {
        // With a transition the sides no longer follow the element rows, so
        // take the faces the elements actually leave open: a
        // face used by one element is on the boundary, and where it is says
        // which attribute it carries.
        //
        // The winding is left to MFEM. Finalize's CheckBdrElementOrientation
        // aligns each boundary element with its mesh face, so only the vertex
        // set and the attribute have to be right here.
        std::map<std::array<int, 4>, std::pair<std::array<int, 4>, int>> faces;
        for (const auto& [c, attr] : elems) {
            (void)attr;
            for (const auto& f : kHexFaces) {
                std::array<int, 4> quad = {
                    vtx(c[f[0]][0], c[f[0]][1], c[f[0]][2]),
                    vtx(c[f[1]][0], c[f[1]][1], c[f[1]][2]),
                    vtx(c[f[2]][0], c[f[2]][1], c[f[2]][2]),
                    vtx(c[f[3]][0], c[f[3]][1], c[f[3]][2])};
                std::array<int, 4> key = quad;
                std::sort(key.begin(), key.end());
                auto it = faces.find(key);
                if (it == faces.end()) {
                    faces[key] = {quad, 1};
                } else {
                    it->second.second++;
                }
            }
        }

        const real_t x_lo = spec.origin[0], x_hi = x_lo + spec.sx;
        const real_t y_lo = spec.origin[1], y_hi = y_lo + spec.sy;
        const real_t z_lo = z.front(), z_hi = z.back();
        const real_t eps = 1e-9 * std::max({spec.sx, spec.sy,
                                            spec.TotalThickness()});
        for (const auto& [key, val] : faces) {
            if (val.second != 1) continue;
            const std::array<int, 4>& quad = val.first;
            real_t cx = 0.0, cy = 0.0, cz = 0.0;
            for (int n : quad) {
                const real_t* p = mesh.GetVertex(n);
                cx += p[0]; cy += p[1]; cz += p[2];
            }
            cx /= 4; cy /= 4; cz /= 4;
            int attr = 0;
            if (std::fabs(cz - z_lo) < eps)      attr = 1;   // bottom
            else if (std::fabs(cz - z_hi) < eps) attr = 6;   // top
            else if (std::fabs(cy - y_lo) < eps) attr = 2;   // front
            else if (std::fabs(cy - y_hi) < eps) attr = 4;   // back
            else if (std::fabs(cx - x_hi) < eps) attr = 3;   // right
            else if (std::fabs(cx - x_lo) < eps) attr = 5;   // left
            MFEM_VERIFY(attr != 0,
                        "an open face sits inside the box, at ("
                        << cx << ", " << cy << ", " << cz << "); the "
                        "transition did not close");
            mesh.AddBdrQuad(quad.data(), attr);
        }
    }

    mesh.FinalizeTopology();
    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    return mesh;
}

}  // namespace

std::string ValidateBoxSpec(const BoxSpec& spec) {
    std::ostringstream err;
    if (spec.dim != 2 && spec.dim != 3) {
        err << "dim must be 2 or 3, got " << spec.dim;
        return err.str();
    }
    if (static_cast<int>(spec.origin.size()) != spec.dim) {
        err << "origin must have " << spec.dim << " entries, got "
            << spec.origin.size();
        return err.str();
    }
    if (spec.nx < 1) { return "nx must be at least 1"; }
    if (spec.sx <= 0.0) { return "sx must be positive"; }
    if (spec.dim == 3) {
        if (spec.ny < 1) { return "ny must be at least 1"; }
        if (spec.sy <= 0.0) { return "sy must be positive"; }
    }
    if (spec.bands.empty()) { return "at least one band is required"; }

    // Attributes must be positive: MFEM's marker arrays are sized by
    // attributes.Max() and indexed at attr - 1, and the solver does the same
    // for Dirichlet and absorbing sides.
    for (std::size_t i = 0; i < spec.bands.size(); ++i) {
        const BoxBand& b = spec.bands[i];
        if (b.thickness <= 0.0) {
            err << "band " << i << " thickness must be positive, got "
                << b.thickness;
            return err.str();
        }
        if (b.elements < 1) {
            err << "band " << i << " must have at least one element row, got "
                << b.elements;
            return err.str();
        }
        if (b.attribute < 1) {
            err << "band " << i << " attribute must be at least 1, got "
                << b.attribute;
            return err.str();
        }
    }

    for (std::size_t i = 0; i < spec.bands.size(); ++i) {
        const BoxBand& b = spec.bands[i];
        if (!b.dry.empty() && static_cast<int>(b.dry.size()) != spec.nx) {
            err << "band " << i << " marks " << b.dry.size()
                << " columns dry or wet, but the box has nx = " << spec.nx;
            return err.str();
        }
    }
    return CheckBoxShape(ShapeOf(spec));
}

namespace {

mfem::Array<int> AsArray(const std::set<int>& s) {
    mfem::Array<int> a(static_cast<int>(s.size()));
    int i = 0;
    for (int v : s) a[i++] = v;
    return a;
}

/// Name the attributes, so the mesh says what its numbers are for.
///
/// Without this a mesh states "these elements are attribute 1" and nothing
/// more, and a config has to declare independently that 1 is the fluid. The two
/// can disagree with no error anywhere -- the run simply solves the wrong
/// problem. A name cannot drift silently: a wrong one is a lookup that fails.
///
/// The element sets come from the bands' own fluid flag rather than from
/// anything the user writes twice. A band is fluid or it is not, and the set is
/// that fact collected.
void NameTheAttributes(Mesh& mesh, const BoxSpec& spec) {
    std::set<int> fluid, solid;
    for (const BoxBand& b : spec.bands) {
        (b.is_fluid ? fluid : solid).insert(b.attribute);
    }
    if (!fluid.empty()) {
        mesh.attribute_sets.SetAttributeSet("fluid", AsArray(fluid));
    }
    if (!solid.empty()) {
        mesh.attribute_sets.SetAttributeSet("solid", AsArray(solid));
    }

    // Boundary names follow BoundaryUtils' numbering, which this mesher already
    // reproduces; naming them costs nothing and lets a config say what it means.
    const bool three = spec.dim == 3;
    auto one = [&](const char* name, int attr) {
        mesh.bdr_attribute_sets.SetAttributeSet(name, AsArray({attr}));
    };
    one("bottom", 1);
    one("free_surface", three ? 6 : 3);
    if (three) {
        one("front", 2); one("right", 3); one("back", 4); one("left", 5);
        mesh.bdr_attribute_sets.SetAttributeSet("lateral",
                                                AsArray({2, 3, 4, 5}));
        mesh.bdr_attribute_sets.SetAttributeSet("absorbing",
                                                AsArray({1, 2, 3, 4, 5}));
        mesh.bdr_attribute_sets.SetAttributeSet("outer",
                                                AsArray({1, 2, 3, 4, 5, 6}));
    } else {
        one("right", 2); one("left", 4);
        mesh.bdr_attribute_sets.SetAttributeSet("lateral", AsArray({2, 4}));
        mesh.bdr_attribute_sets.SetAttributeSet("absorbing", AsArray({1, 2, 4}));
        mesh.bdr_attribute_sets.SetAttributeSet("outer", AsArray({1, 2, 3, 4}));
    }

    // Two of these names earn their place by changing with the dimension:
    // `absorbing` is three sides in 2D and five in 3D, `outer` is four and six.
    // A config naming them does not have to be edited when the dimension does,
    // which listing the sides one by one would require.
    //
    // `absorbing` states an intent rather than a place, unlike `lateral` or
    // `free_surface`: it is the set a regional run damps on, which is every
    // side except the free surface. `outer` is the whole boundary, and is the
    // Dirichlet-shaped counterpart -- a rigid box says `dirichlet: [outer]`.
    // Anything more particular than those two is problem-specific, and the
    // individual sides are named for exactly that.
}

/**
 * @brief Give every band boundary a boundary element, and a name.
 *
 * The rule is the one both meshers share (mesher/common/InterfaceMarking.hpp):
 * one boundary attribute per pair of bands that meet, `base of <band above>`,
 * and `fluid_solid` over every interface between a fluid and a solid. The
 * bands are listed from the surface down, which is the order it wants. That
 * the marked face keeps an element on each side is measured in
 * test/unit/interior_boundary_test.
 */
void MarkBandInterfaces(Mesh& mesh, const BoxSpec& spec) {
    std::vector<mesher::common::InterfaceLayer> top_down;
    top_down.reserve(spec.bands.size());
    for (const BoxBand& b : spec.bands) {
        top_down.push_back({b.attribute, b.name, b.is_fluid});
    }
    mesher::common::MarkLayerInterfaces(mesh, top_down);
}

}  // namespace

Mesh BuildLayeredBox(const BoxSpec& spec) {
    const std::string err = ValidateBoxSpec(spec);
    MFEM_VERIFY(err.empty(), "invalid BoxSpec: " << err);
    Mesh mesh = spec.dim == 2 ? Build2D(spec) : Build3D(spec);
    MarkBandInterfaces(mesh, spec);
    NameTheAttributes(mesh, spec);
    if (spec.geometry_order > 1) {
        // Continuous, so the geometry is watertight: shared edge and face nodes
        // are one degree of freedom rather than two that happen to agree.
        mesh.SetCurvature(spec.geometry_order, /*discont=*/false, spec.dim,
                          mfem::Ordering::byVDIM);
    }
    return mesh;
}

}  // namespace mesher::box
