// SPDX-License-Identifier: GPL-3.0-or-later
// banded_box_test — the control, first.
//
// A layered box with one band and no deformation must be the mesh
// Mesh::MakeCartesian2D / MakeCartesian3D would have built: the same vertices
// in the same order at the same bits, the same elements, the same boundary
// attributes. Nothing else in this mesher means anything until that holds.
//
// Bit-identical rather than close: the coordinate is placed as
// (k / n) * thickness, and writing it as k * (thickness / n) instead changes
// the last bit. Comparing with a tolerance would accept the second spelling,
// and then the first mesh with bands and relief on it would differ from the
// Cartesian one for a reason nobody could name.
//
// After the control, what the layout is for: element boundaries land on band
// interfaces by construction, so no element spans a material discontinuity.
// That is the property the whole design exists to provide, and it is checkable
// straight off the mesh.

#include "mesher/box/BandedBox.hpp"

// The solver's own name-to-attribute map. Header-only, so including it here
// costs the mesher no dependency: the library still links MFEM and nothing
// else, and only the test knows both sides of the contract.
#include "common/BoundaryUtils.hpp"

#include <mfem.hpp>

#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using mesher::box::BoxBand;
using mesher::box::BoxSpec;
using mfem::Element;
using mfem::Mesh;
using mfem::real_t;

/// The floor a relative tolerance can be asked for here.
///
/// This file has its own REQUIRE rather than the shared one, and so needs its
/// own copy of this: mfem's real_t is float under MFEM_USE_SINGLE, where a
/// unit in the last place is 1.2e-7 and the 1e-9 written below is not a tight
/// check but an impossible one.
inline double SemTestTol(double written) {
    const double floor_ = 16.0 * static_cast<double>(
        std::numeric_limits<mfem::real_t>::epsilon());
    return written > floor_ ? written : floor_;
}

#define REQUIRE(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

namespace {

/// Same mesh, entry by entry. Coordinates are compared as bits.
void RequireSameMesh(Mesh& got, Mesh& want, const char* what) {
    REQUIRE(got.Dimension() == want.Dimension());
    REQUIRE(got.SpaceDimension() == want.SpaceDimension());
    REQUIRE(got.GetNV() == want.GetNV());
    REQUIRE(got.GetNE() == want.GetNE());
    REQUIRE(got.GetNBE() == want.GetNBE());

    const int sdim = want.SpaceDimension();
    for (int v = 0; v < want.GetNV(); ++v) {
        const real_t* a = got.GetVertex(v);
        const real_t* b = want.GetVertex(v);
        for (int d = 0; d < sdim; ++d) {
            if (a[d] != b[d]) {
                std::fprintf(stderr,
                             "FAIL %s: vertex %d component %d: %.17g != %.17g\n",
                             what, v, d, static_cast<double>(a[d]),
                             static_cast<double>(b[d]));
                std::exit(1);
            }
        }
    }

    mfem::Array<int> va, vb;
    for (int e = 0; e < want.GetNE(); ++e) {
        REQUIRE(got.GetAttribute(e) == want.GetAttribute(e));
        REQUIRE(got.GetElementType(e) == want.GetElementType(e));
        got.GetElementVertices(e, va);
        want.GetElementVertices(e, vb);
        REQUIRE(va.Size() == vb.Size());
        for (int i = 0; i < va.Size(); ++i) REQUIRE(va[i] == vb[i]);
    }

    for (int b = 0; b < want.GetNBE(); ++b) {
        REQUIRE(got.GetBdrAttribute(b) == want.GetBdrAttribute(b));
        got.GetBdrElementVertices(b, va);
        want.GetBdrElementVertices(b, vb);
        REQUIRE(va.Size() == vb.Size());
        for (int i = 0; i < va.Size(); ++i) REQUIRE(va[i] == vb[i]);
    }
    std::printf("  %s: %d vertices, %d elements, %d boundary -- identical\n",
                what, want.GetNV(), want.GetNE(), want.GetNBE());
}

void TestMatchesCartesian2D() {
    const int nx = 5, nz = 3;
    const real_t sx = 2000.0, sz = 900.0;

    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, 0.0};
    spec.sx = sx;
    spec.nx = nx;
    // Order 1 on purpose: MakeCartesian builds a straight-sided mesh with
    // no Nodes, and the control is about the lattice. The default is 2.
    spec.geometry_order = 1;
    spec.bands.push_back(BoxBand{sz, nz, 1, false, "only"});

    Mesh got = mesher::box::BuildLayeredBox(spec);
    Mesh want = Mesh::MakeCartesian2D(nx, nz, Element::QUADRILATERAL,
                                      /*generate_edges=*/false, sx, sz,
                                      /*sfc_ordering=*/false);
    RequireSameMesh(got, want, "2D vs MakeCartesian2D");
}

void TestMatchesCartesian3D() {
    const int nx = 3, ny = 2, nz = 4;
    const real_t sx = 1600.0, sy = 800.0, sz = 1200.0;

    BoxSpec spec;
    spec.dim = 3;
    spec.origin = {0.0, 0.0, 0.0};
    spec.sx = sx;
    spec.sy = sy;
    spec.nx = nx;
    spec.ny = ny;
    // Order 1 on purpose: MakeCartesian builds a straight-sided mesh with
    // no Nodes, and the control is about the lattice. The default is 2.
    spec.geometry_order = 1;
    spec.bands.push_back(BoxBand{sz, nz, 1, false, "only"});

    Mesh got = mesher::box::BuildLayeredBox(spec);
    Mesh want = Mesh::MakeCartesian3D(nx, ny, nz, Element::HEXAHEDRON,
                                      sx, sy, sz, /*sfc_ordering=*/false);
    RequireSameMesh(got, want, "3D vs MakeCartesian3D");
}

/// Vertical extent of an element, from its vertex coordinates.
void ElementZRange(Mesh& mesh, int e, real_t& lo, real_t& hi) {
    mfem::Array<int> v;
    mesh.GetElementVertices(e, v);
    const int zc = mesh.SpaceDimension() - 1;
    lo = hi = mesh.GetVertex(v[0])[zc];
    for (int i = 1; i < v.Size(); ++i) {
        const real_t z = mesh.GetVertex(v[i])[zc];
        if (z < lo) lo = z;
        if (z > hi) hi = z;
    }
}

/// No element may span a band interface: that is what puts a discontinuity on
/// an element boundary instead of inside one, and it is the reason the vertical
/// axis is described as bands at all.
void TestNoElementSpansAnInterface() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -3000.0};
    spec.sx = 4000.0;
    spec.nx = 4;
    // top-down: 200 m of sediment, 1300 m of crust, 1500 m of basement.
    spec.bands.push_back(BoxBand{200.0, 2, 1, false, "sediment"});
    spec.bands.push_back(BoxBand{1300.0, 5, 2, false, "crust"});
    spec.bands.push_back(BoxBand{1500.0, 3, 3, false, "basement"});

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    REQUIRE(mesh.GetNE() == 4 * (2 + 5 + 3));

    // Interfaces, as absolute heights from the bottom up.
    const std::vector<real_t> interfaces = {-3000.0 + 1500.0,
                                            -3000.0 + 1500.0 + 1300.0};

    for (int e = 0; e < mesh.GetNE(); ++e) {
        real_t lo, hi;
        ElementZRange(mesh, e, lo, hi);
        for (real_t zi : interfaces) {
            if (lo < zi && zi < hi) {
                std::fprintf(stderr,
                             "FAIL element %d spans interface %.17g "
                             "(z from %.17g to %.17g)\n",
                             e, static_cast<double>(zi),
                             static_cast<double>(lo), static_cast<double>(hi));
                std::exit(1);
            }
        }
    }

    // And each element carries the attribute of the band it sits in.
    for (int e = 0; e < mesh.GetNE(); ++e) {
        real_t lo, hi;
        ElementZRange(mesh, e, lo, hi);
        const real_t mid = 0.5 * (lo + hi);
        const int expect = (mid > interfaces[1]) ? 1
                         : (mid > interfaces[0]) ? 2 : 3;
        REQUIRE(mesh.GetAttribute(e) == expect);
    }

    std::printf("  bands: %d elements, 3 attributes, no element spans an "
                "interface\n", mesh.GetNE());
}

/// The heights the bands ask for are the heights that come out. Placed with the
/// same divide-then-multiply as MakeCartesian, so a band boundary is exactly
/// the sum of the thicknesses below it.
void TestBandBoundariesAreExact() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, 0.0};
    spec.sx = 1.0;
    spec.nx = 1;
    spec.bands.push_back(BoxBand{300.0, 3, 1, false, "upper"});
    spec.bands.push_back(BoxBand{700.0, 7, 2, false, "lower"});

    Mesh mesh = mesher::box::BuildLayeredBox(spec);

    std::set<real_t> heights;
    for (int v = 0; v < mesh.GetNV(); ++v) heights.insert(mesh.GetVertex(v)[1]);
    REQUIRE(heights.count(0.0) == 1);
    REQUIRE(heights.count(700.0) == 1);     // the interface
    REQUIRE(heights.count(1000.0) == 1);    // the top
    std::printf("  interface at 700 and top at 1000 land exactly\n");
}

/// Centre of a boundary element, per coordinate.
void BdrCentre(Mesh& mesh, int b, std::vector<real_t>& c) {
    mfem::Array<int> v;
    mesh.GetBdrElementVertices(b, v);
    const int sdim = mesh.SpaceDimension();
    c.assign(sdim, 0.0);
    for (int i = 0; i < v.Size(); ++i) {
        const real_t* p = mesh.GetVertex(v[i]);
        for (int d = 0; d < sdim; ++d) c[d] += p[d];
    }
    for (int d = 0; d < sdim; ++d) c[d] /= v.Size();
}

/// Every boundary face carries the attribute its position says it should, and
/// every face of the box is covered.
///
/// This is what the absorbing boundary rests on, and it rests on it silently.
/// `GetABCBoundaryAttributes` takes side *names* and maps them through
/// BoundaryUtils; CerjanABC then hardcodes the same table again and applies the
/// taper by position relative to the global bounding box. So a mesh that put
/// attribute 2 on the left would be damped on the right, with no error --
/// the sponge would simply be in the wrong place. The single-band control
/// compares against MakeCartesian and would catch it there; with bands, and
/// later with doubling changing how many faces a side has, nothing else does.
/// Which side of the box a point is on, by *name*, or empty if none.
///
/// Names, not numbers, so the expected attribute comes from the solver's own
/// `ParseBoundarySide` below rather than from a third hand-written copy of the
/// table. The convention already lives in two places -- BoundaryUtils and the
/// mesher -- and a test that spells it out a third time can agree with a
/// mistake instead of catching it. This is the half of the mesh->solver
/// contract that can be checked without running the solver.
std::string SideNameOf(const BoxSpec& spec, const std::vector<real_t>& c) {
    const real_t eps = 1e-9;
    const int zc = spec.dim - 1;
    const real_t z_lo = spec.origin[zc];
    const real_t z_hi = z_lo + spec.TotalThickness();
    const real_t x_lo = spec.origin[0], x_hi = x_lo + spec.sx;
    if (std::fabs(c[zc] - z_lo) < eps) return "bottom";
    if (std::fabs(c[zc] - z_hi) < eps) return "top";
    if (spec.dim == 3) {
        const real_t y_lo = spec.origin[1], y_hi = y_lo + spec.sy;
        if (std::fabs(c[1] - y_lo) < eps) return "front";
        if (std::fabs(c[1] - y_hi) < eps) return "back";
    }
    if (std::fabs(c[0] - x_hi) < eps) return "right";
    if (std::fabs(c[0] - x_lo) < eps) return "left";
    return {};
}

/// The attribute the solver would look for when a config names this side.
/// `boundary.absorbing.sides` accepts names only, and ConfigLoaders resolves
/// them through exactly this function, so a mesh that disagrees with it damps
/// the wrong face and still runs.
int ExpectedAttribute(const std::string& side, int dim) {
    const int a = SEM::ParseBoundarySide(side, dim);
    REQUIRE(a > 0);
    return a;
}

void CheckBoundary(const BoxSpec& spec, const char* what) {
    Mesh mesh = mesher::box::BuildLayeredBox(spec);

    std::vector<int> counts(8, 0);
    std::vector<real_t> c;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        // Band interfaces are boundary elements too, and they are inside the
        // box by construction. They carry attributes past the six sides, which
        // is how they are told apart from a side that has gone astray.
        if (mesh.GetBdrAttribute(b) > 2 * spec.dim) { continue; }

        BdrCentre(mesh, b, c);
        const std::string side = SideNameOf(spec, c);
        if (side.empty()) {
            std::fprintf(stderr, "FAIL %s boundary element %d is on no side "
                         "of the box\n", what, b);
            std::exit(1);
        }
        const int expect = ExpectedAttribute(side, spec.dim);
        if (mesh.GetBdrAttribute(b) != expect) {
            std::fprintf(stderr,
                         "FAIL %s boundary element %d is on the %s and has "
                         "attribute %d; the solver looks for %d there\n",
                         what, b, side.c_str(), mesh.GetBdrAttribute(b),
                         expect);
            std::exit(1);
        }
        counts[expect]++;
    }

    // Fully covered, and no more than covered. The counts follow the spec: a
    // doubling halves the cells below it, and presents one full-height edge on
    // each side in place of the two the rows would have had.
    const int nz = spec.TotalVerticalElements();
    if (spec.dim == 2) {
        int coarsening = 1;
        int side_segments = 0;
        for (const BoxBand& b : spec.bands) {
            side_segments += b.elements - (b.double_below ? 1 : 0);
            if (b.double_below) coarsening *= 2;
        }
        REQUIRE(counts[1] == spec.nx / coarsening);   // bottom, coarsest
        REQUIRE(counts[3] == spec.nx);                // top, finest
        REQUIRE(counts[2] == side_segments);          // right
        REQUIRE(counts[4] == side_segments);          // left
        // The sides only: interfaces are boundary elements as well, and their
        // count depends on the bands.
        REQUIRE(counts[1] + counts[3] + counts[2] + counts[4] ==
                spec.nx / coarsening + spec.nx + 2 * side_segments);
    } else {
        int coarsening = 1;
        for (const BoxBand& b : spec.bands) if (b.double_below) coarsening *= 2;
        // The horizontal faces scale with the lateral coarsening; the vertical
        // ones are whatever the transition leaves, so they are compared against
        // the mesh rather than predicted here -- the point of this check is the
        // attribute on each face, which was verified one by one above.
        REQUIRE(counts[1] ==
                (spec.nx / coarsening) * (spec.ny / coarsening));  // bottom
        REQUIRE(counts[6] == spec.nx * spec.ny);                   // top
        // The six sides account for every boundary element that is not on a
        // band interface; the interfaces are counted separately below.
        int total = 0;
        for (int a = 1; a <= 6; ++a) total += counts[a];
        int on_sides = 0;
        for (int b = 0; b < mesh.GetNBE(); ++b) {
            if (mesh.GetBdrAttribute(b) <= 6) on_sides++;
        }
        REQUIRE(total == on_sides);
        if (coarsening == 1) {
            REQUIRE(counts[2] == spec.nx * nz);
            REQUIRE(counts[3] == spec.ny * nz);
            REQUIRE(counts[2] == counts[4]);
            REQUIRE(counts[3] == counts[5]);
        } else {
            // The four vertical walls need not agree. Blocks alternate their
            // mirroring, and a block's lateral face pattern cannot be
            // mirror-symmetric -- that is the parity obstruction the block
            // exists around -- so a wall meeting mirrored blocks is cut
            // differently from the wall opposite. Both are conforming and both
            // are fully covered, which is what was checked face by face above;
            // only the counts differ.
            std::printf("      walls: front %d back %d, right %d left %d "
                        "(mirroring makes opposite walls differ)\n",
                        counts[2], counts[4], counts[3], counts[5]);
        }
    }

    // A side's boundary element is on a face with nothing behind it; an
    // interface's is on a face with an element on each side. Both directions
    // are asserted, because getting either wrong is silent: a side on an
    // interior face would expose the inside of the box, and an interface on an
    // exterior one would be a side wearing the wrong number. An interface
    // is marked so that it keeps one number through a coupled run's cut.
    int on_sides = 0, on_interfaces = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        const int f = mesh.GetBdrElementFaceIndex(b);
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        REQUIRE(e1 >= 0);
        if (mesh.GetBdrAttribute(b) > 2 * spec.dim) {
            REQUIRE(e2 >= 0);
            on_interfaces++;
        } else {
            REQUIRE(e2 < 0);
            on_sides++;
        }
    }

    std::printf("  %s boundary: %d on the sides, %d on band interfaces\n",
                what, on_sides, on_interfaces);
}

void TestBoundaryAttributesFollowGeometry() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {-500.0, -2000.0};
    spec.sx = 3000.0;
    spec.nx = 6;
    spec.bands.push_back(BoxBand{400.0, 2, 1, false, "top"});
    spec.bands.push_back(BoxBand{900.0, 3, 2, false, "mid"});
    spec.bands.push_back(BoxBand{700.0, 4, 3, false, "bottom"});

    CheckBoundary(spec, "2D");

    BoxSpec spec3;
    spec3.dim = 3;
    spec3.origin = {-500.0, 100.0, -2000.0};
    spec3.sx = 3000.0;
    spec3.sy = 1200.0;
    spec3.nx = 3;
    spec3.ny = 2;
    spec3.bands.push_back(BoxBand{400.0, 2, 1, false, "top"});
    spec3.bands.push_back(BoxBand{900.0, 3, 2, false, "mid"});
    CheckBoundary(spec3, "3D");
}

/// A doubling saves what it claims, stays conforming, and keeps its boundary.
///
/// The element count is the point of the feature, so it is checked directly
/// rather than inferred: below the transition the rows are half as many cells
/// wide, and the slab itself costs six elements per block against the four a
/// pair of uniform rows would have used there.
void TestDoublingHalvesTheRowsBelow() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, 0.0};
    spec.sx = 4000.0;
    spec.nx = 8;                       // fine side; 8 is a multiple of 4
    // top-down: a fine band carrying the transition at its base, then a coarse
    // one below it.
    spec.bands.push_back(BoxBand{600.0, 4, 1, false, "upper", true});
    spec.bands.push_back(BoxBand{900.0, 3, 2, false, "lower", false});

    const std::string why = mesher::box::ValidateBoxSpec(spec);
    REQUIRE(why.empty());
    Mesh mesh = mesher::box::BuildLayeredBox(spec);

    // Upper band: 2 uniform rows of 8, plus a slab of 2 blocks x 6 quads.
    // Lower band: 3 rows of 4.
    const int expect = 2 * 8 + (8 / 4) * 6 + 3 * 4;
    REQUIRE(mesh.GetNE() == expect);

    // A uniform pair of rows there would have been 2 x 8 = 16 elements above
    // the transition and 2 x 8 below; the doubling makes the below-rows 4 wide.
    // Count the elements by which side of the transition their centre is on.
    const real_t z_trans = 900.0 + (600.0 / 4) * 2;   // two rows into the upper band
    int above = 0, below = 0;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        real_t lo, hi;
        ElementZRange(mesh, e, lo, hi);
        if (0.5 * (lo + hi) > z_trans) ++above; else ++below;
    }
    std::printf("  doubling: %d elements total, %d above the transition, "
                "%d below\n", mesh.GetNE(), above, below);
    REQUIRE(above == 2 * 8);

    // Conforming: no hanging nodes, so every interior face has two elements
    // and every face with one carries a boundary element.
    int interior = 0, exterior = 0;
    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e2 >= 0) ++interior; else ++exterior;
    }
    // Every open face carries a boundary element, and the boundary elements
    // that are not on an open face are the band interfaces, which are marked
    // on purpose.
    int on_open = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(b), &e1, &e2);
        if (e2 < 0) ++on_open;
    }
    REQUIRE(exterior == on_open);
    std::printf("  doubling: %d interior faces, %d exterior, %d boundary "
                "elements on open faces and %d on interfaces\n",
                interior, exterior, on_open, mesh.GetNBE() - on_open);

    // Euler, for a filling of a disc: V - E + F = 1.
    REQUIRE(mesh.GetNV() - mesh.GetNumFaces() + mesh.GetNE() == 1);

    // Positive Jacobian everywhere, which for straight-sided quads is the
    // statement that none of them is folded.
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mfem::IsoparametricTransformation T;
        mesh.GetElementTransformation(e, &T);
        const mfem::IntegrationRule& ir =
            mfem::IntRules.Get(mesh.GetElementBaseGeometry(e), 4);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
            T.SetIntPoint(&ir.IntPoint(q));
            if (T.Weight() <= 0.0) {
                std::fprintf(stderr, "FAIL element %d has Jacobian %.17g at "
                             "quadrature point %d\n", e,
                             static_cast<double>(T.Weight()), q);
                std::exit(1);
            }
        }
    }
    std::printf("  doubling: every element has a positive Jacobian\n");

    CheckBoundary(spec, "2D doubled");
}

/// The same in 3D, where a block sits on one coarse cell and makes a 2x2 patch,
/// so the saving is four to one rather than two.
void TestDoubling3D() {
    BoxSpec spec;
    spec.dim = 3;
    spec.origin = {0.0, 0.0, -2000.0};
    spec.sx = 3000.0;
    spec.sy = 2000.0;
    spec.nx = 6;                 // odd numbers of coarse cells are fine in 3D
    spec.ny = 4;
    spec.bands.push_back(BoxBand{800.0, 5, 1, false, "upper", true});
    spec.bands.push_back(BoxBand{1200.0, 2, 2, false, "lower", false});

    const std::string why = mesher::box::ValidateBoxSpec(spec);
    REQUIRE(why.empty());
    Mesh mesh = mesher::box::BuildLayeredBox(spec);

    // Upper band: one uniform row of 6x4, plus a slab of 3x2 blocks x 8 hexes.
    // Lower band: two rows of 3x2.
    const int expect = 1 * 6 * 4 + (3 * 2) * 8 + 2 * (3 * 2);
    std::printf("  3D doubling: %d elements (expected %d), %d vertices, "
                "%d boundary\n", mesh.GetNE(), expect, mesh.GetNV(),
                mesh.GetNBE());
    REQUIRE(mesh.GetNE() == expect);

    // Every open face carries a boundary element. Closed ones may carry one
    // too: a band interface is marked so that it can be named.
    int exterior = 0;
    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e2 < 0) ++exterior;
    }
    int on_open = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(b), &e1, &e2);
        if (e2 < 0) ++on_open;
    }
    REQUIRE(exterior == on_open);

    // No element folded. In 3D this is the check that matters most: MFEM
    // cannot repair an inverted hexahedron -- the fix branch for that case is
    // empty -- so a bad block would travel all the way to the solver.
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mfem::IsoparametricTransformation T;
        mesh.GetElementTransformation(e, &T);
        const mfem::IntegrationRule& ir =
            mfem::IntRules.Get(mesh.GetElementBaseGeometry(e), 4);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
            T.SetIntPoint(&ir.IntPoint(q));
            if (T.Weight() <= 0.0) {
                std::fprintf(stderr, "FAIL 3D element %d has Jacobian %.17g\n",
                             e, static_cast<double>(T.Weight()));
                std::exit(1);
            }
        }
    }
    REQUIRE(mesh.CheckElementOrientation(false) == 0);
    std::printf("  3D doubling: %d exterior faces covered, no inverted "
                "hexahedron\n", exterior);

    // Boundary attributes still follow position, with the counts a coarsened
    // bottom implies.
    CheckBoundary(spec, "3D doubled");
}

void TestRejectsDoublingThatCannotClose() {
    BoxSpec base;
    base.dim = 2;
    base.origin = {0.0, 0.0};
    base.sx = 1000.0;
    base.nx = 8;
    base.bands.push_back(BoxBand{600.0, 4, 1, false, "upper", true});
    base.bands.push_back(BoxBand{900.0, 3, 2, false, "lower", false});
    REQUIRE(mesher::box::ValidateBoxSpec(base).empty());

    // Six is even but not a multiple of four: a 2-into-4 block cannot tile it.
    BoxSpec six = base;
    six.nx = 6;
    REQUIRE(!mesher::box::ValidateBoxSpec(six).empty());

    // A transition costs two rows, so a band of one cannot carry it.
    BoxSpec thin = base;
    thin.bands[0].elements = 1;
    REQUIRE(!mesher::box::ValidateBoxSpec(thin).empty());

    // Two doublings need the count divisible twice over.
    BoxSpec twice = base;
    twice.bands[1].double_below = true;
    twice.bands[1].elements = 3;
    twice.bands.push_back(BoxBand{500.0, 2, 3, false, "deepest", false});
    // nx = 8: fine side of the second doubling is 8/2 = 4, a multiple of 4.
    REQUIRE(mesher::box::ValidateBoxSpec(twice).empty());
    Mesh m = mesher::box::BuildLayeredBox(twice);
    std::printf("  two doublings: %d elements, %d vertices\n",
                m.GetNE(), m.GetNV());
    REQUIRE(m.GetNV() - m.GetNumFaces() + m.GetNE() == 1);

    std::printf("  transitions that cannot close are rejected\n");
}

/// The default geometry order is 2, and what that buys has to be true: the
/// element shape gains control points without the corners moving.
///
/// Relief is why the default is 2 rather than 1. At order 1 a mesh has no nodes
/// of its own and the free surface is a straight chord across the topography in
/// every element -- not a surface that follows it at all. Raising the order is
/// therefore not an optimisation to remember, and a default that has to be
/// changed before the main feature works would be forgotten.
void TestGeometryOrderDefaultsToTwo() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -500.0};
    spec.sx = 1000.0;
    spec.nx = 4;
    spec.bands.push_back(BoxBand{500.0, 2, 1, false, "only"});
    REQUIRE(spec.geometry_order == 2);

    Mesh curved = mesher::box::BuildLayeredBox(spec);
    REQUIRE(curved.GetNodes() != nullptr);
    REQUIRE(curved.GetNodalFESpace()->GetMaxElementOrder() == 2);

    BoxSpec straight = spec;
    straight.geometry_order = 1;
    Mesh flat = mesher::box::BuildLayeredBox(straight);
    REQUIRE(flat.GetNodes() == nullptr);

    // The corners are where they were. Adding control points describes the same
    // box more finely; it must not move it.
    REQUIRE(curved.GetNV() == flat.GetNV());
    for (int v = 0; v < flat.GetNV(); ++v) {
        for (int d = 0; d < 2; ++d) {
            REQUIRE(curved.GetVertex(v)[d] == flat.GetVertex(v)[d]);
        }
    }

    // And the box still measures the same, which a spuriously curved edge would
    // change.
    real_t vol_curved = 0.0, vol_flat = 0.0;
    for (int e = 0; e < flat.GetNE(); ++e) {
        vol_curved += curved.GetElementVolume(e);
        vol_flat += flat.GetElementVolume(e);
    }
    // Summed element by element over the whole mesh, so the difference is
    // the order the volumes were added in and not the geometry.
    REQUIRE(std::fabs(vol_curved - vol_flat) <= SemTestTol(1e-9) * vol_flat);
    REQUIRE(std::fabs(vol_flat - 1000.0 * 500.0)
            <= SemTestTol(1e-9) * vol_flat);

    std::printf("  geometry order: default %d gives nodes and keeps the "
                "corners; area %.6g either way\n",
                spec.geometry_order, static_cast<double>(vol_flat));
}

void TestRejectsBadSpecs() {
    BoxSpec ok;
    ok.dim = 2;
    ok.origin = {0.0, 0.0};
    ok.sx = 1.0;
    ok.nx = 1;
    ok.bands.push_back(BoxBand{1.0, 1, 1, false, ""});
    REQUIRE(mesher::box::ValidateBoxSpec(ok).empty());

    BoxSpec no_bands = ok;
    no_bands.bands.clear();
    REQUIRE(!mesher::box::ValidateBoxSpec(no_bands).empty());

    BoxSpec zero_thick = ok;
    zero_thick.bands[0].thickness = 0.0;
    REQUIRE(!mesher::box::ValidateBoxSpec(zero_thick).empty());

    BoxSpec bad_attr = ok;
    bad_attr.bands[0].attribute = 0;
    REQUIRE(!mesher::box::ValidateBoxSpec(bad_attr).empty());

    // Same attribute on a fluid and a solid band: the coupled split would then
    // be handed one attribute for both sides.
    BoxSpec mixed = ok;
    mixed.bands.push_back(BoxBand{1.0, 1, 1, true, ""});
    REQUIRE(!mesher::box::ValidateBoxSpec(mixed).empty());

    // But a repeated attribute agreeing on fluid/solid is fine -- one material
    // appearing at two depths.
    BoxSpec repeated = ok;
    repeated.bands.push_back(BoxBand{1.0, 1, 2, false, ""});
    repeated.bands.push_back(BoxBand{1.0, 1, 1, false, ""});
    REQUIRE(mesher::box::ValidateBoxSpec(repeated).empty());

    std::printf("  bad specs rejected, a repeated attribute accepted\n");
}

}  // namespace


/// Every fluid-solid boundary is named, not just the last one met.
///
/// `SetAttributeSet` replaces rather than appends, so writing the name once per
/// pair of bands left a box of water over crust over magma over rock naming one
/// of its three interfaces. The coupled run then exchanged nothing across the
/// other two and said nothing about it, because one name was still there and
/// the solver only asked whether the mesh had it. An Earth is this case as a
/// matter of course: the inner-core boundary and the core-mantle boundary are
/// both fluid against solid.
void TestEveryFluidSolidBoundaryIsNamed() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -4000.0};
    spec.sx = 2000.0;
    spec.nx = 4;
    // top-down; fluid, solid, fluid, solid -- three interfaces, all of them
    // between something with shear strength and something without.
    spec.bands.push_back(BoxBand{500.0,  2, 1, true,  "water"});
    spec.bands.push_back(BoxBand{1500.0, 4, 2, false, "crust"});
    spec.bands.push_back(BoxBand{500.0,  2, 3, true,  "magma"});
    spec.bands.push_back(BoxBand{1500.0, 4, 4, false, "basement"});

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("fluid_solid"));

    const mfem::Array<int>& named =
        mesh.bdr_attribute_sets.GetAttributeSet("fluid_solid");
    std::printf("fluid_solid names %d attributes:", named.Size());
    for (int i = 0; i < named.Size(); ++i) { std::printf(" %d", named[i]); }
    std::printf("\n");
    REQUIRE(named.Size() == 3);

    // Each is one of the three band bases, and each carries faces.
    for (int i = 0; i < named.Size(); ++i) {
        int faces = 0;
        for (int b = 0; b < mesh.GetNBE(); ++b) {
            if (mesh.GetBdrAttribute(b) == named[i]) { faces++; }
        }
        REQUIRE(faces == spec.nx);
    }

    // And the boundary between two bands that agree about being fluid is not
    // among them -- otherwise the count above would pass by naming everything.
    BoxSpec plain = spec;
    plain.bands[2].is_fluid = false;          // magma becomes rock
    Mesh one = mesher::box::BuildLayeredBox(plain);
    const mfem::Array<int>& fewer =
        one.bdr_attribute_sets.GetAttributeSet("fluid_solid");
    std::printf("with one fluid band, fluid_solid names %d\n", fewer.Size());
    REQUIRE(fewer.Size() == 1);
}

/// An interface is named after the band immediately above it, and only that.
///
/// A over an unnamed band over B: the boundary between the unnamed band and B
/// is the base of the unnamed band, which has no name to give; it is not named
/// `base of B`.
void TestAnUnnamedBandNamesNoInterface() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -3000.0};
    spec.sx = 2000.0;
    spec.nx = 4;
    spec.bands.push_back(BoxBand{1000.0, 2, 1, false, "A"});
    spec.bands.push_back(BoxBand{1000.0, 2, 2, false, ""});
    spec.bands.push_back(BoxBand{1000.0, 2, 3, false, "B"});

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("base of A"));
    REQUIRE(!mesh.bdr_attribute_sets.AttributeSetExists("base of B"));

    // Both interfaces are still marked: a boundary element per face of each.
    int interface_faces = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        if (mesh.GetBdrAttribute(b) > 4) { interface_faces++; }
    }
    REQUIRE(interface_faces == 2 * spec.nx);
    std::printf("an unnamed band names no interface\n");
}

/// A band on two attributes names both interfaces below it.
///
/// A sea that runs dry onto land of another attribute than the rock beneath
/// it sits on the rock below and on the land beside it: the seafloor and the step up to the
/// coast are both its base.
void TestABandOnTwoAttributesNamesBothInterfaces() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -1300.0};
    spec.sx = 3000.0;
    spec.nx = 6;
    spec.bands.push_back(BoxBand{300.0, 3, 1, true, "water"});
    spec.bands.push_back(BoxBand{600.0, 2, 2, false, "crust"});
    spec.bands.push_back(BoxBand{400.0, 2, 3, false, "mantle"});
    spec.bands[0].dry = {0, 0, 0, 0, 1, 1};
    spec.bands[0].dry_attribute = 3;     // land of the mantle's, not the crust's
    REQUIRE(mesher::box::ValidateBoxSpec(spec).empty());

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("base of water"));
    const mfem::Array<int>& base =
        mesh.bdr_attribute_sets.GetAttributeSet("base of water");
    std::printf("base of water names %d attributes\n", base.Size());
    // Water over the crust (1|2) and water beside the land (1|3).
    REQUIRE(base.Size() == 2);
    int faces = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        for (int k = 0; k < base.Size(); ++k) {
            if (mesh.GetBdrAttribute(b) == base[k]) { faces++; }
        }
    }
    // Four columns of seafloor, and the step: three water rows high.
    REQUIRE(faces == 4 + 3);
}

/// A sea that ends at a coast. The land columns of the water band are rock,
/// and the coastline -- a vertical face between a water element and a rock
/// element -- is part of the fluid-solid boundary, so the coupled run exchanges
/// across it. Unmarked, the two sides would run uncoupled there: a free surface
/// for the water and a traction-free face for the rock.
void TestADryBandMeetsTheLandAtAMarkedCoast() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, -2000.0};
    spec.sx = 3000.0;
    spec.nx = 6;
    spec.geometry_order = 1;
    spec.bands.push_back(BoxBand{300.0, 2, 1, true, "water"});
    spec.bands.push_back(BoxBand{1700.0, 4, 2, false, "rock"});
    spec.bands[0].dry = {0, 0, 0, 0, 1, 1};     // the coast at x = 2000
    spec.bands[0].dry_attribute = 2;
    REQUIRE(mesher::box::ValidateBoxSpec(spec).empty());

    Mesh mesh = mesher::box::BuildLayeredBox(spec);
    int water = 0, land_rock = 0;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        real_t lo, hi;
        ElementZRange(mesh, e, lo, hi);
        mfem::Vector c;
        mesh.GetElementCenter(e, c);
        if (lo >= -300.0 - 1e-9) {               // a row of the water band
            const bool dry = c(0) > 2000.0;
            REQUIRE(mesh.GetAttribute(e) == (dry ? 2 : 1));
            (dry ? land_rock : water)++;
        } else {
            REQUIRE(mesh.GetAttribute(e) == 2);
        }
    }
    REQUIRE(water == 8 && land_rock == 4);

    // The seam: the seafloor under the four sea columns, and the two faces of
    // the step at x = 2000 -- and nothing under the land, where rock meets rock.
    REQUIRE(mesh.bdr_attribute_sets.AttributeSetExists("fluid_solid"));
    const mfem::Array<int>& named =
        mesh.bdr_attribute_sets.GetAttributeSet("fluid_solid");
    REQUIRE(named.Size() == 1);
    int floor = 0, step = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        if (mesh.GetBdrAttribute(b) != named[0]) { continue; }
        std::vector<real_t> c;
        BdrCentre(mesh, b, c);
        if (std::fabs(c[1] + 300.0) < 1e-9) {
            REQUIRE(c[0] < 2000.0);
            ++floor;
        } else {
            REQUIRE(std::fabs(c[0] - 2000.0) < 1e-9);
            ++step;
        }
    }
    REQUIRE(floor == 4 && step == 2);

    // The land columns are solid, so the solid set names attribute 2 and the
    // fluid set still only 1.
    REQUIRE(mesh.attribute_sets.GetAttributeSet("fluid").Size() == 1);

    // And the rules that make it a coast.
    BoxSpec bad = spec;
    bad.bands[0].dry_attribute = 1;              // dries into water
    REQUIRE(!mesher::box::ValidateBoxSpec(bad).empty());
    bad = spec;
    bad.bands[0].dry.pop_back();                 // one column short
    REQUIRE(!mesher::box::ValidateBoxSpec(bad).empty());
    bad = spec;
    std::swap(bad.bands[0], bad.bands[1]);       // not the top band
    REQUIRE(!mesher::box::ValidateBoxSpec(bad).empty());
    std::printf("  coast: %d water and %d land elements in the top band, "
                "seam %d faces under the sea and %d up the step\n",
                water, land_rock, floor, step);
}

int main() {
    std::printf("banded_box_test\n");
    TestMatchesCartesian2D();
    TestMatchesCartesian3D();
    TestNoElementSpansAnInterface();
    TestEveryFluidSolidBoundaryIsNamed();
    TestAnUnnamedBandNamesNoInterface();
    TestABandOnTwoAttributesNamesBothInterfaces();
    TestBandBoundariesAreExact();
    TestBoundaryAttributesFollowGeometry();
    TestDoublingHalvesTheRowsBelow();
    TestDoubling3D();
    TestRejectsDoublingThatCannotClose();
    TestGeometryOrderDefaultsToTwo();
    TestRejectsBadSpecs();
    TestADryBandMeetsTheLandAtAMarkedCoast();
    std::printf("  all passed\n");
    return 0;
}
