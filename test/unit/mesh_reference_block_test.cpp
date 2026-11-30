// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_reference_block_test — the conforming doubling box: that it welds (no
// interior boundary faces, no hanging nodes), that the lateral resolution
// really doubles, that it fills the box exactly, and that nothing inverts.

#include "mesher/sphere/ReferenceBlock.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

std::vector<BoxLayer> Uniform(int n) {
    std::vector<BoxLayer> layers;
    for (int i = 0; i < n; i++) {
        BoxLayer layer;
        layer.attribute = i + 1;
        layers.push_back(layer);
    }
    return layers;
}

/// Count boundary quads carrying each attribute.
void CountBoundary(Mesh& mesh, int counts[7]) {
    for (int a = 0; a < 7; a++) { counts[a] = 0; }
    for (int b = 0; b < mesh.GetNBE(); b++) {
        const int attr = mesh.GetBdrAttribute(b);
        REQUIRE(attr >= 1 && attr <= 6);
        counts[attr]++;
    }
}

/**
 * @brief The property everything else rests on: the mesh is conforming and
 * watertight.
 *
 * Every face is used by either two elements (interior) or one (boundary), and
 * every boundary face lies on the surface of the unit box. A transition slab
 * that failed to weld would show up as a face used once in the interior.
 */
void CheckConformingAndClosed(Mesh& mesh) {
    REQUIRE(mesh.Conforming());

    Vector centre(3);
    int interior = 0;
    int boundary = 0;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        REQUIRE(e1 >= 0);
        if (e2 >= 0) { interior++; continue; }

        boundary++;
        FaceElementTransformations* trans =
            mesh.GetFaceElementTransformations(f);
        trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                         centre);
        // A face with only one neighbour must be on the surface of the box.
        const bool on_surface =
            centre(0) < 1e-8 || centre(0) > 1.0 - 1e-8 ||
            centre(1) < 1e-8 || centre(1) > 1.0 - 1e-8 ||
            centre(2) < 1e-8 || centre(2) > 1.0 - 1e-8;
        if (!on_surface) {
            std::fprintf(stderr,
                         "FAIL: face %d has one neighbour but sits at "
                         "(%.6f, %.6f, %.6f), inside the box — the transition "
                         "did not weld\n",
                         f, centre(0), centre(1), centre(2));
            std::exit(1);
        }
    }
    REQUIRE(interior + boundary == mesh.GetNumFaces());
    REQUIRE_EQ(boundary, mesh.GetNBE());
}

void CheckGeometry(Mesh& mesh) {
    // Fills the unit box exactly: overlaps or gaps both break this.
    double volume = 0.0;
    for (int e = 0; e < mesh.GetNE(); e++) { volume += mesh.GetElementVolume(e); }
    REQUIRE_NEAR(volume, 1.0, SemTestTol(1.0e-10));

    // Nothing inverted.
    REQUIRE_EQ(mesh.CheckElementOrientation(false), 0);
    REQUIRE_EQ(mesh.CheckBdrElementOrientation(false), 0);

    for (int e = 0; e < mesh.GetNE(); e++) {
        REQUIRE(mesh.GetElementType(e) == Element::HEXAHEDRON);
        REQUIRE(mesh.GetElementVolume(e) > 0.0);
    }
}

void TestNoDoublingMatchesCartesian() {
    // With no doubling the result must be exactly a Cartesian box, which is
    // the baseline that says the assembler itself is sound.
    Mesh box = BuildLayeredBox(4, 3, Uniform(5));
    Mesh reference = Mesh::MakeCartesian3D(4, 3, 5, Element::HEXAHEDRON,
                                           1.0, 1.0, 1.0, false);

    REQUIRE_EQ(box.GetNE(), reference.GetNE());
    REQUIRE_EQ(box.GetNV(), reference.GetNV());
    REQUIRE_EQ(box.GetNBE(), reference.GetNBE());

    CheckConformingAndClosed(box);
    CheckGeometry(box);

    // Boundary attributes match MakeCartesian3D face for face.
    int mine[7], theirs[7];
    CountBoundary(box, mine);
    CountBoundary(reference, theirs);
    for (int a = 1; a <= 6; a++) { REQUIRE_EQ(mine[a], theirs[a]); }
}

void TestSingleDoubling() {
    // The smallest case that exercises the transition: 2x2 coarse, one
    // doubling layer, one uniform layer either side.
    std::vector<BoxLayer> layers;
    BoxLayer plain;
    plain.attribute = 1;
    layers.push_back(plain);

    BoxLayer twice;
    twice.doubling = true;
    twice.attribute = 2;
    layers.push_back(twice);

    BoxLayer top;
    top.attribute = 3;
    layers.push_back(top);

    Mesh box = BuildLayeredBox(2, 2, layers);

    CheckConformingAndClosed(box);
    CheckGeometry(box);

    // 4 below + 32 in the transition + 16 above.
    REQUIRE_EQ(box.GetNE(), 4 + 32 + 16);
    REQUIRE_EQ(box.GetNE(), ReferenceBlockElementCount(2, 2, layers));

    int nx_top = 0, ny_top = 0;
    ReferenceBlockTopResolution(2, 2, layers, nx_top, ny_top);
    REQUIRE_EQ(nx_top, 4);
    REQUIRE_EQ(ny_top, 4);

    // The sharp statement: the coarse face carries 2x2 quads and the fine face
    // 4x4. That is the doubling, measured rather than assumed.
    int counts[7];
    CountBoundary(box, counts);
    REQUIRE_EQ(counts[1], 2 * 2);
    REQUIRE_EQ(counts[6], 4 * 4);

    // All three attributes present, one per layer.
    REQUIRE_EQ(box.attributes.Size(), 3);
}

void TestTwoDoublings() {
    // Two doublings: 4x4 -> 8x8 -> 16x16, with plain layers between them.
    std::vector<BoxLayer> layers;
    BoxLayer plain;
    layers.push_back(plain);
    layers.push_back(plain);

    BoxLayer twice;
    twice.doubling = true;
    twice.attribute = 2;
    layers.push_back(twice);

    layers.push_back(plain);
    layers.push_back(twice);
    layers.push_back(plain);
    layers.push_back(plain);

    Mesh box = BuildLayeredBox(4, 4, layers);

    CheckConformingAndClosed(box);
    CheckGeometry(box);
    REQUIRE_EQ(box.GetNE(), ReferenceBlockElementCount(4, 4, layers));

    int nx_top = 0, ny_top = 0;
    ReferenceBlockTopResolution(4, 4, layers, nx_top, ny_top);
    REQUIRE_EQ(nx_top, 16);
    REQUIRE_EQ(ny_top, 16);

    int counts[7];
    CountBoundary(box, counts);
    REQUIRE_EQ(counts[1], 4 * 4);
    REQUIRE_EQ(counts[6], 16 * 16);
}

void TestNonUniformThickness() {
    // Layer thicknesses are honoured and normalised, so a doubling can be made
    // thin without changing anything else.
    std::vector<BoxLayer> layers;
    BoxLayer thick;
    thick.thickness = 9.0;
    layers.push_back(thick);

    BoxLayer thin;
    thin.doubling = true;
    thin.thickness = 1.0;
    thin.attribute = 2;
    layers.push_back(thin);

    Mesh box = BuildLayeredBox(2, 2, layers);
    CheckConformingAndClosed(box);
    CheckGeometry(box);

    // The plain layer must occupy nine tenths of the height.
    Vector centre(3);
    double z_max_plain = 0.0;
    for (int e = 0; e < box.GetNE(); e++) {
        if (box.GetAttribute(e) != 1) { continue; }
        box.GetElementCenter(e, centre);
        z_max_plain = std::max(z_max_plain, (double)centre(2));
    }
    REQUIRE_NEAR(z_max_plain, 0.45, SemTestTol(1.0e-9));
}

void TestSavings() {
    // What doubling is for. A whole-Earth-shaped stack: many layers at depth,
    // doubling twice on the way out. The uniform mesh at the same surface
    // resolution must be substantially larger.
    std::vector<BoxLayer> layers;
    BoxLayer plain;
    for (int i = 0; i < 10; i++) { layers.push_back(plain); }
    BoxLayer twice;
    twice.doubling = true;
    layers.push_back(twice);
    for (int i = 0; i < 10; i++) { layers.push_back(plain); }
    layers.push_back(twice);
    for (int i = 0; i < 10; i++) { layers.push_back(plain); }

    const long long doubled = ReferenceBlockElementCount(8, 8, layers);

    // Same surface resolution (32 x 32) carried all the way down.
    const long long uniform = 32LL * 32LL * 30LL;

    REQUIRE(doubled < uniform);
    std::printf("doubling: %lld elements vs %lld uniform (%.2fx smaller)\n",
                doubled, uniform, (double)uniform / (double)doubled);
    REQUIRE((double)uniform / (double)doubled > 1.5);

    // A doubling layer costs exactly 8 * nx * ny: one block of eight
    // elements per coarse cell. Since it saves 3 * nx * ny for every layer
    // beneath it, it pays for itself after three layers -- which is why it is
    // worth doing even once, let alone twice.
    std::vector<BoxLayer> one_doubling;
    BoxLayer twice_only;
    twice_only.doubling = true;
    one_doubling.push_back(twice_only);
    REQUIRE_EQ(ReferenceBlockElementCount(8, 8, one_doubling), 8 * 8 * 8);
    REQUIRE_EQ(ReferenceBlockElementCount(16, 4, one_doubling), 8 * 16 * 4);
}

/// The condition that lets a doubling slab wrap a sphere.
///
/// Six chunks of a cubed sphere meet along twelve seams, and at every one of
/// them the two sides disagree about which lateral direction is which. A slab
/// welds across a seam only if the pattern it cuts on a face normal to xi is
/// the same as the one it cuts on a face normal to eta. The two-pass slab this
/// replaced failed exactly here -- one face showed the transition low and the
/// other showed it high -- and nothing else about it was wrong, which is why
/// the property is worth asserting rather than assuming.
void TestLateralFacesAgree() {
    std::vector<BoxLayer> layers;
    BoxLayer twice;
    twice.doubling = true;
    layers.push_back(twice);

    Mesh box = BuildLayeredBox(4, 4, layers);

    // The quads a lateral face cuts, as sets of (tangential, height) pairs so
    // that the two directions can be compared at all. Boundary numbering is
    // MakeCartesian3D's: 2 = y_min, 3 = x_max, 4 = y_max, 5 = x_min.
    typedef std::set<std::pair<long long, long long> > Quad;
    struct Trace {
        static std::set<Quad> Of(Mesh& box, int attribute) {
            std::set<Quad> out;
            const int axis = (attribute == 3 || attribute == 5) ? 0 : 1;
            const int other = 1 - axis;
            Array<int> v;
            for (int b = 0; b < box.GetNBE(); b++) {
                if (box.GetBdrAttribute(b) != attribute) { continue; }
                box.GetBdrElementVertices(b, v);
                Quad quad;
                for (int i = 0; i < v.Size(); i++) {
                    const real_t* p = box.GetVertex(v[i]);
                    quad.insert(std::make_pair(llround(p[other] * 1e9),
                                               llround(p[2] * 1e9)));
                }
                out.insert(quad);
            }
            return out;
        }
    };

    const std::set<Quad> xi_min = Trace::Of(box, 5);
    const std::set<Quad> xi_max = Trace::Of(box, 3);
    const std::set<Quad> eta_min = Trace::Of(box, 2);
    const std::set<Quad> eta_max = Trace::Of(box, 4);

    REQUIRE(!xi_min.empty());
    REQUIRE(xi_min == eta_min);
    REQUIRE(xi_min == xi_max);
    REQUIRE(xi_min == eta_max);
}

void TestRejectsOddCounts() {
    std::vector<BoxLayer> layers;
    BoxLayer twice;
    twice.doubling = true;
    layers.push_back(twice);

    // A 2:1 transition consumes coarse cells in pairs, so an odd count cannot
    // work and must be refused rather than silently mis-meshed.
    REQUIRE_THROWS(BuildLayeredBox(3, 4, layers));
    REQUIRE_THROWS(BuildLayeredBox(4, 3, layers));
    REQUIRE_THROWS(BuildLayeredBox(1, 1, layers));

    REQUIRE_THROWS(BuildLayeredBox(0, 4, Uniform(1)));
    REQUIRE_THROWS(BuildLayeredBox(4, 4, {}));

    BoxLayer bad;
    bad.thickness = 0.0;
    REQUIRE_THROWS(BuildLayeredBox(4, 4, {bad}));
}

}  // namespace

int main() {
    TestNoDoublingMatchesCartesian();
    TestSingleDoubling();
    TestTwoDoublings();
    TestNonUniformThickness();
    TestSavings();
    TestLateralFacesAgree();
    TestRejectsOddCounts();
    return 0;
}
