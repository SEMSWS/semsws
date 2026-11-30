// SPDX-License-Identifier: GPL-3.0-or-later
// interior_boundary_test — a boundary element on a face that is not the outside.
//
// Marking an interface as a boundary is what lets one rule serve every question
// about it: which faces it is, what to call it, where to put a station on it,
// and which attribute the two sides of a coupled run share. All of that rests
// on two things being true and neither is documented: that MFEM accepts a
// boundary element on an interior face at all, and that MeshPartitioner carries
// it into the parts. If the second fails the whole design fails on exactly the
// meshes it matters for, since every large run is pre-partitioned.

#include <mfem.hpp>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <set>
#include <sstream>

#include "Require.hpp"
using namespace mfem;

namespace {

constexpr int kNx = 8;
constexpr int kNz = 8;
constexpr int kInterface = 7;   ///< past the six sides a box already uses

/// A box whose middle row of horizontal faces carries boundary elements, the
/// way a mesher would mark the base of a band.
Mesh MakeMarkedBox() {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNz, Element::QUADRILATERAL, false,
                                      1000.0, 500.0);

    // The faces at z = Lz/2, by where their vertices are. A mesher knows the
    // level it is marking; element indices do not give it -- MFEM's Cartesian
    // numbering runs down the columns, so dividing by nx gives a column.
    const double level = 250.0;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e2 < 0) { continue; }               // an outside face

        Array<int> fv;
        mesh.GetFaceVertices(f, fv);
        bool on_level = true;
        for (int k = 0; k < fv.Size(); k++) {
            if (std::fabs(mesh.GetVertex(fv[k])[1] - level) > 1.0e-9) {
                on_level = false;
            }
        }
        if (!on_level) { continue; }

        Array<int> v;
        mesh.GetFaceVertices(f, v);
        Element* be = mesh.NewElement(Geometry::SEGMENT);
        be->SetVertices(v.GetData());
        be->SetAttribute(kInterface);
        mesh.AddBdrElement(be);
    }
    mesh.FinalizeTopology();
    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    mesh.SetAttributes();
    mesh.bdr_attribute_sets.SetAttributeSet("interface",
                                            Array<int>({kInterface}));
    return mesh;
}

int CountAttribute(const Mesh& mesh, int attr) {
    int n = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) == attr) { n++; }
    }
    return n;
}

/// MFEM takes a boundary element on an interior face, and the face keeps both
/// of its elements -- it does not become an outside face.
void TestAnInteriorFaceCanCarryABoundaryElement() {
    Mesh mesh = MakeMarkedBox();
    const int marked = CountAttribute(mesh, kInterface);
    std::printf("marked %d interior faces of %d expected\n", marked, kNx);
    REQUIRE(marked == kNx);

    int both_sided = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) != kInterface) { continue; }
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(b), &e1, &e2);
        if (e1 >= 0 && e2 >= 0) { both_sided++; }
    }
    std::printf("of those, %d still have an element on each side\n",
                both_sided);
    REQUIRE(both_sided == marked);
}

/// And MeshPartitioner carries them, which is the half that matters: every
/// large run reads parts rather than a whole mesh.
void TestPartitioningCarriesThem() {
    Mesh mesh = MakeMarkedBox();
    const int before = CountAttribute(mesh, kInterface);

    for (int nparts : {2, 4}) {
        MeshPartitioner partitioner(mesh, nparts);
        int after = 0;
        for (int p = 0; p < nparts; p++) {
            MeshPart part;
            partitioner.ExtractPart(p, part);

            // Through the file, because that is how a partitioned run reads
            // them, and the writer is where a v1.2 format would drop things.
            std::ostringstream os;
            part.Print(os);
            std::istringstream is(os.str());
            Mesh piece(is);
            after += CountAttribute(piece, kInterface);
        }
        std::printf("at %d parts: %d marked faces, %d before\n", nparts, after,
                    before);
        // A face on a partition seam belongs to one part, so the total is the
        // original -- not more, not fewer.
        REQUIRE(after == before);
    }
}

/**
 * A face that was already a boundary keeps its number when the mesh is cut.
 *
 * This is what the whole design rests on. SubMesh generates a fresh attribute
 * for faces it newly exposes -- one past the parent's largest -- so if the
 * marked interface were treated as newly exposed, each side of a coupled run
 * would get its own number and the interface would have two names again, which
 * is the state marking it was meant to end.
 */
void TestTheMarkedInterfaceKeepsItsNumberOnBothSides() {
    Mesh serial = MakeMarkedBox();
    // Below and above the marked level, by position: the numbering runs down
    // the columns, so an index test would cut the wrong way.
    Vector c(2);
    for (int e = 0; e < serial.GetNE(); e++) {
        serial.GetElementTransformation(e)->Transform(
            Geometries.GetCenter(serial.GetElementBaseGeometry(e)), c);
        serial.SetAttribute(e, c(1) < 250.0 ? 1 : 2);
    }
    serial.SetAttributes();

    ParMesh mesh(MPI_COMM_WORLD, serial);
    for (int want : {1, 2}) {
        Array<int> dom(1);
        dom[0] = want;
        ParSubMesh side = ParSubMesh::CreateFromDomain(mesh, dom);
        const int kept = CountAttribute(side, kInterface);
        std::printf("domain %d: %d faces still at attribute %d, bdr set:",
                    want, kept, kInterface);
        for (int i = 0; i < side.bdr_attributes.Size(); i++) {
            std::printf(" %d", side.bdr_attributes[i]);
        }
        std::printf("\n");
        REQUIRE(kept == kNx);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestAnInteriorFaceCanCarryABoundaryElement();
    TestPartitioningCarriesThem();
    TestTheMarkedInterfaceKeepsItsNumberOnBothSides();
    return 0;
}
