// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_part_writer_test — partition a mesh that carries named attribute sets,
// then read the partitions back the way the solver does and check the names
// arrived. Run under MPI with the rank count equal to the partition count, so
// that the read goes through ParMesh rather than a serial reader that would
// never see the parallel sections.

#include "util/MeshPartWriter.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace mfem;

namespace {

/// A box split into two element attributes and given the names the spherical
/// meshers give: the halves the coupled solver would take as its two domains.
Mesh BuildNamedMesh() {
    Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON);
    for (int e = 0; e < mesh.GetNE(); e++) {
        Vector centre;
        mesh.GetElementCenter(e, centre);
        mesh.SetAttribute(e, centre(2) < 0.5 ? 1 : 2);
    }
    mesh.SetAttributes();

    Array<int> fluid, solid, top;
    fluid.Append(1);
    solid.Append(2);
    top.Append(6);
    mesh.attribute_sets.SetAttributeSet("fluid", fluid);
    mesh.attribute_sets.SetAttributeSet("solid", solid);
    mesh.bdr_attribute_sets.SetAttributeSet("free_surface", top);
    return mesh;
}

std::string PartPath(const std::string& dir, int rank) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "/mesh.mesh.%06d", rank);
    return dir + buf;
}

/**
 * @brief The whole point: names must survive the round trip.
 *
 * Written by rank 0 for every partition, then read back by each rank through
 * ParMesh — the same constructor LoadParMeshFromPartition uses.
 */
void TestNamesSurviveThePartition(const std::string& dir, int rank, int nparts) {
    Mesh mesh = BuildNamedMesh();

    if (rank == 0) {
        MeshPartitioner partitioner(mesh, nparts);
        MeshPart part;
        for (int p = 0; p < nparts; p++) {
            partitioner.ExtractPart(p, part);
            std::ofstream ofs(PartPath(dir, p));
            REQUIRE(ofs.good());
            SEM::PrintMeshPartWithSets(mesh, part, ofs);
        }
    }
    MPI_Barrier(MPI_COMM_WORLD);

    std::ifstream ifs(PartPath(dir, rank));
    REQUIRE(ifs.good());
    std::ostringstream buf;
    buf << ifs.rdbuf();
    std::istringstream iss(buf.str());
    ParMesh pmesh(MPI_COMM_WORLD, iss);

    // Every rank must see every name, whether or not it holds an element of
    // that attribute. A partition of this mesh into four lands entirely on one
    // side of the split, so a writer that pruned each set to what its own
    // partition holds would pass a one-rank run and fail here.
    REQUIRE(pmesh.attribute_sets.AttributeSetExists("fluid"));
    REQUIRE(pmesh.attribute_sets.AttributeSetExists("solid"));
    REQUIRE(pmesh.bdr_attribute_sets.AttributeSetExists("free_surface"));

    const Array<int>& fluid = pmesh.attribute_sets.GetAttributeSet("fluid");
    REQUIRE(fluid.Size() == 1);
    REQUIRE(fluid[0] == 1);

    // The marker is what a caller actually uses. ParMesh makes `attributes` the
    // union over ranks, so it is sized the same everywhere and this is safe to
    // call collectively -- which is the reason the sets are not pruned.
    const Array<int> marker =
        pmesh.attribute_sets.GetAttributeSetMarker("fluid");
    REQUIRE(marker.Size() == pmesh.attributes.Max());
    REQUIRE(marker[0] == 1);

    // Same names on every rank, which is what makes a collective call by name
    // safe. Compare each rank's count against rank 0's.
    int n_names = static_cast<int>(pmesh.attribute_sets.GetAttributeSetNames().size());
    int n_root = n_names;
    MPI_Bcast(&n_root, 1, MPI_INT, 0, MPI_COMM_WORLD);
    REQUIRE(n_names == n_root);

    if (rank == 0) {
        std::printf("names survived on every one of %d partitions\n", nparts);
    }
}

/**
 * @brief Without sets to carry, nothing changes.
 *
 * A partition file for a plain mesh must stay byte-identical to what
 * MeshPart::Print writes, so this cannot alter meshes it has nothing to add to.
 */
void TestUnnamedMeshIsUntouched(int rank) {
    if (rank != 0) { return; }

    Mesh mesh = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON);
    MeshPartitioner partitioner(mesh, 1);
    MeshPart part;
    partitioner.ExtractPart(0, part);

    std::ostringstream plain, ours;
    plain.precision(SEM::kMeshDigits);
    part.Print(plain);
    SEM::PrintMeshPartWithSets(mesh, part, ours);

    REQUIRE(ours.str() == plain.str());
    REQUIRE(ours.str().compare(0, 14, "MFEM mesh v1.2") == 0);
    std::printf("a mesh with no names is written exactly as before\n");
}

/// What follows `mfem_serial_mesh_end`: the groups and their shared entities.
std::string ParallelSection(const std::string& text) {
    const std::size_t at = text.find("mfem_serial_mesh_end");
    REQUIRE(at != std::string::npos);
    return text.substr(at);
}

/**
 * @brief A mesh that is parallel already is written with its groups ordered.
 *
 * refine_mesh refines a ParMesh and writes it back as partitions, with no
 * serial mesh to partition. Read from a file whose groups are in
 * MeshPartitioner's order -- as a partition written before the mfem#5639
 * workaround existed has them -- a ParMesh keeps that order, and ParPrint
 * alone writes it back unchanged, so ParSubMesh would pair the wrong shared
 * DOFs on the refined mesh too. PrintParMeshWithSets must write the order
 * PrintMeshPartWithSets writes for the same part.
 */
void TestAParallelMeshIsWrittenWithItsGroupsOrdered(int rank, int nparts) {
    Mesh mesh = Mesh::MakeCartesian3D(6, 6, 6, Element::HEXAHEDRON);
    MeshPartitioner partitioner(mesh, nparts);
    MeshPart part;
    partitioner.ExtractPart(rank, part);

    std::ostringstream plain, reference;
    part.Print(plain);                       // MeshPartitioner's group order
    SEM::PrintMeshPartWithSets(mesh, part, reference);

    std::istringstream in(plain.str());
    ParMesh pmesh(MPI_COMM_WORLD, in);
    std::ostringstream ours;
    SEM::PrintParMeshWithSets(pmesh, ours);

    REQUIRE(ParallelSection(ours.str()) == ParallelSection(reference.str()));

    // And the input really was out of order somewhere, or this proved nothing.
    // Two parts have at most two groups, which have only one order.
    int reordered = ParallelSection(plain.str()) !=
                    ParallelSection(reference.str()) ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &reordered, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    if (nparts >= 4) { REQUIRE(reordered == 1); }
    if (rank == 0) {
        std::printf("a parallel mesh is written with its groups ordered "
                    "(input out of order: %s)\n", reordered ? "yes" : "no");
    }
}

/// A box whose element @a e carries attribute e + 1, so that a partition says
/// which element of the whole mesh each of its own is.
Mesh BuildNumberedMesh(int order, std::function<void(const Vector&, Vector&)> map) {
    Mesh mesh = Mesh::MakeCartesian3D(3, 4, 5, Element::HEXAHEDRON);
    for (int e = 0; e < mesh.GetNE(); e++) { mesh.SetAttribute(e, e + 1); }
    mesh.SetAttributes();
    if (order > 0) { mesh.SetCurvature(order); }
    mesh.Transform(map);
    return mesh;
}

/// The number of node coordinates in which @a part is not @a whole, bit for bit.
int CoordinatesMoved(Mesh& whole, ParMesh& part) {
    int moved = 0;
    for (int e = 0; e < part.GetNE(); e++) {
        IsoparametricTransformation in_whole, in_part;
        whole.GetElementTransformation(part.GetAttribute(e) - 1, &in_whole);
        part.GetElementTransformation(e, &in_part);
        const DenseMatrix& want = in_whole.GetPointMat();
        const DenseMatrix& got = in_part.GetPointMat();
        REQUIRE(want.Height() == got.Height() && want.Width() == got.Width());
        for (int j = 0; j < got.Width(); j++) {
            for (int i = 0; i < got.Height(); i++) {
                if (got(i, j) != want(i, j)) { moved++; }
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    return moved;
}

/**
 * @brief A partition has the node coordinates of the mesh it was cut from.
 *
 * The text has to hold every digit of them. At the six a stream writes by
 * default a UTM northing lands on a 10 m lattice and a node of a whole Earth
 * moves by metres, and nothing downstream can tell.
 */
void TestCoordinatesSurviveThePartition(int rank, int nparts) {
    const auto utm = [](const Vector& x, Vector& y) {
        y.SetSize(3);
        y(0) = 543210.125 + 1000.0 * x(0) / 3.0;
        y(1) = 3912345.625 + 1000.0 * x(1) / 7.0;
        y(2) = -1000.0 * x(2) / 9.0;
    };
    const auto earth = [](const Vector& x, Vector& y) {
        y.SetSize(3);
        const double r = 5.371e6 + 1.0e6 * x(2);
        const double a = 0.3 * x(0), b = 0.4 * x(1);
        const double n = std::sqrt(1.0 + a * a + b * b);
        y(0) = r * a / n;
        y(1) = r * b / n;
        y(2) = r / n;
    };
    struct Case { const char* name; int order; std::function<void(const Vector&, Vector&)> map; };
    for (const Case& c : {Case{"vertices at UTM coordinates", 0, utm},
                          Case{"nodes at UTM coordinates", 1, utm},
                          Case{"second-order nodes of a chunk", 2, earth}}) {
        Mesh mesh = BuildNumberedMesh(c.order, c.map);
        MeshPartitioner partitioner(mesh, nparts);
        MeshPart part;
        partitioner.ExtractPart(rank, part);

        // As partition_mesh and LoadParMesh write it.
        std::stringstream cut;
        SEM::PrintMeshPartWithSets(mesh, part, cut);
        ParMesh pmesh(MPI_COMM_WORLD, cut);
        REQUIRE(CoordinatesMoved(mesh, pmesh) == 0);

        // As refine_mesh writes it.
        std::stringstream again;
        SEM::PrintParMeshWithSets(pmesh, again);
        ParMesh pmesh2(MPI_COMM_WORLD, again);
        REQUIRE(CoordinatesMoved(mesh, pmesh2) == 0);
        if (rank == 0) { std::printf("%s: every bit survived\n", c.name); }
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    const int rank = Mpi::WorldRank();
    const int nparts = Mpi::WorldSize();

    // One directory per rank count, so the registered invocations can run
    // concurrently without overwriting each other's partitions.
    std::ostringstream dir;
    dir << "mesh_part_writer_test_np" << nparts;
    if (rank == 0) {
        const std::string cmd = "mkdir -p " + dir.str();
        REQUIRE(std::system(cmd.c_str()) == 0);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    TestNamesSurviveThePartition(dir.str(), rank, nparts);
    TestUnnamedMeshIsUntouched(rank);
    TestAParallelMeshIsWrittenWithItsGroupsOrdered(rank, nparts);
    TestCoordinatesSurviveThePartition(rank, nparts);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        const std::string cmd = "rm -rf " + dir.str();
        REQUIRE(std::system(cmd.c_str()) == 0);
    }
    return 0;
}
