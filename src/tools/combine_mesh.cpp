// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file combine_mesh.cpp
 * @brief MPI tool to combine partitioned mesh files into a single mesh
 *
 * This tool loads pre-partitioned mesh files (created by partition_mesh or
 * refine_mesh) and writes the serial mesh they partition: the same elements,
 * attributes, boundary, nodes and named attribute sets, one vertex per vertex
 * (SEM::WriteParMeshAsOne).
 *
 * The parts are read as the solver reads `mesh.type: prepart_mfem`
 * (LoadParMeshFromPartition), which refuses a rank count other than the
 * number of parts.
 *
 * Usage:
 *   mpirun -np 64 ./combine_mesh <partition_dir> <output_mesh>
 */

#include "config/ConfigLoaders.hpp"
#include "geo/MeshProvenance.hpp"
#include "util/MeshPartWriter.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <fstream>
#include <iostream>
#include <memory>

using namespace mfem;

const char* const kUsage =
    "Usage: mpirun -np <parts> combine_mesh <partition_dir> <output_mesh>\n\n"
    "Writes the partitioned mesh in <partition_dir> (mesh.mesh.000000,\n"
    "mesh.mesh.000001, ...) as one serial mesh, for GLVis or as the input of\n"
    "another partitioning. Runs on as many ranks as there are parts.\n\n"
    "Options:\n"
    "  -h, --help           Show this help message\n\n"
    "Examples:\n"
    "  # Combine 64 partitions\n"
    "  mpirun -np 64 combine_mesh partitions/ combined.mesh\n";

/// How many parts the directory holds: mesh.mesh.000000 onwards, until one
/// is missing.
static int CountParts(const std::string& dir) {
    int n = 0;
    while (std::ifstream(SEM::MeshPartPath(dir, n)).good()) { n++; }
    return n;
}

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    const int rank = Mpi::WorldRank();

    std::vector<std::string> positional;
    SEM::ToolArgs args("combine_mesh", argc, argv);
    args.Usage(kUsage);
    args.Positional(positional);
    if (!args.Parse()) { return args.ExitCode(); }
    if (positional.size() != 2) {
        return args.Fail("partition_dir and output_mesh are required");
    }
    const std::string& partition_dir = positional[0];
    const std::string& output_file = positional[1];

    int nparts = rank == 0 ? CountParts(partition_dir) : 0;
    MPI_Bcast(&nparts, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (nparts == 0) {
        throw std::runtime_error("no partition files in " + partition_dir +
                                 " (expected " +
                                 SEM::MeshPartPath(partition_dir, 0) + ", ...)");
    }
    if (rank == 0) {
        std::cout << "Loading " << nparts << " partition files from: "
                  << partition_dir << std::endl;
    }
    std::unique_ptr<ParMesh> pmesh(
        SEM::LoadParMeshFromPartition(partition_dir, nparts, MPI_COMM_WORLD));

    const long long total_ne = pmesh->GetGlobalNE();
    if (rank == 0) {
        std::cout << "Total elements: " << total_ne << ", dimension: "
                  << pmesh->Dimension() << std::endl;
        std::cout << "Saving combined mesh to: " << output_file << std::endl;
    }

    SEM::WriteParMeshAsOne(*pmesh, output_file);

    if (rank == 0) {
        // The parts' record, if the tool that made them carried one, is the
        // stem's plan beside them.
        if (SEM::CarryMeshProvenance(SEM::MeshPartStem(partition_dir), output_file,
                                     "Combined from the partitions in " +
                                         partition_dir)) {
            std::cout << "Carried the build record to: "
                      << SEM::PlanPathForMesh(output_file) << std::endl;
        }
        std::cout << "Done! Combined mesh saved to: " << output_file << std::endl;
        std::cout << "\nFor GLVis visualization:\n";
        std::cout << "  glvis -m " << output_file << " -g <solution.gf>\n";
        std::cout << "\nNote: the solution.gf must be written on this mesh, as "
                     "ParGridFunction::SaveAsSerial writes one\n";
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
