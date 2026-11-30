// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file refine_mesh.cpp
 * @brief MPI-parallel mesh refinement tool using YAML config and FromConfig() material pipeline
 *
 * Reads a YAML config (same format as test_forward_simulation) to load mesh
 * and material, computes required element size from min velocity, max_freq,
 * PPW, and polynomial order, then applies conforming uniform refinement
 * via ParMesh::UniformRefinement().
 *
 * Usage:
 *   mpirun -np N ./refine_mesh --config config.yaml [options]
 */

#include <set>
#include <mfem.hpp>
#include "util/Directories.hpp"
#include "util/MeshPartWriter.hpp"
#include "util/ElementMetrics.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "material/MaterialFactory.hpp"
#include "config/YamlConfig.hpp"
#include "geo/MeshProvenance.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include "common/Types.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/MaterialBase.hpp"
#include "coupling/CoupledSimulationFacade.hpp"
#include "simulation/MeshReport.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <fstream>
#include <functional>
#include <iostream>
#include <cmath>
#include <map>
#include <algorithm>
#include <sys/stat.h>

using namespace mfem;
using namespace SEM;

const char* const kUsage =
    "Usage: mpirun -np N refine_mesh --config config.yaml --output-dir <dir> [options]\n"
    "\n"
    "Required:\n"
    "  --config <file>        YAML config file (mesh, material, order, mesh.max_freq, mesh.ppw)\n"
    "  --output-dir <dir>     Output directory for partitioned files (mesh.mesh.NNNNNN),\n"
    "                         one per rank. Required for parallel runs (np > 1)\n"
    "\n"
    "Optional:\n"
    "  --max-refinements <n>  At most n refinement levels, however many the criterion\n"
    "                         below asks for (default: no cap)\n"
    "  --save-as-one <file>   Also write the refined mesh as one serial mesh file\n"
    "  -h, --help             Show this help\n"
    "\n"
    "A serial run without --output-dir or --save-as-one writes the refined mesh\n"
    "as one file, refined.mesh, in the current directory.\n"
    "\n"
    "Refinement criteria:\n"
    "  h_required = v_min * ngll / (max_freq * ppw)   [ngll = order+1]\n"
    "  n_refinements = ceil(log2(h_current / h_required))\n"
    "\n"
    "Examples:\n"
    "  # Serial (single process)\n"
    "  refine_mesh --config config.yaml --output-dir MESH/\n"
    "\n"
    "  # Parallel\n"
    "  mpirun -np 8 refine_mesh --config config.yaml --output-dir MESH/\n"
    "\n"
    "  # With visualization mesh\n"
    "  mpirun -np 8 refine_mesh --config config.yaml --output-dir MESH/ --save-as-one refined.mesh\n";

// =============================================================================
// Build material and compute refinement levels
// =============================================================================

template<int Dim>
std::unique_ptr<MaterialBase> BuildMaterial(
    const YamlConfig& config, ParMesh& mesh, int order) {

    // Create FESpace (scalar, for material interpolation)
    H1_FECollection fec(order, Dim, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec);

    // Load material config
    MaterialConfig mat_config = LoadMaterialConfig(config);

    // Through the factory, as the solver builds it: every material type,
    // the anisotropic one included, which the hand-written switch here sent
    // to the acoustic builder.
    return material::CreateMaterial(mat_config, fes, GllTensorRule(Dim, order), Dim);
}

// Velocities per element (SEM::ElementVelocity), so `ComputeRefinementLevels`
// and the report read them either from a single `MaterialBase` or, on a
// coupled parent mesh, from each side's material laid onto its elements.

template<int Dim>
int ComputeRefinementLevels(ParMesh& mesh, const ElementVelocity& v_min_fn,
                             int order, real_t max_freq, real_t ppw,
                             MPI_Comm comm) {
    int ne = mesh.GetNE();
    int local_n_ref = 0;

    for (int e = 0; e < ne; e++) {
        // Each halving doubles the points per wavelength.
        const real_t have = ElementPpw(mesh, e, order, v_min_fn(e), max_freq);
        if (have < ppw) {
            int n_ref = static_cast<int>(std::ceil(std::log2(ppw / have)));
            local_n_ref = std::max(local_n_ref, n_ref);
        }
    }

    int global_n_ref = 0;
    MPI_Allreduce(&local_n_ref, &global_n_ref, 1, MPI_INT, MPI_MAX, comm);
    return global_n_ref;
}

// =============================================================================
// Main
// =============================================================================

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    int rank = Mpi::WorldRank();
    int nprocs = Mpi::WorldSize();

    // --- Parse arguments ---
    std::string config_file;
    std::string output_dir;
    std::string save_as_one_file;
    int max_refinements = 0;

    ToolArgs args("refine_mesh", argc, argv);
    args.Usage(kUsage);
    args.Add({"--config"}, config_file);
    args.Add({"--output-dir"}, output_dir);
    args.Add({"--save-as-one"}, save_as_one_file);
    args.Add({"--max-refinements"}, max_refinements);
    if (!args.Parse()) { return args.ExitCode(); }
    if (max_refinements < 0) {
        return args.Fail("--max-refinements must be 0 or more (got " +
                         std::to_string(max_refinements) + ")");
    }

    if (config_file.empty()) {
        return args.Fail("--config is required");
    }

    // Parallel run requires --output-dir
    if (nprocs > 1 && output_dir.empty()) {
        return args.Fail("--output-dir is required for parallel runs (np > 1)");
    }

    // Default: save as single mesh if no output dir specified (serial only)
    if (output_dir.empty() && save_as_one_file.empty()) {
        save_as_one_file = "refined.mesh";
    }

    // --- Load config ---
    if (rank == 0) std::cout << "Loading config: " << config_file << std::endl;
    YamlConfig config(config_file);
    if (!config.IsValid()) {
        if (rank == 0) {
            std::cerr << "Error: Invalid config: " << config.GetValidationError() << std::endl;
        }
        Mpi::Finalize();
        return 1;
    }

    int order = config.GetOrder();
    int dim = config.GetDimension();
    real_t max_freq = config.GetMaxFreq();
    real_t ppw = config.GetPPW();
    real_t cfl_factor = config.GetCflFactor();

    if (rank == 0) {
        std::cout << "  Dimension:  " << dim << "\n";
        std::cout << "  Order:      " << order << "\n";
        std::cout << "  Max freq:   " << max_freq << " Hz\n";
        std::cout << "  PPW target: " << ppw << "\n";
    }

    // --- Load mesh ---
    if (rank == 0) std::cout << "\nLoading mesh..." << std::endl;
    // The mesh's own geometry order is kept, as the solver keeps it
    // (SimulationFacade::SetupMeshFromConfig): a curved mesh is refined with
    // its own nodes and a straight one stays straight. Re-projecting onto the
    // simulation order added no shape and wrote order-N discontinuous nodes.
    // A coupled mesh is the coupled run's own parent mesh, so its sides are
    // built exactly as a run builds them.
    const bool is_coupled = (config.GetMaterialType() == "coupled");
    std::unique_ptr<CoupledSimulationFacade<2>> coupled2;
    std::unique_ptr<CoupledSimulationFacade<3>> coupled3;
    std::unique_ptr<ParMesh> owned;
    ParMesh* pmesh = nullptr;
    if (is_coupled) {
        if (dim == 2) {
            coupled2 = std::make_unique<CoupledSimulationFacade<2>>(MPI_COMM_WORLD);
            coupled2->LoadConfig(std::make_unique<YamlConfig>(config_file));
            coupled2->SetupMaterials();
            pmesh = &coupled2->ParentMesh();
        } else {
            coupled3 = std::make_unique<CoupledSimulationFacade<3>>(MPI_COMM_WORLD);
            coupled3->LoadConfig(std::make_unique<YamlConfig>(config_file));
            coupled3->SetupMaterials();
            pmesh = &coupled3->ParentMesh();
        }
    } else {
        owned.reset(LoadParMesh(config, MPI_COMM_WORLD));
        pmesh = owned.get();
    }

    long long local_ne = pmesh->GetNE();
    long long global_ne = 0;
    MPI_Allreduce(&local_ne, &global_ne, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        std::cout << "  Elements (global): " << global_ne << "\n";
    }

    // --- Velocities, per element of the mesh being refined -------------
    // Single material: from the material built on this mesh, and rebuilt on
    // the refined one. Coupled: from each side's material on its submesh,
    // laid onto the parent's elements through the submesh's parent map, and
    // carried to the refined elements through the refinement's embeddings.
    std::unique_ptr<MaterialBase> material;
    std::vector<real_t> v_min_of, v_max_of;   // coupled: per parent element

    ElementVelocity v_min_fn, v_max_fn;
    real_t v_min_global = 0.0, v_max_global = 0.0;

    if (is_coupled) {
        v_min_of.assign(pmesh->GetNE(), 0.0);
        v_max_of.assign(pmesh->GetNE(), 0.0);
        auto lay = [&](const MaterialBase& m, ParMesh& sub) {
            const Array<int>& map = dynamic_cast<ParSubMesh&>(sub).GetParentElementIDMap();
            for (int e = 0; e < map.Size(); e++) {
                v_min_of[map[e]] = m.GetElementMinVelocity(e);
                v_max_of[map[e]] = m.GetElementMaxVelocity(e);
            }
        };
        if (dim == 2) {
            lay(coupled2->FluidMaterial(), coupled2->FluidComponents().Mesh());
            lay(coupled2->SolidMaterial(), coupled2->SolidComponents().Mesh());
        } else {
            lay(coupled3->FluidMaterial(), coupled3->FluidComponents().Mesh());
            lay(coupled3->SolidMaterial(), coupled3->SolidComponents().Mesh());
        }
        real_t v_min_local = std::numeric_limits<real_t>::max(), v_max_local = 0.0;
        for (int e = 0; e < pmesh->GetNE(); e++) {
            v_min_local = std::min(v_min_local, v_min_of[e]);
            v_max_local = std::max(v_max_local, v_max_of[e]);
        }
        MPI_Allreduce(&v_min_local, &v_min_global, 1, MFEM_MPI_REAL_T, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(&v_max_local, &v_max_global, 1, MFEM_MPI_REAL_T, MPI_MAX,
                      MPI_COMM_WORLD);
        if (rank == 0) {
            std::cout << "  Type: coupled\n";
            std::cout << "  V_min (global): " << v_min_global << "\n";
            std::cout << "  V_max (global): " << v_max_global << "\n";
        }
        v_min_fn = [&v_min_of](int e) -> real_t { return v_min_of[e]; };
        v_max_fn = [&v_max_of](int e) -> real_t { return v_max_of[e]; };
    } else {
        if (rank == 0) std::cout << "\nLoading material..." << std::endl;
        if (dim == 2) {
            material = BuildMaterial<2>(config, *pmesh, order);
        } else {
            material = BuildMaterial<3>(config, *pmesh, order);
        }
        real_t v_min_local = material->GetMinVelocity();
        real_t v_max_local = material->GetMaxVelocity();
        MPI_Allreduce(&v_min_local, &v_min_global, 1, MFEM_MPI_REAL_T,
                      MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&v_max_local, &v_max_global, 1, MFEM_MPI_REAL_T,
                      MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0) {
            std::cout << "  Type: " << config.GetMaterialType() << "\n";
            std::cout << "  V_min (global): " << v_min_global << "\n";
            std::cout << "  V_max (global): " << v_max_global << "\n";
        }
        MaterialBase* m = material.get();
        v_min_fn = [m](int e) -> real_t {
            return m->GetElementMinVelocity(e);
        };
        v_max_fn = [m](int e) -> real_t {
            return m->GetElementMaxVelocity(e);
        };
    }

    // --- Compute refinement levels ---
    int n_ref;
    if (dim == 2) {
        n_ref = ComputeRefinementLevels<2>(*pmesh, v_min_fn, order,
                                            max_freq, ppw, MPI_COMM_WORLD);
    } else {
        n_ref = ComputeRefinementLevels<3>(*pmesh, v_min_fn, order,
                                            max_freq, ppw, MPI_COMM_WORLD);
    }

    if (rank == 0) {
        std::cout << "\nRefinement levels needed: " << n_ref;
    }
    if (args.Given("--max-refinements") && n_ref > max_refinements) {
        n_ref = max_refinements;
        if (rank == 0) { std::cout << " (capped at " << n_ref << " by --max-refinements)"; }
    }
    if (rank == 0) { std::cout << "\n"; }

    if (n_ref == 0) {
        if (rank == 0) {
            std::cout << "Mesh already satisfies PPW criterion. No refinement needed.\n";
        }
    }

    // --- Apply parallel uniform refinement ---
    // The single-material path holds a MaterialBase whose FESpace is bound to
    // the pre-refinement mesh; it is released here and rebuilt on the refined
    // one. The coupled path carries its per-element velocities to each new
    // element from the one it was cut from.
    if (!is_coupled) {
        material.reset();
        v_min_fn = nullptr;
        v_max_fn = nullptr;
    }

    for (int r = 0; r < n_ref; r++) {
        pmesh->UniformRefinement();
        if (is_coupled) {
            const CoarseFineTransformations& tr = pmesh->GetRefinementTransforms();
            std::vector<real_t> v_min_fine(pmesh->GetNE()), v_max_fine(pmesh->GetNE());
            for (int e = 0; e < pmesh->GetNE(); e++) {
                const int parent = tr.embeddings[e].parent;
                v_min_fine[e] = v_min_of[parent];
                v_max_fine[e] = v_max_of[parent];
            }
            v_min_of.swap(v_min_fine);
            v_max_of.swap(v_max_fine);
        }
        local_ne = pmesh->GetNE();
        MPI_Allreduce(&local_ne, &global_ne, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        if (rank == 0) {
            std::cout << "  Refinement " << (r + 1) << ": " << global_ne << " elements (global)\n";
        }
    }

    // --- Rebuild material on refined mesh for statistics ---
    if (!is_coupled) {
        if (dim == 2) {
            material = BuildMaterial<2>(config, *pmesh, order);
        } else {
            material = BuildMaterial<3>(config, *pmesh, order);
        }
        MaterialBase* m = material.get();
        v_min_fn = [m](int e) -> real_t { return m->GetElementMinVelocity(e); };
        v_max_fn = [m](int e) -> real_t { return m->GetElementMaxVelocity(e); };
    }

    // --- The refined mesh, measured as semsws --check measures a run's ---
    MeshReportOptions report;
    report.cfl_factor = cfl_factor;
    report.max_freq = max_freq;
    report.ppw = ppw;
    if (dim == 2) {
        ReportMesh<2>(*pmesh, order, v_min_fn, v_max_fn, report, MPI_COMM_WORLD,
                      "refined mesh");
    } else {
        ReportMesh<3>(*pmesh, order, v_min_fn, v_max_fn, report, MPI_COMM_WORLD,
                      "refined mesh");
    }

    // --- Output ---
    // Refining changes the counts the plan describes, so the resolution half
    // of it is not carried; how the mesh was built is unchanged by refinement
    // and is. Rank 0 owns the file either way.
    // Beside the mesh's file, or in its partition directory, where
    // partition_mesh puts it; an internal mesh has none, and a plan left
    // beside the target by an earlier mesh is removed.
    const std::string source_mesh = config.MeshRecordPath();
    auto CarryRecord = [&](const std::string& target) {
        if (rank != 0) { return; }
        if (SEM::CarryMeshProvenance(source_mesh, target,
                                     "Refined from the mesh named in " +
                                         std::string(config_file))) {
            std::cout << "Carried the build record to: "
                      << SEM::PlanPathForMesh(target) << std::endl;
        }
    };

    // One file: the serial mesh, rank 0 writes it.
    if (!save_as_one_file.empty()) {
        if (rank == 0) std::cout << "\nSaving as one mesh: " << save_as_one_file << std::endl;
        WriteParMeshAsOne(*pmesh, save_as_one_file);
        CarryRecord(save_as_one_file);
    }

    // Partitioned output: each rank writes its part in the parallel MFEM format
    // ParMesh(comm, istream) reads, communication groups included.
    if (!output_dir.empty()) {
        MakeDirectoriesOnRoot(output_dir, MPI_COMM_WORLD);

        if (rank == 0) {
            std::cout << "\nSaving partitioned mesh to: " << output_dir << "/\n";
            std::cout << "  " << nprocs << " partition files (mesh.mesh.NNNNNN)\n";
        }
        CarryRecord(MeshPartStem(output_dir));

        // Write partition files in batches to avoid Lustre MDS overload
        // at large rank counts (2000+)
        const int batch_size = 256;
        int num_batches = (nprocs + batch_size - 1) / batch_size;
        for (int batch = 0; batch < num_batches; batch++) {
            int batch_start = batch * batch_size;
            int batch_end = std::min(batch_start + batch_size, nprocs);

            if (rank >= batch_start && rank < batch_end) {
                const std::string fname = MeshPartPath(output_dir, rank);
                std::ofstream ofs(fname);
                // Not ParPrint on its own: the groups go out in the order
                // the mfem#5639 workaround needs, as partition_mesh's do.
                PrintParMeshWithSets(*pmesh, ofs);
                ofs.close();
                if (!ofs) {
                    throw std::runtime_error("cannot write the partition " +
                                             fname);
                }
            }

            MPI_Barrier(MPI_COMM_WORLD);
        }

        // Write partition_info.yaml (rank 0 only)
        if (rank == 0) {
            std::string info_file = output_dir + "/partition_info.yaml";
            std::ofstream info_ofs(info_file);
            info_ofs << "# Partition info generated by refine_mesh tool\n";
            info_ofs << "partition:\n";
            info_ofs << "  nparts: " << nprocs << "\n";
            info_ofs << "  method: refine\n";
            info_ofs << "\nmesh:\n";
            info_ofs << "  dimension: " << dim << "\n";
            info_ofs << "  num_elements_global: " << global_ne << "\n";
            info_ofs << "  refinement_levels: " << n_ref << "\n";
            info_ofs << "  source_config: " << config_file << "\n";
            info_ofs.close();
            std::cout << "  Wrote: " << info_file << "\n";
        }
    }

    if (rank == 0) std::cout << "\nDone.\n";

    Mpi::Finalize();
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
