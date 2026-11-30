// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file export_model.cpp
 * @brief Materialize a YAML-described material once and write per-field BPs
 *
 * Reads a SEMSWS YAML config, loads the mesh and the material on its GLL
 * points, and writes one .bp per parameter into an output directory: vp, vs
 * and rho for an isotropic solid, vp and rho for a fluid, and for an
 * anisotropic solid its parameters by the names of its parameterization (the
 * moduli c11 ... in Voigt form) and rho; plus qinv_kappa / qinv_mu when
 * attenuation is enabled. The material is built as the run builds it, through
 * the factory on the GLL rule of the order.
 *
 * A `material.type: coupled` model (2D or 3D) is written on the parent mesh, both
 * sides in one file per parameter, vs zero in the fluid -- the layout the
 * coupled FWI kernels are written in.
 *
 * The Q files hold 1/Q, not Q: that is the parameter the sensitivity kernel
 * differentiates, so a model and its gradient are in the same units and
 * update_model can step one with the other. See Q_PARAMETERISATION.md.
 *
 * Intended use: pre-pass before a multi-shot forward / FWI run when the
 * user-provided material is `format: grid` or `by_attribute_mixed` with a
 * `grid` sub-mode. Running this once into a shared directory lets every
 * subsequent shot consume the same BPs via `format: adios2`, avoiding N
 * concurrent ASCII grid reads.
 *
 * Usage:
 *   mpirun -np N ./semsws_export_model --config <config.yaml> --output-dir <out_dir>
 *
 * Notes on parallelism:
 *   - The BPs encode the writer-side `nprocs` and per-rank ne_local. Any
 *     run that later reads them with `format: adios2` must use the SAME
 *     number of MPI ranks as this export step (SEMSWS LoadFieldBP enforces).
 *   - The mesh partitioning is otherwise deterministic with MFEM's default
 *     partitioner, so per-rank ne_local matches automatically.
 *   - A mesh with a build record (`<mesh>.plan`) is checked against the config
 *     here as the run checks it, so a model is not exported onto a mesh the
 *     run would refuse.
 */

#include <mfem.hpp>
#include "util/Directories.hpp"
#include "material/MaterialFactory.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigError.hpp"
#include "config/ConfigLoaders.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "config/ConfigTypes.hpp"
#include "common/Types.hpp"
#include "material/MaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/isotropic/IsotropicIO.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "coupling/CoupledSimulationFacade.hpp"
#include "simulation/MeshRecordCheck.hpp"
#include "material/ADIOS2IO.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <iostream>
#include <map>
#include <string>

using namespace mfem;
using namespace SEM;

namespace {

/// An elastic material's parameters, whichever elastic it is.
template <int Dim>
void ExportSolid(const MaterialBase& material,
                 const ExportSink<MaterialFieldT<Dim>>& sink) {
    switch (material.GetType()) {
        case MaterialType::AnisotropicElastic:
            ExportFields(static_cast<const AnisotropicElasticMaterialT<Dim>&>(material), sink);
            return;
        case MaterialType::IsotropicElastic:
            ExportFields(static_cast<const ElasticMaterialBaseT<Dim>&>(material), sink);
            return;
        default:
            MFEM_ABORT("export of this solid material type is not implemented");
    }
}

template<int Dim>
int RunExport(const YamlConfig& config, const std::string& out_dir) {
    // Before the mesh is read, as the run does it.
    CheckMeshWasBuiltForThisRun(config, MPI_COMM_WORLD);
    SemSpace space = LoadSemSpace(config, MPI_COMM_WORLD);

    // Through the factory, as the solver builds it (ForwardSide::BuildMaterial).
    MaterialConfig mat_config = LoadMaterialConfig(config);
    const MaterialType mat_type = StringToMaterialType(mat_config.material_type);
    std::unique_ptr<MaterialBase> material = SEM::material::CreateMaterial(
        mat_config, *space.fes, GllTensorRule(Dim, space.order), Dim);

    // --- Output directory ---
    if (Mpi::Root()) {
        MakeDirectories(out_dir);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    if (mat_type == MaterialType::IsotropicAcoustic) {
        ExportMaterialBP(static_cast<const AcousticMaterialBaseT<Dim>&>(*material),
                         out_dir, MPI_COMM_WORLD);
    } else {
        ExportSolid<Dim>(*material,
                         WriteFieldsBP<MaterialFieldT<Dim>>(out_dir, MPI_COMM_WORLD));
    }

    if (Mpi::Root()) {
        std::cout << "[export_model] wrote BP files to: " << out_dir << std::endl;
    }
    return 0;
}

// A coupled model, on the parent mesh. Each side's material is built on its
// own submesh exactly as a coupled run builds it, and the parameters of the two
// are laid into one field each through the submeshes' parent maps -- the layout
// the coupled kernels are written in, so a model and its gradient are on one
// mesh. vs is zero in the fluid. An attenuating solid's 1/Q goes out the same
// way, zero (Q infinite) under the lossless water.
template<int Dim>
int RunExportCoupled(std::unique_ptr<YamlConfig> config,
                     const std::string& out_dir) {
    MPI_Comm comm = MPI_COMM_WORLD;
    CoupledSimulationFacade<Dim> sim(comm);
    sim.LoadConfig(std::move(config));
    sim.SetupMaterials();
    MFEM_VERIFY(!sim.FluidMaterial().HasAttenuation(),
        "exporting a coupled model with an attenuating fluid is not "
        "implemented; the coupled inversion takes attenuation in the solid only");

    if (Mpi::Root()) MakeDirectories(out_dir);
    MPI_Barrier(comm);

    const int ne = sim.ParentMesh().GetNE();
    const int ngll = sim.FluidComponents().Order() + 1;
    // Parameters the fluid has given its part of, until the solid's is in.
    std::map<std::string, MaterialFieldT<Dim>> open;
    auto lay = [&](const std::string& name, const Vector& side, ParMesh& sub) {
        MaterialFieldT<Dim>& out =
            open.try_emplace(name, ne, ngll).first->second;
        const int per = out.PointsPerElement();
        const Array<int>& map = dynamic_cast<ParSubMesh&>(sub).GetParentElementIDMap();
        MFEM_VERIFY(side.Size() == map.Size() * per, name << " has " << side.Size()
                    << " values, the submesh " << map.Size() << " elements of "
                    << per);
        const real_t* src = side.HostRead();
        real_t* dst = out.Data().HostReadWrite();
        for (int e = 0; e < map.Size(); ++e) {
            for (int q = 0; q < per; ++q) dst[map[e] * per + q] = src[e * per + q];
        }
    };
    auto write = [&](const std::string& name, const std::string& quantity) {
        SaveFieldBP(out_dir + "/" + name + ".bp", "data", open.at(name), comm, quantity);
        open.erase(name);
    };

    ExportFields<Dim>(
        static_cast<const AcousticMaterialBaseT<Dim>&>(sim.FluidMaterial()),
        [&](const std::string& name, const std::string&, const MaterialFieldT<Dim>& f) {
            lay(name, f.Data(), sim.FluidComponents().Mesh());
        });
    ExportSolid<Dim>(sim.SolidMaterial(),
                     [&](const std::string& name, const std::string& quantity,
                         const MaterialFieldT<Dim>& f) {
                         lay(name, f.Data(), sim.SolidComponents().Mesh());
                         write(name, quantity);
                     });
    // What only the fluid has: an anisotropic solid's rock has no vp.
    while (!open.empty()) {
        const std::string name = open.begin()->first;
        write(name, name);
    }

    if (Mpi::Root()) {
        std::cout << "[export_model] wrote coupled BP files to: " << out_dir
                  << std::endl;
    }
    return 0;
}

}  // namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    std::string config_file;
    std::string out_dir;
    ToolArgs args("semsws_export_model", argc, argv);
    args.Usage("Usage: mpirun -np N semsws_export_model --config <config.yaml> "
               "--output-dir <dir>\n"
               "  --config <yaml>      Configuration file (YAML); same "
               "schema as the semsws binary\n"
               "  --output-dir <dir>   Output directory, one <name>.bp per parameter:\n"
               "                         isotropic solid    vp vs rho\n"
               "                         fluid              vp rho\n"
               "                         anisotropic solid  its parameters (c11 ... in\n"
               "                                            Voigt form) and rho\n"
               "                         coupled            vp vs rho on the whole mesh,\n"
               "                                            vs zero in the fluid (an\n"
               "                                            anisotropic solid's own\n"
               "                                            parameters, and vp, rho)\n"
               "                       plus qinv_kappa qinv_mu, holding 1/Q, with "
               "attenuation\n"
               "A run reads the files with the rank count that wrote them: export "
               "with the N\nthe run will use.\n");
    // -config and -out are the driver's spellings (semsws_driver preflight).
    args.Add({"--config", "-config"}, config_file);
    // -out is the forward driver's spelling and --out-dir the FWI driver's tests'.
    args.Add({"--output-dir", "-out", "--out-dir"}, out_dir);
    if (!args.Parse()) { return args.ExitCode(); }

    if (config_file.empty() || out_dir.empty()) {
        return args.Fail("--config and --output-dir are required");
    }

    auto config = std::make_unique<YamlConfig>(config_file);
    SEM_CONFIG_REQUIRE(config->IsValid(),
                       "Config error: " << config->GetValidationError());

    if (config->GetMaterialType() == "coupled") {
        return config->GetDimension() == 3 ? RunExportCoupled<3>(std::move(config), out_dir)
                                           : RunExportCoupled<2>(std::move(config), out_dir);
    }

    int rc = (config->GetDimension() == 2)
                 ? RunExport<2>(*config, out_dir)
                 : RunExport<3>(*config, out_dir);
    return rc;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
