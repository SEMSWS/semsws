// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SimulationFacadeSetup.cpp
 * @brief Setup methods for SimulationFacade class
 *
 * Contains all configuration and setup methods:
 * - LoadConfig
 * - SetupMeshFromConfig
 * - SetupMaterialFromConfig
 * - SetupOperatorFromConfig
 * - SetupSourcesFromConfig
 * - SetupReceiversFromConfig
 * - SetupFromConfig
 */

#include "simulation/SimulationFacade.hpp"
#include "util/Directories.hpp"
#include "util/MeshPartWriter.hpp"
#include "operator/damping/CerjanABC.hpp"
#include "mesher/sphere/GriddedSurface.hpp"
#include "geo/MeshProvenance.hpp"
#include "simulation/MeshRecordCheck.hpp"
#include "simulation/SpongeCheck.hpp"
#include "common/Types.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include "util/Profiler.hpp"

#include <filesystem>

namespace SEM {

using namespace mesher::sphere;

// =============================================================================
// Helper Functions
// =============================================================================

namespace {

/// Validate local DOFs fit in int (for gather_map arrays)
void ValidateLocalDOFSize(const ParFiniteElementSpace& fes, MPI_Comm comm, int rank) {
    HYPRE_BigInt local_tdofs = fes.GetTrueVSize();
    HYPRE_BigInt global_tdofs = fes.GlobalTrueVSize();

    constexpr HYPRE_BigInt INT_MAX_VAL = 2147483647LL;

    // Check local DOFs fit in int (required for gather_map arrays)
    if (local_tdofs > INT_MAX_VAL) {
        if (rank == 0) {
            std::cerr << "\n[ERROR] Local DOFs (" << local_tdofs
                      << ") exceed 32-bit integer limit (2.1B).\n"
                      << "        Solution: Use more MPI ranks to reduce per-rank DOFs.\n"
                      << "        Current global DOFs: " << global_tdofs << "\n\n";
        }
        MPI_Abort(comm, 1);
    }

    // Warning for approaching limit (80%)
    if (local_tdofs > INT_MAX_VAL * 0.8 && rank == 0) {
        std::cerr << "\n[WARNING] Local DOFs (" << local_tdofs
                  << ") approaching 32-bit limit.\n"
                  << "          Consider using more MPI ranks for safety margin.\n\n";
    }
}

}  // anonymous namespace

// =============================================================================
// Configuration Methods
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::LoadConfig(const std::string& yaml_file) {
    config_ = std::make_unique<YamlConfig>(yaml_file);

    // Check validation result
    if (!config_->IsValid()) {
        MFEM_ABORT("Invalid configuration file: " + config_->GetValidationError());
    }

    // Create output directory (rank 0 only, then barrier)
    std::string output_dir = config_->GetOutputDirectory();
    if (!output_dir.empty()) {
        if (rank_ == 0) {
            MakeDirectories(output_dir);
        }
        MPI_Barrier(comm_);
    }

    // Extract common parameters and set in runner
    real_t dt = config_->GetDt();
    int nt = config_->GetNumSteps();
    fwd_.runner.SetDt(dt);
    fwd_.runner.SetNumSteps(nt);

    // Set order in components
    fwd_.comp.SetOrder(config_->GetOrder());

    return *this;
}

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::LoadConfig(std::unique_ptr<YamlConfig> config) {
    config_ = std::move(config);

    // Check validation result
    if (!config_->IsValid()) {
        MFEM_ABORT("Invalid configuration file: " + config_->GetValidationError());
    }

    // Create output directory (rank 0 only, then barrier)
    std::string output_dir = config_->GetOutputDirectory();
    if (!output_dir.empty()) {
        if (rank_ == 0) {
            MakeDirectories(output_dir);
        }
        MPI_Barrier(comm_);
    }

    // Extract common parameters and set in runner
    real_t dt = config_->GetDt();
    int nt = config_->GetNumSteps();
    fwd_.runner.SetDt(dt);
    fwd_.runner.SetNumSteps(nt);

    // Set order in components
    fwd_.comp.SetOrder(config_->GetOrder());

    return *this;
}

// =============================================================================
// Mesh Setup Methods
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupMeshFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupMeshFromConfig");

    constexpr int dim = Dim;
    int order = fwd_.comp.Order();

    // Before the file is opened: a 150 MB read is a poor way to find out the
    // mesh was built from a different model.
    CheckMeshWasBuiltForThisRun(*config_, comm_);

    // Load mesh via config loader
    std::unique_ptr<ParMesh> mesh(LoadParMesh(*config_, comm_));
    // The observation file's positions are this mesh's, or the file was
    // placed on another one.
    CheckObservationFileMesh(*config_, *mesh);

    UseMeshGeometry(*mesh);

    // Save mesh if enabled in config (vis.mesh: true)
    if (config_->GetMeshSave()) {
        std::string vis_dir = config_->GetVisDirectory();
        MakeDirectories(vis_dir);
        WriteParMeshAsOne(*mesh, vis_dir + "/mesh.mesh");
    }

    // Set mesh in components
    fwd_.comp.SetMesh(std::move(mesh));

    // Create FE spaces based on material type
    std::string mat_type_str = config_->GetMaterialType();
    SEM::MaterialType mat_type = StringToMaterialType(mat_type_str);
    DomainType domain = GetDomainFromMaterial(mat_type);
    int vdim = (domain == DomainType::Solid) ? dim : 1;

    fwd_.comp.CreateFESpaces(order, vdim);

    mesh_ready_ = true;

    return *this;
}

// =============================================================================
// Material Setup Methods
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupScalesFromConfig() {
    MFEM_VERIFY(mesh_ready_ && material_ready_,
                "the units are taken from the mesh and the material");
    scales_ = Scales{};
    if (config_->GetScaling() != "auto") { return *this; }

    ScaleSurvey survey;
    SurveyMesh(survey, fwd_.comp.Mesh());
    SurveyMaterial(survey, *fwd_.material);
    scales_ = survey.Finish(comm_);
    return *this;
}

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupMaterialFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupMaterialFromConfig");
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up before material");

    fwd_.material = fwd_.BuildMaterial(LoadMaterialConfig(*config_));

    material_ready_ = true;

    return *this;
}

// =============================================================================
// Operator Setup Methods
// =============================================================================

template<int Dim>
OperatorConfig SimulationFacade<Dim>::OperatorConfigFor(const MaterialBase& material) {
    // The sponge on the boundaries the config names.
    ABCConfig abc = config_->GetABCConfig();
    VerifySpongeGeometry(*config_, abc);
    DampingConfig sponge;
    if (!abc.sides.empty()) {
        Array<int> abc_attrs = GetABCBoundaryAttributes(abc, Dim, fwd_.comp.Mesh());
        sponge = damping::SpongeConfigFor(
            abc, std::vector<int>(abc_attrs.begin(), abc_attrs.end()), Dim);
    }
    // boundary.dirichlet: p = 0 (a solid naming one is refused at validation).
    Array<int> held;
    if (material.GetDomainType() == DomainType::Fluid) {
        held = GetDirichletBoundaryAttributes(*config_, Dim, fwd_.comp.Mesh());
    }
    return fwd_.OperatorConfigFor(material, *config_, fwd_.runner.Dt(), scales_,
                                   sponge, held, fwd_.comp.Mesh());
}

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupOperatorFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupOperatorFromConfig");
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up before operator");
    MFEM_VERIFY(material_ready_, "Material must be set up before operator");

    fwd_.SetupOperator(*config_, scales_, OperatorConfigFor(*fwd_.material));
    operator_ready_ = true;

    return *this;
}

// =============================================================================
// Source Setup Methods
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupSourcesFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupSourcesFromConfig");
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up before sources");
    MFEM_VERIFY(operator_ready_, "Operator must be set up before sources");

    // A geographic source with a datum drops along the radius, as a station
    // does: placed along z instead, a source and a station asking for the same
    // 100 km at the same latitude and longitude ended up 39 km apart.
    fwd_.LoadSources(*config_, fwd_.LoadSourceConfig(*config_),
                      fwd_.runner.NumSteps(), fwd_.runner.Dt(), comm_, nullptr);

    // The amplitude unit is the displacement the largest nodal source term
    // makes against one element's stiffness; the sources are then divided by
    // the load unit it gives.
    if (scales_.enabled) {
        scales_.amplitude = 1.0;
        scales_.amplitude = AmplitudeScale(
            fwd_.PeakLoad() / scales_.LoadUnit(fwd_.Solid()), comm_);
        fwd_.ScaleSources(scales_);
    }

    fwd_.op->SetupSource(*fwd_.sources);
    sources_ready_ = true;

    return *this;
}

// =============================================================================
// Receiver Setup Methods
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupReceiversFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupReceiversFromConfig");
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up before receivers");
    MFEM_VERIFY(material_ready_, "Material must be set up before receivers");

    // Skip receiver setup if no receivers section (inversion mode)
    if (!config_->HasReceivers()) {
        return *this;
    }

    // HDF5 and SU are written under the config's file name; the other
    // formats name their files themselves.
    std::string recv_filename = "";
    for (const auto& f : config_->GetReceiverOutputFormats()) {
        if (f == "hdf5" || f == "su") {
            recv_filename = config_->GetReceiverOutputFilename();
            break;
        }
    }
    const std::string filtered = fwd_.LoadReceivers(
        *config_, fwd_.runner.NumSteps(), fwd_.runner.Dt(), scales_, comm_, nullptr,
        recv_filename);
    if (fwd_.receivers) {
        receivers_ready_ = true;
    }
    if (!filtered.empty()) {
        // Stations were asked for and none of them is in the mesh. The run
        // is about to record nothing at all, which reads afterwards as a
        // quiet simulation rather than as a config that missed.
        long long kept = fwd_.receivers->NumReceivers();
        long long kept_any = 0;
        MPI_Allreduce(&kept, &kept_any, 1, MPI_LONG_LONG, MPI_MAX, comm_);
        if (kept_any == 0 && IsRoot()) {
            std::cerr << "WARNING: every receiver was filtered; this run "
                         "will record nothing. See " << filtered << std::endl;
        }
    }

    return *this;
}

// =============================================================================
// Combined Setup
// =============================================================================

template<int Dim>
typename SimulationFacade<Dim>::DerivedType&
SimulationFacade<Dim>::SetupFromConfig() {
    MFEM_VERIFY(config_, "Config must be loaded before SetupFromConfig");

    {
        PROFILE_REGION("Setup:MeshFromConfig");
        SetupMeshFromConfig();
    }
    memory_report_.Record("MeshLoaded");

    {
        PROFILE_REGION("Setup:MaterialFromConfig");
        SetupMaterialFromConfig();
    }
    memory_report_.Record("MaterialSetup");

    SetupScalesFromConfig();

    {
        PROFILE_REGION("Setup:OperatorFromConfig");
        SetupOperatorFromConfig();
    }
    memory_report_.Record("OperatorBuilt");

    // Validate DOF sizes before kernel allocations (gather_map uses int)
    ValidateLocalDOFSize(fwd_.comp.FES(), comm_, rank_);

    {
        PROFILE_REGION("Setup:SourcesFromConfig");
        SetupSourcesFromConfig();
    }
    {
        PROFILE_REGION("Setup:ReceiversFromConfig");
        SetupReceiversFromConfig();
    }
    CheckPointsOutsideSponge(*fwd_.op, fwd_.comp.Mesh(), fwd_.sources.get(),
                             fwd_.receivers.get(),
                             config_->GetABCConfig().allow_points_inside, comm_);
    memory_report_.Record("SourceReceiverSetup");

    // Check CFL condition using factor from config (warn but don't abort by default)
    // Users can call CheckCFL(cfl_factor, true) to abort on violation
    CheckCFL(config_->GetCflFactor(), false);

    // Check wavelength sampling using mesh.max_freq and mesh.ppw from config
    real_t f_max = config_->GetMaxFreq();
    real_t ppw_required = config_->GetPPW();
    CheckWavelengthSampling(f_max, ppw_required, true);

    memory_report_.Record("SetupComplete");

    return *this;
}

// =============================================================================
// Device Initialization
// =============================================================================

template<int Dim>
void SimulationFacade<Dim>::DeviceInit() {
    PROFILE_REGION("DeviceInit");

    fwd_.DeviceInit(config_ ? config_->GetReceiverBufferSteps() : 0);
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::LoadConfig(const std::string&);
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::LoadConfig(const std::string&);
template SimulationFacade<2>::DerivedType& SimulationFacade<2>::LoadConfig(std::unique_ptr<YamlConfig>);
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::LoadConfig(std::unique_ptr<YamlConfig>);

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupMeshFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupMeshFromConfig();

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupMaterialFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupMaterialFromConfig();

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupScalesFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupScalesFromConfig();

template OperatorConfig SimulationFacade<2>::OperatorConfigFor(const MaterialBase&);
template OperatorConfig SimulationFacade<3>::OperatorConfigFor(const MaterialBase&);

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupOperatorFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupOperatorFromConfig();

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupSourcesFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupSourcesFromConfig();

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupReceiversFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupReceiversFromConfig();

template SimulationFacade<2>::DerivedType& SimulationFacade<2>::SetupFromConfig();
template SimulationFacade<3>::DerivedType& SimulationFacade<3>::SetupFromConfig();

template void SimulationFacade<2>::DeviceInit();
template void SimulationFacade<3>::DeviceInit();

}  // namespace SEM
