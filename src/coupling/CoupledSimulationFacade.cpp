// SPDX-License-Identifier: GPL-3.0-or-later
// Fluid-solid coupled simulation driver. See header for the design overview.

#include "simulation/SimulationIO.hpp"
#include "simulation/SpongeCheck.hpp"
#include "simulation/MeshRecordCheck.hpp"
#include "util/SharedDofConsistency.hpp"
#include "util/FloatEnv.hpp"

#include <algorithm>
#include "coupling/CoupledSimulationFacade.hpp"
#include "timeinteg/TimeIntegrator.hpp"
#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include "config/ConfigError.hpp"
#include "config/ConfigLoaders.hpp"
#include "common/AnisotropicModuli.hpp"
#include "material/MaterialField.hpp"
#include "material/ADIOS2IO.hpp"
#include "operator/damping/CerjanABC.hpp"
#include "srcrecv/SrcRecvLoaders.hpp"
#include "simulation/CFLReport.hpp"
#include "util/Directories.hpp"
#include "util/MeshPartWriter.hpp"
#include "util/ElementMetrics.hpp"
#include "util/Profiler.hpp"
#include "simulation/WavelengthReport.hpp"

#include <mfem.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace SEM {

using namespace mfem;

namespace {

/// Stop on a station the config lists and neither side records.
///
/// Each side keeps the stations of its own quantities that lie inside it
/// (ForwardSide::LoadReceivers), which is what lets one list serve both. A
/// station both sides drop -- a hydrophone under `type: [VEL]`, a node in the
/// rock under `type: [PS]`, a point outside the model -- stops the run.
void RefuseUnrecordedStations(const YamlConfig& cfg,
                              std::initializer_list<const ReceiverArray*> sides) {
    std::set<std::string> recorded;
    for (const ReceiverArray* side : sides) {
        if (!side) { continue; }
        for (const auto& kv : side->GetAllReceivers()) {
            for (const ReceiverData& r : kv.second) { recorded.insert(r.Name()); }
        }
    }
    std::ostringstream lost;
    int n = 0;
    for (const ReceiverDef& def : cfg.GetAllReceivers()) {
        if (recorded.count(def.name)) { continue; }
        bool fluid = false, solid = false;
        for (const std::string& t : def.types) {
            (IsAcousticReceiverType(StringToReceiverType(t)) ? fluid : solid) = true;
        }
        lost << "\n  '" << def.name << "' at [";
        for (size_t d = 0; d < def.location.size(); d++) {
            lost << (d ? ", " : "") << def.location[d];
        }
        lost << "]: ";
        if (fluid && solid) {
            lost << "inside neither the fluid nor the solid";
        } else if (solid) {
            lost << "not inside the solid, and receivers.type has no PS, the one quantity"
                    " the fluid records";
        } else {
            lost << "not inside the fluid, and receivers.type has none of DISP, VEL, ACC,"
                    " which the solid records";
        }
        n++;
    }
    SEM_CONFIG_REQUIRE(n == 0,
        n << " station(s) would record nothing:" << lost.str()
          << "\nA station records the quantities of the side it lies in: PS in the fluid,"
             " DISP/VEL/ACC in the solid. Add the missing type to receivers.type, or move"
             " or remove the station.");
}

}  // namespace

template<int Dim>
CoupledSimulationFacade<Dim>::CoupledSimulationFacade(MPI_Comm comm)
    : comm_(comm),
      fluid_fwd_(comm, "fluid"), solid_fwd_(comm, "solid")
{
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &num_procs_);

    // Not a SimulationFacade, so it has to ask for this itself. It did not,
    // and a single-precision coupled run went sevenfold slower the moment its
    // source started. See util/FloatEnv.hpp.
    EnableFlushToZero();
}

template<int Dim>
CoupledSimulationFacade<Dim>::~CoupledSimulationFacade() = default;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::LoadConfig(const std::string& yaml_file)
{
    auto cfg = std::make_unique<YamlConfig>(yaml_file);
    MFEM_VERIFY(cfg->IsValid(),
                "Failed to load coupled simulation config '" << yaml_file
                << "': " << cfg->GetValidationError());
    return LoadConfig(std::move(cfg));
}

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::LoadConfig(std::unique_ptr<YamlConfig> config)
{
    MFEM_VERIFY(config, "null YamlConfig passed to LoadConfig");
    MFEM_VERIFY(config->IsCoupledMaterial(),
                "CoupledSimulationFacade requires material.type: coupled");
    config_      = std::move(config);
    coupled_cfg_ = LoadCoupledMaterialConfig(*config_);

    // Create the top-level output directory (rank 0, everyone waits).
    // Mirrors SimulationFacade<Dim>::LoadConfig so that log.txt / summary.txt
    // / wavefield subdirs can be opened without the user pre-creating the
    // directory. The GLVis writer still creates its own nested subdirs.
    const std::string outdir = config_->GetOutputDirectory();
    if (!outdir.empty()) {
        if (IsRoot()) {
            std::error_code ec;
            std::filesystem::create_directories(outdir, ec);
            MFEM_VERIFY(!ec, "cannot create output directory '" << outdir
                        << "': " << ec.message());
        }
        MPI_Barrier(comm_);
    }
    return *this;
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

namespace {

/// Let a side read its `format: adios2` model from files on the parent mesh.
///
/// A coupled model exported with `semsws_export_model`, and every model a
/// coupled inversion updates, holds one field per parameter over the whole
/// parent mesh -- the layout the coupled kernels are written in. A side's
/// material is built on its submesh, so the side's own elements are taken out
/// through the submesh's parent map and written next to the run's output,
/// and the side reads those. Files already on the submesh are used as they
/// are: the layout is told by the element count, decided over all ranks, since
/// a rank holding only one side has the same count either way. The side's
/// files are written in the shape its dimension's loader reads.
template <int Dim>
void UseParentLayoutModel(MaterialConfig& cfg, ParSubMesh& sub, int parent_ne,
                          const std::string& dir, const std::string& side,
                          MPI_Comm comm)
{
    if (cfg.format != "adios2") return;
    struct Entry { std::string* path; const char* quantity; const char* name; };
    std::vector<Entry> entries = {
        {&cfg.adios2_vp_file, "vp", "vp"},
        {&cfg.adios2_vs_file, "vs", "vs"},
        {&cfg.adios2_rho_file, "rho", "rho"},
        {&cfg.adios2_qinv_kappa_file, "qinv", "qinv_kappa"},
        {&cfg.adios2_qinv_mu_file, "qinv", "qinv_mu"},
    };
    // An anisotropic side's parameters, each tagged with its own name.
    for (auto& kv : cfg.adios2_moduli_files) {
        entries.push_back({&kv.second, kv.first.c_str(), kv.first.c_str()});
    }
    const Array<int>& map = sub.GetParentElementIDMap();
    const int sub_ne = sub.GetNE();
    for (const Entry& e : entries) {
        if (e.path->empty()) continue;
        int file_ne = 0, per = 0;
        const Vector in = LoadFieldFlatBP(*e.path, "data", comm, file_ne, per,
                                          e.quantity);
        int parent_layout = (file_ne == parent_ne && file_ne != sub_ne) ? 1 : 0;
        int sub_layout_violated = (file_ne != sub_ne && file_ne != parent_ne) ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &parent_layout, 1, MPI_INT, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &sub_layout_violated, 1, MPI_INT, MPI_MAX,
                      comm);
        MFEM_VERIFY(!sub_layout_violated, "material." << side << ": " << *e.path
                    << " has neither the parent mesh's nor the " << side
                    << " submesh's element count on some rank");
        if (!parent_layout) continue;
        MFEM_VERIFY(file_ne == parent_ne, "material." << side << ": "
                    << *e.path << " is on the parent mesh on some ranks only");
        const int n = static_cast<int>(std::lround(std::pow(double(per), 1.0 / Dim)));
        MaterialFieldT<Dim> part(sub_ne, n);
        MFEM_VERIFY(part.PointsPerElement() == per, "material." << side << ": "
                    << *e.path << " holds " << per << " values an element");
        const real_t* src = in.HostRead();
        real_t* dst = part.HostWrite();
        for (int el = 0; el < sub_ne; ++el) {
            for (int q = 0; q < per; ++q) dst[el * per + q] = src[map[el] * per + q];
        }
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0) std::filesystem::create_directories(dir);
        MPI_Barrier(comm);
        const std::string path = dir + "/" + side + "_" + e.name + ".bp";
        SaveFieldBP(path, "data", part, comm, e.quantity);
        *e.path = path;
    }
}

template<int Dim>
void SetupSubmesh(SimulationComponents<Dim>& comp,
                  ParMesh& parent,
                  const std::vector<int>& domain_attrs,
                  int order,
                  int vdim)
{
    Array<int> attrs(static_cast<int>(domain_attrs.size()));
    for (int i = 0; i < attrs.Size(); ++i) attrs[i] = domain_attrs[i];
    // Heap-allocate so SimulationComponents can take std::unique_ptr<ParMesh>.
    auto* sub = new ParSubMesh(ParSubMesh::CreateFromDomain(parent, attrs));
    // ParSubMesh carries the parent's nodes across, so a curved parent gives
    // curved halves.
    UseMeshGeometry(*sub);
    comp.SetOrder(order);
    comp.SetMesh(std::unique_ptr<ParMesh>(sub));
    comp.CreateFESpaces(order, vdim);
    // A ParSubMesh can come out with its ranks pairing shared DOFs wrongly,
    // and then every step runs and the answer depends on the rank count. See
    // SharedDofConsistency.hpp. Cheap next to the run: one projection per axis.
    VerifySharedDofConsistency(comp.FES(), "coupled submesh");
}

}  // namespace

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::SetupMaterials()
{
    MFEM_VERIFY(config_, "LoadConfig must be called before SetupMaterials");
    MFEM_VERIFY(!fluid_fwd_.material,
                "CoupledSimulationFacade::SetupMaterials already called");

    // 1. Parent mesh (same path as single-physics simulations), checked
    // against the record it was built from first, as the single-physics setup
    // does. Every whole-Earth run is coupled, so this is the route the record
    // matters most on.
    CheckMeshWasBuiltForThisRun(*config_, comm_);
    {
        PROFILE_REGION("Setup:MeshFromConfig");
        parent_mesh_.reset(LoadParMesh(*config_, comm_));
        CheckObservationFileMesh(*config_, *parent_mesh_);
    }
    MFEM_VERIFY(parent_mesh_, "LoadParMesh returned null for coupled config");
    memory_report_.Record("MeshLoaded");

    // Sanity: parent must have BOTH element attributes that the coupled
    // config references. Misconfiguration here produces a deeply confusing
    // error later (empty submesh on all ranks), so catch it up front.
    //
    // Checked per attribute, not per domain: a domain of several attributes
    // where one of them names nothing still builds a submesh, so a typo in a
    // multi-band config would otherwise pass silently.
    {
        const std::set<int> present(parent_mesh_->attributes.begin(),
                                    parent_mesh_->attributes.end());
        auto verify_all = [&](const std::vector<int>& attrs, const char* side) {
            for (int attr : attrs) {
                // attributes is the set observed on this rank; aggregate via
                // MPI so ranks holding none of them don't abort.
                int here = present.count(attr) ? 1 : 0;
                int anywhere = 0;
                MPI_Allreduce(&here, &anywhere, 1, MPI_INT, MPI_LOR, comm_);
                MFEM_VERIFY(anywhere, "parent mesh has no elements with "
                            << side << " attribute " << attr);
            }
        };
        verify_all(coupled_cfg_.fluid_attributes, "fluid");
        verify_all(coupled_cfg_.solid_attributes, "solid");
    }

    // vis.mesh: the parent mesh, as a single-physics run saves its own.
    if (config_->GetMeshSave()) {
        const std::string vis_dir = config_->GetVisDirectory();
        MakeDirectories(vis_dir);
        WriteParMeshAsOne(*parent_mesh_, vis_dir + "/mesh.mesh");
    }

    const int order = config_->GetOrder();
    MFEM_VERIFY(order > 0, "simulation.order must be set (got " << order << ")");

    // 2. Submesh + FE spaces per domain.
    //    Fluid: scalar field (displacement potential φ), vdim = 1.
    //    Solid: vector displacement u_s, vdim = Dim.
    {
        PROFILE_REGION("Setup:Submeshes");
        SetupSubmesh<Dim>(fluid_fwd_.comp, *parent_mesh_,
                          coupled_cfg_.fluid_attributes, order, /*vdim=*/1);
        SetupSubmesh<Dim>(solid_fwd_.comp, *parent_mesh_,
                          coupled_cfg_.solid_attributes, order, /*vdim=*/Dim);
    }
    memory_report_.Record("SubmeshesBuilt");

    // 3. Materials — go through the same factory as single-physics paths
    //    so attenuation correction and future MaterialType additions apply
    //    automatically.
    {
        const std::string model_dir = config_->GetOutputDirectory() + "/model";
        UseParentLayoutModel<Dim>(coupled_cfg_.fluid,
                                  dynamic_cast<ParSubMesh&>(fluid_fwd_.comp.Mesh()),
                                  parent_mesh_->GetNE(), model_dir, "fluid", comm_);
        UseParentLayoutModel<Dim>(coupled_cfg_.solid,
                                  dynamic_cast<ParSubMesh&>(solid_fwd_.comp.Mesh()),
                                  parent_mesh_->GetNE(), model_dir, "solid", comm_);
    }
    {
        PROFILE_REGION("Setup:MaterialFromConfig");
        fluid_fwd_.material = fluid_fwd_.BuildMaterial(coupled_cfg_.fluid);
        solid_fwd_.material = solid_fwd_.BuildMaterial(coupled_cfg_.solid);
    }
    memory_report_.Record("MaterialSetup");

    // Physical sanity: the MaterialFactory returns concrete types matching
    // the YAML. Re-check domain assignment here so typos in the YAML fail
    // loudly rather than producing a silently inverted coupling later.
    MFEM_VERIFY(fluid_fwd_.material->GetDomainType() == DomainType::Fluid,
                "fluid sub-material resolves to domain "
                << (int)fluid_fwd_.material->GetDomainType()
                << " — material.fluid.type must be acoustic");
    MFEM_VERIFY(solid_fwd_.material->GetDomainType() == DomainType::Solid,
                "solid sub-material resolves to domain "
                << (int)solid_fwd_.material->GetDomainType()
                << " — material.solid.type must be elastic");

    return *this;
}

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::SetupFromConfig()
{
    MFEM_VERIFY(config_,
                "LoadConfig must be called before SetupFromConfig");
    MFEM_VERIFY(!setup_done_,
                "CoupledSimulationFacade::SetupFromConfig already called");
    SetupMaterials();
    const int order = config_->GetOrder();

    // The units of the time loop: one set for both sides, the size taken
    // over the whole parent mesh and the velocity and density over both
    // materials, so the coupling terms see the same units from either side.
    scales_ = Scales{};
    if (config_->GetScaling() == "auto") {
        ScaleSurvey survey;
        SurveyMesh(survey, *parent_mesh_);
        SurveyMaterial(survey, *fluid_fwd_.material);
        SurveyMaterial(survey, *solid_fwd_.material);
        scales_ = survey.Finish(comm_);
    }

    // 4. Operators. Both sides share a single dt read from simulation
    //    so the time loop stays aligned; the effective CFL is the min of
    //    the two sides.
    dt_ = config_->GetDt();
    nt_ = config_->GetNumSteps();
    MFEM_VERIFY(dt_ > 0.0, "simulation.dt must be positive");
    MFEM_VERIFY(nt_ > 0,   "simulation.steps must be positive");

    // Whatever the mesh names `fluid_solid` -- the same source
    // `FluidSolidInterface::DetectInterfaceAttributes` reads, which also
    // verifies both sides carry those attributes through the cut.
    auto interface_bdrs = [&](ParMesh& p) {
        std::set<int> out;
        if (p.bdr_attribute_sets.AttributeSetExists("fluid_solid")) {
            const mfem::Array<int>& named =
                p.bdr_attribute_sets.GetAttributeSet("fluid_solid");
            for (int i = 0; i < named.Size(); ++i) { out.insert(named[i]); }
        }
        return out;
    };
    auto as_set = [](const mfem::Array<int>& arr) {
        std::set<int> s;
        for (int i = 0; i < arr.Size(); ++i) s.insert(arr[i]);
        return s;
    };

    // Cerjan absorbing boundary.
    //
    // Cerjan is a **volumetric multiplicative taper**: every state DOF
    // whose physical position lies within `thickness` of one of the
    // boundary attributes listed in `abc_attrs` gets scaled down each
    // timestep. Note: this includes interface DOFs that happen to sit
    // inside a side-wall sponge layer; that is the physically correct
    // behavior (the sponge eats waves regardless of which material
    // they're propagating in), and it applies symmetrically on both
    // fluid and solid sides so the interface exchange stays balanced.
    //
    // The auto-generated interface attribute is never in `abc.sides` —
    // users specify outer faces (top/bottom/left/right/front/back) in
    // YAML and the interface is auto-detected — so no explicit
    // interface filter is needed.
    //
    // The only filter we do apply is "attribute actually exists on THIS
    // submesh": e.g., a bottom-face attr only shows up on the fluid
    // submesh in a water-over-rock setup, so passing it to the solid
    // side's DampingConfig would be a no-op. We strip it for clarity
    // and to avoid spurious diagnostic output, not for correctness.
    //
    // Dirichlet × Cerjan overlap: a held DOF is zero whatever the taper
    // multiplies it by (AcousticOperator::HoldDofs), so Dirichlet wins and
    // nothing filters its boundaries out of the damping list.
    DampingConfig fluid_sponge, solid_sponge;
    {
        ABCConfig abc = config_->GetABCConfig();
        // The same check the single-physics path runs. Without it a coupled
        // run whose mesh records `domain: chunk` could ask for the box sponge,
        // or the other way round, and find out by getting the wrong answer.
        VerifySpongeGeometry(*config_, abc);
        if (!abc.sides.empty() && abc.thickness > 0.0) {
            const mfem::Array<int> abc_attrs =
                GetABCBoundaryAttributes(abc, Dim, *parent_mesh_);
            if (abc_attrs.Size() > 0) {
                auto filter_to_submesh = [&](const ParMesh& sub_mesh) {
                    const auto sub_bdrs = as_set(sub_mesh.bdr_attributes);
                    std::vector<int> out;
                    for (int i = 0; i < abc_attrs.Size(); ++i) {
                        const int a = abc_attrs[i];
                        if (sub_bdrs.count(a)) out.push_back(a);
                    }
                    return out;
                };
                fluid_sponge = damping::SpongeConfigFor(
                    abc, filter_to_submesh(fluid_fwd_.comp.Mesh()), Dim);
                solid_sponge = damping::SpongeConfigFor(
                    abc, filter_to_submesh(solid_fwd_.comp.Mesh()), Dim);
            }
        }
    }

    // boundary.dirichlet is p = 0 on the fluid's part of the sides it names;
    // the solid's are traction-free. What it cannot mean is refused: the
    // coupling surface, where pinning phi would leave the exchange writing
    // into held rows, a rigid wall with nothing said, and a side with no fluid
    // on it.
    mfem::Array<int> fluid_dirichlet;
    {
        const auto interface = interface_bdrs(*parent_mesh_);
        const auto fluid_bdrs = as_set(fluid_fwd_.comp.Mesh().bdr_attributes);
        for (const DirichletEntry& entry :
                 GetDirichletEntries(*config_, Dim, *parent_mesh_)) {
            bool on_fluid = false;
            for (int a : entry.attrs) {
                SEM_CONFIG_REQUIRE(!interface.count(a),
                    "boundary.dirichlet: '" << entry.name << "' names the fluid-solid "
                    "interface (attribute " << a << "); p = 0 there would replace the "
                    "coupling with a wall. Remove the entry");
                if (fluid_bdrs.count(a)) {
                    fluid_dirichlet.Append(a);
                    on_fluid = true;
                }
            }
            SEM_CONFIG_REQUIRE(on_fluid,
                "boundary.dirichlet: '" << entry.name << "' touches no boundary of the "
                "fluid; it is the pressure condition p = 0 of a fluid, and a solid's side "
                "is traction-free without it. Remove the entry");
        }
    }

    // The ocean, on the solid side only (ForwardSide::OperatorConfigFor). The
    // fluid region of a coupled run is the outer core, which has no free
    // surface for water to sit on -- and a whole Earth is always coupled, so
    // this is the only place the ocean can ever be applied. Its boundary, as
    // every name the config gives, is the parent's.
    //
    // Both sides use the same integrator type so a per-step comparison against
    // a single-physics reference stays bit-reproducible when the interface
    // term is later zeroed out.
    fluid_fwd_.SetupOperator(*config_, scales_,
                         fluid_fwd_.OperatorConfigFor(*fluid_fwd_.material, *config_, dt_, scales_,
                                                  fluid_sponge, fluid_dirichlet,
                                                  *parent_mesh_));
    solid_fwd_.SetupOperator(*config_, scales_,
                         solid_fwd_.OperatorConfigFor(*solid_fwd_.material, *config_, dt_, scales_,
                                                  solid_sponge, mfem::Array<int>(),
                                                  *parent_mesh_));

    fluid_fwd_.runner.SetDt(dt_);
    fluid_fwd_.runner.SetNumSteps(nt_);
    fluid_fwd_.runner.SetT0(config_->GetT0());
    fluid_fwd_.runner.SetOperator(fluid_fwd_.op.get());
    fluid_fwd_.runner.SetIntegrator(fluid_fwd_.integrator.get());

    solid_fwd_.runner.SetDt(dt_);
    solid_fwd_.runner.SetNumSteps(nt_);
    solid_fwd_.runner.SetT0(config_->GetT0());
    solid_fwd_.runner.SetOperator(solid_fwd_.op.get());
    solid_fwd_.runner.SetIntegrator(solid_fwd_.integrator.get());

    // 6. Sources & receivers (if present in YAML). Routing is type-based:
    //   pressure      -> fluid (acoustic)        — error if put in solid
    //   force / MT    -> solid (elastic)         — error if put in fluid
    //   receiver PS   -> fluid
    //   receiver DISP/VEL/ACC/GRAD -> solid
    // Geometric validation (position actually inside the expected submesh)
    // is delegated to PointFinder inside PointSourceCollection / ReceiverArray;
    // a type-vs-position mismatch surfaces as a "point not found" error
    // from the per-submesh search.
    //
    // TODO (future): dipole / volumetric force sources in acoustic media
    // (e.g. vertical force in water from a submerged surface vibration).
    // When implemented, forces with an "acoustic" flag / location inside
    // the fluid submesh should route to fluid_fwd_.sources rather than
    // solid_fwd_.sources here. The domain routing rules above assume the
    // current source-type space (pressure, force, moment_tensor) only.
    SetupSourcesFromConfig();
    SetupReceiversFromConfig();
    {
        // Each side against its own sponge: the taper is built on the
        // submesh, so its bounding box is the side's, not the parent's.
        const bool allow = config_->GetABCConfig().allow_points_inside;
        CheckPointsOutsideSponge(*fluid_fwd_.op, fluid_fwd_.comp.Mesh(),
                                 fluid_fwd_.sources.get(), fluid_fwd_.receivers.get(),
                                 allow, comm_, "fluid");
        CheckPointsOutsideSponge(*solid_fwd_.op, solid_fwd_.comp.Mesh(),
                                 solid_fwd_.sources.get(), solid_fwd_.receivers.get(),
                                 allow, comm_, "solid");
    }
    SetupBornFromConfig();

    // 7. Interface cache — auto-detected attribute + per-quad normals /
    //    jacobianw / DOF lists ready for Step() to consume via the
    //    Apply*/Extract* API. Safe to set up here because both submeshes,
    //    FE spaces and materials are in place.
    iface_.Setup(*parent_mesh_,
                 static_cast<ParSubMesh&>(fluid_fwd_.comp.Mesh()),
                 static_cast<ParSubMesh&>(solid_fwd_.comp.Mesh()),
                 coupled_cfg_.fluid_attributes,
                 coupled_cfg_.solid_attributes,
                 fluid_fwd_.comp.FES(), solid_fwd_.comp.FES());

    // The sponge leaves Gamma_fs undamped, or the run is not reciprocal
    // where the sponge crosses it (WaveOperator::UntaperBoundary).
    fluid_fwd_.op->UntaperBoundary(iface_.InterfaceAttributes());
    solid_fwd_.op->UntaperBoundary(iface_.InterfaceAttributes());

    // Both interface terms carry 1/L^2 in the units of a scaled run: the
    // fluid unknown's unit rho0 U L is what makes the two agree.
    if (scales_.enabled) {
        iface_.SetUnitScale(real_t(1.0 / (scales_.length * scales_.length)));
    }

    setup_done_ = true;

    // The checks every run makes at the end of setup, as the single-physics
    // facade makes them: warned, not refused, so a marginal mesh shows its
    // numbers before the time loop.
    CheckCFL(config_->GetCflFactor(), /*abort_on_violation=*/false);
    CheckWavelengthSampling(config_->GetMaxFreq(), config_->GetPPW(), /*warn=*/true);

    memory_report_.Record("SetupComplete");
    return *this;
}

// ---------------------------------------------------------------------------
// Sources & Receivers
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledSimulationFacade<Dim>::SetupSourcesFromConfig()
{
    // Each side carries its own kinds; the water's pressure sources follow the
    // single-domain acoustic rule (ForwardSide::LoadSources), phi-integrated
    // in the adjoint modes and as sources.phi_integrate says. Stations are
    // placed against the parent, which carries the boundary names.
    auto [fluid_cfg, solid_cfg] =
        SourceConfig::SplitByDomain(ForwardSide<Dim>::LoadSourceConfig(*config_));
    fluid_fwd_.LoadSources(*config_, fluid_cfg, nt_, dt_, comm_, parent_mesh_.get());
    solid_fwd_.LoadSources(*config_, solid_cfg, nt_, dt_, comm_, parent_mesh_.get());

    // One amplitude unit for both sides, from whichever source is larger
    // against its side's load unit; each side is then divided by its own.
    if (scales_.enabled) {
        scales_.amplitude = 1.0;
        scales_.amplitude = AmplitudeScale(
            std::max(fluid_fwd_.PeakLoad() / scales_.LoadUnit(false),
                     solid_fwd_.PeakLoad() / scales_.LoadUnit(true)), comm_);
        fluid_fwd_.ScaleSources(scales_);
        solid_fwd_.ScaleSources(scales_);
    }

    if (fluid_fwd_.sources && fluid_fwd_.sources->NumSources() > 0) {
        fluid_fwd_.op->SetupSource(*fluid_fwd_.sources);
    }
    if (solid_fwd_.sources && solid_fwd_.sources->NumSources() > 0) {
        solid_fwd_.op->SetupSource(*solid_fwd_.sources);
    }
}

template<int Dim>
void CoupledSimulationFacade<Dim>::SetupReceiversFromConfig()
{
    if (!config_->HasReceivers()) return;

    // Each side loads the list for its own quantities, PS on the fluid and
    // DISP/VEL/ACC on the solid, and keeps the stations inside it; the ones a
    // side drops are logged as filtered_receivers_<side>.txt. A station that
    // neither side keeps stops the run. The parent: it carries the boundary
    // names, and a station placed on its boundary is on whichever submesh
    // owns that piece of it.
    for (ForwardSide<Dim>* side : {&fluid_fwd_, &solid_fwd_}) {
        side->LoadReceivers(*config_, nt_, dt_, scales_, comm_, parent_mesh_.get(),
                            side->Tagged(config_->GetReceiverOutputFilename()));
    }
    RefuseUnrecordedStations(*config_, {fluid_fwd_.receivers.get(), solid_fwd_.receivers.get()});
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// simulation.mode: born
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledSimulationFacade<Dim>::SetupBornFromConfig()
{
    const SimulationMode mode = config_->Mode();
    if (mode != SimulationMode::Born && mode != SimulationMode::GnHvp) return;
    // The perturbation is a field on the parent mesh, as a model or a
    // kernel is; each side's elements are read out of it through its
    // submesh's parent map, the inverse of the scatter the kernels use.
    born_ = std::make_unique<BornRun<Dim>>(*config_, scales_, comm_, dt_);
    auto add = [&](SimulationComponents<Dim>& comp, const MaterialBase& material,
                   WaveOperator& op, PointSourceCollection* sources) {
        BornSide<Dim>& b = born_->AddSide();
        b.material = &material;
        b.fes = &comp.FES();
        b.op = &op;
        b.u0 = &comp.U();
        b.v0 = &comp.V();
        b.a0 = &comp.A();
        b.sources = sources;
        b.parent_elements = &static_cast<ParSubMesh&>(comp.Mesh()).GetParentElementIDMap();
        b.parent_ne = parent_mesh_->GetNE();
    };
    add(fluid_fwd_.comp, *fluid_fwd_.material, *fluid_fwd_.op, fluid_fwd_.sources.get());
    add(solid_fwd_.comp, *solid_fwd_.material, *solid_fwd_.op, solid_fwd_.sources.get());
    if (born_->FiniteDifference()) { BuildPerturbedModel(); }
    born_->Setup();

    // The same stations, reading the scattered state, written as
    // <filename>_born_{fluid,solid}. gn_hvp builds its own from the observed
    // bundle instead (AdjointSide::MakeBornReceivers).
    if (mode == SimulationMode::Born && config_->HasReceivers()) {
        for (const bool solid : {false, true}) {
            BornSide<Dim>& b = born_->Side(solid);
            b.receivers.reset(LoadReceivers(
                *config_, *b.fes, comm_, solid ? DomainType::Solid : DomainType::Fluid,
                nt_, dt_, parent_mesh_.get()));
            if (!b.receivers) continue;
            ConfigureReceivers(*b.receivers, b.u.get(), b.v.get(), b.a.get(), scales_,
                               solid, *config_,
                               config_->GetReceiverOutputFilename()
                                   + (solid ? "_born_solid" : "_born_fluid"));
        }
    }
}

template<int Dim>
void CoupledSimulationFacade<Dim>::BuildPerturbedModel()
{
    // Each side's own material description with the perturbed fields swapped
    // in -- files on the parent mesh, as a coupled model's are -- and the
    // side's elements taken out of them as the run's own were.
    MaterialConfig f = coupled_cfg_.fluid;
    MaterialConfig s = coupled_cfg_.solid;
    born_->PerturbModel(f);
    born_->PerturbModel(s);
    if (!f.attenuation.enabled) { f.adios2_qinv_kappa_file.clear(); }
    {
        const std::string dir = config_->GetOutputDirectory() + "/model_born";
        UseParentLayoutModel<Dim>(f, dynamic_cast<ParSubMesh&>(fluid_fwd_.comp.Mesh()),
                                  parent_mesh_->GetNE(), dir, "fluid", comm_);
        UseParentLayoutModel<Dim>(s, dynamic_cast<ParSubMesh&>(solid_fwd_.comp.Mesh()),
                                  parent_mesh_->GetNE(), dir, "solid", comm_);
    }
    BornSide<Dim>& bf = born_->Side(0);
    BornSide<Dim>& bs = born_->Side(1);
    bf.perturbed_material = fluid_fwd_.BuildMaterial(f);
    bs.perturbed_material = solid_fwd_.BuildMaterial(s);
    bf.perturbed_op = fluid_fwd_.BuildOperator(*bf.perturbed_material, fluid_fwd_.op_cfg);
    bs.perturbed_op = solid_fwd_.BuildOperator(*bs.perturbed_material, solid_fwd_.op_cfg);
    bf.perturbed_material->ReleaseAfterSetup(MaterialUse::Forward);
    bs.perturbed_material->ReleaseAfterSetup(MaterialUse::Forward);
    bf.perturbed_op->UntaperBoundary(iface_.InterfaceAttributes());
    bs.perturbed_op->UntaperBoundary(iface_.InterfaceAttributes());
}

template<int Dim>
void CoupledSimulationFacade<Dim>::AdvanceBorn(real_t t_next)
{
    PROFILE_REGION_GPU("Born:Step");
    born_->Step(t_next, [&](const std::vector<BornField>& fields) {
        const BornField& f = fields[0];
        const BornField& s = fields[1];
        AdvanceStateWith(f.op, s.op, f.u, f.v, f.a, s.u, s.v, s.a, t_next,
                         s.secondary ? &s.secondary : nullptr,
                         f.secondary ? &f.secondary : nullptr);
    });
}

template<int Dim>
void CoupledSimulationFacade<Dim>::Initialize()
{
    MFEM_VERIFY(setup_done_, "Initialize called before SetupFromConfig");
    fluid_fwd_.runner.Initialize(fluid_fwd_.comp.U(), fluid_fwd_.comp.V(), fluid_fwd_.comp.A());
    solid_fwd_.runner.Initialize(solid_fwd_.comp.U(), solid_fwd_.comp.V(), solid_fwd_.comp.A());
    initialized_once_ = true;
}

template<int Dim>
void CoupledSimulationFacade<Dim>::Reset()
{
    // Both runners own their own t0/step state, so each side is reset
    // through its own runner, and its record buffer is zeroed so the next run
    // starts with a clean recording.
    fluid_fwd_.Reset();
    solid_fwd_.Reset();

    // Arm the initialize flag so a subsequent Step() treats the new state
    // as t=T0 rather than racing into the loop body uninitialised.
    initialized_once_ = false;
}

template<int Dim>
void CoupledSimulationFacade<Dim>::DeviceInit()
{
    PROFILE_REGION("CoupledDeviceInit");
    MFEM_VERIFY(setup_done_, "DeviceInit called before SetupFromConfig");

    // State, operator, sources and receiver recording buffers of each side.
    const int buffer_steps = config_ ? config_->GetReceiverBufferSteps() : 0;
    fluid_fwd_.DeviceInit(buffer_steps);
    solid_fwd_.DeviceInit(buffer_steps);

    // A Born run's stations, as the background's above; its fields and
    // source-free collections are there already (BornRun::Setup).
    if (born_) {
        for (const auto& b : born_->Sides()) {
            if (b->receivers) { b->receivers->DeviceInit(buffer_steps); }
        }
    }

    // NOTE: FluidSolidInterface::Setup has already flipped its cached
    // normals / jacobian_w / DOF arrays and remote-exchange buffers to
    // UseDevice(true), so nothing extra is needed here for the coupling
    // path. See FluidSolidInterface.cpp for the UseDevice(true) calls.
}

template<int Dim>
bool CoupledSimulationFacade<Dim>::Step()
{
    MFEM_VERIFY(initialized_once_, "Step called before Initialize");

    // Record both sides at the current step BEFORE integration (matches
    // SimulationFacade<Dim>::Step), so the first sample is the zero
    // initial state and recorded index == runner step index.
    const int buffer_steps = config_ ? config_->GetReceiverBufferSteps() : 0;
    if (fluid_fwd_.receivers && record_receivers_) {
        fluid_fwd_.receivers->Record(fluid_fwd_.runner.CurrentStep(), buffer_steps);
    }
    if (solid_fwd_.receivers && record_receivers_) {
        solid_fwd_.receivers->Record(solid_fwd_.runner.CurrentStep(), buffer_steps);
    }
    if (born_ && record_receivers_) {
        for (const auto& b : born_->Sides()) {
            if (b->receivers) {
                b->receivers->Record(fluid_fwd_.runner.CurrentStep(), buffer_steps);
            }
        }
    }

    // Coupling-disabled fallback: no interface found or explicitly turned off → each
    // side steps independently. This is still the code path that backs the
    // no-coupling independence regression.
    if (!coupling_enabled_ || iface_.InterfaceAttributes().empty()) {
        const bool f_more = fluid_fwd_.runner.Step(
            fluid_fwd_.comp.U(), fluid_fwd_.comp.V(), fluid_fwd_.comp.A());
        const bool s_more = solid_fwd_.runner.Step(
            solid_fwd_.comp.U(), solid_fwd_.comp.V(), solid_fwd_.comp.A());
        return f_more || s_more;
    }

    // -----------------------------------------------------------------
    // Coupled step. Staggered order (Doc §2.5): predictor → fluid
    // solve (+ interface from predictor u_s) → solid solve
    // (+ interface from UPDATED φ_tt) → corrector.
    //
    // We bypass SimulationRunner::Step here so we can inject the
    // interface contributions between the two ExplicitSolves without
    // reassembling a BoundaryLFIntegrator every timestep. The runners
    // still own time/step bookkeeping via SetState.
    // -----------------------------------------------------------------

    // From t0, not from zero. `SetT0` is wired into both runners above and
    // `Initialize` honours it, and this loop then computed its own time and
    // overwrote the state with it on the first step -- so `simulation.t0` was
    // a documented, validated key that the coupled branch dropped while the
    // uncoupled fallback in this same function kept it. A source wavelet is
    // evaluated at absolute time, so a run with t0 set fired its source at the
    // wrong step, or past the end of the run, and wrote an all-zero wavefield
    // with exit code 0 and a t0 in the receiver header.
    const real_t t_next  = fluid_fwd_.runner.T0()
                         + (fluid_fwd_.runner.CurrentStep() + 1) * dt_;

    AdvanceState(fluid_fwd_.comp.U(), fluid_fwd_.comp.V(), fluid_fwd_.comp.A(),
                 solid_fwd_.comp.U(), solid_fwd_.comp.V(), solid_fwd_.comp.A(), t_next);
    if (born_ && born_->active) { AdvanceBorn(t_next); }

    // Update runner state counters so CurrentStep / Dt / IsFinished
    // queries (e.g. from the receiver record loop) stay consistent.
    const int next_step = fluid_fwd_.runner.CurrentStep() + 1;
    fluid_fwd_.runner.SetState(next_step, t_next);
    solid_fwd_.runner.SetState(next_step, t_next);
    return next_step < nt_;
}

template<int Dim>
void CoupledSimulationFacade<Dim>::AdvanceState(
    ParGridFunction& fluid_u, ParGridFunction& fluid_v,
    ParGridFunction& fluid_a, ParGridFunction& solid_u,
    ParGridFunction& solid_v, ParGridFunction& solid_a, real_t t_next,
    const std::function<void(ParGridFunction&)>* solid_extra,
    const std::function<void(ParGridFunction&)>* fluid_extra)
{
    AdvanceStateWith(*fluid_fwd_.op, *solid_fwd_.op, fluid_u, fluid_v, fluid_a,
                     solid_u, solid_v, solid_a, t_next, solid_extra, fluid_extra);
}

template<int Dim>
void CoupledSimulationFacade<Dim>::AdvanceStateWith(
    WaveOperator& fop, WaveOperator& sop,
    ParGridFunction& fluid_u, ParGridFunction& fluid_v,
    ParGridFunction& fluid_a, ParGridFunction& solid_u,
    ParGridFunction& solid_v, ParGridFunction& solid_a, real_t t_next,
    const std::function<void(ParGridFunction&)>* solid_extra,
    const std::function<void(ParGridFunction&)>* fluid_extra)
{
    const real_t dt      = dt_;
    // The update arithmetic runs in the units of the time loop; the time
    // itself, and the dt the operators turn into a step index, stay in
    // seconds (see ExplicitTimeIntegrator::SetTimeUnit).
    const real_t dt_loop = dt / real_t(scales_.time);
    // Operator time (source evaluation) at t+dt, as the single-domain step.
    fop.SetTime(t_next);
    sop.SetTime(t_next);
    fluid_fwd_.integrator->Advance(
        {{fop, fluid_u, fluid_v, fluid_a}, {sop, solid_u, solid_v, solid_a}}, dt_loop, [&] {
        // Fluid: pre-coupling RHS -> scatter solid->fluid coupling into the
        // raw rhs_ -> finalize (sum over ranks + M^-1). The coupling
        // surface integral is added to the unassembled RHS before the final
        // mass inversion. u_s is the predictor and the fluid stiffness does
        // not read it, so its exchange is posted first and travels while the
        // stiffness runs.
        iface_.BeginSolidToFluid(solid_u);
        fop.AssemblePreCouplingRHS(fluid_u, dt);
        ParGridFunction* fluid_rhs_pgf = fop.RhsPtr();
        MFEM_VERIFY(fluid_rhs_pgf, "fluid operator must expose RhsPtr() for coupling");
        iface_.FinishSolidToFluid(solid_u, *fluid_rhs_pgf);
        if (fluid_extra) { (*fluid_extra)(*fluid_rhs_pgf); }
        fop.FinalizeAndApplyMass(fluid_v, fluid_a);

        // The fluid's Dirichlet DOFs (free surface p=0) have no acceleration
        // (HoldDofs), so the solid reads phi_tt = 0 there -- at corners where
        // the interface meets a fluid free surface (the vertical sidewalls of
        // the 2D fluid-solid benchmark) the coupling scatter puts a spurious
        // load on them, which, read, accumulated through round-trip
        // reflections into an O(20 %) L2 drift over ~2 s.

        // Solid: same pattern, the fluid->solid coupling from the UPDATED
        // fluid acceleration (Doc 2.5: "requires this coupling term uses the
        // updated pressure at time step [t+delta_t]"). The solid stiffness
        // does not read it, so the exchange of phi_tt overlaps it as above.
        iface_.BeginFluidToSolid(fluid_a);
        sop.AssemblePreCouplingRHS(solid_u, dt);
        ParGridFunction* solid_rhs_pgf = sop.RhsPtr();
        MFEM_VERIFY(solid_rhs_pgf, "solid operator must expose RhsPtr() for coupling");
        iface_.FinishFluidToSolid(fluid_a, *solid_rhs_pgf);
        if (solid_extra) { (*solid_extra)(*solid_rhs_pgf); }
        sop.FinalizeAndApplyMass(solid_v, solid_a);
    });
}

template<int Dim>
void CoupledSimulationFacade<Dim>::ConvertState(bool to_si)
{
    fluid_fwd_.ConvertState(scales_, to_si);
    solid_fwd_.ConvertState(scales_, to_si);
}

template<int Dim>
void CoupledSimulationFacade<Dim>::Run()
{
    if (!initialized_once_) Initialize();

    // Initialize wavefield writers (one set per submesh). Each writer
    // takes its own mesh + total step count so GLVis / HDF5 output stays
    // separate for fluid and solid sides.
    //
    // Before Init, hand each writer the *parent* mesh bbox so any
    // grid-based writer (GMT) lays its interpolation grid over the
    // full domain, not just the side's submesh. Without this the
    // fluid side's GMT grid covers only the disjoint inclusion
    // bounding-box (e.g. just the "icm" letter rectangle) while the
    // solid side covers the full host, so overlay visualisers see
    // two incompatible grids. Writers that aren't grid-based (GLVis /
    // ParaView) ignore this call via the base-class no-op.
    Vector parent_bb_min, parent_bb_max;
    parent_mesh_->GetBoundingBox(parent_bb_min, parent_bb_max);
    for (auto& w : fluid_wavefield_writers_) {
        w->SetBoundingBoxOverride(parent_bb_min, parent_bb_max);
        w->Init(fluid_fwd_.comp.Mesh(), nt_, comm_);
    }
    for (auto& w : solid_wavefield_writers_) {
        w->SetBoundingBoxOverride(parent_bb_min, parent_bb_max);
        w->Init(solid_fwd_.comp.Mesh(), nt_, comm_);
    }

    // The rate is measured from here, not from EnableProgressOutput, so it
    // reports the time loop rather than the time loop plus the setup.
    fluid_progress_.ResetClock();
    solid_progress_.ResetClock();

    // Time-step loop. Progress + wavefield output happen WITHIN this loop
    // so the same cadence is observed on both domains.
    while (Step()) {
        const int step = fluid_fwd_.runner.CurrentStep();
        const real_t t = fluid_fwd_.runner.CurrentTime();
        if (step_callback_) { step_callback_(step - 1, t); }

        // Progress and snapshots read the state in SI; a scaled run converts
        // it in place and back, exactly (the units are powers of two).
        bool due = fluid_progress_.Due(step) || solid_progress_.Due(step);
        for (auto& w : fluid_wavefield_writers_) { due = due || w->ShouldWrite(step); }
        for (auto& w : solid_wavefield_writers_) { due = due || w->ShouldWrite(step); }
        if (due) { ConvertState(true); }

        // Per-step progress: per-domain u_min/u_max (min/max over this
        // rank, MPI-reduced inside ProgressLogger::Tick). Gated on `Due`
        // rather than `Enabled`: Min/Max are evaluated before Tick can
        // discard them, and on a device each is a synchronising reduction --
        // four per step here, on every step of the run.
        if (fluid_progress_.Due(step)) {
            real_t lo = fluid_fwd_.comp.U().Min();
            real_t hi = fluid_fwd_.comp.U().Max();
            fluid_progress_.Tick(step, nt_, t, lo, hi);
        }
        if (solid_progress_.Due(step)) {
            real_t lo = solid_fwd_.comp.U().Min();
            real_t hi = solid_fwd_.comp.U().Max();
            solid_progress_.Tick(step, nt_, t, lo, hi);
        }

        // Wavefield snapshots, named by the shot id as ForwardSimulation's
        // are (and as the receiver output is).
        const int src_id = config_->GetSourceShotId();
        for (auto& w : fluid_wavefield_writers_) {
            if (w->ShouldWrite(step)) {
                w->Write(step, t,
                         &fluid_fwd_.comp.U(), &fluid_fwd_.comp.V(), &fluid_fwd_.comp.A(),
                         src_id);
            }
        }
        for (auto& w : solid_wavefield_writers_) {
            if (w->ShouldWrite(step)) {
                w->Write(step, t,
                         &solid_fwd_.comp.U(), &solid_fwd_.comp.V(), &solid_fwd_.comp.A(),
                         src_id);
            }
        }

        if (due) { ConvertState(false); }
    }

    // The last step leaves the loop above; its state is still the solve's.
    if (step_callback_) {
        step_callback_(fluid_fwd_.runner.CurrentStep() - 1, fluid_fwd_.runner.CurrentTime());
    }

    // Final snapshot at the last recorded step, in SI; the loop is over.
    ConvertState(true);
    {
        const int step = fluid_fwd_.runner.CurrentStep();
        const real_t t = fluid_fwd_.runner.CurrentTime();
        const int src_id = config_->GetSourceShotId();
        for (auto& w : fluid_wavefield_writers_) {
            if (w->ShouldWrite(step)) {
                w->Write(step, t,
                         &fluid_fwd_.comp.U(), &fluid_fwd_.comp.V(), &fluid_fwd_.comp.A(),
                         src_id);
            }
        }
        for (auto& w : solid_wavefield_writers_) {
            if (w->ShouldWrite(step)) {
                w->Write(step, t,
                         &solid_fwd_.comp.U(), &solid_fwd_.comp.V(), &solid_fwd_.comp.A(),
                         src_id);
            }
        }
    }

    // Close writers. Same pattern as ForwardSimulation::Run.
    for (auto& w : fluid_wavefield_writers_) w->Finalize();
    for (auto& w : solid_wavefield_writers_) w->Finalize();
}

// ---------------------------------------------------------------------------
// Observability configuration / accessors
// ---------------------------------------------------------------------------

template<int Dim>
int CoupledSimulationFacade<Dim>::LogInterval() const {
    return config_ ? config_->GetLogInterval() : 0;
}

template<int Dim>
std::string CoupledSimulationFacade<Dim>::OutputDir() const {
    return config_ ? config_->GetOutputDirectory() : std::string{};
}

template<int Dim>
bool CoupledSimulationFacade<Dim>::IsWavefieldOutputEnabled() const {
    return config_ ? config_->IsWavefieldOutputEnabled() : false;
}

template<int Dim>
int CoupledSimulationFacade<Dim>::WavefieldInterval() const {
    return config_ ? config_->GetWavefieldInterval() : 0;
}

template<int Dim>
std::string CoupledSimulationFacade<Dim>::SummaryFile() const {
    return config_ ? SummaryPath(*config_) : std::string{};
}

template<int Dim>
real_t CoupledSimulationFacade<Dim>::T0() const {
    return config_ ? config_->GetT0() : real_t(0);
}

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::EnableProgressOutput(int interval)
{
    const std::string outdir = OutputDir();
    log_file_ = outdir.empty() ? std::string{} : outdir + "/log.txt";
    // Rank 0 truncates the shared log file once so both loggers append
    // cleanly afterwards.
    if (IsRoot() && !log_file_.empty()) {
        std::ofstream ofs(log_file_, std::ios::trunc);
    }
    fluid_progress_.Configure(interval, log_file_, "fluid", comm_, IsRoot());
    solid_progress_.Configure(interval, log_file_, "solid", comm_, IsRoot());
    return *this;
}

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::SetFluidWavefieldWriters(
    std::vector<std::unique_ptr<WavefieldWriter>> writers)
{
    fluid_wavefield_writers_ = std::move(writers);
    return *this;
}

template<int Dim>
CoupledSimulationFacade<Dim>&
CoupledSimulationFacade<Dim>::SetSolidWavefieldWriters(
    std::vector<std::unique_ptr<WavefieldWriter>> writers)
{
    solid_wavefield_writers_ = std::move(writers);
    return *this;
}

template<int Dim>
bool CoupledSimulationFacade<Dim>::CheckCFL(real_t cfl_factor,
                                            bool   abort_on_violation)
{
    MFEM_VERIFY(setup_done_,
                "CheckCFL called before SetupFromConfig");
    const int fluid_order = fluid_fwd_.comp.Order();
    const int solid_order = solid_fwd_.comp.Order();
    const bool fluid_ok = CheckCFLOnSubmesh<Dim>(
        fluid_fwd_.comp.Mesh(), fluid_order, *fluid_fwd_.material,
        dt_, cfl_factor, comm_, "fluid", abort_on_violation);
    const bool solid_ok = CheckCFLOnSubmesh<Dim>(
        solid_fwd_.comp.Mesh(), solid_order, *solid_fwd_.material,
        dt_, cfl_factor, comm_, "solid", abort_on_violation);
    return fluid_ok && solid_ok;
}

template<int Dim>
bool CoupledSimulationFacade<Dim>::CheckWavelengthSampling(
    real_t f_max, real_t ppw_required, bool warn_on_insufficient)
{
    MFEM_VERIFY(setup_done_,
                "CheckWavelengthSampling called before SetupFromConfig");
    const bool fluid_ok = CheckWavelengthSamplingOnSubmesh<Dim>(
        fluid_fwd_.comp.Mesh(), fluid_fwd_.comp.Order(), *fluid_fwd_.material,
        f_max, ppw_required, comm_, "fluid", warn_on_insufficient);
    const bool solid_ok = CheckWavelengthSamplingOnSubmesh<Dim>(
        solid_fwd_.comp.Mesh(), solid_fwd_.comp.Order(), *solid_fwd_.material,
        f_max, ppw_required, comm_, "solid", warn_on_insufficient);
    return fluid_ok && solid_ok;
}

namespace {

/**
 * Emit one full per-domain block in the same layout pure's
 * WriteSummaryToFile uses for its single-domain case: Material,
 * Discretization, Operator, Numerical stability. Kept identical so
 * `diff <pure-summary> <coupled-fluid-section>` inside a single domain
 * is (modulo the `-- <side> domain --` banner) byte-for-byte the same.
 */
template<int Dim>
void WriteDomainSection(std::ostream&                     ofs,
                        const char*                       label,
                        const SimulationComponents<Dim>&  comp,
                        const MaterialBase&               mat,
                        WaveOperator*                     op,
                        const DomainSummaryStats<Dim>&    s,
                        real_t                            dt,
                        real_t                            f_source)
{
    ofs << "-- " << label << " domain --\n";

    ofs << "Material: " << MaterialTypeToString(mat.GetType()) << "\n";
    ofs << std::fixed << std::setprecision(2);
    ofs << "  Vmax: " << s.v_max << " m/s, Vmin: " << s.v_min << " m/s\n";
    if (mat.HasAttenuation()) {
        ofs << "  Attenuation: enabled (f0=" << mat.AttenuationF0()
            << " Hz, " << mat.AttenuationNumUnits() << " SLS units)\n";
    } else {
        ofs << "  Attenuation: disabled\n";
    }
    ofs << std::defaultfloat;

    ofs << "\nDiscretization:\n";
    ofs << "  Order: " << comp.Order() << "\n";
    if (s.global_ne   > 0) ofs << "  Elements: " << s.global_ne   << "\n";
    if (s.global_dofs > 0) ofs << "  DOFs: "     << s.global_dofs << "\n";

    if (op) {
        ofs << "\nOperator:\n";
        std::ostringstream op_oss;
        op->PrintInfo(op_oss);
        std::string line;
        std::istringstream op_iss(op_oss.str());
        while (std::getline(op_iss, line)) ofs << "  " << line << "\n";
    }

    ofs << "\nNumerical stability:\n";
    ofs << std::fixed << std::setprecision(2);
    ofs << "  h_min: " << s.h_min << " m, h_max: " << s.h_max << " m\n";
    ofs << "  CFL dt_max: " << std::scientific << std::setprecision(4) << s.dt_cfl
        << " s (dt/dt_max = " << std::fixed << std::setprecision(2)
        << (dt / s.dt_cfl) << ")\n";
    if (s.ppw_achieved > 0) {
        ofs << "  PPW: " << std::fixed << std::setprecision(1) << s.ppw_achieved
            << " (f=" << f_source << " Hz)\n";
    }
    ofs << std::defaultfloat;
}

}  // namespace

template<int Dim>
void CoupledSimulationFacade<Dim>::WriteSummaryToFile(
    const std::string& path, const TimingInfo& timing)
{
    // NOTE: every statistics call below is MPI-collective — do them on
    // all ranks before gating file I/O on IsRoot(). Layout mirrors
    // SimulationFacade<Dim>::WriteSummaryToFile so `diff <pure> <coupled>`
    // shows a fluid/solid pair of identical per-domain blocks instead of
    // a completely foreign format.

    // Pick the highest source frequency (shared between both domains, same
    // convention as pure). Used for PPW on each submesh.
    real_t f_source = 0.0;
    if (config_) {
        for (const auto& src : config_->GetAllSources()) {
            f_source = std::max(f_source, src.wavelet.frequency);
        }
    }
    const real_t cfl_factor = config_ ? config_->GetCflFactor() : real_t(0.3);

    const auto fluid_stats = BuildDomainStats<Dim>(
        fluid_fwd_.comp, *fluid_fwd_.material, cfl_factor, f_source, comm_);
    const auto solid_stats = BuildDomainStats<Dim>(
        solid_fwd_.comp, *solid_fwd_.material, cfl_factor, f_source, comm_);

    // Interface quadrature count (MPI sum). A face whose fluid and solid
    // elements land on different ranks is in no rank's local count: it moves
    // to the remote records, once on the rank owning its fluid side and once
    // on the rank owning its solid side. Adding both remote counts would
    // therefore count that face twice, so every face is counted from its
    // fluid side alone -- the solid side gives the same total, since a remote
    // face has exactly one record of each kind. This is the invariant
    // coupled_multi_attribute_test asserts.
    long long iface_quad_local  = iface_.NumLocalQuadPoints() +
                                  iface_.NumRemoteFluidOwnedQuadPoints();
    long long iface_quad_global = 0;
    MPI_Allreduce(&iface_quad_local, &iface_quad_global, 1, MPI_LONG_LONG,
                  MPI_SUM, comm_);

    // Memory report (MPI collective, before the IsRoot gate).
    std::ostringstream mem_buffer;
    memory_report_.PrintSummary(mem_buffer, comm_);

    if (!IsRoot()) return;

    std::ofstream ofs(path);
    if (!ofs.is_open()) return;

    // ---- Header (matches pure) --------------------------------------
    if (config_) ofs << "# Simulation: " << config_->GetName() << "\n";
    ofs << "# Generated by SEMSWS\n\n";
    ofs << "========================================\n";
    ofs << "        SEMSWS " << Dim << "D Coupled Simulation\n";
    ofs << "========================================\n\n";

    // ---- Per-domain sections (same shape as pure, one per side) -----
    WriteDomainSection<Dim>(ofs, "Fluid", fluid_fwd_.comp, *fluid_fwd_.material,
                            fluid_fwd_.op.get(), fluid_stats, dt_, f_source);
    ofs << "\n";
    WriteDomainSection<Dim>(ofs, "Solid", solid_fwd_.comp, *solid_fwd_.material,
                            solid_fwd_.op.get(), solid_stats, dt_, f_source);

    // ---- Fluid-solid interface (coupled-only section) ---------------
    ofs << "\nInterface:\n";
    ofs << "  Attribute: ";
    for (int a : iface_.InterfaceAttributes()) { ofs << " " << a; }
    ofs << "\n";
    ofs << "  Quad points: " << iface_quad_global << "\n";

    // ---- Combined source / receiver counts --------------------------
    const int n_src_total =
        (fluid_fwd_.sources   ? fluid_fwd_.sources->NumSources()     : 0) +
        (solid_fwd_.sources   ? solid_fwd_.sources->NumSources()     : 0);
    const int n_rcv_total =
        (fluid_fwd_.receivers ? fluid_fwd_.receivers->NumReceivers() : 0) +
        (solid_fwd_.receivers ? solid_fwd_.receivers->NumReceivers() : 0);
    if (n_src_total > 0) {
        ofs << "\nSources: " << n_src_total << " total ("
            << (fluid_fwd_.sources ? fluid_fwd_.sources->NumSources() : 0) << " fluid, "
            << (solid_fwd_.sources ? solid_fwd_.sources->NumSources() : 0) << " solid)\n";
    }
    if (n_rcv_total > 0) {
        ofs << "\nReceivers: " << n_rcv_total << " total ("
            << (fluid_fwd_.receivers ? fluid_fwd_.receivers->NumReceivers() : 0) << " fluid, "
            << (solid_fwd_.receivers ? solid_fwd_.receivers->NumReceivers() : 0) << " solid)\n";
    }

    // ---- Time stepping (shared between domains) ---------------------
    ofs << "\nTime stepping:\n";
    ofs << "  dt: " << dt_ << " s\n";
    ofs << "  nt: " << nt_ << "\n";
    ofs << "  Simulation time: " << (dt_ * nt_) << " s\n";

    // ---- Parallel configuration -------------------------------------
    ofs << "\n";
    scales_.Print(ofs);
    ofs << "Flush-to-zero: " << (FlushToZeroEnabled() ? "on" : "off") << "\n";

    ofs << "\nParallel configuration:\n";
    ofs << "  Device: " << (config_ ? config_->GetDevice() : "cpu") << "\n";
    ofs << "  MPI processes: " << num_procs_ << "\n";

    // ---- Performance metrics ----------------------------------------
    ofs << "\nPerformance:\n";
    ofs << std::fixed << std::setprecision(4);
    ofs << "  Setup time:  " << timing.setup_time << " s\n";
    ofs << "  Run time:    " << timing.run_time   << " s\n";
    ofs << "  IO time:     " << timing.io_time    << " s\n";
    ofs << "  Total time:  " << timing.total_time << " s\n";
    if (timing.run_time > 0) {
        // The "active" DOF count for the coupled run is the sum of both
        // domains (each timestep updates both), so report combined
        // throughput to stay comparable with the pure summary's DOFs/sec.
        const HYPRE_BigInt total_dofs = fluid_stats.global_dofs +
                                        solid_stats.global_dofs;
        ofs << "  Steps/sec:   " << std::fixed << std::setprecision(4)
            << (nt_ / timing.run_time) << "\n";
        ofs << "  Time/step:   " << std::fixed << std::setprecision(4)
            << (timing.run_time / nt_ * 1000.0) << " ms\n";
        const double dofs_per_sec =
            static_cast<double>(total_dofs) * nt_ / timing.run_time;
        ofs << "  DOFs/sec:    " << std::scientific << std::setprecision(2)
            << dofs_per_sec << "\n";
    }
    ofs << std::defaultfloat;

    ofs << "\n" << mem_buffer.str();
    ofs << "========================================\n";

    ofs.close();
}

template<int Dim>
void CoupledSimulationFacade<Dim>::SaveReceivers()
{
    // Named as ForwardSimulation names its output -- by the shot id, with
    // the shot's sources embedded -- through the same call, each side's
    // array on its own and the sources split by side as they were loaded.
    // The Born arrays are the same shot's.
    const real_t t0 = config_ ? config_->GetT0() : real_t(0);
    std::vector<ReceiverArray*> arrays = {fluid_fwd_.receivers.get(), solid_fwd_.receivers.get()};
    if (born_) {
        for (const auto& b : born_->Sides()) { arrays.push_back(b->receivers.get()); }
    }
    for (ReceiverArray* r : arrays) {
        if (!r) { continue; }
        SaveShotReceivers<Dim>(*r, *config_, nt_, dt_, t0,
                               solid_fwd_.sources.get(), fluid_fwd_.sources.get());
    }
}

// ---------------------------------------------------------------------------
// Explicit instantiation
// ---------------------------------------------------------------------------

template class CoupledSimulationFacade<2>;
template class CoupledSimulationFacade<3>;

}  // namespace SEM
