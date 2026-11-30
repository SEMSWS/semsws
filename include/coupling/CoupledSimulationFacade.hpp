// SPDX-License-Identifier: GPL-3.0-or-later
// Fluid-solid coupled simulation driver. Owns a parent ParMesh plus two
// ParSubMeshes (fluid, solid) with their own SimulationComponents, Materials,
// operators, time integrators, and a FluidSolidInterface that exchanges
// phi / u_s across Gamma_fs at every step.

#ifndef SEM_COUPLING_COUPLED_SIMULATION_FACADE_HPP
#define SEM_COUPLING_COUPLED_SIMULATION_FACADE_HPP

#include <mfem.hpp>
#include <functional>
#include <memory>
#include <string>

#include "config/ConfigTypes.hpp"
#include "config/YamlConfig.hpp"
#include "coupling/FluidSolidInterface.hpp"
#include "io/WavefieldWriter.hpp"
#include "material/MaterialBase.hpp"
#include "util/ProgressLogger.hpp"
#include "util/MemoryReport.hpp"
#include "operator/Operator.hpp"
#include "simulation/BornRun.hpp"
#include "simulation/ForwardSide.hpp"
#include "simulation/SimulationComponents.hpp"
#include "simulation/SimulationFacade.hpp"   // for SEM::TimingInfo
#include "simulation/SimulationRunner.hpp"
#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"
#include "timeinteg/TimeIntegrator.hpp"

namespace SEM {

using mfem::ParMesh;
using mfem::ParSubMesh;
using mfem::ParGridFunction;

/**
 * @class CoupledSimulationFacade
 * @tparam Dim Spatial dimension (2 or 3)
 *
 * Loads the parent ParMesh and `material.type: coupled` config, splits
 * the mesh into fluid/solid ParSubMeshes via ParSubMesh::CreateFromDomain,
 * builds FE spaces, materials, operators and time integrators per side,
 * constructs a FluidSolidInterface over the auto-detected interface bdr
 * attribute, and drives the staggered acoustic→elastic coupled time loop.
 */
template<int Dim>
class CoupledSimulationFacade {
public:
    explicit CoupledSimulationFacade(MPI_Comm comm);

    ~CoupledSimulationFacade();

    CoupledSimulationFacade(const CoupledSimulationFacade&)            = delete;
    CoupledSimulationFacade& operator=(const CoupledSimulationFacade&) = delete;
    CoupledSimulationFacade(CoupledSimulationFacade&&)                 = default;
    CoupledSimulationFacade& operator=(CoupledSimulationFacade&&)      = default;

    // -------------------------------------------------------------------------
    // Configuration / setup (fluent)
    // -------------------------------------------------------------------------

    CoupledSimulationFacade& LoadConfig(const std::string& yaml_file);
    CoupledSimulationFacade& LoadConfig(std::unique_ptr<YamlConfig> config);

    /// Load parent mesh, build submeshes, create FE spaces, materials,
    /// operators, integrators, sources, receivers and the interface.
    CoupledSimulationFacade& SetupFromConfig();

    /// The first part of SetupFromConfig: the parent mesh, the two submeshes
    /// with their FE spaces, and the two materials. All a tool that reads the
    /// model needs.
    CoupledSimulationFacade& SetupMaterials();

    // -------------------------------------------------------------------------
    // Execution
    // -------------------------------------------------------------------------

    /// Zero the state vectors on both submeshes and arm both integrators.
    void Initialize();

    /// Enable device (GPU) memory + sync for both submeshes: state vectors,
    /// wave operators (integrators/geometry/M⁻¹/taper/rhs), sources and
    /// receiver recording buffers. Call AFTER `SetupFromConfig` and BEFORE
    /// `Run`. The fluid-solid interface already flips its own internal
    /// caches to `UseDevice(true)` during Setup so nothing extra is needed
    /// for the coupling path. No-op if built without a GPU backend.
    void DeviceInit();

    /// Advance both sub-simulations by exactly one time step. Returns true
    /// while more steps remain.
    bool Step();

    /// One coupled Newmark step of an arbitrary state pair, to time `t_next`:
    /// predictor, fluid solve with the solid's u·n on Γ_fs, solid solve with
    /// the updated φ̈, corrector and Cerjan taper. The operators'
    /// own sources are injected at `t_next`. Records nothing and leaves the
    /// runners alone, so the adjoint sweep can drive its own fields through
    /// exactly the update the forward uses -- the adjoint of the P-u_s
    /// formulation has the structure of this φ-u_s forward system (Cao et al.
    /// 2022, GJI 229, eq. 14 against eq. 8).
    ///
    /// `solid_extra`, when given, adds to the solid's raw right-hand side
    /// after its pre-coupling assembly and before the mass inversion -- the
    /// slot where a body force that is not a point source goes (born mode's
    /// -(dK u0 + dM a0)). `fluid_extra` is the same for the fluid, added
    /// after the solid-to-fluid coupling term. Null leaves the step exactly
    /// as it was.
    void AdvanceState(ParGridFunction& fluid_u, ParGridFunction& fluid_v,
                      ParGridFunction& fluid_a, ParGridFunction& solid_u,
                      ParGridFunction& solid_v, ParGridFunction& solid_a,
                      real_t t_next,
                      const std::function<void(ParGridFunction&)>* solid_extra
                          = nullptr,
                      const std::function<void(ParGridFunction&)>* fluid_extra
                          = nullptr);
    /// AdvanceState with a given pair of operators (the run's own, or a
    /// finite-difference Born run's perturbed pair) and the same interface.
    void AdvanceStateWith(WaveOperator& fluid_op, WaveOperator& solid_op,
                          ParGridFunction& fluid_u, ParGridFunction& fluid_v,
                          ParGridFunction& fluid_a, ParGridFunction& solid_u,
                          ParGridFunction& solid_v, ParGridFunction& solid_a,
                          real_t t_next,
                          const std::function<void(ParGridFunction&)>* solid_extra,
                          const std::function<void(ParGridFunction&)>* fluid_extra);

    /// Whether Step() records the config's receivers. On by default; an
    /// inversion records its own receivers and replays forward segments
    /// that must not record again.
    void SetRecordReceivers(bool on) { record_receivers_ = on; }

    /// Initialize + drive Step() until both runners report finished.
    void Run();

    /// Called by Run() after every step, with the state in the solve's own
    /// units: the 0-based index of the step just taken and the time it
    /// reached, as SimulationRunner's step callback reports them. For
    /// accumulations over the run (the field DFTs), which read both sides'
    /// components themselves.
    void SetStepCallback(std::function<void(int step, real_t t)> cb) {
        step_callback_ = std::move(cb);
    }

    /// Reset both sub-simulations to their initial state (u=v=a=0, step=0,
    /// time=T0, attenuation memory variables zeroed, receiver buffers
    /// zeroed). Mirrors `SimulationFacade::Reset` — required for sequential
    /// multi-shot mode and coupled-domain FWI iterations.
    void Reset();

    /// Write both receiver seismograms to the output directory configured in
    /// YAML. Filenames are suffixed with `_fluid` / `_solid` so the two sides
    /// do not clobber each other.
    void SaveReceivers();

    // -------------------------------------------------------------------------
    // Accessors
    // -------------------------------------------------------------------------

    const YamlConfig& Config() const { return *config_; }

    ParMesh& ParentMesh() { return *parent_mesh_; }
    const ParMesh& ParentMesh() const { return *parent_mesh_; }

    SimulationComponents<Dim>& FluidComponents()             { return fluid_fwd_.comp; }
    const SimulationComponents<Dim>& FluidComponents() const { return fluid_fwd_.comp; }
    SimulationComponents<Dim>& SolidComponents()             { return solid_fwd_.comp; }
    const SimulationComponents<Dim>& SolidComponents() const { return solid_fwd_.comp; }

    MaterialBase& FluidMaterial()             { return *fluid_fwd_.material; }
    const MaterialBase& FluidMaterial() const { return *fluid_fwd_.material; }
    MaterialBase& SolidMaterial()             { return *solid_fwd_.material; }
    const MaterialBase& SolidMaterial() const { return *solid_fwd_.material; }

    WaveOperator& FluidOperator()             { return *fluid_fwd_.op; }
    const WaveOperator& FluidOperator() const { return *fluid_fwd_.op; }
    WaveOperator& SolidOperator()             { return *solid_fwd_.op; }
    const WaveOperator& SolidOperator() const { return *solid_fwd_.op; }

    SimulationRunner<Dim>& FluidRunner()             { return fluid_fwd_.runner; }
    const SimulationRunner<Dim>& FluidRunner() const { return fluid_fwd_.runner; }
    SimulationRunner<Dim>& SolidRunner()             { return solid_fwd_.runner; }
    const SimulationRunner<Dim>& SolidRunner() const { return solid_fwd_.runner; }

    PointSourceCollection* FluidSources()             { return fluid_fwd_.sources.get(); }
    PointSourceCollection* SolidSources()             { return solid_fwd_.sources.get(); }
    ReceiverArray*         FluidReceivers()           { return fluid_fwd_.receivers.get(); }
    ReceiverArray*         SolidReceivers()           { return solid_fwd_.receivers.get(); }

    int NumFluidSources()   const { return fluid_fwd_.sources ? fluid_fwd_.sources->NumSources() : 0; }
    int NumSolidSources()   const { return solid_fwd_.sources ? solid_fwd_.sources->NumSources() : 0; }
    int NumFluidReceivers() const { return fluid_fwd_.receivers ? fluid_fwd_.receivers->NumReceivers() : 0; }
    int NumSolidReceivers() const { return solid_fwd_.receivers ? solid_fwd_.receivers->NumReceivers() : 0; }

    FluidSolidInterface<Dim>&       Interface()       { return iface_; }
    const FluidSolidInterface<Dim>& Interface() const { return iface_; }

    /// Enable / disable the fluid-solid coupling terms. Default: enabled
    /// after SetupFromConfig. When disabled, fluid and solid advance
    /// independently — used by the no-coupling regression test.
    void SetCouplingEnabled(bool on) { coupling_enabled_ = on; }
    bool IsCouplingEnabled() const   { return coupling_enabled_; }

    /// Parent-mesh element attributes each domain claims. A domain may be
    /// several attributes and need not be connected.
    const std::vector<int>& FluidAttributes() const {
        return coupled_cfg_.fluid_attributes;
    }
    const std::vector<int>& SolidAttributes() const {
        return coupled_cfg_.solid_attributes;
    }

    real_t Dt() const      { return dt_; }
    /// The units of the time loop; SI (all 1, disabled) unless scaling: auto.
    const Scales& GetScales() const { return scales_; }

    /// Put both sides' u, v, a in SI (`to_si`) or back in the units of the
    /// time loop; a no-op for an unscaled run. Exact: the units are powers
    /// of two.
    void ConvertState(bool to_si);
    int    NumSteps() const { return nt_; }

    MPI_Comm Comm() const { return comm_; }
    int      Rank() const { return rank_; }
    bool     IsRoot() const { return rank_ == 0; }

    // -------------------------------------------------------------------------
    // Observability: progress / log.txt / wavefield output / CFL / summary
    //
    // These mirror the ForwardSimulation accessors so that
    // `test_forward_simulation` can wire them up uniformly regardless of
    // whether it dispatches to pure or coupled execution.
    // -------------------------------------------------------------------------

    /// Convenience accessors forwarded from the loaded YAML config.
    int         LogInterval()        const;
    std::string OutputDir()          const;
    bool        IsWavefieldOutputEnabled() const;
    int         WavefieldInterval()  const;
    std::string SummaryFile()        const;
    real_t      T0()                 const;

    /// Enable per-step progress line on stdout (and appended to log.txt under
    /// `OutputDir()`) at the given step interval. Pass 0 to disable.
    CoupledSimulationFacade& EnableProgressOutput(int interval);

    /// Attach wavefield writers for each submesh. `Run()` will call their
    /// `Init / ShouldWrite / Write / Finalize` hooks with the respective
    /// fluid / solid state vectors. Files are prefixed with "fluid_" and
    /// "solid_" so the two sides don't clobber each other.
    CoupledSimulationFacade& SetFluidWavefieldWriters(
        std::vector<std::unique_ptr<WavefieldWriter>> writers);
    CoupledSimulationFacade& SetSolidWavefieldWriters(
        std::vector<std::unique_ptr<WavefieldWriter>> writers);

    /// Run `SimulationFacade::CheckCFL` semantics on BOTH sub-operators and
    /// return true iff both pass. Call after `SetupFromConfig`. When
    /// `abort_on_violation=true`, aborts on the first violation found.
    bool CheckCFL(real_t cfl_factor, bool abort_on_violation = true);

    /// Run `SimulationFacade::CheckWavelengthSampling` semantics on BOTH
    /// submeshes and return true iff both have sufficient PPW coverage.
    /// Fluid submesh uses Vp_min (water), solid submesh uses Vs_min
    /// (shear wavelength is typically the binding constraint).
    bool CheckWavelengthSampling(real_t f_max, real_t ppw_required = 5.0,
                                 bool warn_on_insufficient = true);

    /// Write a combined summary (geometry, sources, receivers, timing) to
    /// the given path. Mirrors `ForwardSimulation::WriteSummaryToFile`.
    void WriteSummaryToFile(const std::string& path, const TimingInfo& timing);

protected:
    MPI_Comm comm_;
    int rank_ = 0;
    int num_procs_ = 1;

    std::unique_ptr<YamlConfig> config_;
    CoupledMaterialConfig coupled_cfg_;

    std::unique_ptr<ParMesh> parent_mesh_;

    // The two wave fields, each on its submesh: components (owning the
    // submesh through SetMesh), material, operator, integrator, runner,
    // sources and receivers.
    ForwardSide<Dim> fluid_fwd_;
    ForwardSide<Dim> solid_fwd_;

    FluidSolidInterface<Dim> iface_;
    Scales scales_;
    bool                     coupling_enabled_ = true;

    real_t dt_ = 0.0;
    int    nt_ = 0;

    bool setup_done_      = false;
    bool initialized_once_ = false;
    bool record_receivers_ = true;

    // Progress / log.txt / wavefield state
    ProgressLogger fluid_progress_;
    ProgressLogger solid_progress_;
    /// Memory at each setup stage, printed in the run summary as the
    /// single-domain facade's is.
    MemoryReport memory_report_;
    std::string    log_file_;          ///< <OutputDir>/log.txt once enabled
    std::function<void(int, real_t)> step_callback_;
    std::vector<std::unique_ptr<WavefieldWriter>> fluid_wavefield_writers_;
    std::vector<std::unique_ptr<WavefieldWriter>> solid_wavefield_writers_;

    // simulation.mode: born and gn_hvp. The scattered state, carried next to
    // the background one through the same staggered step (BornRun: the fluid
    // its side 0, the solid side 1); in mode born its receivers record J dm.
    // Nothing here is built, and nothing in Step() runs, in any other mode.
    std::unique_ptr<BornRun<Dim>> born_;

private:
    // Internal setup helpers (called from SetupFromConfig)
    void SetupSourcesFromConfig();
    void SetupReceiversFromConfig();
    void BuildPerturbedModel();   ///< born.method: finite_difference
    void SetupBornFromConfig();

    void AdvanceBorn(real_t t_next);
};

using CoupledSimulationFacade2D = CoupledSimulationFacade<2>;
using CoupledSimulationFacade3D = CoupledSimulationFacade<3>;

}  // namespace SEM

#endif  // SEM_COUPLING_COUPLED_SIMULATION_FACADE_HPP
