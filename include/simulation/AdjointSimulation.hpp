// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSimulation.hpp
 * @brief Adjoint simulation for FWI gradient computation
 *
 * AdjointSimulation extends SimulationFacade with:
 * - Checkpointed forward simulation
 * - Adjoint (time-reversed) simulation with kernel accumulation
 * - L2 waveform misfit computation
 * - Per-source loop (independent adjoint sweep per source)
 *
 * The sweep (checkpoint/CheckpointSweep.hpp) recomputes the fewest forward
 * steps the given checkpoints allow.
 */

#ifndef SEM_ADJOINT_SIMULATION_HPP
#define SEM_ADJOINT_SIMULATION_HPP

#include "simulation/AdjointSide.hpp"
#include "simulation/BornRun.hpp"
#include "simulation/SimulationFacade.hpp"
#include "timeinteg/TimeIntegrator.hpp"
#include <memory>

namespace SEM {

/**
 * @class AdjointSimulation
 * @brief FWI gradient computation via adjoint method with optimal checkpointing
 * @tparam Dim Spatial dimension (2 only for now)
 *
 * Supports two modes:
 * - "inversion": full gradient computation (forward + adjoint + kernel)
 * - "misfit_only": forward + misfit computation only (no adjoint/kernel)
 *
 * Workflow per shot (inversion mode), all configured sources fire simultaneously:
 * 1. Load observed data from the bundled HDF5 (sources.file + shot_id)
 * 2. Forward sweep: record synthetics + save checkpoints
 * 3. At its end: compute residual → build adjoint sources
 * 4. Backward sweep: replay forward segments +
 *    adjoint steps with kernel accumulation
 * 5. Save kernel + per-shot misfit to file
 *
 * Workflow per shot (misfit_only mode):
 * 1. Load observed data from the bundled HDF5
 * 2. Forward sweep (0→T): record synthetics
 * 3. Compute misfit, save to file (no adjoint, no kernel)
 *
 * Multi-shot inversion is handled by the driver (per-shot YAML synthesis)
 * which accumulates kernels across shots externally.
 */
template<int Dim>
class AdjointSimulation : public SimulationFacade<Dim> {
public:
    using Self = AdjointSimulation<Dim>;

    explicit AdjointSimulation(MPI_Comm comm);
    ~AdjointSimulation() = default;

    /**
     * @brief Run FWI computation (inversion or misfit_only mode)
     *
     * Mode is determined by config->Mode():
     * - "inversion": full gradient (forward + adjoint + kernel per source)
     * - "misfit_only": forward + misfit only (no adjoint, no kernel)
     */
    void Run();

    /// Misfit value for this shot (populated after Run())
    double TotalMisfit() const { return run_ ? run_->misfit : 0.0; }

    /// Write summary to file (extends base class with checkpointing info)
    void WriteSummaryToFile(const std::string& filepath, const TimingInfo& timing);

private:
    // misfit_only: forward sweep + misfit computation only
    void RunMisfitOnly();

    // Checkpointed forward + adjoint computation (records receivers during first pass)
    void AdjointSweep();

    // Forward stepping (recording the stations on the first pass)
    void AdvanceForward(int from_step, int to_step, bool recording);

    // simulation.mode: gn_hvp. The scattered (Born) state along the `born:`
    // perturbation (BornRun) is carried next to the background on the first
    // forward sweep only and recorded at the stations; the residual is then
    // the misfit linearised along it (AdjointSource::ComputeLinearizedResidual),
    // so the kernel is J^T H_d J v.
    void SetupBorn();
    /// Step it to `step`, which the background has just reached.
    void AdvanceBorn(int step);
    void RestoreCheckpoint(int slot);

    // Adjoint step: accumulate kernel at one time step
    void AdjointStep();
    // One level of the backward sweep: contract, then step the adjoint.
    void AdjointLevel(bool contract);

    // Create sensitivity kernel for current material
    void CreateKernel();

    // Members
    int num_checkpoints_ = 10;
    // This shot's run and its one side; AdjointSide holds the adjoint state,
    // the stations and the kernel.
    std::unique_ptr<AdjointRun> run_;
    std::unique_ptr<AdjointSide> side_;
    std::unique_ptr<ExplicitTimeIntegrator> adj_integrator_;

    // Sweep state tracking
    int current_forward_step_ = 0;
    int adjoint_step_ = 0;
    int adjoint_level_ = 0;    // the adjoint source's index, one ahead of the step

    // Mode flag
    bool misfit_only_ = false;
    bool gn_hvp_ = false;
    bool linearized_ = false;   ///< simulation.mode: linearized_residual

    // gn_hvp: see SetupBorn; null otherwise. Its stations are side_'s, freed
    // first (AdjointRun::Release). born.method: finite_difference steps the
    // perturbed model with an integrator of its own.
    std::unique_ptr<BornRun<Dim>> born_;
    std::unique_ptr<ExplicitTimeIntegrator> born_integ_;

    // Per-phase timing accumulators (seconds, summed over all sources).
    // Reset at the top of Run(); read by WriteSummaryToFile to print a
    // forward / adjoint / IO breakdown after the base summary block.
    double t_forward_advance_ = 0.0;   // first-pass forward Advance
    double t_adjoint_replay_  = 0.0;   // forward Advance during adjoint replay
    double t_adjstep_         = 0.0;   // adjoint integrator Step
    double t_save_            = 0.0;   // checkpoint save
    double t_restore_         = 0.0;   // checkpoint restore
    double t_snapshot_        = 0.0;   // forward state snapshot per adjoint step
    double t_io_kernel_       = 0.0;   // kernel BP + Hessian write
    double t_io_misfit_       = 0.0;   // misfit_shot{N}.txt ASCII write

    // Per-phase counters
    int n_forward_steps_      = 0;     // first-pass forward step count
    int n_replay_steps_       = 0;     // forward steps during adjoint replay
    int n_adjoint_steps_      = 0;     // adjoint integrator step count
    int n_save_               = 0;
    int n_restore_            = 0;
    int n_kernel_writes_      = 0;
    int n_misfit_writes_      = 0;

    void ResetPhaseTimers() {
        t_forward_advance_ = t_adjoint_replay_ = t_adjstep_ = 0.0;
        t_save_ = t_restore_ = t_snapshot_ = 0.0;
        t_io_kernel_ = t_io_misfit_ = 0.0;
        n_forward_steps_ = n_replay_steps_ = n_adjoint_steps_ = 0;
        n_save_ = n_restore_ = 0;
        n_kernel_writes_ = n_misfit_writes_ = 0;
    }
};

// Type aliases
using AdjointSimulation2D = AdjointSimulation<2>;
using AdjointSimulation3D = AdjointSimulation<3>;

}  // namespace SEM

#endif  // SEM_ADJOINT_SIMULATION_HPP
