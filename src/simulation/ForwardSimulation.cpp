// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ForwardSimulation.cpp
 * @brief Implementation of ForwardSimulation class
 */

#include "simulation/ForwardSimulation.hpp"
#include "simulation/SimulationIO.hpp"
#include "util/Profiler.hpp"
#include <iostream>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

template<int Dim>
ForwardSimulation<Dim>::ForwardSimulation(MPI_Comm comm)
    : SimulationFacade<Dim>(comm) {
    // The old member defaults were enabled-at-100-steps with no log file, and
    // a caller that never reaches EnableProgressOutput still got that.
    progress_.Configure(100, "", "", this->Comm(), this->IsRoot());
}

// =============================================================================
// Fluent Configuration
// =============================================================================

template<int Dim>
ForwardSimulation<Dim>& ForwardSimulation<Dim>::SetWavefieldWriters(
    std::vector<std::unique_ptr<WavefieldWriter>> writers) {
    wavefield_writers_ = std::move(writers);
    return *this;
}

template<int Dim>
ForwardSimulation<Dim>& ForwardSimulation<Dim>::EnableProgressOutput(int interval) {
    const std::string outdir = this->OutputDir();
    const std::string log_file =
        (interval > 0 && !outdir.empty()) ? outdir + "/log.txt" : std::string{};

    // Configure truncates the file itself, on rank 0 only.
    progress_.Configure(interval, log_file, "", this->Comm(), this->IsRoot());
    return *this;
}


// =============================================================================
// Run
// =============================================================================

template<int Dim>
void ForwardSimulation<Dim>::Run() {
    // Initialize if not already done
    const SimulationState& state = this->State();
    if (!state.is_initialized) {
        this->Initialize();
    }

    // Initialize wavefield writers
    for (auto& writer : wavefield_writers_) {
        writer->Init(this->Mesh(), this->NumSteps(), this->Comm());
    }

    // The rate is measured from here, not from EnableProgressOutput, so it
    // reports the time loop rather than the time loop plus the setup.
    progress_.ResetClock();

    // Time stepping loop
    while (this->Step()) {
        const SimulationState& current_state = this->State();
        int step = current_state.step;

        // Per-step progress. Collective on every rank: Tick reduces the
        // local min/max before rank 0 prints. Gated on `Due`, not `Enabled`:
        // the min/max arguments are evaluated whether or not Tick keeps them,
        // and on a device each is a reduction that synchronises. `step` is the
        // same on every rank, so the reduction inside stays collective.
        //
        // Both read the state in SI. A scaled run converts it in place and
        // back, which is exact: the units are powers of two.
        bool due = progress_.Due(step);
        for (auto& writer : wavefield_writers_) {
            due = due || writer->ShouldWrite(step);
        }
        if (due) { this->ConvertState(true); }

        if (progress_.Due(step)) {
            progress_.Tick(step, this->NumSteps(), current_state.time,
                           this->Displacement().Min(),
                           this->Displacement().Max());
        }

        // Wavefield output at specified intervals.
        // Use input shot_id as the file id (matches receiver output naming).
        const int wf_id = this->config_->GetSourceShotId();
        for (auto& writer : wavefield_writers_) {
            if (writer->ShouldWrite(step)) {
                writer->Write(step, current_state.time,
                              &this->Displacement(),
                              &this->Velocity(),
                              &this->Acceleration(),
                              wf_id);
            }
        }

        if (due) { this->ConvertState(false); }
    }

    // Final wavefield output, in SI; the loop is over, so it stays there.
    this->ConvertState(true);
    const SimulationState& final_state = this->State();
    const int wf_id_final = this->config_->GetSourceShotId();
    for (auto& writer : wavefield_writers_) {
        if (writer->ShouldWrite(final_state.step)) {
            writer->Write(final_state.step, final_state.time,
                          &this->Displacement(),
                          &this->Velocity(),
                          &this->Acceleration(),
                          wf_id_final);
        }
    }

    // Finalize wavefield writers
    for (auto& writer : wavefield_writers_) {
        writer->Finalize();
    }

    // Save receivers under the shot's name (sources.shot_id, default 0), so
    // multi-shot pipelines produce distinct files even with every source
    // numbered id=1, with the shot's sources embedded so the file reads back
    // as an input. The coupled run names its output through the same call.
    if (this->fwd_.receivers) {
        SaveShotReceivers<Dim>(*this->fwd_.receivers, *this->config_,
                               this->NumSteps(), this->Dt(), this->T0(),
                               this->fwd_.sources.get());
    }

    // Record memory usage after simulation completes
    this->memory_report_.Record("RunComplete");

#ifdef SEM_ENABLE_PROFILING
    // Print profiling summary
    SEM::Profiler::Instance().PrintMPISummary(this->Comm());
#endif
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

template class ForwardSimulation<2>;
template class ForwardSimulation<3>;

}  // namespace SEM
