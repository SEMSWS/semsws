// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSimulation.cpp
 * @brief Implementation of AdjointSimulation class
 */

#include "checkpoint/CheckpointSweep.hpp"
#include "util/Directories.hpp"
#include "simulation/AdjointSimulation.hpp"
#include "timeinteg/TimeIntegrator.hpp"
#include "fwi/SensitivityKernelFactory.hpp"
#include "util/Profiler.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "operator/OperatorFactory.hpp"
#include "operator/WaveOperatorBase.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <cmath>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

template<int Dim>
AdjointSimulation<Dim>::AdjointSimulation(MPI_Comm comm)
    : SimulationFacade<Dim>(comm) {}

// =============================================================================
// Run — main entry point
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::Run() {
    static_assert(Dim == 2 || Dim == 3,
                  "AdjointSimulation supports 2D and 3D");

    MFEM_VERIFY(this->config_, "Config must be loaded before Run()");
    MFEM_VERIFY(this->fwd_.sources, "Sources must be set up before Run()");

    num_checkpoints_ = this->config_->GetNumCheckpoints();

    // Determine mode
    const SimulationMode sim_mode = this->config_->Mode();
    misfit_only_ = (sim_mode == SimulationMode::MisfitOnly);
    gn_hvp_ = (sim_mode == SimulationMode::GnHvp);
    linearized_ = (sim_mode == SimulationMode::LinearizedResidual);

    // Per-phase timers reset for this Run() call.
    ResetPhaseTimers();

    // Create kernel output directory (used for misfit files in both modes)
    std::string kernel_dir = this->config_->GetKernelOutputDir();
    if (kernel_dir.empty()) kernel_dir = this->OutputDir() + "/kernels";
    MakeDirectoriesOnRoot(kernel_dir, this->Comm());

    run_.reset(new AdjointRun{*this->config_, this->Comm(), Dim, this->NumSteps(),
                              this->Dt(), this->T0(), this->scales_, this->Mesh(),
                              kernel_dir, this->OutputDir(), {}});
    side_ = std::make_unique<AdjointSide>(this->Material().GetDomainType(), "");
    side_->fes = &this->FESpace();
    side_->op = &this->Operator();
    side_->u = &this->Displacement();
    side_->v = &this->Velocity();
    side_->a = &this->Acceleration();
    side_->sources = &this->Sources();
    run_->sides = {side_.get()};

    // Create sensitivity kernel (inversion mode only)
    if (!misfit_only_ && !linearized_) {
        PROFILE_REGION_GPU("Run:CreateKernel");
        CreateKernel();
    }

    // Single forward+adjoint per shot. All configured sources fire together
    // (simultaneous superposition), mirroring ForwardSimulation::Run.
    // Multi-shot inversion is handled externally by the driver (per-shot
    // YAML synthesis), which accumulates kernels across shots via SumKernels.
    this->Reset();
    this->Initialize();
    {
        PROFILE_REGION_GPU("Run:SetupObservedData");
        run_->SetupData(/*record=*/!linearized_);
        run_->ApplyDataWeights();
    }
    if (linearized_) {
        run_->LinearizedResidual();
    } else if (misfit_only_) {
        RunMisfitOnly();
    } else {
        if (gn_hvp_) SetupBorn();
        num_checkpoints_ = run_->AllocateCheckpoints();
        // Includes the forward sweep with receiver recording
        PROFILE_REGION_GPU("Run:AdjointSweep");
        AdjointSweep();
    }
    run_->Release();
    born_.reset();
    born_integ_.reset();

    using Clock = std::chrono::steady_clock;
    const int shot_id = this->config_->GetSourceShotId();

    // Before anything this shot produced reaches disk.
    run_->RefuseNonFiniteMisfit();

    // Save kernel (inversion mode only)
    if (!misfit_only_ && !linearized_) {
        auto t0 = Clock::now();
        PROFILE_REGION_GPU("Run:SaveKernels");
        SensitivityKernelBase& kernel = *side_->kernel;
        kernel.Save(kernel_dir, this->Mesh(), shot_id);
        kernel.SaveHessian(kernel_dir, this->Mesh(), shot_id);
        t_io_kernel_ += std::chrono::duration<double>(Clock::now() - t0).count();
        n_kernel_writes_++;
        kernel.Reset();
        kernel.ResetHessian();
    }

    // Save shot misfit to file (both modes)
    if (this->IsRoot()) {
        auto t0 = Clock::now();
        run_->WriteMisfit();
        t_io_misfit_ += std::chrono::duration<double>(Clock::now() - t0).count();
        n_misfit_writes_++;
    }

#ifdef SEM_ENABLE_PROFILING
    // The region table, as ForwardSimulation::Run prints it.
    SEM::Profiler::Instance().PrintMPISummary(this->Comm());
#endif
}

// =============================================================================
// RunMisfitOnly — forward sweep + misfit computation only (no adjoint/kernel)
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::RunMisfitOnly() {
    const int nt = this->NumSteps();
    {
        // Timed, because the summary prints it. The counters are otherwise
        // only touched inside AdjointSweep, which this route never enters,
        // so the line always read "Forward sweep: 0.000 (0.0%, 0 steps)" and
        // the whole run fell into "Other".
        using Clock = std::chrono::steady_clock;
        const auto t_begin = Clock::now();
        for (int step = 0; step < nt; step++) {
            run_->Record(step);
            this->fwd_.runner.Step(
                this->Displacement(), this->Velocity(), this->Acceleration());
        }
        t_forward_advance_ += std::chrono::duration<double>(
            Clock::now() - t_begin).count();
        n_forward_steps_ += nt;
    }
    run_->EvaluateMisfit();
}

// =============================================================================
// AdjointSweep — checkpointed forward (with receiver recording) + adjoint
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::AdjointSweep() {
    int nt = this->NumSteps();

    side_->AllocateAdjoint();
    adjoint_step_ = 0;
    adjoint_level_ = 0;
    current_forward_step_ = 0;

    // Progress file for monitoring (rank 0 only)
    std::string progress_path = run_->kernel_dir + "/progress.txt";
    auto t_start = std::chrono::steady_clock::now();
    auto t_last_report = t_start;
    int last_report_adj_step = 0;

    // Per-operation cumulative timers (seconds). Member-scoped so the
    // breakdown survives AdjointSweep return and reaches WriteSummaryToFile.
    // `t_advance` is split by phase: first-pass forward vs adjoint-replay.
    using Clock = std::chrono::steady_clock;
    int n_advance_count = 0;

    // What each action of the sweep (checkpoint/CheckpointSweep.hpp) does here,
    // with the timing the summary reports.
    CheckpointSweepActions act;
    act.advance = [&](int from, int to, bool recording) {
        n_advance_count++;
        int n_steps = to - from;
        auto t0 = Clock::now();
        AdvanceForward(from, to, recording);
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        if (recording) {
            t_forward_advance_ += dt;
            n_forward_steps_   += n_steps;
        } else {
            t_adjoint_replay_  += dt;
            n_replay_steps_    += n_steps;
        }
    };
    act.save = [&](int slot) {
        n_save_++;
        auto t0 = Clock::now();
        side_->SaveCheckpoint(slot, current_forward_step_);
        t_save_ += std::chrono::duration<double>(Clock::now() - t0).count();
    };
    act.restore = [&](int slot) {
        n_restore_++;
        auto t0 = Clock::now();
        RestoreCheckpoint(slot);
        t_restore_ += std::chrono::duration<double>(Clock::now() - t0).count();
    };
    act.begin_adjoint = [&] {
        // First forward pass complete — process receivers and setup adjoint

        // Record the final sample. The first pass ends with the forward
        // state at step nt-1, and AdvanceForward records *before*
        // stepping, so steps 0..nt-2 are recorded and nt-1 is not.
        // RunMisfitOnly records all nt of them, and the two modes must
        // agree: `misfit_only` is what a line search evaluates while
        // `inversion` is what the kernel differentiates, so a sample of
        // disagreement makes the gradient the gradient of a different
        // functional than the one being minimised.
        MFEM_VERIFY(current_forward_step_ == nt - 1,
            "AdjointSimulation: forward sweep ended at step "
            << current_forward_step_ << ", expected " << nt - 1);
        run_->Record(nt - 1);
        run_->EvaluateMisfit();

        // Build adjoint sources, and the units of the field they drive
        const Scales adj_scales = run_->BuildAdjointSources();
        if (adj_scales.enabled) {
            const bool solid = side_->Solid();
            side_->kernel->SetUnits(this->scales_.FieldUnit(solid),
                                    adj_scales.FieldUnit(solid), this->scales_.time,
                                    solid ? this->scales_.SolidStiffness()
                                          : this->scales_.FluidStiffness());
        }

        // Initialize adjoint integrator
        adj_integrator_ = CreateTimeScheme(
            this->config_->GetTimeScheme(),
            this->scales_.enabled ? real_t(this->scales_.time) : real_t(1));
        this->Operator().SetupSource(*side_->adjoint_source->GetSourceCollection());
        adj_integrator_->Init(this->Operator(), 0.0, this->Dt());

        // Restore forward source on operator for subsequent forward replay
        this->Operator().SetupSource(this->Sources());
    };
    act.adjoint_step = [&](int step) {
        MFEM_VERIFY(current_forward_step_ == step,
            "AdjointSimulation: the adjoint of step " << step
            << " with the forward state at " << current_forward_step_);
        // Save forward state snapshot for kernel accumulation
        auto t0_snap = Clock::now();
        side_->TakeForward(*run_, current_forward_step_);
        t_snapshot_ += std::chrono::duration<double>(Clock::now() - t0_snap).count();

        // Adjoint step
        auto t0_adj = Clock::now();
        AdjointStep();
        t_adjstep_ += std::chrono::duration<double>(Clock::now() - t0_adj).count();
        n_adjoint_steps_++;
        // Write progress file every 100 adjoint steps (rank 0 only)
        if (adjoint_step_ % 100 == 0 && adjoint_step_ > 0 && this->IsRoot()) {
            auto t_now = std::chrono::steady_clock::now();
            double elapsed_total = std::chrono::duration<double>(t_now - t_start).count();
            double elapsed_interval = std::chrono::duration<double>(t_now - t_last_report).count();
            int steps_interval = adjoint_step_ - last_report_adj_step;
            double rate = (elapsed_interval > 0) ? steps_interval / elapsed_interval : 0;
            double pct = 100.0 * adjoint_step_ / nt;
            double eta = (rate > 0) ? (nt - adjoint_step_) / rate : 0;
            // Overwrite progress file from beginning
            double t_advance_total = t_forward_advance_ + t_adjoint_replay_;
            double t_other = elapsed_total - t_restore_ - t_save_
                             - t_advance_total - t_snapshot_ - t_adjstep_;
            std::ofstream pf(progress_path, std::ios::trunc);
            pf << "adj_step: " << adjoint_step_ << " / " << nt
               << " (" << std::fixed << std::setprecision(1) << pct << "%)\n"
               << "elapsed: " << std::setprecision(1) << elapsed_total << " s\n"
               << "rate: " << std::setprecision(1) << rate << " adj_steps/s\n"
               << "ETA: " << std::setprecision(0) << eta << " s\n"
               << "--- breakdown (cumulative) ---\n"
               << "restore:  " << std::setprecision(1) << t_restore_ << " s"
               << " (" << std::setprecision(0) << (100*t_restore_/elapsed_total) << "%)\n"
               << "save:     " << std::setprecision(1) << t_save_ << " s"
               << " (" << std::setprecision(0) << (100*t_save_/elapsed_total) << "%)\n"
               << "fwd 1st:  " << std::setprecision(1) << t_forward_advance_ << " s"
               << " (" << std::setprecision(0) << (100*t_forward_advance_/elapsed_total) << "%)\n"
               << "fwd repl: " << std::setprecision(1) << t_adjoint_replay_ << " s"
               << " (" << std::setprecision(0) << (100*t_adjoint_replay_/elapsed_total) << "%)\n"
               << "snapshot: " << std::setprecision(1) << t_snapshot_ << " s"
               << " (" << std::setprecision(0) << (100*t_snapshot_/elapsed_total) << "%)\n"
               << "adjstep:  " << std::setprecision(1) << t_adjstep_ << " s"
               << " (" << std::setprecision(0) << (100*t_adjstep_/elapsed_total) << "%)\n"
               << "other:    " << std::setprecision(1) << t_other << " s"
               << " (" << std::setprecision(0) << (100*t_other/elapsed_total) << "%)\n"
               << "--- checkpoint stats ---\n"
               << "saves:     " << n_save_ << "\n"
               << "restores:  " << n_restore_ << "\n"
               << "advances:  " << n_advance_count
               << " (" << (n_forward_steps_ + n_replay_steps_) << " fwd steps)\n"
               << "save_ms:   " << std::setprecision(1)
               << (n_save_ > 0 ? 1000*t_save_/n_save_ : 0) << "\n"
               << "restore_ms:" << std::setprecision(1)
               << (n_restore_ > 0 ? 1000*t_restore_/n_restore_ : 0) << "\n";
            t_last_report = t_now;
            last_report_adj_step = adjoint_step_;
        }
    };
    RunCheckpointSweep(nt, num_checkpoints_, act);

    adj_integrator_.reset();
}

// =============================================================================
// AdvanceForward — run forward from from_step to to_step
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::AdvanceForward(int from_step, int to_step, bool recording) {
    // The Born state is carried on the recording (first) sweep only: J v is
    // complete when it ends, and every replay is of the background alone.
    const bool born = recording && born_;
    for (int s = from_step; s < to_step; s++) {
        if (recording) run_->Record(s);
        this->fwd_.runner.Step(
            this->Displacement(), this->Velocity(), this->Acceleration());
        if (born) { AdvanceBorn(s + 1); }
        current_forward_step_ = s + 1;
    }
}

// =============================================================================
// gn_hvp: the Born state
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::SetupBorn() {
    born_ = std::make_unique<BornRun<Dim>>(*this->config_, this->scales_, this->Comm(),
                                           this->Dt());
    BornSide<Dim>& b = born_->AddSide();
    b.material = &this->Material();
    b.fes = &this->FESpace();
    b.op = &this->Operator();
    b.u0 = &this->Displacement();
    b.v0 = &this->Velocity();
    b.a0 = &this->Acceleration();
    b.sources = &this->Sources();
    if (born_->FiniteDifference()) {
        // The run's own material description with the perturbed fields swapped
        // in: an FWI run reads its model from .bp files, and the driver writes
        // m + epsilon v beside them.
        MaterialConfig mc = LoadMaterialConfig(*this->config_);
        born_->PerturbModel(mc);
        b.perturbed_material = this->fwd_.BuildMaterial(mc);
        b.perturbed_op = this->fwd_.BuildOperator(
            *b.perturbed_material, this->OperatorConfigFor(*b.perturbed_material));
        b.perturbed_material->ReleaseAfterSetup(MaterialUse::Forward);
        born_integ_ = CreateTimeScheme(
            this->config_->GetTimeScheme(),
            this->scales_.enabled ? real_t(this->scales_.time) : real_t(1));
        born_integ_->Init(*b.perturbed_op, this->T0(), this->Dt());
    }
    born_->Setup();
    side_->MakeBornReceivers(*run_, b.u.get(), b.v.get(), b.a.get());
}

template<int Dim>
void AdjointSimulation<Dim>::AdvanceBorn(int step) {
    PROFILE_REGION_GPU("Born:Step");
    // The end-of-step time from the step index, as the background's runner
    // forms it (ExplicitTimeIntegrator::Step).
    const real_t dt_op = this->Dt();
    const real_t t_next = this->T0() + step * dt_op;
    born_->Step(t_next, [&](const std::vector<BornField>& fields) {
        const BornField& f = fields.front();
        if (born_integ_) {
            born_integ_->Step(f.u, f.v, f.a, t_next, dt_op);
            return;
        }
        // The same Newmark step as the background's (its integrator's
        // Advance), split at the operator's pre-coupling RHS so the secondary
        // source can go in. The update in the run's time unit, the operator's
        // dt in seconds, as the integrator keeps them (SetTimeUnit).
        const real_t dt = this->scales_.enabled
            ? real_t(dt_op / this->scales_.time) : dt_op;
        this->Integrator().Advance({{f.op, f.u, f.v, f.a}}, dt, [&] {
            f.op.AssemblePreCouplingRHS(f.u, dt_op);
            ParGridFunction* rhs = f.op.RhsPtr();
            MFEM_VERIFY(rhs, "gn_hvp: the operator does not expose its right-hand side");
            if (f.secondary) { f.secondary(*rhs); }
            f.op.FinalizeAndApplyMass(f.v, f.a);
        });
    });
}

// =============================================================================
// RestoreCheckpoint
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::RestoreCheckpoint(int slot) {
    current_forward_step_ = side_->RestoreCheckpoint(slot);

    // Reset runner state to match restored step
    this->Runner().SetState(current_forward_step_,
                            this->T0() + current_forward_step_ * this->Dt());

    // And the integrator, whose first call after Init only zeroes the state.
    // Without this a replay from the step-0 checkpoint runs a real integration
    // where the first pass ran that no-op, so it injects a source sample the
    // recorded pass never saw and the kernel is contracted against a wavefield
    // that did not produce the synthetics. See ExplicitTimeIntegrator::RewindTo.
    this->Integrator().RewindTo(current_forward_step_);
}

// =============================================================================
// AdjointStep — one adjoint time step + kernel accumulation
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::AdjointStep() {
    // The sweep starts one level past the record, at nt: a VEL or ACC sample
    // at nt-1 reads the state there (ApplyAdjointPipeline), and its adjoint
    // source sample is the first injected. Its adjoint state is zero, so it
    // contracts nothing; it only starts the adjoint, before forward step nt-1.
    if (adjoint_level_ == 0) { AdjointLevel(false); }
    AdjointLevel(true);
    adjoint_step_++;
}

template<int Dim>
void AdjointSimulation<Dim>::AdjointLevel(bool contract) {
    // Accumulate kernel using current forward and adjoint wavefields
    // K_kappa += (1/kappa^2) * p_fwd_tt * p_adj * dt
    // K_rho   += (1/rho) * grad(p_fwd) . grad(p_adj) * dt
    side_->Accumulate(*side_->adj_u, this->Dt(), contract);

    // Swap to adjoint source for the adjoint time step
    {
        PROFILE_REGION_GPU("Adjoint:SetupSource");
        this->Operator().SetupSource(*side_->adjoint_source->GetSourceCollection());
    }

    // The adjoint STF is time-reversed: stf(0) is the record's level nt.
    // The operator is its own adjoint (WaveOperator::ExplicitSolve).
    // The first level starts the central difference transposed: the state
    // zero at levels nt+1 and nt and the source at index 0 its acceleration,
    // which is a step from rest at time index 0 (the integrator's first call
    // only zeroes the state). A start from rest a level later, as the
    // forward's, never injects index 0 and 1 (test_adjoint_record_end.py).
    // The operator is its own adjoint but for a fluid's attenuation, which
    // steps its transpose (WaveOperator::SetTransposedAttenuation).
    this->Operator().SetTransposedAttenuation(true);
    if (adjoint_level_ == 0) {
        for (int i = 0; i < 2; ++i) {
            adj_integrator_->Step(*side_->adj_u, *side_->adj_v, *side_->adj_a, 0,
                                  this->Dt());
        }
    }
    adj_integrator_->Step(*side_->adj_u, *side_->adj_v, *side_->adj_a,
                          (adjoint_level_ + 1) * this->Dt(), this->Dt());
    this->Operator().SetTransposedAttenuation(false);
    adjoint_level_++;
    side_->ReturnMemory();

    // Restore forward source for subsequent forward replay
    PROFILE_REGION_GPU("Adjoint:SetupSource");
    this->Operator().SetupSource(this->Sources());
}

// =============================================================================
// CreateKernel
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::CreateKernel() {
    MFEM_VERIFY(this->material_ready_, "Material must be set up before creating kernel");

    // CreateSensitivityKernel dispatches on dimension, domain and material
    // type, and aborts if a combination is not yet implemented, so new cases
    // are added there rather than here.
    // Whether the Q kernels are formed, and nothing else; see
    // YamlConfig::GetSensitivityQKernel.
    const bool q_kernel = this->config_
        ? this->config_->GetSensitivityQKernel()
        : true;
    auto& kernel = side_->kernel;
    kernel = CreateSensitivityKernel<Dim>(this->Material(), this->FESpace(), q_kernel);

    MFEM_VERIFY(kernel,
        "AdjointSimulation::CreateKernel: factory returned nullptr for material "
        << MaterialTypeToString(this->Material().GetType()));
    if (this->config_ && this->config_->GetPseudoHessian() == "none") {
        kernel->DropHessian();
    }
}

// =============================================================================
// WriteSummaryToFile — extends base class with checkpoint info
// =============================================================================

template<int Dim>
void AdjointSimulation<Dim>::WriteSummaryToFile(
    const std::string& filepath, const TimingInfo& timing) {
    // Base class summary (MPI collective)
    SimulationFacade<Dim>::WriteSummaryToFile(filepath, timing);

    // Append checkpoint info + per-phase breakdown (root only).
    if (this->IsRoot()) {
        std::ofstream ofs(filepath, std::ios::app);

        if (!misfit_only_) {
            const std::int64_t nforw =
                CheckpointForwardSteps(this->NumSteps(), num_checkpoints_);
            ofs << "\nCheckpointing:\n";
            ofs << "  Checkpoints: " << num_checkpoints_
                << (this->config_ && this->config_->GetCheckpointsOnHost()
                        ? " (host memory)" : "") << "\n";
            ofs << "  Forward recomputations: " << nforw << "\n";
            ofs << "  Expected slowdown: " << std::fixed
                << std::setprecision(2) << double(nforw) / this->NumSteps() << "x\n";
        }

        // Per-phase breakdown for this shot's forward+adjoint sweep.
        double t_io_total = t_io_kernel_ + run_->synthetic_write_s + t_io_misfit_;
        double t_compute  = t_forward_advance_ + t_adjoint_replay_ + t_adjstep_;
        double t_ckpt_io  = t_save_ + t_restore_ + t_snapshot_;
        double t_accounted = t_compute + t_ckpt_io + t_io_total;
        double t_other = (timing.run_time > t_accounted)
                          ? (timing.run_time - t_accounted) : 0.0;

        auto pct = [&](double x) -> double {
            return (timing.run_time > 0) ? 100.0 * x / timing.run_time : 0.0;
        };

        ofs << std::fixed << std::setprecision(3);
        ofs << "\nPer-phase breakdown (this shot, seconds):\n";
        if (!misfit_only_) {
            ofs << "  Forward (1st pass):    " << t_forward_advance_
                << "  (" << std::setprecision(1) << pct(t_forward_advance_)
                << "%, " << n_forward_steps_ << " steps)\n";
            ofs << std::setprecision(3);
            ofs << "  Adjoint compute:       " << t_adjstep_
                << "  (" << std::setprecision(1) << pct(t_adjstep_)
                << "%, " << n_adjoint_steps_ << " steps)\n";
            ofs << std::setprecision(3);
            ofs << "  Adjoint fwd-replay:    " << t_adjoint_replay_
                << "  (" << std::setprecision(1) << pct(t_adjoint_replay_)
                << "%, " << n_replay_steps_ << " steps)\n";
            ofs << std::setprecision(3);
            ofs << "  Checkpoint IO:         " << t_ckpt_io
                << "  (" << std::setprecision(1) << pct(t_ckpt_io)
                << "%, save=" << n_save_
                << " restore=" << n_restore_ << ")\n";
            ofs << std::setprecision(3);
            ofs << "  Kernel BP write:       " << t_io_kernel_
                << "  (" << std::setprecision(1) << pct(t_io_kernel_)
                << "%, " << n_kernel_writes_ << " writes)\n";
        } else {
            ofs << std::setprecision(3);
            ofs << "  Forward sweep:         " << t_forward_advance_
                << "  (" << std::setprecision(1) << pct(t_forward_advance_)
                << "%, " << n_forward_steps_ << " steps)\n";
        }
        ofs << std::setprecision(3);
        ofs << "  Synthetic HDF5 write:  " << run_->synthetic_write_s
            << "  (" << std::setprecision(1) << pct(run_->synthetic_write_s)
            << "%, " << run_->synthetic_writes << " writes)\n";
        ofs << std::setprecision(3);
        ofs << "  Misfit file write:     " << t_io_misfit_
            << "  (" << std::setprecision(1) << pct(t_io_misfit_)
            << "%, " << n_misfit_writes_ << " writes)\n";
        ofs << std::setprecision(3);
        ofs << "  Other (residual/MPI):  " << t_other
            << "  (" << std::setprecision(1) << pct(t_other) << "%)\n";
    }
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

template class AdjointSimulation<2>;
template class AdjointSimulation<3>;

}  // namespace SEM
