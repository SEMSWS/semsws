// SPDX-License-Identifier: GPL-3.0-or-later
// CoupledAdjointSimulation — see the header for the formulation.

#include "checkpoint/CheckpointSweep.hpp"
#include "coupling/CoupledAdjointSimulation.hpp"
#include "util/Directories.hpp"
#include "fwi/SensitivityKernel.hpp"

#include "fwi/SensitivityKernelFactory.hpp"
#include "material/ADIOS2IO.hpp"
#include "common/AnisotropicModuli.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>

namespace SEM {

// ---------------------------------------------------------------------------
// Run
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledAdjointSimulation<Dim>::RunInversion()
{
    static_assert(Dim == 2 || Dim == 3, "2D or 3D");
    auto& cfg = *this->config_;
    MFEM_VERIFY(!this->fluid_fwd_.material->HasAttenuation(),
        "a coupled fluid-solid inversion supports attenuation in the solid "
        "only so far: the fluid's memory variables are not carried through "
        "the coupled adjoint");
    MFEM_VERIFY(this->coupling_enabled_
                && !this->iface_.InterfaceAttributes().empty(),
        "a coupled inversion needs the fluid-solid interface; none was found "
        "or coupling is disabled");

    misfit_only_ = (cfg.Mode() == SimulationMode::MisfitOnly);
    gn_hvp_ = (cfg.Mode() == SimulationMode::GnHvp);
    linearized_ = (cfg.Mode() == SimulationMode::LinearizedResidual);
    MFEM_VERIFY(!gn_hvp_ || this->born_,
        "simulation.mode: gn_hvp needs the born perturbation set up");
    num_checkpoints_ = cfg.GetNumCheckpoints();

    std::string kernel_dir = cfg.GetKernelOutputDir();
    if (kernel_dir.empty()) kernel_dir = this->OutputDir() + "/kernels";
    MakeDirectoriesOnRoot(kernel_dir, this->comm_);

    // The config's own receivers are not what an inversion records.
    this->SetRecordReceivers(false);
    this->Reset();
    this->Initialize();

    run_.reset(new AdjointRun{cfg, this->comm_, Dim, this->nt_, this->dt_,
                              this->fluid_fwd_.runner.T0(), this->scales_,
                              *this->parent_mesh_, kernel_dir, kernel_dir,
                              {&fluid_, &solid_}});
    auto bind = [](AdjointSide& side, SimulationComponents<Dim>& comp, WaveOperator& op,
                   PointSourceCollection* sources) {
        side.fes = &comp.FES();
        side.op = &op;
        side.u = &comp.U();
        side.v = &comp.V();
        side.a = &comp.A();
        side.sources = sources;
    };
    bind(fluid_, this->fluid_fwd_.comp, *this->fluid_fwd_.op, this->fluid_fwd_.sources.get());
    bind(solid_, this->solid_fwd_.comp, *this->solid_fwd_.op, this->solid_fwd_.sources.get());
    run_->SetupData(/*record=*/!linearized_);
    for (AdjointSide* s : run_->sides) {
        if (s->HasData()) s->adjoint_source->SetPressureAdjointIdentity(true);
    }
    run_->ApplyDataWeights();

    const int shot_id = cfg.GetSourceShotId();

    if (linearized_) {
        run_->LinearizedResidual();
    } else if (misfit_only_) {
        for (int s = 0; s < this->nt_; ++s) ForwardStep(s, /*record=*/true);
        run_->EvaluateMisfit();
    } else {
        // The solid's Q kernels when it attenuates and the run asks for them.
        const bool solid_q = this->solid_fwd_.material->HasAttenuation()
                             && cfg.GetSensitivityQKernel();
        auto fluid_kernel = [&]() {
            return CreateSensitivityKernel<Dim>(*this->fluid_fwd_.material, this->fluid_fwd_.comp.FES(),
                                                /*q_kernel=*/false);
        };
        auto solid_kernel = [&](bool q) {
            return CreateSensitivityKernel<Dim>(*this->solid_fwd_.material, this->solid_fwd_.comp.FES(),
                                                q);
        };
        fluid_.kernel = fluid_kernel();
        solid_.kernel = solid_kernel(solid_q);
        if (cfg.GetPseudoHessian() == "none") {
            fluid_.kernel->DropHessian();
            solid_.kernel->DropHessian();
        }
        if (cfg.GetPseudoHessian() == "source_receiver") {
            fluid_receiver_light_ = fluid_kernel();
            solid_receiver_light_ = solid_kernel(false);
        }
        if (gn_hvp_) {
            for (size_t i = 0; i < run_->sides.size(); i++) {
                const BornSide<Dim>& b = this->born_->Side(i);
                run_->sides[i]->MakeBornReceivers(*run_, b.u.get(), b.v.get(), b.a.get());
            }
        }
        fluid_.AllocateAdjoint();
        solid_.AllocateAdjoint();
        // A side with no forward source (or no data) still has to hand its
        // operator a collection; these empty ones outlive every swap.
        no_fluid_sources_ = std::make_unique<PointSourceCollection>(
            &this->fluid_fwd_.comp.FES(), this->comm_);
        no_solid_sources_ = std::make_unique<PointSourceCollection>(
            &this->solid_fwd_.comp.FES(), this->comm_);
        no_fluid_sources_->Setup();
        no_solid_sources_->Setup();
        if (Device::Allows(Backend::DEVICE_MASK)) {
            for (PointSourceCollection* s : {no_fluid_sources_.get(),
                                             no_solid_sources_.get()}) {
                s->EnableDevice();
                s->SyncToDevice();
            }
        }
        num_checkpoints_ = run_->AllocateCheckpoints();

        current_forward_step_ = 0;
        adjoint_step_ = 0;
        adjoint_level_ = 0;
        CheckpointSweepActions act;
        act.advance = [&](int from, int to, bool recording) {
            for (int s = from; s < to; ++s) { ForwardStep(s, recording); }
        };
        act.save = [&](int slot) {
            fluid_.SaveCheckpoint(slot, current_forward_step_);
            solid_.SaveCheckpoint(slot, current_forward_step_);
        };
        act.restore = [&](int slot) { RestoreCheckpoint(slot); };
        act.begin_adjoint = [&] { BeginAdjoint(); };
        act.adjoint_step = [&](int step) {
            MFEM_VERIFY(current_forward_step_ == step, "coupled adjoint: the adjoint of step "
                << step << " with the forward state at " << current_forward_step_);
            AdjointStep();
        };
        RunCheckpointSweep(this->nt_, num_checkpoints_, act);
        run_->RefuseNonFiniteMisfit();
        run_->Release();
        SaveKernels(kernel_dir, shot_id);
    }

    run_->RefuseNonFiniteMisfit();
    if (this->IsRoot()) { run_->WriteMisfit(); }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledAdjointSimulation<Dim>::ForwardStep(int step, bool record)
{
    if (record) { run_->Record(step); }
    this->Step();
    current_forward_step_ = step + 1;
}

template<int Dim>
void CoupledAdjointSimulation<Dim>::RestoreCheckpoint(int slot)
{
    const int step = fluid_.RestoreCheckpoint(slot);
    const int step_s = solid_.RestoreCheckpoint(slot);
    MFEM_VERIFY(step == step_s, "checkpoint " << slot << " holds fluid step "
                << step << " and solid step " << step_s);
    current_forward_step_ = step;
    const real_t t = this->fluid_fwd_.runner.T0() + step * this->dt_;
    this->fluid_fwd_.runner.SetState(step, t);
    this->solid_fwd_.runner.SetState(step, t);
}

// ---------------------------------------------------------------------------
// Adjoint
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledAdjointSimulation<Dim>::BeginAdjoint()
{
    const int nt = this->nt_;
    // The forward sweep ends at step nt-1 and records before stepping, so the
    // last sample is taken here -- as AdjointSimulation does, and as the
    // misfit_only route records it, so both evaluate the same J.
    MFEM_VERIFY(current_forward_step_ == nt - 1,
        "coupled adjoint: forward sweep ended at step " << current_forward_step_
        << ", expected " << nt - 1);
    run_->Record(nt - 1);
    // J v is complete; every later forward step is a replay of the background
    // for the adjoint, which the scattered state has no part in.
    if (gn_hvp_) { this->born_->active = false; }

    run_->EvaluateMisfit();
    // Every kernel reads its forward and adjoint slots in their units -- the
    // water's adjoint slot holds the adjoint acceleration (the pressure
    // formulation), hence the 1/T^2.
    const Scales& sc = this->scales_;
    const Scales adj = run_->BuildAdjointSources();
    if (!adj.enabled) return;
    const double T2 = sc.time * sc.time;
    fluid_.kernel->SetUnits(sc.FieldUnit(false), adj.FieldUnit(false) / T2,
                            sc.time, sc.FluidStiffness());
    solid_.kernel->SetUnits(sc.FieldUnit(true), adj.FieldUnit(true),
                            sc.time, sc.SolidStiffness());
    if (fluid_receiver_light_) {
        fluid_receiver_light_->SetUnits(adj.FieldUnit(false), adj.FieldUnit(false) / T2,
                                        sc.time, sc.FluidStiffness());
        solid_receiver_light_->SetUnits(adj.FieldUnit(true), adj.FieldUnit(true),
                                        sc.time, sc.SolidStiffness());
    }
}

template<int Dim>
PointSourceCollection& CoupledAdjointSimulation<Dim>::ForwardSources(bool fluid)
{
    auto& own = fluid ? this->fluid_fwd_.sources : this->solid_fwd_.sources;
    if (own && own->NumSources() > 0) return *own;
    return fluid ? *no_fluid_sources_ : *no_solid_sources_;
}

template<int Dim>
void CoupledAdjointSimulation<Dim>::AdjointStep()
{
    fluid_.TakeForward(*run_, current_forward_step_);
    solid_.TakeForward(*run_, current_forward_step_);
    // One level past the record first, as AdjointSimulation::AdjointStep.
    if (adjoint_level_ == 0) { AdjointLevel(false); }
    AdjointLevel(true);
    adjoint_step_++;
}

template<int Dim>
void CoupledAdjointSimulation<Dim>::AdjointLevel(bool contract)
{
    const real_t dt = this->dt_;
    // Fluid: the acoustic kernel's expressions in (φ, φ̈) against μ̈ (eq. 17
    // with both time derivatives moved onto μ); the solid: eq. 20 against λ.
    fluid_.Accumulate(*fluid_.adj_a, dt, contract);
    // The receivers' illumination: the pseudo-Hessian's own expressions,
    // evaluated on the adjoint state (μ, μ̈) and (λ, λ̈) where the forward one
    // takes (φ, φ̈) and (u, ü). The kernel these also accumulate is unused.
    if (fluid_receiver_light_ && contract) {
        fluid_receiver_light_->Accumulate(*fluid_.adj_u, *fluid_.adj_a, *fluid_.adj_a, dt);
        solid_receiver_light_->Accumulate(*solid_.adj_u, *solid_.adj_a, *solid_.adj_u, dt);
    }
    solid_.Accumulate(*solid_.adj_u, dt, contract);

    // Every level injects the time-reversed source at index level + 1, and
    // the first starts the central difference transposed: the state zero at
    // levels nt+1 and nt, the source at index 0 its acceleration -- a step
    // from rest at time index 0. A start from rest a level later, as the
    // forward's, never injects indices 0 and 1, and through a VEL or ACC
    // channel that cost the kernel O(dt^2) and O(dt)
    // (test_adjoint_record_end.py).
    auto adjoint_of = [](AdjointSide& side, PointSourceCollection& none)
        -> PointSourceCollection& {
        return side.HasData() ? *side.adjoint_source->GetSourceCollection() : none;
    };
    this->fluid_fwd_.op->SetupSource(adjoint_of(fluid_, *no_fluid_sources_));
    this->solid_fwd_.op->SetupSource(adjoint_of(solid_, *no_solid_sources_));
    if (adjoint_level_ == 0) {
        this->AdvanceState(*fluid_.adj_u, *fluid_.adj_v, *fluid_.adj_a,
                           *solid_.adj_u, *solid_.adj_v, *solid_.adj_a, real_t(0));
    }
    this->AdvanceState(*fluid_.adj_u, *fluid_.adj_v, *fluid_.adj_a,
                       *solid_.adj_u, *solid_.adj_v, *solid_.adj_a,
                       (adjoint_level_ + 1) * dt);
    // Back to the forward sources for the replay that follows.
    this->fluid_fwd_.op->SetupSource(ForwardSources(true));
    this->solid_fwd_.op->SetupSource(ForwardSources(false));

    fluid_.ReturnMemory();
    solid_.ReturnMemory();
    adjoint_level_++;
}

// ---------------------------------------------------------------------------
// Kernels on the parent mesh
// ---------------------------------------------------------------------------

template<int Dim>
void CoupledAdjointSimulation<Dim>::SaveKernels(const std::string& kernel_dir,
                                                int shot_id)
{
    const std::string fdir = kernel_dir + "/fluid";
    const std::string sdir = kernel_dir + "/solid";
    MakeDirectoriesOnRoot(fdir, this->comm_);
    MakeDirectoriesOnRoot(sdir, this->comm_);
    // Each side's files are written as before, and every field is also kept
    // here by the path it went to, so the parent-mesh fields below are put
    // together from memory instead of from reading those files back.
    std::map<std::string, Vector> written;
    const SensitivityKernelBase::FieldSink keep =
        [&written](const std::string& path, const Vector& data) {
            Vector& v = written[path];
            v.SetSize(data.Size());
            const real_t* d = data.HostRead();
            std::copy(d, d + data.Size(), v.HostWrite());
        };
    // Set for this call only: `written` does not outlive it.
    struct Sinks {
        std::vector<SensitivityKernelBase*> kernels;
        ~Sinks() { for (auto* k : kernels) { k->SetFieldSink(nullptr); } }
    } sinks;
    for (SensitivityKernelBase* k : {fluid_.kernel.get(), solid_.kernel.get(),
                                     fluid_receiver_light_.get(),
                                     solid_receiver_light_.get()}) {
        if (k) { k->SetFieldSink(keep); sinks.kernels.push_back(k); }
    }
    // What a side wrote to `path`, handed over: each is read once.
    auto take = [&written](const std::string& path) {
        auto it = written.find(path);
        MFEM_VERIFY(it != written.end(), "coupled kernels: no field was written to "
                    << path);
        Vector v;
        v.Swap(it->second);
        written.erase(it);
        return v;
    };
    fluid_.kernel->Save(fdir, this->fluid_fwd_.comp.Mesh(), shot_id);
    solid_.kernel->Save(sdir, this->solid_fwd_.comp.Mesh(), shot_id);
    fluid_.kernel->SaveHessian(fdir, this->fluid_fwd_.comp.Mesh(), shot_id);
    solid_.kernel->SaveHessian(sdir, this->solid_fwd_.comp.Mesh(), shot_id);
    const bool receiver_side = static_cast<bool>(fluid_receiver_light_);
    if (receiver_side) {
        MakeDirectoriesOnRoot(fdir + "/receiver", this->comm_);
        MakeDirectoriesOnRoot(sdir + "/receiver", this->comm_);
        fluid_receiver_light_->SaveHessian(fdir + "/receiver",
                                           this->fluid_fwd_.comp.Mesh(), shot_id);
        solid_receiver_light_->SaveHessian(sdir + "/receiver",
                                           this->solid_fwd_.comp.Mesh(), shot_id);
    }

    // One field per parameter on the parent mesh, element by element through
    // each submesh's parent map. Submesh and parent elements live on the same
    // rank, so the map is local.
    auto& fsub = dynamic_cast<ParSubMesh&>(this->fluid_fwd_.comp.Mesh());
    auto& ssub = dynamic_cast<ParSubMesh&>(this->solid_fwd_.comp.Mesh());
    const Array<int>& fmap = fsub.GetParentElementIDMap();
    const Array<int>& smap = ssub.GetParentElementIDMap();
    const int ne = this->parent_mesh_->GetNE();
    const int ngll = fluid_.kernel->Ngll();
    MFEM_VERIFY(solid_.kernel->Ngll() == ngll, "fluid and solid kernels differ "
                "in GLL points per direction");
    int per = ngll;
    for (int d = 1; d < Dim; ++d) { per *= ngll; }
    const std::string suffix = SourceSuffix(shot_id);
    // A field on the parent mesh in the shape this dimension's files take.
    auto save = [&](const std::string& path, const Vector& data) {
        if constexpr (Dim == 2) {
            MaterialField f(ne, ngll, ngll);
            f.Data() = data;
            SaveFieldBP(path, "data", f, this->comm_);
        } else {
            MaterialField3D f(ne, ngll, ngll, ngll);
            f.Data() = data;
            SaveFieldBP(path, "data", f, this->comm_);
        }
    };

    auto combine = [&](const std::string& name, bool fluid_has, bool solid_has) {
        Vector out(ne * per);
        out = 0.0;
        real_t* o = out.HostReadWrite();
        auto scatter = [&](const std::string& dir, const Array<int>& map) {
            const Vector in = take(dir + "/kernel_" + name + suffix + ".bp");
            MFEM_VERIFY(in.Size() == map.Size() * per,
                "kernel_" << name << " in " << dir << " has " << in.Size() / per
                << " elements, the submesh " << map.Size());
            const real_t* src = in.HostRead();
            for (int e = 0; e < map.Size(); ++e) {
                for (int q = 0; q < per; ++q) {
                    o[map[e] * per + q] = src[e * per + q];
                }
            }
        };
        if (fluid_has) scatter(fdir, fmap);
        // The fluid's kernel_rho is at fixed Vp already, as the solid's is at
        // fixed (Vp, Vs) (IsotropicAcousticSensitivity*), so one model file
        // holding Vp and rho on both sides is stepped by one kernel_rho.
        if (solid_has) scatter(sdir, smap);
        save(kernel_dir + "/kernel_" + name + suffix + ".bp", out);
    };
    // An anisotropic solid's kernels are in its own parameters; the water
    // keeps vp, and rho is the one parameter both sides have.
    const bool aniso = this->solid_fwd_.material->GetType() == MaterialType::AnisotropicElastic;
    const std::vector<std::string> solid_params = aniso
        ? AnisotropicParameterNames(this->coupled_cfg_.solid.aniso_parameterization, Dim)
        : std::vector<std::string>{"vp", "vs", "rho"};
    if (aniso) {
        combine("vp", true, false);
        for (const std::string& n : solid_params) {
            if (n != "rho") { combine(n, false, true); }
        }
    } else {
        MFEM_VERIFY(this->solid_fwd_.material->GetType() == MaterialType::IsotropicElastic,
                    "which kernels this solid material type has is not known here");
        combine("vp", true, true);
        combine("vs", false, true);
    }
    combine("rho", true, true);
    // 1/Q: the solid's, when it attenuates; zero under water, which does not.
    if (this->solid_fwd_.material->HasAttenuation() && this->config_->GetSensitivityQKernel()) {
        combine("qinv_kappa", false, true);
        combine("qinv_mu", false, true);
    }

    // Pseudo-Hessians, scattered the same way; with the receiver side on,
    // multiplied point by point by its own. No unit conversion for the
    // fluid's ρ: a preconditioner reads only the shape, normalised by its
    // maximum.
    auto combine_hessian_side = [&](const std::string& name, bool fluid_has,
                                    bool solid_has) {
        Vector out(ne * per);
        out = 0.0;
        real_t* o = out.HostReadWrite();
        auto scatter = [&](const std::string& dir, const Array<int>& map) {
            const std::string file = "/hessian_" + name + suffix + ".bp";
            const Vector h = take(dir + file);
            MFEM_VERIFY(h.Size() == map.Size() * per,
                "hessian_" << name << " in " << dir << " has "
                << h.Size() / per << " elements, the submesh " << map.Size());
            const real_t* src = h.HostRead();
            const real_t* rec = nullptr;
            Vector r;
            if (receiver_side) {
                r = take(dir + "/receiver" + file);
                MFEM_VERIFY(r.Size() == h.Size(), "receiver-side hessian_" << name
                            << " in " << dir << " differs in size from the source side's");
                rec = r.HostRead();
            }
            for (int e = 0; e < map.Size(); ++e) {
                for (int q = 0; q < per; ++q) {
                    const int i = e * per + q;
                    o[map[e] * per + q] = rec ? src[i] * rec[i] : src[i];
                }
            }
        };
        if (fluid_has) scatter(fdir, fmap);
        if (solid_has) scatter(sdir, smap);
        save(kernel_dir + "/hessian_" + name + suffix + ".bp", out);
    };
    auto combine_hessian = [&](const std::string& name, bool fluid_has) {
        combine_hessian_side(name, fluid_has, true);
    };
    if (this->config_->GetPseudoHessian() == "none") { return; }  // none was kept
    if (aniso) {
        // The water's vp has no solid counterpart: its own Hessian alone.
        combine_hessian_side("vp", true, false);
        for (const std::string& n : solid_params) {
            if (n != "rho") { combine_hessian_side(n, false, true); }
        }
    } else {
        combine_hessian("vp", true);
        combine_hessian("vs", false);
    }
    combine_hessian("rho", true);
}

template<int Dim>
void CoupledAdjointSimulation<Dim>::WriteSummaryToFile(const std::string& path,
                                                      const TimingInfo& timing)
{
    CoupledSimulationFacade<Dim>::WriteSummaryToFile(path, timing);
    if (this->rank_ != 0) { return; }
    std::ofstream ofs(path, std::ios::app);
    ofs << "\nInversion:\n";
    ofs << "  Mode: " << this->config_->GetSimulationMode() << "\n";
    ofs << "  Misfit: " << std::scientific << std::setprecision(12)
        << run_->misfit << "\n";
    if (!misfit_only_) {
        ofs << "\nCheckpointing:\n";
        ofs << "  Checkpoints: " << num_checkpoints_
            << (this->config_->GetCheckpointsOnHost() ? " (host memory)" : "")
            << "\n";
        const std::int64_t forward = CheckpointForwardSteps(this->nt_, num_checkpoints_);
        ofs << "  Forward recomputations: " << forward << "\n";
        ofs << "  Expected slowdown: " << std::fixed << std::setprecision(2)
            << double(forward) / this->nt_ << "x\n";
    }
}

template class CoupledAdjointSimulation<2>;
template class CoupledAdjointSimulation<3>;

}  // namespace SEM
