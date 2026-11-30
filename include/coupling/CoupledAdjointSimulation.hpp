// SPDX-License-Identifier: GPL-3.0-or-later
// CoupledAdjointSimulation — FWI gradient for a fluid-solid coupled model.
//
// The forward is the φ-u_s formulation the coupled facade already solves
// (Cao et al. 2022, GJI 229, 671-703, eq. 8): displacement potential φ in the
// fluid, displacement u_s in the solid, u_s·n and φ̈ exchanged across Γ_fs.
// The receivers' `PS` channel records the pressure P = -φ̈ (eq. 6).
//
// The adjoint is that of the pressure formulation, eq. 14 (= A12-A13):
//
//   (1/κ) ∂tt μ - ∇·(ρ⁻¹∇μ) = Σ α S^T(S P - d_P)     in Ω_f
//   ρ ∂tt λ = ∇·T + Σ β S^T(S u - d_u)                in Ω_s
//   λ·n = ρ⁻¹∇μ·n,   T·n = ∂tt μ n                    on Γ_fs
//
// which has exactly the structure of the φ-u_s forward. That is the paper's
// "hybrid" route (§2.2): the adjoint runs on the forward's own explicit step,
// and the pressure residual enters as it is -- no double time-derivative, which
// the φ-u_s adjoint (eq. 15) would put into its source.
//
// Kernels. Solid: eq. 20, the elastic kernel unchanged, against λ. Fluid:
// eq. 17, ∂J/∂κ = (μ, κ⁻² ∂tt P) and ∂J/∂ρ = (∇μ, ρ⁻² ∇P). With P = -φ̈ and
// both time derivatives moved onto μ by parts (zero initial and final
// conditions), these are the acoustic kernel's own expressions in φ and φ̈
// contracted with μ̈ -- the adjoint field the pure-acoustic path computes from
// a d²/dt²-filtered pressure source is that same μ̈. So the existing kernels are
// used as they are, the fluid one handed the adjoint acceleration.
//
// Kernels are written on the parent mesh, one file per parameter:
// kernel_vp (fluid and solid), kernel_vs (solid; zero in the fluid) and
// kernel_rho (both), so the tools downstream see one model on one mesh.
// kernel_rho is dJ/dρ at fixed velocities on both sides: the acoustic
// kernel's own ρ (at fixed κ) is converted when the fluid part is written.
//
// Pseudo-Hessians, for preconditioning, go beside them as hessian_vp/vs/rho
// on the parent mesh. `inversion.pseudo_hessian: source` (default) writes the
// diagonal pseudo-Hessian of the forward field -- the source side's
// illumination. `source_receiver` multiplies it, point by point, by the same
// quantity accumulated from the adjoint field -- the receivers'
// illumination -- so a preconditioner also evens out what the receivers put
// into the kernel: the near field of an OBS geophone, a point force under the
// seafloor, and the interface waves the receivers there pick up. Each side's
// own files stay under fluid/ and solid/ (the receiver side's under
// fluid/receiver/ and solid/receiver/).
// A fluid has no vs: the fluid elements' slot in kernel_vs (and in the vs.bp
// the coupled export writes) is a 0 placeholder the fluid side never reads.
// The FWI driver keeps it 0 by working on vs in the solid's attributes only.
//
// 2D and 3D, on a device, scaled or not, with attenuation in the solid; a
// fluid with attenuation is refused (its memory variables are not carried
// through the coupled adjoint).

#ifndef SEM_COUPLING_COUPLED_ADJOINT_SIMULATION_HPP
#define SEM_COUPLING_COUPLED_ADJOINT_SIMULATION_HPP

#include "coupling/CoupledSimulationFacade.hpp"
#include "simulation/AdjointSide.hpp"

#include <memory>
#include <string>

namespace SEM {

/// 2D and 3D, on the CPU.
template<int Dim>
class CoupledAdjointSimulation : public CoupledSimulationFacade<Dim> {
public:
    explicit CoupledAdjointSimulation(MPI_Comm comm)
        : CoupledSimulationFacade<Dim>(comm) {}

    /// `mode: inversion` (misfit and kernels) or `mode: misfit_only`.
    void RunInversion();

    double TotalMisfit() const { return run_ ? run_->misfit : 0.0; }

    /// The coupled summary (geometry, sources, receivers, timing) plus what
    /// the inversion did: mode, misfit, checkpoints. MPI collective, as
    /// the facade's; the inversion part is appended by rank 0.
    void WriteSummaryToFile(const std::string& path, const TimingInfo& timing);

private:
    void ForwardStep(int step, bool record);
    void RestoreCheckpoint(int slot);
    void BeginAdjoint();
    void AdjointStep();
    void AdjointLevel(bool contract);
    void SaveKernels(const std::string& kernel_dir, int shot_id);
    PointSourceCollection& ForwardSources(bool fluid);

    // This shot's run and its two sides. The adjoint state: μ in the fluid,
    // λ in the solid.
    std::unique_ptr<AdjointRun> run_;
    AdjointSide fluid_{DomainType::Fluid, "fluid"};
    AdjointSide solid_{DomainType::Solid, "solid"};

    // `pseudo_hessian: source_receiver`: the same accumulators fed the adjoint
    // field in place of the forward one; only their pseudo-Hessian is used.
    std::unique_ptr<SensitivityKernelBase> fluid_receiver_light_;
    std::unique_ptr<SensitivityKernelBase> solid_receiver_light_;
    std::unique_ptr<PointSourceCollection> no_fluid_sources_;
    std::unique_ptr<PointSourceCollection> no_solid_sources_;

    int  num_checkpoints_ = 0;
    int  current_forward_step_ = 0;
    int  adjoint_step_ = 0;
    int  adjoint_level_ = 0;   // the adjoint source's index, one ahead of the step
    bool misfit_only_ = false;
    /// simulation.mode: gn_hvp -- the residual is -J v (data zeroed, the
    /// scattered state's recording as the synthetic), so the kernel the
    /// sweep accumulates is J^T W J v.
    bool gn_hvp_ = false;
    bool linearized_ = false;   ///< simulation.mode: linearized_residual
};

}  // namespace SEM

#endif  // SEM_COUPLING_COUPLED_ADJOINT_SIMULATION_HPP
