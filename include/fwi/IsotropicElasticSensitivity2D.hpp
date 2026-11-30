// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticSensitivity2D.hpp
 * @brief Sensitivity kernel for 2D isotropic (plane-strain) elastic media
 *
 * Accumulates Vp, Vs, and ρ sensitivity kernels from a displacement-
 * formulation forward wavefield u = (ux, uy) and its adjoint λ^*.
 *
 * Starting kernels in Lamé parameters (λ, μ, ρ) are classical:
 *   K_λ = -∫ (∇·u)(∇·λ^*) dt
 *   K_μ = -∫ 2 ε(u):ε(λ^*) dt        with ε:ε' = Σ_ij ε_ij·ε'_ij
 *   K_ρ = -∫ ü · λ^* dt              (vector dot)
 *
 * These are converted to (Vp_user, Vs_user, ρ) at Save() time via the
 * standard chain rule.  With viscoelastic attenuation the forward solver
 * internally uses unrelaxed moduli (λ_u, μ_u) = (c_κ κ_user − c_μ μ_user,
 * c_μ μ_user) in 2D (plane-strain κ = λ + μ). Propagating a perturbation
 * of the user-facing (Vp, Vs) through the chain rule gives:
 *   K_Vp = 2 c_κ ρ Vp · K_λu
 *   K_Vs = 2 c_μ ρ Vs · K_μu − 2 (c_κ + c_μ) ρ Vs · K_λu
 *   K_ρ  = K_ρ + (λ_u/ρ) · K_λu + (μ_u/ρ) · K_μu
 * Pure elastic (c_κ = c_μ = 1) reduces to the classical forms
 *   K_Vp = 2 ρ Vp · K_λ,  K_Vs = 2 ρ Vs · (K_μ − 2 K_λ).
 *
 * (the material's ChainToParameters, IsotropicChainRule.hpp).
 *
 * Pseudo-Hessian (Shin diagonal) uses the sum of squared chain-rule
 * coefficients for the velocities, and rho's own path for rho:
 *   H_Vp = (2 c_κ ρ Vp)² · H_λu
 *   H_Vs = (2 c_μ ρ Vs)² · H_μu + (2 (c_κ+c_μ) ρ Vs)² · H_λu
 *   H_ρ  = ∫ |ü_fwd|² dt
 */

#ifndef SEM_ISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP
#define SEM_ISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP

#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/MaterialField.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

namespace SEM {

using mfem::ParFiniteElementSpace;

class IsotropicElasticSensitivity2D : public SensitivityKernelBase {
public:
    /// @param fes      Vector (vdim=2) FE space used by the elastic forward.
    /// @param material The medium: its moduli, unrelaxed corrections and the
    ///                 chain rule to its parameters (ChainToParameters).
    /// @param q_kernel Also accumulate and write the two kernel_qinv_*, when
    ///                 the medium attenuates (`inversion.sensitivity_q_kernel`);
    ///                 never decides the memory term of the moduli kernels.
    IsotropicElasticSensitivity2D(ParFiniteElementSpace& fes,
                                  const IsotropicElasticMaterial& material,
                                  bool q_kernel = true);

    /// Build the Q-derivative tables, for a run that writes the Q kernels.
    void InitQCoefficients();

    /// With `att`, the memory-variable contribution to the moduli kernels
    /// and the Q kernels' memory part too, in the same element pass. See
    /// AttenuationFields.
    void Accumulate(const Vector& fwd_u, const Vector& fwd_a,
                    const Vector& adj_u, real_t dt,
                    const AttenuationFields* att = nullptr) override;

    void Save(const std::string& dir, ParMesh& mesh, int source_id) override;
    void SaveHessian(const std::string& dir, ParMesh& mesh, int source_id) override;
    void Reset() override;
    void ResetHessian() override;
    void DropHessian() override;
    int Ngll() const override { return ngll_; }

    // GPU kernel (public for CUDA extended lambda). `Att` is
    // std::true_type when `att` carries a memory state, so a run without
    // attenuation compiles to the kernel without the memory term.
    template <int NGLL, class Att>
    void AccumulateKernel(const Vector& fwd_u, const Vector& fwd_a,
                          const Vector& adj_u, real_t dt,
                          const AttenuationFields* att, Att);

private:
    // The stiffness integrator's geometry for this space when it has one
    // (SharedGeometry); own_geom_ only otherwise.
    SEMGeometry2D own_geom_;
    const SEMGeometry2D* geom_ = nullptr;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering2D own_dofs_;
    const SEMDofOrdering2D* dofs_ = nullptr;

    // The medium, whose chain rule (ChainToParameters) takes the raw
    // (lambda_u, mu_u, rho) sums to its parameters when they are written.
    const IsotropicElasticMaterial& material_;

    // Accumulated kernels in (λ, μ, ρ) space.
    Vector k_lambda_;
    Vector k_mu_;
    Vector k_rho_;

    // ---- Q kernels, in 1/Q ---------------------------------------------------
    // dJ/d(1/Q) has two parts (Q_KERNEL.md sections 3-5). The memory
    // constraint's part is accumulated per step below; the part carried by the
    // unrelaxed correction is a Save()-time chain rule on k_lambda_/k_mu_,
    // because dU/deps only moves the stored moduli:
    //   dJ/d(1/Qkappa) += k_lambda            · dU_kappa/deps · kappa_user
    //   dJ/d(1/Qmu)    += (k_mu - k_lambda)   · dU_mu/deps    · mu_user
    // That second term is the one the published Q kernels omit.
    bool has_q_ = false;
    Vector k_qkappa_;        // memory-constraint part only until Save()
    Vector k_qmu_;
    Vector coeff_qk_;        // dU_kappa/deps · kappa_user, per GLL point
    Vector coeff_qm_;        // dU_mu/deps    · mu_user
    // r_l = (dsc_l/deps)/sc_l = (dnorm_l/deps)/norm_l, so it needs neither dt
    // nor strain_coeff, with the memory coupling folded in (κ_U for
    // q_ratio_kappa_, 2 μ_U for q_ratio_mu_), per (point, unit); built by
    // InitElasticQTables.
    Vector q_ratio_kappa_;   // [npts * n_units]
    Vector q_ratio_mu_;
    int n_units_ = 0;

    // Accumulated pseudo-Hessian diagonals (forward-only illumination).
    Vector h_lambda_;     // Σ (∇·u_fwd)² dt
    bool hessian_ = true;   ///< false after DropHessian
    Vector h_mu_;         // Σ 2 ε(u_fwd):ε(u_fwd) dt
    Vector h_rho_;        // Σ |ü_fwd|² dt

    ParFiniteElementSpace* fes_;
    int ngll_ = 0;
    int ne_   = 0;
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP
