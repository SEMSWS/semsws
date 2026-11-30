// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticSensitivity3D.hpp
 * @brief Sensitivity kernel for 3D isotropic elastic media.
 *
 * Dim=3 counterpart to IsotropicElasticSensitivity2D. Identical math form,
 * extended to 3 spatial directions and 6 strain components.
 *
 *   K_λ = -∫ (∇·u)(∇·λ*) dt            (∇·u = ∂ux/∂x + ∂uy/∂y + ∂uz/∂z)
 *   K_μ = -∫ 2 ε(u):ε(λ*) dt           (full 3×3 symmetric contraction)
 *   K_ρ = -∫ ü · λ* dt                 (3-component vector dot)
 *
 * Chain rule in Save(), on the UNRELAXED moduli the kernels differentiate
 * (κ = λ + 2μ/3 here, so the Vs row is not the 2D one):
 *   K_Vp = 2 c_κ ρ Vp · K_λu
 *   K_Vs = 2 c_μ ρ Vs · K_μu − ((8/3) c_κ + (4/3) c_μ) ρ Vs · K_λu
 *   K_ρ  = K_ρ + (λ_u/ρ) · K_λu + (μ_u/ρ) · K_μu
 * Pure elastic (c_κ = c_μ = 1) reduces to 2ρVp · K_λ and
 * 2ρVs · (K_μ − 2 K_λ), the classical forms. It is the material's
 * (ChainToParameters, IsotropicChainRule.hpp), the pseudo-Hessian's too.
 */

#ifndef SEM_ISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP
#define SEM_ISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP

#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/MaterialField.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

namespace SEM {

using mfem::ParFiniteElementSpace;

class IsotropicElasticSensitivity3D : public SensitivityKernelBase {
public:
    /// @param material The medium: its moduli, unrelaxed corrections and the
    ///                 chain rule to its parameters (ChainToParameters).
    /// @param q_kernel Also accumulate and write the two kernel_qinv_*, when
    ///                 the medium attenuates (`inversion.sensitivity_q_kernel`);
    ///                 never decides the memory term of the moduli kernels.
    IsotropicElasticSensitivity3D(ParFiniteElementSpace& fes,
                                  const IsotropicElasticMaterial3D& material,
                                  bool q_kernel = true);

    /// Build the Q-derivative tables, for a run that writes the Q kernels.
    void InitQCoefficients();

    /// With `att`, the SLS memory term in K_λ and K_μ and term (3) of the Q
    /// kernels too, in the same element pass. See AttenuationFields for why
    /// the moduli kernels are wrong without it, and the .cpp for the 3D
    /// contraction, which is NOT the 2D one: κ = λ + 2μ/3 changes the
    /// volumetric weight, and d33 = −(d11 + d22) couples the two deviatoric
    /// diagonals.
    void Accumulate(const Vector& fwd_u, const Vector& fwd_a,
                    const Vector& adj_u, real_t dt,
                    const AttenuationFields* att = nullptr) override;

    void Save(const std::string& dir, ParMesh& mesh, int source_id) override;
    void SaveHessian(const std::string& dir, ParMesh& mesh, int source_id) override;
    void Reset() override;
    void ResetHessian() override;
    void DropHessian() override;
    int Ngll() const override { return ngll_; }

    template <int NGLL, class Att>
    void AccumulateKernel(const Vector& fwd_u, const Vector& fwd_a,
                          const Vector& adj_u, real_t dt,
                          const AttenuationFields* att, Att);

private:
    // The stiffness integrator's geometry for this space when it has one
    // (SharedGeometry); own_geom_ only otherwise.
    SEMGeometry3D own_geom_;
    const SEMGeometry3D* geom_ = nullptr;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering3D own_dofs_;
    const SEMDofOrdering3D* dofs_ = nullptr;

    // The medium, whose chain rule (ChainToParameters) takes the raw
    // (lambda_u, mu_u, rho) sums to its parameters when they are written.
    const IsotropicElasticMaterial3D& material_;

    Vector k_lambda_, k_mu_, k_rho_;
    Vector h_lambda_, h_mu_, h_rho_;
    bool hessian_ = true;   ///< false after DropHessian

    // dJ/d(1/Q), terms (1)+(2) of Q_KERNEL.md section 3: the unrelaxed
    // correction moving the stored moduli. A Save-time chain rule on the
    // moduli kernels, with no accumulation of its own.
    //
    // With λ_u = κ_u − (2/3) μ_u in 3D, and k_lambda/k_mu at their
    // FD-verified meaning (dJ/dλ_u at fixed μ_u, dJ/dμ_u at fixed λ_u):
    //   dJ/dκ_u |_μ = k_lambda
    //   dJ/dμ_u |_κ = k_mu − (2/3) k_lambda      <- 2D has −1, not −(2/3)
    // so, since κ_u = U_κ(1/Qκ) κ_user and μ_u = U_μ(1/Qμ) μ_user,
    //   dJ/d(1/Qκ) += k_lambda                · dU_κ/d(1/Q) · κ_user
    //   dJ/d(1/Qμ) += (k_mu − (2/3) k_lambda)  · dU_μ/d(1/Q) · μ_user
    // These two vectors hold the per-point scalars after the kernels.
    //
    Vector coeff_qk_;        ///< dU_κ/d(1/Q) · κ_user
    Vector coeff_qm_;        ///< dU_μ/d(1/Q) · μ_user

    // Term (3), the relaxation weights moving. Accumulated per step in
    // `AccumulateKernel` against the adjoint memory the sweep already
    // carries (Q_KERNEL.md section 5):
    //   (3) = + dt Σ_n Σ_l r_l · < D N_l^n, e(u^n) >,
    //         r_l = (dsc_l/dε)/sc_l = (dnorm_l/dε)/norm_l
    // `q_ratio_*` hold r_l with the memory coupling D folded in, so the
    // accumulation loop never touches the moduli. They are per (point, unit)
    // because r_l differs per relaxation mechanism and cannot be pre-summed.
    //
    // D is where 3D departs from 2D and the departure is not a factor. In 2D
    // D = diag(κ, 2μ, 2μ) acts componentwise on (ekk, d11, d12). In 3D the
    // deviatoric diagonals are coupled by d33 = −(d11 + d22), so the μ-side
    // contraction is
    //   μ [ (2N2+N3) d11(u) + (N2+2N3) d22(u)
    //       + 2(N4 d12(u) + N5 d13(u) + N6 d23(u)) ]
    // and `q_ratio_mu_` folds in μ, not 2μ. See the .cpp.
    Vector q_ratio_kappa_;   ///< r_κ,l · κ_u, per (point, unit)
    Vector q_ratio_mu_;      ///< r_μ,l · μ_u, per (point, unit)
    Vector k_qkappa_, k_qmu_;
    bool has_q_ = false;
    int n_units_ = 0;

    ParFiniteElementSpace* fes_;
    int ngll_ = 0;
    int ne_   = 0;
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP
