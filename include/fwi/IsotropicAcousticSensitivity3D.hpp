// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticSensitivity3D.hpp
 * @brief Sensitivity kernel for 3D isotropic acoustic media.
 *
 * Dim=3 counterpart to `IsotropicAcousticSensitivity2D`. Same math, same
 * public API; the only differences are the extra gradient component and
 * the 10-entry invJPacked layout (9 invJ entries + detJ).
 *
 *   K_Vp = -Σ_t 2/(ρ·Vp³) · p̈_fwd · p_adj · dt       (mass path)
 *   K_ρ  = -Σ_t (1/ρ²) · ∇p_fwd · ∇p_adj · dt         (stiffness path;
 *          saved at fixed Vp as K_ρ + (Vp/2ρ)·K_Vp, the pair update_model steps)
 *
 * Pseudo-Hessian (Shin diagonal, forward-only):
 *   H_Vp += 4/(ρ²·Vp⁶) · p̈_fwd² · dt
 *   H_ρ  += (1/ρ²) · |∇p_fwd|² · dt
 */

#ifndef SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_3D_HPP
#define SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_3D_HPP

#include "fwi/AcousticMemorySensitivity.hpp"
#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/MaterialField.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"

namespace SEM {

using mfem::ParFiniteElementSpace;

class IsotropicAcousticSensitivity3D : public SensitivityKernelBase {
public:
    /// @param fes       Scalar space of the forward run.
    /// @param material  The medium. When it attenuates, the memory path into
    ///                  K_rho is part of the rho kernel.
    /// @param q_kernel  Also accumulate and write kernel_qinv_kappa
    ///                  (`inversion.sensitivity_q_kernel`). Decides the Q
    ///                  output only, never the memory path into K_rho.
    IsotropicAcousticSensitivity3D(ParFiniteElementSpace& fes,
                                    const IsotropicAcousticMaterial3D& material,
                                    bool q_kernel = true);

    /// With `att`, the memory variables' path into K_rho and the 1/Q kernel
    /// as well. The derivation is IsotropicAcousticSensitivity2D's, unchanged
    /// by the extra axis: xi_l^n = alpha_l xi_l^{n+1} - lambda^n at each
    /// node, the rho kernel with lambda replaced by lambda + Xi, and
    /// dJ/d(1/Q) as a nodal product.
    void Accumulate(const Vector& fwd_p, const Vector& fwd_a,
                    const Vector& adj_p, real_t dt,
                    const AttenuationFields* att = nullptr) override;

    void Save(const std::string& dir, ParMesh& mesh, int source_id) override;
    void SaveHessian(const std::string& dir, ParMesh& mesh, int source_id) override;
    void Reset() override;
    void ResetHessian() override;
    void DropHessian() override;
    int Ngll() const override { return ngll_; }

    // GPU kernel (public for CUDA extended lambda): every term of a step in
    // one element pass; see IsotropicAcousticSensitivity2D.
    template <int NGLL, class Att>
    void AccumulateKernel(const Vector& fwd_p, const Vector& fwd_a,
                          const Vector& adj_p, real_t dt,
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

    // The medium, whose chain rule (ChainToParameters) takes the bare sums to
    // its parameters when they are written.
    const IsotropicAcousticMaterial3D& material_;

    Vector vp_kernel_;    ///< sum of -p_tt p_adj dt; K_Vp after the chain rule
    Vector rho_kernel_;   ///< sum of -grad p . grad p_adj dt (and Xi's)
    Vector vp_hessian_;
    bool hessian_ = true;   ///< false after DropHessian
    Vector rho_hessian_;

    // Memory-term state, as in the 2D kernel; the multipliers' tables are
    // built lazily because they need dt.
    bool has_mem_ = false;   ///< the memory path into K_rho (attenuating material)
    bool q_out_ = false;     ///< and the Q kernel, kernel_qinv_kappa, as well
    int n_units_ = 0;
    real_t f0_ = 0.0;
    Vector qk_;            ///< [ngll^3*ne]
    AcousticMemoryMultipliers mult_;
    Vector k_qk_;          ///< [ngll^3*ne], the accumulated part of dJ/d(1/Q)
    Vector coeff_qk_;      ///< [ngll^3*ne], the Save-time factor on K_vp

    ParFiniteElementSpace* fes_;
    int ngll_ = 0;
    int ne_   = 0;
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_3D_HPP
