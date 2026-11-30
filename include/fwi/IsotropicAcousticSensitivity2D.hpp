// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticSensitivity2D.hpp
 * @brief Sensitivity kernel for 2D isotropic acoustic media
 *
 * Accumulates Vp and ρ sensitivity kernels directly from forward and adjoint wavefields:
 *   K_Vp = -Σ_t 2/(ρ·Vp³) · p̈_fwd · p_adj · dt   (velocity kernel)
 *   K_ρ  = -Σ_t (1/ρ²) · ∇p_fwd · ∇p_adj · dt     (density kernel, from d(1/ρ)/dρ = -1/ρ²;
 *          saved at fixed Vp as K_ρ + (Vp/2ρ)·K_Vp, the pair update_model steps)
 *
 * Pseudo-Hessian (Shin diagonal approximation):
 *   H_Vp = Σ_t 4/(ρ²·Vp⁶) · p̈_fwd² · dt
 *   H_ρ  = Σ_t (1/ρ²) · |∇p_fwd|² · dt
 *
 * Both from the material's ChainToParameters (IsotropicChainRule.hpp).
 *
 * Uses the same forall_2D GPU kernel pattern as IsotropicAcousticKernels2D.
 * Uses the stiffness integrator's SEMGeometry2D and SEMDofOrdering2D when it
 * has them (SharedGeometry, SharedDofs), its own otherwise; does not inherit
 * from the integrator.
 */

#ifndef SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP
#define SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP

#include "fwi/AcousticMemorySensitivity.hpp"
#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/MaterialField.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"

namespace SEM {

using mfem::ParFiniteElementSpace;

class IsotropicAcousticSensitivity2D : public SensitivityKernelBase {
public:
    /// @param fes       Scalar space of the forward run.
    /// @param material  The medium. When it attenuates, the memory path into
    ///                  K_rho is part of the rho kernel.
    /// @param q_kernel  Also accumulate and write kernel_qinv_kappa
    ///                  (`inversion.sensitivity_q_kernel`). Decides the Q
    ///                  output only, never the memory path into K_rho.
    IsotropicAcousticSensitivity2D(ParFiniteElementSpace& fes,
                                    const IsotropicAcousticMaterial& material,
                                    bool q_kernel = true);

    /**
     * @brief Accumulate one time step; with `att`, the memory variables'
     *        path into K_rho as well
     *
     * The fluid's memory relaxes the assembled right-hand side R^n
     * (stiffness and interface; the point sources go in after it) at every
     * node, so the bulk modulus is the complex one. d/dkappa through the mass needs nothing
     * new; every parameter that R depends on has a second path through the
     * memory, which the step's own fields cannot see.
     *
     * The memory enters the force through the identity (not through S^T D as
     * in the elastic case), so the multiplier on the memory constraint obeys
     *
     *     xi_l^n = alpha_l xi_l^{n+1} - lambda^n
     *
     * at each node, and differentiating the discrete Lagrangian collapses onto
     * a single sum
     *
     *     dJ/dm = sum_n [ lambda^n + Xi^n ] . dR^n/dm,
     *     Xi^n = sum_l c_l ( xi_l^n + xi_l^{n+1} )
     *
     * -- the lossless kernels with lambda replaced by lambda + Xi. So this
     * accumulates the Xi half of the rho kernel's flux term, in the same form
     * and with the same sign.
     *
     * The elastic folding does NOT carry over: there the adjoint memory the
     * sweep already holds is (sc/D)(xi + xi'), because the memory couples
     * through S^T D. Here xi has to be carried separately. It is carried here
     * rather than in AdjointSide because lambda is the only thing its
     * recursion needs.
     */
    void Accumulate(const Vector& fwd_p, const Vector& fwd_a,
                    const Vector& adj_p, real_t dt,
                    const AttenuationFields* att = nullptr) override;

    void Save(const std::string& dir, ParMesh& mesh, int source_id) override;
    void Reset() override;
    int Ngll() const override { return ngll_; }

    void SaveHessian(const std::string& dir, ParMesh& mesh, int source_id);
    void ResetHessian();
    void DropHessian() override;

    // GPU kernel (public for CUDA extended lambda): every term of a step in
    // one element pass. `Att` is std::true_type with the memory term, so a
    // run without attenuation compiles to the kernel without it.
    template <int NGLL, class Att>
    void AccumulateKernel(const Vector& fwd_p, const Vector& fwd_a,
                          const Vector& adj_p, real_t dt,
                          const AttenuationFields* att, Att);

private:
    // Geometry and DOF ordering (reused from integrator pattern)
    // The stiffness integrator's geometry for this space when it has one
    // (SharedGeometry); own_geom_ only otherwise.
    SEMGeometry2D own_geom_;
    const SEMGeometry2D* geom_ = nullptr;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering2D own_dofs_;
    const SEMDofOrdering2D* dofs_ = nullptr;

    // The medium, whose chain rule (ChainToParameters) takes the bare sums to
    // its parameters when they are written.
    const IsotropicAcousticMaterial& material_;

    Vector vp_kernel_;    ///< sum of -p_tt p_adj dt; K_Vp after the chain rule
    Vector rho_kernel_;   ///< sum of -grad p . grad p_adj dt (and Xi's)

    Vector vp_hessian_;

    bool hessian_ = true;   ///< false after DropHessian
    Vector rho_hessian_;

    // Memory-term state; see Accumulate. The multipliers' tables need dt,
    // which only arrives with the first accumulation -- hence the lazy build.
    bool has_mem_ = false;   ///< the memory path into K_rho (attenuating material)
    bool q_out_ = false;     ///< and the Q kernel, kernel_qinv_kappa, as well
    int n_units_ = 0;
    real_t f0_ = 0.0;
    Vector qk_;            ///< [ngll^2*ne]
    AcousticMemoryMultipliers mult_;

    // Q kernel: the same S, against r_l sc_l at each point.
    Vector k_qk_;          ///< [ngll^2*ne], the accumulated part of dJ/d(1/Q)
    Vector coeff_qk_;      ///< [ngll^2*ne], the Save-time factor on K_vp

    // FE space for output
    ParFiniteElementSpace* fes_;

    // Dimensions
    int ngll_ = 0;
    int ne_ = 0;
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP
