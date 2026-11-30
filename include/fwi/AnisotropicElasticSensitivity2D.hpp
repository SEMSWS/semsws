// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticSensitivity2D.hpp
 * @brief Sensitivity kernels for the 2D general-stiffness elastic medium
 *
 * The derivatives of the misfit with respect to the six Voigt moduli and
 * the density at fixed moduli, in the definitions SPECFEM2D uses
 * (compute_kernels.f90), with e = e_xx, e_yy and the engineering shear
 * g = du_x/dy + du_y/dx of the forward field, and l the same of the adjoint:
 *
 *   K_c11 = -sum e_xx l_xx dt
 *   K_c13 = -sum (e_xx l_yy + e_yy l_xx) dt
 *   K_c15 = -sum (g l_xx + e_xx l_g) dt
 *   K_c33 = -sum e_yy l_yy dt
 *   K_c35 = -sum (g l_yy + e_yy l_g) dt
 *   K_c55 = -sum g l_g dt
 *   K_rho = -sum u_tt . lambda dt
 *
 * each the term dsigma/dc : eps(adjoint). They are accumulated in the
 * moduli and written in the material's own parameters (its
 * parameterization's chain rule, Parameterization.hpp) as
 * kernel_<name>_srcNNN.bp, the pairing update_model needs with <name>.bp.
 *
 * Pseudo-Hessian: the diagonal moduli take the forward self-contraction,
 * as the isotropic kernels do (e_xx^2, e_yy^2, g^2). For the mixed ones that
 * contraction (2 e_xx e_yy, ...) changes sign, so they take its bound
 * e_xx^2 + e_yy^2 (and g^2 + e_xx^2, g^2 + e_yy^2) instead, which keeps the
 * preconditioner positive. Those are sums of the diagonal ones, so only the
 * three self-contractions are accumulated and the mixed ones formed at Save.
 */

#ifndef SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP
#define SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP

#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"

#include <array>

namespace SEM {

using mfem::ParFiniteElementSpace;

class AnisotropicElasticSensitivity2D : public SensitivityKernelBase {
public:
    /// @param fes       Vector (vdim = 2) space of the forward run.
    /// @param material  The medium: its parameterization decides what the
    ///                  saved kernels are taken with respect to.
    /// @param q_kernel  Also accumulate and write kernel_qinv_kappa and
    ///                  kernel_qinv_mu (`inversion.sensitivity_q_kernel`).
    ///                  Decides the Q output only, never the memory term of
    ///                  the moduli kernels.
    AnisotropicElasticSensitivity2D(ParFiniteElementSpace& fes,
                                    const AnisotropicElasticMaterial& material,
                                    bool q_kernel = true);

    /// With `att`, when the medium attenuates, the memory term and Q's
    /// relaxation weights as well (AnisotropicAttenuationKernel.hpp): the
    /// isotropic solid's accumulation, on the nearest isotropic medium.
    void Accumulate(const Vector& fwd_u, const Vector& fwd_a,
                    const Vector& adj_u, real_t dt,
                    const AttenuationFields* att = nullptr) override;

    void Save(const std::string& dir, ParMesh& mesh, int source_id) override;
    void SaveHessian(const std::string& dir, ParMesh& mesh, int source_id) override;
    void Reset() override;
    void ResetHessian() override;
    void DropHessian() override;
    int Ngll() const override { return ngll_; }

    // GPU kernel (public for CUDA extended lambda)
    template <int NGLL, class Att>
    void AccumulateKernel(const Vector& fwd_u, const Vector& fwd_a,
                          const Vector& adj_u, real_t dt,
                          const AttenuationFields* att, Att);

    static constexpr int kFields = 7;   ///< six moduli, then rho
    /// The pseudo-Hessian keeps the self-contractions e_xx^2, e_yy^2, g^2
    /// and rho's |u_tt|^2; the moduli's seven are formed from them at Save.
    static constexpr int kHessians = 4;

private:
    /// The moduli kernels (and rho's) in SI, taken to the material's
    /// parameters (squared coefficients for the Hessian), and written.
    void SaveAll(const std::array<const Vector*, kFields>& all, bool hessian,
                 const std::string& dir, int source_id);

    const AnisotropicElasticMaterial& material_;
    SEMGeometry2D own_geom_;
    const SEMGeometry2D* geom_ = nullptr;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering2D own_dofs_;
    const SEMDofOrdering2D* dofs_ = nullptr;

    Vector k_[kFields];
    Vector h_[kHessians];
    bool hessian_ = true;

    // Attenuation: memory parts of dJ/dlambda_U, dJ/dmu_U; term (3) of the Q
    // kernels; the Save-time factors and the memory ratios.
    bool has_mem_ = false;   ///< the memory term (attenuating material)
    bool q_out_ = false;     ///< and the Q kernels as well
    int n_units_ = 0;
    Vector k_lmem_, k_mmem_, k_qk_, k_qm_;
    Vector coeff_qk_, coeff_qm_, ratio_k_, ratio_m_;

    ParFiniteElementSpace* fes_;
    int ngll_ = 0;
    int ne_   = 0;
};

}  // namespace SEM

#endif  // SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_2D_HPP
