// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticSensitivity3D.hpp
 * @brief Sensitivity kernels for the 3D general-stiffness elastic medium
 *
 * The 3D counterpart of AnisotropicElasticSensitivity2D: with e_I the
 * forward strain and l_I the adjoint one in Voigt order (1 = xx, 2 = yy,
 * 3 = zz, 4 = yz, 5 = xz, 6 = xy, engineering shear),
 *
 *   K_cII = -sum e_I l_I dt
 *   K_cIJ = -sum (e_I l_J + e_J l_I) dt          (I < J)
 *   K_rho = -sum u_tt . lambda dt
 *
 * each dsigma/dc_IJ : eps(adjoint), the derivatives SPECFEM3D accumulates as
 * cijkl_kl (compute_strain_product, with its tensor strains: the factors 2
 * and 4 there are the engineering shear here). Accumulated in the moduli and
 * written in the material's own parameters (Parameterization.hpp) as
 * kernel_<name>_srcNNN.bp.
 *
 * Pseudo-Hessian as in 2D: e_I^2 for a diagonal modulus, e_I^2 + e_J^2 (the
 * bound of the indefinite 2 e_I e_J) for a mixed one, |u_tt|^2 for rho. The
 * mixed ones are sums of the diagonal ones, so only the six e_I^2 and rho's
 * are accumulated (7 arrays, not 22) and the 15 mixed formed at Save.
 *
 * The 22 kernels (and the 7 Hessian sums) are one array each, one after
 * another, so the accumulation is one device pointer and an offset.
 */

#ifndef SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP
#define SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP

#include "fwi/SensitivityKernel.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"

namespace SEM {

using mfem::ParFiniteElementSpace;

class AnisotropicElasticSensitivity3D : public SensitivityKernelBase {
public:
    /// @param fes       Vector (vdim = 3) space of the forward run.
    /// @param material  The medium: its parameterization decides what the
    ///                  saved kernels are taken with respect to.
    /// @param q_kernel  Also accumulate and write kernel_qinv_kappa and
    ///                  kernel_qinv_mu (`inversion.sensitivity_q_kernel`).
    ///                  Decides the Q output only, never the memory term of
    ///                  the moduli kernels.
    AnisotropicElasticSensitivity3D(ParFiniteElementSpace& fes,
                                    const AnisotropicElasticMaterial3D& material,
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

    static constexpr int kFields = 22;   ///< 21 moduli, then rho
    /// The pseudo-Hessian keeps the six self-contractions e_I^2 and rho's
    /// |u_tt|^2; the moduli's 21 are formed from them at Save.
    static constexpr int kHessians = 7;

private:
    void SaveAll(const Vector& all, const std::string& prefix, bool hessian,
                 const std::string& dir, int source_id);

    const AnisotropicElasticMaterial3D& material_;
    SEMGeometry3D own_geom_;
    const SEMGeometry3D* geom_ = nullptr;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering3D own_dofs_;
    const SEMDofOrdering3D* dofs_ = nullptr;

    /// On a globe, each point's rotation local -> xyz (9 per point): the
    /// strains are turned into the local frame before they are multiplied,
    /// so that the kernels are accumulated in the parameters' own frame.
    /// Empty on a box.
    Vector frame_;
    Vector k_;     ///< [kFields][npts]
    Vector h_;     ///< [kHessians][npts], empty after DropHessian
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
    int npts_ = 0;
};

}  // namespace SEM

#endif  // SEM_ANISOTROPIC_ELASTIC_SENSITIVITY_3D_HPP
