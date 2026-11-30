// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicAttenuationKernel.hpp
 * @brief The attenuating anisotropic solid's kernels: memory terms and Q
 *
 * The solid relaxes through its nearest isotropic medium
 * (AnisotropicElasticMaterial), with the isotropic solid's memory variables
 * and their coefficients, so the memory's part of the gradient is the
 * isotropic solid's (Q_KERNEL.md), accumulated against the unrelaxed nearest
 * isotropic kappa_U and mu_U:
 *
 *   klm, kmm      dJ/dlambda_U, dJ/dmu_U (at fixed lambda_U) of the memory
 *                 term -kappa_U sum m_vol I - 2 mu_U sum m_dev, as the
 *                 isotropic sensitivities accumulate them;
 *   kqk, kqm      term (3), the relaxation weights moving.
 *
 * At Save, kappa_U and mu_U being the nearest isotropic medium of C_U --
 * linear functionals a, b of it -- the memory part joins the 21 (or 6) moduli
 * kernels as K_CU += a dJ/dkappa_U + b dJ/dmu_U, and terms (1)+(2) of the Q
 * kernel are the moduli kernels along the unrelaxed shift's directions,
 * v (P_vol, kappa(v) = 1) and w (2 P_dev, mu(w) = 1):
 *
 *   kernel_qinv_kappa = kqk + dU_kappa/d(1/Q) kappa_user (v . K_el + dJ/dkappa_U)
 *   kernel_qinv_mu    = kqm + dU_mu/d(1/Q)    mu_user    (w . K_el + dJ/dmu_U)
 *
 * For an isotropic C these are the isotropic solid's kernels exactly.
 *
 * The memory part belongs to the moduli kernels whenever the medium
 * attenuates; the Q kernels (kqk, kqm and their factors) are formed only when
 * the run asks for them (`inversion.sensitivity_q_kernel`).
 */

#ifndef SEM_ANISOTROPIC_ATTENUATION_KERNEL_HPP
#define SEM_ANISOTROPIC_ATTENUATION_KERNEL_HPP

#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/KelvinForm.hpp"

#include <mfem.hpp>
#include <vector>

namespace SEM {
namespace aniso_q {

/// a_k = dkappa/dc_k and b_k = dmu/dc_k: the nearest isotropic medium is
/// linear in the moduli.
template <int Dim>
void IsotropicFunctionals(double* a, double* b) {
    constexpr int nc = AnisotropicModuliCount(Dim);
    for (int k = 0; k < nc; k++) {
        double e[nc] = {};
        e[k] = 1.0;
        double lam, mu;
        kelvin::NearestIsotropic(e, Dim, lam, mu);
        a[k] = lam + 2.0 * mu / Dim;
        b[k] = mu;
    }
}

/// The memory part as dJ/dkappa_U and dJ/dmu_U at point i. lambda_U =
/// kappa_U - (2/Dim) mu_U: dJ/dkappa_U = dJ/dlambda_U, and at fixed kappa_U,
/// dJ/dmu_U = dJ/dmu_U|lambda - (2/Dim) dJ/dlambda_U.
template <int Dim>
inline void MemoryDerivatives(const real_t* klm, const real_t* kmm, int i, double& dk,
                              double& dm) {
    dk = klm[i];
    dm = kmm[i] - (2.0 / Dim) * klm[i];
}

/// The two Q kernels out, from the elastic moduli kernels kc (SI) before
/// the memory part joins them (AddMemory); see the file comment. One value
/// a point.
template <int Dim>
void QKernels(int n, const std::vector<const real_t*>& kc, const real_t* klm,
              const real_t* kmm, const real_t* kqk, const real_t* kqm, const real_t* cqk,
              const real_t* cqm, real_t* qk_out, real_t* qm_out) {
    constexpr int nc = AnisotropicModuliCount(Dim);
    double v[nc], w[nc];
    kelvin::IsotropicDirections(Dim, v, w);
    for (int i = 0; i < n; i++) {
        double kv = 0.0, kw = 0.0;
        for (int k = 0; k < nc; k++) {
            kv += v[k] * kc[k][i];
            kw += w[k] * kc[k][i];
        }
        double dk, dm;
        MemoryDerivatives<Dim>(klm, kmm, i, dk, dm);
        qk_out[i] = static_cast<real_t>(kqk[i] + cqk[i] * (kv + dk));
        qm_out[i] = static_cast<real_t>(kqm[i] + cqm[i] * (kw + dm));
    }
}

/// The memory part into the moduli kernels kc (SI, modified): present
/// whenever the medium attenuates, whether or not the Q kernels are wanted.
template <int Dim>
void AddMemory(int n, const std::vector<real_t*>& kc, const real_t* klm, const real_t* kmm) {
    constexpr int nc = AnisotropicModuliCount(Dim);
    double a[nc], b[nc];
    IsotropicFunctionals<Dim>(a, b);
    for (int i = 0; i < n; i++) {
        double dk, dm;
        MemoryDerivatives<Dim>(klm, kmm, i, dk, dm);
        for (int k = 0; k < nc; k++) {
            kc[k][i] = static_cast<real_t>(kc[k][i] + a[k] * dk + b[k] * dm);
        }
    }
}

}  // namespace aniso_q
}  // namespace SEM

#endif  // SEM_ANISOTROPIC_ATTENUATION_KERNEL_HPP
