// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicChainRule.hpp
 * @brief The isotropic media's chain rule from the sensitivity kernels' raw
 *        sums to the parameters a model is written in, (Vp, rho) and
 *        (Vp, Vs, rho) -- the isotropic counterpart of
 *        AnisotropicElasticMaterialT::ChainToParameters.
 *
 * The kernels accumulate the bare sums in the variables the wave equation
 * carries, and the material, which knows its parameterization, takes them to
 * its parameters at Save:
 *
 *   out_p = sum_j (dm_j/dp) k_j               (kernels)
 *   out_p = sum_j (dm_j/dp)^2 h_j             (`hessian`: the diagonal
 *                                              pseudo-Hessian of a velocity)
 *
 * with the same coefficients for both, except rho's pseudo-Hessian: the
 * illumination of rho's own path alone, as each medium states it below. Its
 * kernel's other paths are left out of it because the forward self-contractions
 * are not in one unit -- a strain squared and an acceleration squared lose
 * different factors with the adjoint -- and summing them would make the shape
 * depend on the unit of length. Host arrays in SI, one value a GLL point; out
 * is sized and written here, in ParameterNames order.
 *
 * Acoustic. The sums are s_vp = -sum p_tt p_adj dt and s_rho = -sum grad p .
 * grad p_adj dt, against 1/kappa_U and 1/rho, from the stored (unrelaxed)
 * kappa_U, 1/rho and the unrelaxed correction c (1 for pure acoustic):
 *
 *   K_Vp  = a s_vp,                 a = 2/(c rho Vp^3),  Vp^2 = kappa_U/(c rho)
 *   K_rho = rho^-2 s_rho + b K_Vp,  b = Vp/(2 rho)
 *   H_Vp  = a^2 h_vp,   H_rho = rho^-2 h_rho
 *
 * The 1/rho path gives dJ/drho at fixed kappa [d(1/rho)/drho = -rho^-2];
 * kappa = rho Vp^2 moves with rho at fixed Vp, the variable update_model
 * steps, which adds b K_Vp.
 *
 * Elastic. The sums are dJ/dlambda_U, dJ/dmu_U (at fixed lambda_U) and
 * dJ/drho at fixed moduli. The kernels differentiate the modulus that
 * multiplies the strain in the stress, the stored, unrelaxed one, so the
 * unrelaxed corrections c_kappa, c_mu (1 without attenuation) enter here: with
 * kappa_U = c_kappa kappa_user, mu_U = c_mu mu_user, mu_user = rho Vs^2 and
 *
 *   2D  kappa = lambda + mu,        kappa_user = rho (Vp^2 - Vs^2)
 *   3D  kappa = lambda + (2/3) mu,  kappa_user = rho (Vp^2 - (4/3) Vs^2)
 *
 *   d lambda_U/dVp = v     = 2 rho Vp c_kappa               (mu_U fixed)
 *   d mu_U    /dVs = s_mu  = 2 rho Vs c_mu
 *   d lambda_U/dVs = s_lam = -2 rho Vs (c_kappa + c_mu)                 (2D)
 *                          = -(8/3) c_kappa rho Vs - (4/3) c_mu rho Vs  (3D)
 *   d lambda_U/drho = r_lam = lambda_U/rho,  d mu_U/drho = r_mu = mu_U/rho
 *
 *   K_Vp  = v k_lam,  K_Vs = s_mu k_mu + s_lam k_lam,
 *   K_rho = k_rho + r_lam k_lam + r_mu k_mu
 *   H_Vp  = v^2 h_lam,  H_Vs = s_mu^2 h_mu + s_lam^2 h_lam,  H_rho = h_rho
 *
 * The corrections only bite under attenuation, where finite differences
 * settle them: test_visco_kernel_fd_3d.py's `kappa_only` case read kernel_vp
 * at 1.135846 against c_kappa = 1.129379 without its factor, and the
 * user-facing moduli in r_lam, r_mu would leave the 2D density kernel 4.9%
 * low at Q = 20.
 */

#ifndef SEM_ISOTROPIC_CHAIN_RULE_HPP
#define SEM_ISOTROPIC_CHAIN_RULE_HPP

#include <mfem.hpp>

#include <cmath>
#include <string>
#include <vector>

namespace SEM {

using mfem::real_t;

inline std::vector<std::string> IsotropicAcousticParameterNames() { return {"vp", "rho"}; }
inline std::vector<std::string> IsotropicElasticParameterNames() { return {"vp", "vs", "rho"}; }

/// See the file comment. `corr` may be null (c = 1).
inline void AcousticChainToParameters(int n, const real_t* kappa_u, const real_t* inv_rho,
                                      const real_t* corr, const real_t* s_vp,
                                      const real_t* s_rho, bool hessian,
                                      std::vector<mfem::Vector>& out)
{
    out.assign(2, mfem::Vector());
    for (auto& v : out) { v.SetSize(n); }
    real_t* o_vp = out[0].HostWrite();
    real_t* o_rho = out[1].HostWrite();
    for (int i = 0; i < n; i++) {
        const real_t ir = inv_rho[i];
        const real_t c = corr ? corr[i] : real_t(1);
        const real_t rho = 1.0 / ir;
        const real_t vp2 = (kappa_u[i] / c) * ir;    // Vp_user^2
        const real_t vp = sqrt(vp2);
        const real_t a = 2.0 / (c * (rho * vp2 * vp));
        const real_t inv_rho2 = ir * ir;
        const real_t b = vp / (2.0 * rho);
        if (hessian) {
            o_vp[i] = a * a * s_vp[i];
            o_rho[i] = inv_rho2 * s_rho[i];
        } else {
            o_vp[i] = a * s_vp[i];
            o_rho[i] = inv_rho2 * s_rho[i] + b * o_vp[i];
        }
    }
}

/// See the file comment. `ck`, `cm` may be null (1).
template <int Dim>
void ElasticChainToParameters(int n, const real_t* lam_u, const real_t* mu_u,
                              const real_t* rho, const real_t* ck, const real_t* cm,
                              const real_t* k_lam, const real_t* k_mu, const real_t* k_rho,
                              bool hessian, std::vector<mfem::Vector>& out)
{
    out.assign(3, mfem::Vector());
    for (auto& v : out) { v.SetSize(n); }
    real_t* o_vp = out[0].HostWrite();
    real_t* o_vs = out[1].HostWrite();
    real_t* o_rho = out[2].HostWrite();
    for (int i = 0; i < n; i++) {
        const real_t r = rho[i];
        const real_t c_k = ck ? ck[i] : real_t(1);
        const real_t c_m = cm ? cm[i] : real_t(1);
        // User-facing moduli: kappa = lambda + mu (2D plane strain) or
        // lambda + 2 mu / 3 (3D), kappa_U = c_kappa kappa_user.
        const real_t mu_user = mu_u[i] / c_m;
        real_t lam_user, vs_lam;
        const real_t vs = sqrt(mu_user / r);
        if constexpr (Dim == 2) {
            lam_user = (lam_u[i] + mu_u[i]) / c_k - mu_user;
            vs_lam = -2.0 * r * vs * (c_k + c_m);
        } else {
            lam_user = (lam_u[i] + (2.0 / 3.0) * mu_u[i]) / c_k - (2.0 / 3.0) * mu_user;
            vs_lam = -(8.0 / 3.0) * c_k * r * vs - (4.0 / 3.0) * c_m * r * vs;
        }
        const real_t vp = sqrt((lam_user + 2.0 * mu_user) / r);
        const real_t v = 2.0 * r * vp * c_k;
        const real_t vs_mu = 2.0 * r * vs * c_m;
        const real_t rho_lam = lam_u[i] / r;
        const real_t rho_mu = mu_u[i] / r;
        if (hessian) {
            o_vp[i] = v * v * k_lam[i];
            o_vs[i] = vs_mu * vs_mu * k_mu[i] + vs_lam * vs_lam * k_lam[i];
            o_rho[i] = k_rho[i];
        } else {
            o_vp[i] = v * k_lam[i];
            o_vs[i] = vs_mu * k_mu[i] + vs_lam * k_lam[i];
            o_rho[i] = k_rho[i] + rho_lam * k_lam[i] + rho_mu * k_mu[i];
        }
    }
}

}  // namespace SEM

#endif  // SEM_ISOTROPIC_CHAIN_RULE_HPP
