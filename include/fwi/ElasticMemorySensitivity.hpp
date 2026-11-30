// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElasticMemorySensitivity.hpp
 * @brief The attenuating solid's memory term and Q accumulation at one GLL
 *        point, shared by the isotropic and anisotropic sensitivity kernels.
 *
 * An attenuating anisotropic solid relaxes as its nearest isotropic medium
 * does (ElasticRelaxationKernel.hpp, the forward's counterpart), so both
 * kernels accumulate the same two things against the same memory state:
 *
 *   klm, kmm   dJ/dlambda_U and dJ/dmu_U (at fixed lambda_U) of the memory
 *              term, the forward memory M against the delayed adjoint's
 *              strain (VISCO_KERNEL_NOTES.md 3.3; the 3D algebra is in
 *              IsotropicElasticSensitivity3D.cpp);
 *   kqk, kqm   term (3) of the Q kernels, the adjoint memory N against the
 *              forward strain with the ratios r_l (Q_KERNEL.md section 5).
 *
 * The isotropic kernels add the memory term to their moduli kernels in place
 * (klm, kmm are k_lambda, k_mu); the anisotropic ones keep it apart and
 * distribute it over the moduli at Save (AnisotropicAttenuationKernel.hpp).
 * The Q part is skipped when `nmem` is null.
 *
 * InitElasticQTables builds the setup-time tables both use: the Save-time
 * factors c_q = dU/d(1/Q) M_user and the ratios r_l = (dnorm_l/d(1/Q))/norm_l
 * with the memory coupling folded in (kappa_U; 2 mu_U in 2D, mu_U in 3D,
 * where the factor 2 sits inside the deviatoric contraction instead). The
 * fit band is ApplyAttenuationCorrection's, or the derivatives would be of
 * another fit than the one the forward ran.
 */

#ifndef SEM_ELASTIC_MEMORY_SENSITIVITY_HPP
#define SEM_ELASTIC_MEMORY_SENSITIVITY_HPP

#include "common/GpuMacros.hpp"
#include "material/attenuation/ConstantQFit.hpp"

#include <mfem.hpp>
#include <vector>

namespace SEM {

/// The Q tables at n points from the unrelaxed moduli kappa_U, mu_U, their
/// unrelaxed corrections and the two Q fields (host arrays). Sizes the four
/// vectors (n; n * n_units) and leaves them on the device.
template <int Dim>
void InitElasticQTables(int n, int n_units, real_t f0, const real_t* kappa_u,
                        const real_t* mu_u, const real_t* ck, const real_t* cm,
                        const real_t* qk, const real_t* qm, mfem::Vector& cqk,
                        mfem::Vector& cqm, mfem::Vector& rk, mfem::Vector& rm)
{
    for (mfem::Vector* v : {&cqk, &cqm}) { v->SetSize(n); v->UseDevice(true); }
    for (mfem::Vector* v : {&rk, &rm}) { v->SetSize(n * n_units); v->UseDevice(true); }
    real_t* a = cqk.HostWrite();
    real_t* b = cqm.HostWrite();
    real_t* r1 = rk.HostWrite();
    real_t* r2 = rm.HostWrite();
    QFitMemo fit_k(n_units, QFitBandMin(f0), QFitBandMax(f0));
    QFitMemo fit_m(n_units, QFitBandMin(f0), QFitBandMax(f0));
    const real_t mu_fold = Dim == 2 ? 2.0 : 1.0;
    for (int i = 0; i < n; i++) {
        const QFitMemo& fk = fit_k.At(qk[i]);
        const QFitMemo& fm = fit_m.At(qm[i]);
        a[i] = fk.p.d_unrelaxed_correction_d_qinv * (kappa_u[i] / ck[i]);
        b[i] = fm.p.d_unrelaxed_correction_d_qinv * (mu_u[i] / cm[i]);
        for (int l = 0; l < n_units; l++) {
            r1[i * n_units + l] = (fk.dnorm[l] / fk.norm[l]) * kappa_u[i];
            r2[i * n_units + l] = (fm.dnorm[l] / fm.norm[l]) * mu_fold * mu_u[i];
        }
    }
}

/// 2D: M and N [3, ngll, ngll, ne, n_units] (0 = bulk, 1 = d11, 2 = d12).
struct ElasticMemorySensitivity2D {
    const real_t* mem;    ///< forward memory M
    const real_t* nmem;   ///< adjoint memory N; null without the Q kernels
    const real_t* rk;     ///< [point][unit]
    const real_t* rm;
    real_t* klm;
    real_t* kmm;
    real_t* kqk;
    real_t* kqm;
    int n_units;
    int per_unit;         ///< 3 ngll^2 ne, one unit's stride

    /// At point `loc`, from the delayed adjoint's physical gradient (p) and
    /// the forward's (u), d<c>_d<x> = d<component>/d<direction>.
    SEM_KERNEL_INLINE void Accumulate(int loc, real_t dpx_dx, real_t dpx_dy, real_t dpy_dx,
                                      real_t dpy_dy, real_t dux_dx, real_t dux_dy,
                                      real_t duy_dx, real_t duy_dy, real_t dt) const
    {
        const real_t div_p = dpx_dx + dpy_dy;
        const real_t d11_p = dpx_dx - real_t(0.5) * div_p;
        const real_t d12_p = real_t(0.5) * (dpx_dy + dpy_dx);
        const int m0 = 3 * loc;
        real_t m1s = 0, m2s = 0, m3s = 0;
        for (int u = 0; u < n_units; ++u) {
            m1s += mem[m0 + u * per_unit];
            m2s += mem[m0 + 1 + u * per_unit];
            m3s += mem[m0 + 2 + u * per_unit];
        }
        klm[loc] += m1s * div_p * dt;
        kmm[loc] += (m1s * div_p + real_t(2) * m2s * d11_p + real_t(2) * m3s * d12_p) * dt;
        if (!nmem) { return; }
        const real_t ekk_u = dux_dx + duy_dy;
        const real_t d11_u = dux_dx - real_t(0.5) * ekk_u;
        const real_t d12_u = real_t(0.5) * (dux_dy + duy_dx);
        // r_l differs per unit, so this cannot be pre-summed as M is.
        real_t qk = 0, qm = 0;
        for (int u = 0; u < n_units; ++u) {
            const real_t r_k = rk[loc * n_units + u];
            const real_t r_m = rm[loc * n_units + u];
            qk += r_k * nmem[m0 + u * per_unit] * ekk_u;
            qm += r_m * (nmem[m0 + 1 + u * per_unit] * d11_u
                         + nmem[m0 + 2 + u * per_unit] * d12_u);
        }
        kqk[loc] += qk * dt;
        kqm[loc] += qm * dt;
    }
};

/// 3D: M and N [6, ngll, ngll, ngll, ne, n_units] (bulk, then d11 d22 d12
/// d13 d23). The deviatoric diagonals cross because d33 = -(d11 + d22): a
/// componentwise diag(kappa, 2 mu, ..., 2 mu), the 2D shape, is 29.2% off on
/// random input in the Q term.
struct ElasticMemorySensitivity3D {
    const real_t* mem;
    const real_t* nmem;
    const real_t* rk;
    const real_t* rm;
    real_t* klm;
    real_t* kmm;
    real_t* kqk;
    real_t* kqm;
    int n_units;
    int per_unit;         ///< 6 ngll^3 ne

    /// dp[c][x], du[c][x] = d<component c>/d<direction x>, physical.
    SEM_KERNEL_INLINE void Accumulate(int loc, const real_t (&dp)[3][3],
                                      const real_t (&du)[3][3], real_t dt) const
    {
        const real_t div_p = dp[0][0] + dp[1][1] + dp[2][2];
        const real_t d11_p = dp[0][0] - div_p / real_t(3);
        const real_t d22_p = dp[1][1] - div_p / real_t(3);
        const real_t d12_p = real_t(0.5) * (dp[0][1] + dp[1][0]);
        const real_t d13_p = real_t(0.5) * (dp[0][2] + dp[2][0]);
        const real_t d23_p = real_t(0.5) * (dp[1][2] + dp[2][1]);
        const int m0 = 6 * loc;
        real_t s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
        for (int u = 0; u < n_units; ++u) {
            const real_t* m = mem + m0 + u * per_unit;
            s1 += m[0];
            s2 += m[1];
            s3 += m[2];
            s4 += m[3];
            s5 += m[4];
            s6 += m[5];
        }
        klm[loc] += s1 * div_p * dt;
        kmm[loc] += ((real_t(2) / real_t(3)) * s1 * div_p
                     + (real_t(2) * s2 + s3) * d11_p
                     + (s2 + real_t(2) * s3) * d22_p
                     + real_t(2) * (s4 * d12_p + s5 * d13_p + s6 * d23_p)) * dt;
        if (!nmem) { return; }
        const real_t ekk_u = du[0][0] + du[1][1] + du[2][2];
        const real_t d11_u = du[0][0] - ekk_u / real_t(3);
        const real_t d22_u = du[1][1] - ekk_u / real_t(3);
        const real_t d12_u = real_t(0.5) * (du[0][1] + du[1][0]);
        const real_t d13_u = real_t(0.5) * (du[0][2] + du[2][0]);
        const real_t d23_u = real_t(0.5) * (du[1][2] + du[2][1]);
        real_t qk = 0, qm = 0;
        for (int u = 0; u < n_units; ++u) {
            const real_t r_k = rk[loc * n_units + u];
            const real_t r_m = rm[loc * n_units + u];
            const real_t* n = nmem + m0 + u * per_unit;
            qk += r_k * n[0] * ekk_u;
            qm += r_m * ((real_t(2) * n[1] + n[2]) * d11_u
                         + (n[1] + real_t(2) * n[2]) * d22_u
                         + real_t(2) * (n[3] * d12_u + n[4] * d13_u + n[5] * d23_u));
        }
        kqk[loc] += qk * dt;
        kqm[loc] += qm * dt;
    }
};

}  // namespace SEM

#endif  // SEM_ELASTIC_MEMORY_SENSITIVITY_HPP
