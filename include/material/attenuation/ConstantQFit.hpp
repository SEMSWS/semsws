// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef SEM_CONSTANT_Q_FIT_HPP
#define SEM_CONSTANT_Q_FIT_HPP

/**
 * @file ConstantQFit.hpp
 * @brief A generalized Zener body whose Q is as constant as it can be over a band
 *
 * With relaxation times tau_l and weights kappa_l, the modulus at omega is
 *
 *     M(omega) / M_R = 1 + sum_l kappa_l i x_l / (1 + i x_l),   x_l = omega tau_l
 *
 * (Emmerich & Korn 1987, Geophysics 52, 1252-1264; their body and this one are
 * the same, Moczo & Kristek 2005, Geophys. Res. Lett. 32, L01306). Asking
 * Im M / Re M = 1/Q is linear in the weights,
 *
 *     sum_l kappa_l (x_l - x_l^2 / Q) / (1 + x_l^2) = 1/Q,
 *
 * and is solved by least squares over the band with the relaxation frequencies
 * given. Blanc et al. 2016 (Geophys. J. Int. 205, 427-439) discuss this fit
 * against ones that move the frequencies too.
 */

#include <mfem.hpp>
#include <string>
#include <utility>
#include <vector>

namespace SEM {

/// The band every Q fit is taken over: a decade either side of the reference
/// frequency f0. One definition, so the forward run, the kernels, the Born run
/// and the exported models fit Q over the same band.
inline double QFitBandMin(double f0) { return 0.1 * f0; }
inline double QFitBandMax(double f0) { return 10.0 * f0; }

using mfem::real_t;

/// The fit at one Q.
struct QFit {
    std::vector<real_t> tau_epsilon;  ///< strain relaxation times, tau_sigma (1 + beta)
    std::vector<real_t> tau_sigma;    ///< stress relaxation times, tau_l above
    std::vector<real_t> phi;          ///< 1 - tau_sigma / tau_epsilon

    /// M_U / Re M(omega0), omega0 the middle of the band: a modulus given at
    /// omega0, times this, is the unrelaxed one.
    real_t unrelaxed_correction = 1.0;

    /// d(unrelaxed_correction) / d(1/Q), needed by the Q sensitivity kernel.
    ///
    /// The user fixes the phase velocity at f0, so the *user-facing* modulus is
    /// held constant and the stored unrelaxed modulus absorbs the dispersion:
    /// `M_U = U(Q) · M_user`. Perturbing Q therefore moves `M_U` as well as the
    /// relaxation weights, and dJ/d(1/Q) has two terms, not one. Omitting this
    /// one leaves the Q gradient in a different parameterisation from the Vp/Vs
    /// gradients — the same defect the rho chain rule had.
    real_t d_unrelaxed_correction_d_qinv = 0.0;

    /// d(tau_epsilon[l]) / d(1/Q). The other half of what the Q kernel needs.
    ///
    /// The memory recursion is
    ///     e_l^{n+1} = alpha_l e_l^n + sc_l (sigma^n + sigma^{n+1})
    /// and of its coefficients only `sc_l` depends on Q. `alpha_l` and the bare
    /// `strain_coeff_l` are built from `tau_sigma` alone, which is fixed by
    /// (N, omega_a, omega_b) and carries no Q at all. So
    ///
    ///     sc_l = strain_coeff_l * norm_factor_l,
    ///     norm_factor_l = (beta_l / tau_sigma_l) / S,
    ///     beta_l = tau_epsilon_l/tau_sigma_l - 1,   S = sum_m tau_epsilon_m/tau_sigma_m
    ///
    /// and every Q derivative in the recursion follows analytically from this
    /// one array -- see `d_norm_factor_d_qinv`.
    std::vector<real_t> d_tau_epsilon_d_qinv;

    /// beta_l = tau_epsilon_l/tau_sigma_l - 1, kept rather than recomputed.
    ///
    /// It is small -- about 1/(N Q) -- and tau_epsilon is 1 + beta times
    /// tau_sigma, so reconstructing it means subtracting one from a number
    /// just above one. In double that costs a few digits and nobody noticed.
    /// In single it costs most of them: at Q = 200 with five mechanisms beta
    /// is 1e-3, stored inside a float whose spacing there is 1.2e-7, so what
    /// comes back is good to about a part in ten thousand -- and the
    /// derivative below then subtracts two nearly equal
    /// terms and turns that into seventeen per cent. Measured against a finite
    /// difference: 78.3 where the answer is 66.6.
    ///
    /// The fit computes it directly, so this carries it across instead.
    std::vector<real_t> beta;

    /// norm_factor_l and its derivative in 1/Q, both formed while the fit's
    /// own numbers are still double.
    ///
    /// The derivative is `(dbeta_l S - beta_l dS) / (S^2 tau_sigma_l)`, and
    /// those two products very nearly cancel: the answer is a small part of
    /// either. Assembling it out of the float copies stored above therefore
    /// magnifies their rounding rather than merely inheriting it -- seventeen
    /// per cent at Q = 200 with five mechanisms, against a finite difference
    /// that agrees with the double build to nine digits. Everything the
    /// expression needs exists in double inside FitConstantQ, so the
    /// cancellation happens there, once, and only the result is narrowed.
    std::vector<real_t> norm_factor;
    std::vector<real_t> d_norm_factor_d_qinv;

    /// Whether the `*_d_qinv` members above were filled.
    ///
    /// The derivatives are read by the Q kernels and cost as much again as the
    /// fit, at every quadrature point of a model whose Q varies; the forward
    /// solver goes without. A fit that was not asked for them carries none,
    /// and NormFactors and DNormFactorDQinv refuse it.
    bool qinv_derivatives = true;
};

/// norm_factor and its derivative in 1/Q, of a fit that carries both; throw
/// std::invalid_argument on one that does not. GeneralizedZener builds the
/// shear factor as 2x the bulk one; every consumer wants the ratio of the
/// two, in which that 2 cancels, so one form serves both channels.
const std::vector<real_t>& NormFactors(const QFit& p);
const std::vector<real_t>& DNormFactorDQinv(const QFit& p);

/**
 * @brief Fit 1/Q over [f_min, f_max] with N relaxation mechanisms
 *
 * N frequencies 1/tau_l and max(3, 2N - 1) frequencies of the fit, each spread
 * over the band logarithmically, ends included. Throws std::invalid_argument
 * on N < 1, Q <= 0 or an empty band.
 *
 * @param derivatives Fill the derivatives in 1/Q as well (QFit::qinv_derivatives)
 */
QFit FitConstantQ(int N, real_t Q, real_t f_min, real_t f_max, bool derivatives = true);

/// The same into `out`, whose vectors are reused, through a cache of bounded
/// size. Q counts as the same within 1e-6: a Q read through 1/Q comes back
/// with its last digits changed. Any coarser -- it was 0.1 -- and J stops
/// responding to a perturbation of Q smaller than that.
void FitConstantQCached(QFit& out, int N, real_t Q, real_t f_min, real_t f_max,
                        bool derivatives = true);

/**
 * @brief The fit at one Q, kept while a loop over points meets the same Q again
 *
 * The FWI kernels prepare their Q coefficients point by point, over every
 * GLL point, and copying the cached fit for each is costly. Models carry Q
 * constant or by layer, so neighbouring points share it: At() recomputes only
 * when Q changes. `derivatives = false`
 * is the forward setup's cheaper fit, for the material and integrator loops.
 */
class QFitMemo {
public:
    QFitMemo(int n_units, real_t f_min, real_t f_max, bool derivatives = true)
        : n_units_(n_units), f_min_(f_min), f_max_(f_max),
          derivatives_(derivatives) {}

    const QFitMemo& At(real_t q) {
        if (!valid_ || q != q_) {
            FitConstantQCached(p, n_units_, q, f_min_, f_max_, derivatives_);
            if (derivatives_) {
                dnorm = DNormFactorDQinv(p);
                norm = NormFactors(p);
            }
            q_ = q;
            valid_ = true;
        }
        return *this;
    }

    QFit p;
    std::vector<real_t> dnorm;   ///< DNormFactorDQinv(p)
    std::vector<real_t> norm;    ///< NormFactors(p)

private:
    int n_units_;
    real_t f_min_, f_max_;
    bool derivatives_;
    real_t q_ = 0;
    bool valid_ = false;
};

void ClearQFitCache();

/// Cache hits and misses since it was last cleared.
std::pair<size_t, size_t> QFitCacheStats();

/// Write 1/Q of the fit against frequency over its band, for the bulk and
/// (Qmu > 0) the shear modulus, tab-separated. Root only.
void WriteQApproximationFile(const std::string& filepath, int N, real_t Qkappa,
                             real_t Qmu, real_t f0);

} // namespace SEM

#endif // SEM_CONSTANT_Q_FIT_HPP
