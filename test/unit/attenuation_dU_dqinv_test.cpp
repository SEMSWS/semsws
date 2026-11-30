// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file attenuation_dU_dqinv_test.cpp
 * @brief `QFit::d_unrelaxed_correction_d_qinv` against two
 *        independent references.
 *
 * Why this quantity exists at all: SEMSWS holds the *user-facing* modulus fixed
 * (Vp, Vs are the phase velocities at f0) and lets the stored unrelaxed modulus
 * absorb the physical dispersion, `M_U = U(Q)·M_user`. Perturbing Q therefore
 * moves `M_U` as well as the relaxation weights, so
 *
 *     dJ/d(1/Q) = sum_l (dJ/dkappa_l)(dkappa_l/d(1/Q))   <- the published K_Q
 *               + (dJ/dM_U)·M_user·dU/d(1/Q)             <- this term
 *
 * Dropping the second term does not make the kernel approximate; it makes it
 * the gradient of a *different* parameterisation than the one the config
 * exposes and `update_model` perturbs. That is exactly the defect the rho
 * chain rule had.
 *
 * Two references, because one would only prove the code agrees with itself:
 *
 *  (1) A finite difference of `unrelaxed_correction` itself, through the public
 *      entry point. Catches a wrong step size, a sign error, or differentiating
 *      with respect to Q instead of 1/Q.
 *
 *  (2) The closed form. To first order in `eps = 1/Q`,
 *          U(eps) = 1 + eps · sum_k c_k / (1 + (omega0 tau_sigma_k)^2),
 *      with `c_k = lim_{eps->0} kappa_k/eps`, so `dU/d(1/Q) -> that sum` as
 *      Q grows. Checked in the high-Q limit where the O(eps^2) part is
 *      negligible; independently derived, not read off the implementation.
 *
 * The weights are held to the fit they are said to be: the residual of
 * sum_l kappa_l (x - x^2/Q)/(1 + x^2) = 1/Q over the max(3, 2N - 1) frequencies
 * is orthogonal to every column, with the columns built here.
 *
 * The last section covers `with_qinv_derivatives = false`, the switch the
 * forward setup uses to buy the coefficients without the four extra fits the
 * derivatives above cost. Two things have to hold: what the forward reads must
 * come back bit-identical, and nothing may quietly accept the cheap result in
 * place of the full one -- including through the cache, whose key carries the
 * flag precisely so that the first caller at a given Q cannot decide for the
 * next.
 */

#include "material/attenuation/ConstantQFit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace SEM;

namespace {

int g_failures = 0;

void Check(bool ok, const char* what, double got, double want, double tol) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: got %.9g want %.9g (tol %.3g)\n",
                     what, got, want, tol);
        ++g_failures;
    }
}

/// Closed-form limit: sum_k c_k / (1 + (omega0 tau_sigma_k)^2), with c_k the
/// slope of the fitted weight in 1/Q. Recovered at a Q high enough that
/// kappa_k/eps has converged to c_k.
/// The Q the limit is taken at. kappa_k is recovered from
/// tau_epsilon/tau_sigma - 1, and that difference is about 1/Q: taken at a Q
/// so high that 1 + 1/Q is not distinguishable from 1 in the arithmetic, the
/// subtraction returns nothing at all. At 1e8 in single it returned a limit
/// thirty-seven times too small. Ten thousand units in the last place keeps
/// three or four digits of the difference, which puts it at 1e8 in double --
/// where the original value stands -- and at 1e3 in single, where the price is
/// that the limit is only a first-order one to about 1e-3. That price is paid
/// in QLimitError below rather than hidden.
inline double ClosedFormQ() {
    const double from_eps = 1.0 / (1.0e4 * static_cast<double>(
        std::numeric_limits<real_t>::epsilon()));
    return std::min(1.0e8, std::max(1.0e3, from_eps));
}

/// What the limit above costs by being taken at a finite Q rather than at
/// infinity: first order, so O(1/Q).
inline double QLimitError() { return 3.0 / ClosedFormQ(); }

/// The finite-difference step, as a fraction of 1/Q.
///
/// A central difference costs cancellation, which grows as eps_mach/h, and
/// truncation, which grows as h^2; the two meet near eps_mach^(1/3). That is
/// about 1e-5 in double, where 1e-3 was a comfortable choice, and about
/// 5e-3 in single, where 1e-3 would leave only the rounding.
inline double FdStepFraction() {
    const double cube_root_eps = std::cbrt(static_cast<double>(
        std::numeric_limits<real_t>::epsilon()));
    return std::max(1.0e-3, 30.0 * cube_root_eps);
}

/// The same, for the per-mechanism norm factors.
///
/// They need a smaller one. The correction the step above serves is nearly
/// linear in 1/Q and wants the widest step the rounding allows; these are the
/// individual weights of a five-mechanism fit, and at fifteen per cent of 1/Q
/// the second-order part of them is larger than what is being measured.
inline double NormFactorStep() { return 0.1 * FdStepFraction(); }

/// What that step leaves, relative: cancellation and truncation both, measured
/// rather than derived. See the tolerances at each call.
inline double FdTol(double written) {
    // Measured, once the fit itself was moved into double: the worst of the
    // forty checks here reads 2.2e-3 and most sit near 1e-4. Eight parts in a
    // thousand leaves that a factor of four and is still two orders inside
    // what a wrong derivative costs -- the one this found was out by
    // seventeen per cent. Zero in double, where 1e-5 and 1e-4 stand.
    const double e = static_cast<double>(std::numeric_limits<real_t>::epsilon());
    const double floor_ = (e > 1.0e-10) ? 8.0e-3 : 0.0;
    return written > floor_ ? written : floor_;
}

double ClosedFormLimit(int n_sls, real_t f0) {
    const double f_min = 0.1 * f0, f_max = 10.0 * f0;
    const double omega0 = 2.0 * M_PI * std::sqrt(f_min * f_max);
    const real_t q_huge = real_t(ClosedFormQ());
    QFit p = FitConstantQ(n_sls, q_huge, f_min, f_max);

    double sum = 0.0;
    for (int k = 0; k < n_sls; ++k) {
        // kappa_k recovered from tau_epsilon = tau_sigma (1 + N kappa_k)
        const double kappa = (p.tau_epsilon[k] / p.tau_sigma[k] - 1.0) / n_sls;
        const double c_k = kappa * static_cast<double>(q_huge);
        const double wt = omega0 * p.tau_sigma[k];
        sum += c_k / (1.0 + wt * wt);
    }
    return sum;
}

/// How far from orthogonal to its columns the residual of the fit is: the
/// largest |a_l . r| / (|a_l| |1/Q|) there is.
double FitResidual(int n, double Q, double f_min, double f_max) {
    const QFit p = FitConstantQ(n, real_t(Q), real_t(f_min), real_t(f_max), false);
    const int m = std::max(3, 2 * n - 1);
    std::vector<double> residual(m, 1.0);
    std::vector<std::vector<double>> a(n, std::vector<double>(m));
    for (int l = 0; l < n; ++l) {
        for (int k = 0; k < m; ++k) {
            const double f = f_min * std::pow(f_max / f_min, double(k) / (m - 1));
            const double x = 2.0 * M_PI * f * p.tau_sigma[l];
            a[l][k] = (x - x * x / Q) / (1.0 + x * x);
            residual[k] -= a[l][k] * Q * p.beta[l] / n;
        }
    }
    double worst = 0.0;
    for (int l = 0; l < n; ++l) {
        double dot = 0.0, length = 0.0;
        for (int k = 0; k < m; ++k) {
            dot += a[l][k] * residual[k];
            length += a[l][k] * a[l][k];
        }
        worst = std::max(worst, std::fabs(dot) / std::sqrt(length * m));
    }
    return worst;
}

}  // namespace

int main() {
    const real_t f0 = 10.0;
    const real_t f_min = 0.1 * f0, f_max = 10.0 * f0;

    for (int n : {1, 2, 3, 5, 8}) {
        for (double Q : {20.0, 200.0, 1.0e4}) {
            char tag[64];
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g least squares", n, Q);
            const double got = FitResidual(n, Q, f_min, f_max);
            // Rounding alone, of the stored weights: 6e-16 at most in double.
            const double tol = 1.0e2 * std::numeric_limits<real_t>::epsilon();
            Check(got <= tol, tag, got, 0.0, tol);
        }
    }

    for (int n_sls : {2, 3, 5}) {
        const double closed = ClosedFormLimit(n_sls, f0);

        for (real_t Q : {real_t(20), real_t(100), real_t(1000), real_t(10000)}) {
            QFit p =
                FitConstantQ(n_sls, Q, f_min, f_max);

            // (1) finite difference of U through the public entry point
            const double eps = 1.0 / static_cast<double>(Q);
            const double h = FdStepFraction() * eps;
            const double up =
                FitConstantQ(n_sls, real_t(1.0 / (eps + h)),
                                         f_min, f_max).unrelaxed_correction;
            const double um =
                FitConstantQ(n_sls, real_t(1.0 / (eps - h)),
                                         f_min, f_max).unrelaxed_correction;
            const double fd = (up - um) / (2.0 * h);
            const double got = p.d_unrelaxed_correction_d_qinv;

            char tag[128];
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g vs finite difference",
                          n_sls, static_cast<double>(Q));
            Check(std::fabs(got - fd) <= FdTol(1.0e-5) * std::fabs(fd), tag,
                  got, fd, FdTol(1.0e-5));

            // The derivative must be strictly positive: more attenuation means
            // a larger unrelaxed modulus at fixed f0 velocity.
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g positive", n_sls,
                          static_cast<double>(Q));
            Check(got > 0.0, tag, got, 1.0, 0.0);

            // (2) closed form. It is the eps -> 0 limit, so the residual is
            // O(eps) *relative* and the tolerance has to scale with eps rather
            // than be a fixed number, which would either fail at the low-Q end
            // or be vacuous at the high-Q end.
            if (Q >= real_t(1000)) {
                const double tol = 5.0 * eps + QLimitError();
                std::snprintf(tag, sizeof(tag), "N=%d Q=%g vs closed form",
                              n_sls, static_cast<double>(Q));
                Check(std::fabs(got - closed) <= tol * closed, tag, got,
                      closed, tol);
            }

            // U itself must track the derivative: U - 1 ~ eps · dU/deps.
            const double u_minus_1 = p.unrelaxed_correction - 1.0;
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g U-1 consistent", n_sls,
                          static_cast<double>(Q));
            Check(std::fabs(u_minus_1 - eps * got) <= 0.15 * std::fabs(u_minus_1),
                  tag, u_minus_1, eps * got, 0.15);
        }

        // ---- d(norm_factor)/d(1/Q): the coefficient the memory recursion
        // actually carries. Checked against a finite difference of norm_factor
        // rebuilt from scratch, so the closed form in DNormFactorDQinv is
        // verified rather than restated.
        for (real_t Q : {real_t(20), real_t(200), real_t(2000)}) {
            QFit p =
                FitConstantQ(n_sls, Q, f_min, f_max);
            std::vector<real_t> dnf = DNormFactorDQinv(p);

            auto nf_at = [&](double e) {
                QFit q = FitConstantQ(
                    n_sls, real_t(1.0 / e), f_min, f_max);
                double S = 0.0;
                for (int l = 0; l < n_sls; ++l) S += q.tau_epsilon[l] / q.tau_sigma[l];
                std::vector<double> nf(n_sls);
                for (int l = 0; l < n_sls; ++l) {
                    const double b = q.tau_epsilon[l] / q.tau_sigma[l] - 1.0;
                    nf[l] = (b / q.tau_sigma[l]) / S;
                }
                return nf;
            };
            const double eps = 1.0 / static_cast<double>(Q);
            const double h = NormFactorStep() * eps;
            std::vector<double> a = nf_at(eps + h), b = nf_at(eps - h);

            for (int l = 0; l < n_sls; ++l) {
                const double fd = (a[l] - b[l]) / (2.0 * h);
                char tag[128];
                std::snprintf(tag, sizeof(tag),
                              "N=%d Q=%g d(norm_factor[%d])/d(1/Q)", n_sls,
                              static_cast<double>(Q), l);
                Check(std::fabs(dnf[l] - fd) <= FdTol(1.0e-4) * std::fabs(fd),
                      tag, dnf[l], fd, FdTol(1.0e-4));
            }
        }

        std::printf("N=%d: closed-form dU/d(1/Q) limit = %.6f\n", n_sls, closed);
    }

    // ---- with_qinv_derivatives = false: the forward's half of the fit.
    for (int n_sls : {2, 3, 5}) {
        for (real_t Q : {real_t(20), real_t(200), real_t(2000)}) {
            const QFit full =
                FitConstantQ(n_sls, Q, f_min, f_max, true);
            const QFit cheap =
                FitConstantQ(n_sls, Q, f_min, f_max, false);

            char tag[128];
            // Bit-identical, not merely close: the two differ only in whether
            // a later block runs, so anything but equality means the fit
            // itself moved and every forward waveform moves with it.
            bool same = cheap.unrelaxed_correction == full.unrelaxed_correction
                     && cheap.tau_sigma == full.tau_sigma
                     && cheap.tau_epsilon == full.tau_epsilon
                     && cheap.phi == full.phi
                     && cheap.beta == full.beta;
            std::snprintf(tag, sizeof(tag),
                          "N=%d Q=%g forward coefficients bit-identical",
                          n_sls, static_cast<double>(Q));
            Check(same, tag, static_cast<double>(cheap.unrelaxed_correction),
                  static_cast<double>(full.unrelaxed_correction), 0.0);

            // And the derivatives are absent, not zero-by-accident: absent is
            // what the two helpers below are able to refuse.
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g derivatives absent",
                          n_sls, static_cast<double>(Q));
            Check(!cheap.qinv_derivatives
                      && cheap.d_unrelaxed_correction_d_qinv == real_t(0)
                      && cheap.d_tau_epsilon_d_qinv.empty()
                      && cheap.d_norm_factor_d_qinv.empty(),
                  tag, static_cast<double>(cheap.d_unrelaxed_correction_d_qinv),
                  0.0, 0.0);

            // The norm factors are part of the forward (GeneralizedZener reads
            // them), so the cheap fit carries them too, and they are the same
            // numbers the full fit -- and so the Q kernel -- uses.
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g norm factors shared",
                          n_sls, static_cast<double>(Q));
            Check(cheap.norm_factor == full.norm_factor
                      && static_cast<int>(cheap.norm_factor.size()) == n_sls,
                  tag, 0.0, 0.0, 0.0);

            // The full fit is unaffected by the flag existing.
            std::snprintf(tag, sizeof(tag), "N=%d Q=%g full fit still full",
                          n_sls, static_cast<double>(Q));
            Check(full.qinv_derivatives
                      && static_cast<int>(full.norm_factor.size()) == n_sls,
                  tag, static_cast<double>(full.norm_factor.size()),
                  static_cast<double>(n_sls), 0.0);

            // Neither helper may answer from the cheap fit. Both have a
            // fallback path -- one rebuilds norm_factor from the narrowed
            // copies, seventeen per cent out at Q = 200 in single; the other
            // returns zeros for a missing d_tau_epsilon_d_qinv, which is a Q
            // gradient that is absent rather than wrong. A throw is the only
            // answer that cannot be mistaken for a number.
            for (int which = 0; which < 2; ++which) {
                bool threw = false;
                try {
                    if (which == 0) { NormFactors(cheap); }
                    else            { DNormFactorDQinv(cheap); }
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                std::snprintf(tag, sizeof(tag), "N=%d Q=%g %s refuses cheap fit",
                              n_sls, static_cast<double>(Q),
                              which == 0 ? "NormFactors" : "DNormFactorDQinv");
                Check(threw, tag, threw ? 1.0 : 0.0, 1.0, 0.0);
            }
        }
    }

    // ---- the cache must not serve one flag's result to the other caller.
    // Without the flag in the key this is the production failure: a forward
    // setup visits a Q first, stores a result with no derivatives, and the Q
    // kernel at the same Q then builds its gradient out of empty vectors.
    {
        ClearQFitCache();
        const int n_sls = 3;
        const real_t Q = 137.0;
        QFit cheap, full, again;
        FitConstantQCached(cheap, n_sls, Q, f_min, f_max, false);
        FitConstantQCached(full, n_sls, Q, f_min, f_max, true);
        auto stats = QFitCacheStats();

        Check(!cheap.qinv_derivatives && full.qinv_derivatives
                  && full.d_unrelaxed_correction_d_qinv > real_t(0),
              "cache keeps the two fits apart",
              static_cast<double>(full.d_unrelaxed_correction_d_qinv), 1.0, 0.0);
        Check(stats.first == 0 && stats.second == 2,
              "cache counted two misses, not a hit",
              static_cast<double>(stats.first), 0.0, 0.0);

        // Same flag twice is still one fit.
        FitConstantQCached(again, n_sls, Q, f_min, f_max, true);
        stats = QFitCacheStats();
        Check(stats.first == 1 && stats.second == 2,
              "cache still caches within one flag",
              static_cast<double>(stats.first), 1.0, 0.0);
        ClearQFitCache();
    }

    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("attenuation_dU_dqinv_test: all checks passed\n");
    return 0;
}
