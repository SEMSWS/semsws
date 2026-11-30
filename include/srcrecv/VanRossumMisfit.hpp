// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file VanRossumMisfit.hpp
 * @brief The van Rossum distance between two traces (misfit_type "vanrossum").
 *
 * The traces are smoothed by a causal exponential kernel of time constant tau
 * before they are compared in L2 (van Rossum 2001, Neural Comput. 13:751):
 *
 *     x   = (sqrt(w) s - sqrt(w) d) / |d|,       |d|^2 = sum_t w_t d_t^2 dt,
 *     y_n = (1 - a) x_n + a y_{n-1},              a = exp(-dt / tau),
 *     J   = 1/2 sum_n y_n^2 dt.
 *
 * With `polarity_split` (the default) the positive and negative parts of each
 * trace are smoothed and compared separately,
 *
 *     x+ = (max(sqrt(w) s, 0) - max(sqrt(w) d, 0)) / |d|,
 *     x- = (max(-sqrt(w) s, 0) - max(-sqrt(w) d, 0)) / |d|,
 *     J  = 1/2 sum_n (y+_n^2 + y-_n^2) dt,
 *
 * so a peak and a trough never cancel inside the smoothing: the misfit keeps
 * the waveform's polarity while the kernel turns a time shift of up to about
 * tau into a smooth, monotone growth of J rather than the half-period basin of
 * L2. Without the split it is L2 of the smoothed difference, which loses that
 * once tau spans a period. The weight w (window, data covariance, end taper)
 * enters as an L2 weight: as tau -> 0, J -> 1/2 sum w (s - d)^2 dt / |d|^2
 * (for each polarity part), and the normalisation by the observed energy
 * makes traces of different amplitude count alike.
 *
 * Gradient: the transpose of the filter is the same recursion run backwards,
 * z_n = (1 - a) g_n + a z_{n+1} with g = y dt, and
 *
 *     dJ/ds_n = sqrt(w_n) / |d| (z_n)                             (no split)
 *     dJ/ds_n = sqrt(w_n) / |d| (z+_n [s_n > 0] - z-_n [s_n < 0]) (split)
 *
 * (the split is not differentiable where s_n = 0, a set of measure zero). A
 * trace with no weighted observed energy contributes J = 0 and no gradient.
 *
 * Self normalisation (`inversion.vanrossum_normalization: self`): the
 * synthetic is divided by its own weighted norm as the observed is by its,
 *
 *     x = sqrt(w) s / |s| - sqrt(w) d / |d|,      |s|^2 = sum_t w_t s_t^2 dt,
 *
 * so J no longer sees the synthetic's amplitude -- J(c s) = J(s) for any
 * c > 0 -- and compares the shape and timing of each polarity only. It is
 * the observed-normalised J at u = c s with c = |d| / |s|, so with g the
 * gradient of that J at u, the chain rule through c gives
 *
 *     dJ/ds_n = c (g_n - w_n s_n dt (g . s) / |s|^2),
 *
 * the projection that normalized_correlation also applies. An amplitude term
 * can be added back in a controlled amount, `vanrossum_amplitude_weight`
 * lambda >= 0:
 *
 *     J += lambda (ln(|s| / |d|))^2,
 *     dJ/ds_n += 2 lambda ln(|s| / |d|) w_n s_n dt / |s|^2.
 *
 * Per window (`vanrossum_normalize_unit: window`): each window -- a run of
 * samples with a positive weight, such as a P and an S window that do not
 * overlap -- is its own unit, from its first sample to the first of the next
 * window, with its own norms, its own smoother start and, with
 * self-normalisation, its own amplitude term; J is their sum. A weak window
 * then counts as much as a strong one in the same trace, as traces of
 * different amplitude already do. With the observed normalisation both
 * traces are divided by the observed window's norm.
 *
 * The norm is the whole unit's, taken once: the two polarity parts
 * are not normalised separately, which would blow up the smaller one and
 * lose the ratio between them. Neither division can blow a near-zero trace
 * up: the synthetic's norm is floored at 1e-3 of the observed's (|s| ->
 * max(|s|, 1e-3 |d|), so the gradient's 1/|s| is bounded and J continuous),
 * and a unit whose weighted observed energy is below `min_unit_energy` is
 * left out altogether (J 0, no forcing; counted in `skipped_units`). The
 * caller sets that floor from `inversion.energy_floor_rel` times the shot's
 * largest component energy, the floor whole components are already held to.
 */

#ifndef SEM_VAN_ROSSUM_MISFIT_HPP
#define SEM_VAN_ROSSUM_MISFIT_HPP

#include <mfem.hpp>

namespace SEM {

using mfem::real_t;

/**
 * @brief van Rossum misfit of one component trace, and optionally its gradient.
 *
 * @param d     observed samples, length n
 * @param s     synthetic samples, length n
 * @param w     data weight per sample (>= 0), length n
 * @param n     number of samples
 * @param dt    sample interval (s)
 * @param tau   kernel time constant (s), > 0
 * @param polarity_split  compare the positive and negative parts separately
 * @param grad  if not null, receives dJ/ds (length n)
 * @param self_normalize   divide the synthetic by its own weighted norm
 *                         (amplitude-blind); false: by the observed norm only
 * @param amplitude_weight lambda of the ln(|s|/|d|)^2 term, used with
 *                         self_normalize (>= 0)
 * @param per_window       normalise each window (run of positive weight)
 *                         on its own instead of the whole trace
 * @param min_unit_energy  weighted observed energy below which a unit is left
 *                         out (0: only units with none)
 * @param skipped_units    if not null, incremented per unit left out
 * @return J (accumulated in double)
 */
double VanRossumMisfit(const real_t* d, const real_t* s, const real_t* w, int n,
                       real_t dt, real_t tau, bool polarity_split, real_t* grad,
                       bool self_normalize = false, real_t amplitude_weight = 0,
                       bool per_window = false, double min_unit_energy = 0.0,
                       int* skipped_units = nullptr);

/**
 * @brief Gauss-Newton term of VanRossumMisfit at s along ds.
 *
 * J is 1/2 |r(s)|^2 (with dt) for a residual r that is the smoothed polarity
 * parts and, with self-normalisation, the amplitude term sqrt(2 lambda) lr.
 * With R = dr/ds at s (the polarity masks taken from s), this returns
 * 1/2 |R ds|^2 and, in `hds`, R^T R ds -- the data-space Gauss-Newton
 * product, positive semi-definite, and the whole Hessian where r = 0. Units,
 * floors and options as VanRossumMisfit.
 */
double VanRossumGaussNewton(const real_t* d, const real_t* s, const real_t* ds,
                            const real_t* w, int n, real_t dt, real_t tau,
                            bool polarity_split, real_t* hds,
                            bool self_normalize = false, real_t amplitude_weight = 0,
                            bool per_window = false, double min_unit_energy = 0.0);

}  // namespace SEM

#endif  // SEM_VAN_ROSSUM_MISFIT_HPP
