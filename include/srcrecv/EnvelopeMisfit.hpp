// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file EnvelopeMisfit.hpp
 * @brief The envelope misfit between two traces (misfit_type "envelope").
 *
 * The envelope of a trace s is E = sqrt(s^2 + H[s]^2 + eps^2), H the Hilbert
 * transform. It keeps a waveform's energy and timing and drops its phase, so
 * it varies on the scale of the source's bandwidth rather than its centre
 * frequency, and J's basin in a time shift is that much wider than L2's
 * (Bozdag et al. 2011, GJI 185:845; Wu et al. 2014, Geophysics 79:WA13):
 *
 *     J = 1/2 sum_c sum_t w_ct (E_s,ct - E_d,ct)^2 dt.
 *
 * With the gradient q of J with respect to E (per sample, without dt),
 * dJ/ds = q s / E + H^T[q H[s] / E], and H^T = -H, so
 *
 *     -dJ/ds / dt = H[q H[s] / E] - q s / E,       q = w (E_s - E_d).
 *
 * H here is the discrete transform of the trace padded with zeros to twice its
 * length: -i sign(f) on the spectrum, zero at DC and Nyquist, then cut back.
 * That operator is exactly antisymmetric, so the gradient is that of the J
 * computed, to rounding; the padding keeps the end of a trace from wrapping
 * onto its start.
 *
 * eps keeps 1/E finite where a trace is silent: 1e-3 of the component's
 * largest observed envelope (of the synthetic's, if the observed is zero). It
 * is the same in J and its gradient, so they stay consistent.
 *
 * `normalize` divides each envelope by its weighted norm over all the
 * channel's components, N^2 = sum_c sum_t w E^2 dt, as normalized_correlation
 * divides the traces:
 *
 *     J = 1/2 sum w (E_s / N_s - E_d / N_d)^2 dt,
 *     q = w (r - Ê <Ê, r>) / N_s,   r = E_s / N_s - E_d / N_d,  Ê = E_s / N_s,
 *
 * <a, b> = sum w a b dt. J then sees no overall amplitude: neither the
 * source's nor a uniform error of Q along the path.
 *
 * The Gauss-Newton term along ds is the misfit of the linearised envelope,
 * dE = (s ds + H[s] H[ds]) / E_s, with the same q and the same chain:
 *
 *     plain:      J = 1/2 sum w dE^2 dt,         q = w dE,
 *     normalize:  dÊ = (dE - Ê <Ê, dE>) / N_s,
 *                 J = 1/2 sum w dÊ^2 dt,         q = w dÊ / N_s.
 *
 * All sums are in double.
 */

#ifndef SEM_ENVELOPE_MISFIT_HPP
#define SEM_ENVELOPE_MISFIT_HPP

#include <vector>

namespace SEM {

/// One channel's components, each n samples: c-th column at [c * n].
struct EnvelopeTraces {
    int ncomp = 1;
    int n = 0;
    double dt = 0.0;
    std::vector<double> d;   ///< observed
    std::vector<double> s;   ///< synthetic (the background, for the linearised form)
    std::vector<double> w;   ///< data weight per sample, >= 0
};

/// out = H[x], x of length n, padded to 2n for the transform.
void Hilbert(const double* x, int n, double* out);

/// The envelope sqrt(x^2 + H[x]^2 + eps^2), length n.
std::vector<double> Envelope(const double* x, int n, double eps);

/**
 * @brief J, and in `density` (resized to ncomp * n) -dJ/ds / dt.
 * @param density null to skip the gradient
 */
double EnvelopeMisfit(const EnvelopeTraces& tr, bool normalize, std::vector<double>* density);

/**
 * @brief The Gauss-Newton term along `ds` (ncomp * n) at tr.s, and in
 *        `density` -dJ_lin/d(ds) / dt.
 */
double EnvelopeLinearized(const EnvelopeTraces& tr, const std::vector<double>& ds,
                          bool normalize, std::vector<double>* density);

}  // namespace SEM

#endif  // SEM_ENVELOPE_MISFIT_HPP
