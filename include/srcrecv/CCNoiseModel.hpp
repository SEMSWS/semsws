// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCNoiseModel.hpp
 * @brief Gaussian likelihood for one cc_pair measurement: a whitened residual
 *        with a low-rank correction for the source jitter.
 *
 * The plain cc_pair misfit `1/2 sum_k w[k] dC[k]^2 dt_lag` treats every lag as
 * an independent datum of the same variance. Neither holds. A correlation of
 * band-limited traces is correlated over about 1/bandwidth in lag, so the sum
 * counts each independent datum tens of times; and the scatter between repeated
 * shots is several times larger where the signal is than away from it. The
 * covariance of the stored (mean) correlation is modelled as
 *
 *     Sigma = Sigma_bg + jitter_var * U U^T
 *
 * `Sigma_bg` is stationary in lag, so it is diagonal in frequency with the
 * power spectrum `P(f)` (`/cc/noise_psd_CC`), and `W = Sigma_bg^{-1/2}` is the
 * filter `g(f) = 1/sqrt(P(f)/dt_lag)` (0 where P = 0: frequencies the file says
 * not to use). `U` is the source jitter: a smooth relative perturbation of the
 * spectrum, `delta(f) = sum_j alpha_j phi_j(f)`, acting on the observed
 * correlation, so each column is IFFT[c phi_j C_obs] for c in {1, i}. The
 * basis `phi_j` is fixed by `@jitter_band` and `@jitter_width` (Gaussian bumps
 * `width` apart, sigma 0.6 width, normalised so sum_j phi_j^2 = 1 in band) and
 * must match the tool that wrote the file.
 *
 * With `z = sqrt(w) W dC` and `V = sqrt(jitter_var) sqrt(w) W U`,
 *
 *     J = 1/2 z^T (I + V V^T)^{-1} z
 *       = 1/2 (z^T z - (V^T z)^T M^{-1} V^T z),   M = I + V^T V   (Woodbury)
 *
 * and `dJ/d(dC) = W^T sqrt(w) (z - V M^{-1} V^T z)`. `W` is symmetric (g is
 * real and even), so `W^T = W`. J is chi^2/2 and carries no dt_lag: whitening
 * made each lag a unit-variance sample already.
 *
 * Everything here depends on observed data only, so it is built once per pair
 * when the rows are read and reused by every misfit and adjoint evaluation.
 * Not thread-safe (scratch buffers, and FFTW's planner is global).
 */

#ifndef SEM_CC_NOISE_MODEL_HPP
#define SEM_CC_NOISE_MODEL_HPP

#include <mfem.hpp>

#include <memory>
#include <vector>

namespace SEM {

using mfem::real_t;

/// The low-rank part of the noise model, from the `@jitter_*` attributes.
struct CCJitter {
    double var = 0.0;      ///< tau^2 / n_rep: variance of a basis coefficient
    double width = 0.0;    ///< [Hz] spacing of the bumps; sigma is 0.6 width
    double band_lo = 0.0;  ///< [Hz]
    double band_hi = 0.0;  ///< [Hz]
};

class CCNoiseModel {
public:
    /// `psd[k]` is P at frequency k*df [C^2 s], linearly interpolated onto the
    /// transform grid and 0 beyond its last entry. `weight` is the pair's
    /// weight_CC row; `cc_obs` its observed row, used only when `jitter` is
    /// given. All rows have `n_lag` entries.
    CCNoiseModel(int n_lag, real_t dt_lag, const std::vector<double>& psd,
                 double df, const std::vector<real_t>& weight,
                 const std::vector<real_t>& cc_obs, const CCJitter* jitter);
    ~CCNoiseModel();

    CCNoiseModel(const CCNoiseModel&) = delete;
    CCNoiseModel& operator=(const CCNoiseModel&) = delete;

    /// J for the residual `dC` [n_lag]; `grad`, when not null, receives
    /// dJ/d(dC) [n_lag].
    double Misfit(const real_t* dC, real_t* grad) const;

    /// y = W x on the stored lag axis (zero-padded transform, first n_lag).
    void Whiten(const real_t* x, real_t* y) const;

    int NumLags() const;
    int TransformLength() const;
    int NumJitterDirections() const;   ///< columns of U; 0 without jitter

    /// The basis on frequencies `f`: row j is phi_j. Shared with the tests so
    /// the definition exists once on this side.
    static std::vector<std::vector<double>> JitterBasis(
        const std::vector<double>& f, const CCJitter& jitter);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace SEM

#endif  // SEM_CC_NOISE_MODEL_HPP
