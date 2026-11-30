// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CrossCorrelation.hpp
 * @brief Zero-padded linear cross-correlation for the CC-FWI misfit.
 *
 * Owns the padding rule for the whole CC path, so the circular-wrap trap is
 * fixed in exactly one place.
 *
 * How long. Two different correlations are needed, against the same cached
 * spectra:
 *
 *   forward measurement   C[k]   = Σ_n u_A[n] u_B[n+k]      (nt   × nt  )
 *   adjoint kernel        g_A[n] = Σ_k ΔC[k] u_B[n+k]       (n_lag × nt )
 *
 * A cyclic correlation of length N holds lag k and, folded onto it, lags k ± N.
 * Of sequences of length `la` and `lb` the linear one is zero outside
 * -(la - 1) .. lb - 1, so the lags k0 .. k1 that are asked for come out clean
 * when `N >= lb - k0` and `N >= la + k1`; the rest of the axis may alias, it
 * is not read. For a lag window within +-L, both correlations above (the
 * adjoint one read at lag n + lag_start, n in [0, nt)) need `nt + L` and no
 * more: RequiredTransformLength(nt, L), 2*nt - 1 for the whole lag axis.
 * Every lag of a length-n_lag residual against a trace needs up to 3*nt - 2
 * (RequiredTransformLength(nt)), which is what a full-axis caller sizes for.
 * Sizing every transform for the window lets one cached spectrum per signal
 * serve both correlations, and `Correlate()` re-checks the bound per call so an
 * undersized transform can never wrap silently.
 *
 * Signals are zero-padded, never wrapped: `AddSignal()` accepts any length up
 * to `TransformLength()`.
 *
 * The transform is pocketfft by default and FFTW with `SEM_USE_FFTW`, both
 * O(n log n). `CorrelateDirect()` is the O(n²) reference the unit test
 * compares against.
 *
 * Not thread-safe: FFTW's planner is global. One instance per rank, built and
 * used inside a single thread.
 */

#ifndef SEM_CROSS_CORRELATION_HPP
#define SEM_CROSS_CORRELATION_HPP

#include <mfem.hpp>
#include <memory>

namespace SEM {

using mfem::real_t;

class CrossCorrelation {
public:
    /// Size every transform for the worst case of a length-`nt` trace set:
    /// `TransformLength() == RequiredTransformLength(nt)`.
    explicit CrossCorrelation(int nt);

    /// A transform of the length given: RequiredTransformLength(nt, max_lag),
    /// or, in a unit test, one too short, which Correlate() refuses.
    CrossCorrelation(int nt, int transform_length);

    ~CrossCorrelation();

    CrossCorrelation(const CrossCorrelation&) = delete;
    CrossCorrelation& operator=(const CrossCorrelation&) = delete;

    /// Smallest FFT-friendly length that cannot alias any correlation in the
    /// CC path for traces of `nt` samples: NextFastSize(3*nt - 2).
    static int RequiredTransformLength(int nt);

    /// The same when only lags within +-max_lag are asked for, of traces, and
    /// of a lag-axis residual at the lags its adjoint kernel reads (above):
    /// NextFastSize(nt + max_lag).
    static int RequiredTransformLength(int nt, int max_lag);

    /// Smallest integer >= n whose only prime factors are 2, 3, 5, 7.
    static int NextFastSize(int n);

    int NumSamples() const { return nt_; }
    int TransformLength() const { return n_fft_; }
    int NumSignals() const;

    /// Register a signal (zero-padded to TransformLength()) and cache its
    /// spectrum. Returns the handle used by Correlate(). `len` must satisfy
    /// 1 <= len <= TransformLength().
    int AddSignal(const real_t* x, int len);

    /// Put another signal in `handle`'s place, reusing its spectrum's memory:
    /// for a signal correlated once and done with. Same rules as AddSignal.
    void SetSignal(int handle, const real_t* x, int len);

    /// Drop all registered signals. Plans and buffers are retained.
    void Clear();

    /// True when the transform is long enough to correlate these two signals
    /// at lags lag_start .. lag_start + n_lag - 1 without aliasing. Correlate()
    /// enforces the same condition; this is the non-fatal query. Without the
    /// lags: at every one.
    bool CanCorrelate(int ha, int hb, int lag_start, int n_lag) const;
    bool CanCorrelate(int ha, int hb) const;

    /**
     * @brief out[j] = scale * Σ_n a[n] · b[n + lag_start + j],  j = 0 .. n_lag-1
     *
     * `a` is the signal at handle `ha`, `b` the one at `hb`; both are treated
     * as zero outside their registered length. Note the argument order: `b` is
     * the shifted one, so a positive lag means `b` is delayed relative to `a` —
     * matching `C_AB(θ) = ∫ u_A(t) u_B(t+θ) dt` with `ha = A`, `hb = B`.
     *
     * Aborts unless CanCorrelate(ha, hb, lag_start, n_lag); a requested lag outside
     * [-(len_a - 1), len_b - 1] would be identically zero and is rejected as a
     * caller bug rather than silently returned.
     */
    void Correlate(int ha, int hb, int lag_start, int n_lag,
                   real_t scale, real_t* out) const;

    /// Direct O(la·n_lag) evaluation of the same quantity: the reference
    /// implementation.
    static void CorrelateDirect(const real_t* a, int len_a,
                                const real_t* b, int len_b,
                                int lag_start, int n_lag,
                                real_t scale, real_t* out);

private:
    struct Impl;

    int nt_;
    int n_fft_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace SEM

#endif  // SEM_CROSS_CORRELATION_HPP
