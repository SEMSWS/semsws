// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CrossCorrelation.cpp
 * @brief Zero-padded linear cross-correlation through RealFft.
 *
 * The FFT backend (pocketfft, or FFTW with SEM_USE_FFTW) is private to
 * RealFft.cpp, so neither reaches include/srcrecv/CrossCorrelation.hpp.
 */

#include "srcrecv/CrossCorrelation.hpp"
#include "srcrecv/inversion/RealFft.hpp"

#include <algorithm>
#include <complex>
#include <vector>

namespace SEM {

// ---------------------------------------------------------------------------
// Impl: one cached half-spectrum per registered signal, and the transform
// whose buffers serve as scratch.
// ---------------------------------------------------------------------------

struct CrossCorrelation::Impl {
    explicit Impl(int n_fft) : fft(n_fft) {}

    RealFft fft;
    std::vector<int> lengths;                               // per signal
    std::vector<std::vector<std::complex<real_t>>> spectra;  // [NumFreq()] each
};

// ---------------------------------------------------------------------------
// Static helpers
// ---------------------------------------------------------------------------

int CrossCorrelation::NextFastSize(int n) {
    if (n <= 1) return 1;
    // Smallest 7-smooth integer >= n. The candidate space is tiny, so a plain
    // scan upward is fine and keeps the rule obvious.
    for (int candidate = n;; ++candidate) {
        int m = candidate;
        for (int p : {2, 3, 5, 7}) {
            while (m % p == 0) m /= p;
        }
        if (m == 1) return candidate;
    }
}

int CrossCorrelation::RequiredTransformLength(int nt) {
    MFEM_VERIFY(nt >= 1, "CrossCorrelation: nt must be >= 1, got " << nt);
    // Worst case in the CC path: ΔC (up to 2*nt-1 lags) against a trace (nt).
    return NextFastSize(3 * nt - 2);
}

int CrossCorrelation::RequiredTransformLength(int nt, int max_lag) {
    MFEM_VERIFY(nt >= 1 && max_lag >= 0 && max_lag < nt,
        "CrossCorrelation: nt " << nt << " and lags to " << max_lag);
    return NextFastSize(nt + max_lag);
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

CrossCorrelation::CrossCorrelation(int nt)
    : CrossCorrelation(nt, RequiredTransformLength(nt)) {}

CrossCorrelation::CrossCorrelation(int nt, int transform_length)
    : nt_(nt), n_fft_(transform_length) {
    MFEM_VERIFY(nt_ >= 1,
        "CrossCorrelation: nt must be >= 1, got " << nt_);
    MFEM_VERIFY(n_fft_ >= 1,
        "CrossCorrelation: transform_length must be >= 1, got " << n_fft_);
    impl_ = std::make_unique<Impl>(n_fft_);
}

CrossCorrelation::~CrossCorrelation() = default;

// ---------------------------------------------------------------------------
// Signal registration
// ---------------------------------------------------------------------------

int CrossCorrelation::NumSignals() const {
    return static_cast<int>(impl_->lengths.size());
}

void CrossCorrelation::Clear() {
    impl_->lengths.clear();
    impl_->spectra.clear();
}

int CrossCorrelation::AddSignal(const real_t* x, int len) {
    const int handle = NumSignals();
    impl_->lengths.push_back(0);
    impl_->spectra.emplace_back();
    SetSignal(handle, x, len);
    return handle;
}

void CrossCorrelation::SetSignal(int handle, const real_t* x, int len) {
    MFEM_VERIFY(handle >= 0 && handle < NumSignals(),
        "CrossCorrelation::SetSignal: handle " << handle << " of " << NumSignals());
    MFEM_VERIFY(x != nullptr, "CrossCorrelation::SetSignal: null pointer");
    MFEM_VERIFY(len >= 1 && len <= n_fft_,
        "CrossCorrelation::SetSignal: len=" << len
        << " outside [1, " << n_fft_ << "]");
    impl_->lengths[handle] = len;

    // Zero-pad into the transform's input, then cache the half-spectrum.
    real_t* r = impl_->fft.Real();
    std::copy(x, x + len, r);
    std::fill(r + len, r + n_fft_, real_t{0.0});
    impl_->fft.Forward();
    const std::complex<real_t>* f = impl_->fft.Spectrum();
    impl_->spectra[handle].assign(f, f + impl_->fft.NumFreq());
}

// ---------------------------------------------------------------------------
// Correlation
// ---------------------------------------------------------------------------

bool CrossCorrelation::CanCorrelate(int ha, int hb, int lag_start, int n_lag) const {
    const int n = NumSignals();
    if (ha < 0 || ha >= n || hb < 0 || hb >= n) return false;
    // Lag k is folded onto k - N and k + N, which have to be outside the
    // support [-(len_a - 1), len_b - 1].
    const int len_a = impl_->lengths[ha], len_b = impl_->lengths[hb];
    return lag_start + n_fft_ >= len_b && lag_start + n_lag - 1 + len_a <= n_fft_;
}

bool CrossCorrelation::CanCorrelate(int ha, int hb) const {
    const int n = NumSignals();
    if (ha < 0 || ha >= n || hb < 0 || hb >= n) return false;
    const int len_a = impl_->lengths[ha], len_b = impl_->lengths[hb];
    return CanCorrelate(ha, hb, -(len_a - 1), len_a + len_b - 1);
}

void CrossCorrelation::Correlate(int ha, int hb, int lag_start, int n_lag,
                                 real_t scale, real_t* out) const {
    const int n = NumSignals();
    MFEM_VERIFY(ha >= 0 && ha < n && hb >= 0 && hb < n,
        "CrossCorrelation::Correlate: handle out of range (ha=" << ha
        << ", hb=" << hb << ", registered=" << n << ")");
    MFEM_VERIFY(n_lag >= 1,
        "CrossCorrelation::Correlate: n_lag must be >= 1, got " << n_lag);
    MFEM_VERIFY(out != nullptr, "CrossCorrelation::Correlate: null output");

    const int len_a = impl_->lengths[ha];
    const int len_b = impl_->lengths[hb];

    // The padding rule, enforced rather than merely documented: without this
    // an undersized transform folds the tails back in and returns a
    // plausible-looking, silently wrong result.
    MFEM_VERIFY(CanCorrelate(ha, hb, lag_start, n_lag),
        "CrossCorrelation::Correlate: transform length " << n_fft_
        << " is too short to correlate signals of length " << len_a
        << " and " << len_b << " at lags " << lag_start << ".."
        << lag_start + n_lag - 1 << " without circular wrap (need >= "
        << std::max(len_b - lag_start, len_a + lag_start + n_lag - 1)
        << "). Size it with RequiredTransformLength.");

    // Lags outside this range are identically zero; asking for them is a
    // caller bug, not something to paper over with zeros.
    MFEM_VERIFY(lag_start >= -(len_a - 1) && lag_start + n_lag - 1 <= len_b - 1,
        "CrossCorrelation::Correlate: lag range [" << lag_start << ", "
        << lag_start + n_lag - 1 << "] outside the support [" << -(len_a - 1)
        << ", " << len_b - 1 << "] of this signal pair");

    // Cyclic correlation r = IFFT(conj(A) * B) is the linear one at these
    // lags, unaliased, because of the length check above. The inverse is unnormalised, so the
    // 1/n_fft factor is folded into `scale`.
    const std::complex<real_t>* A = impl_->spectra[ha].data();
    const std::complex<real_t>* B = impl_->spectra[hb].data();
    std::complex<real_t>* F = impl_->fft.Spectrum();

    for (int i = 0; i < impl_->fft.NumFreq(); ++i) {
        // conj(A) * B
        F[i] = {A[i].real() * B[i].real() + A[i].imag() * B[i].imag(),
                A[i].real() * B[i].imag() - A[i].imag() * B[i].real()};
    }
    impl_->fft.Inverse();

    const real_t* r = impl_->fft.Real();
    const real_t norm = scale / static_cast<real_t>(n_fft_);
    for (int j = 0; j < n_lag; ++j) {
        const int k = lag_start + j;
        const int idx = (k >= 0) ? k : k + n_fft_;
        out[j] = norm * r[idx];
    }
}

void CrossCorrelation::CorrelateDirect(const real_t* a, int len_a,
                                       const real_t* b, int len_b,
                                       int lag_start, int n_lag,
                                       real_t scale, real_t* out) {
    MFEM_VERIFY(a && b && out,
        "CrossCorrelation::CorrelateDirect: null pointer");
    MFEM_VERIFY(len_a >= 1 && len_b >= 1 && n_lag >= 1,
        "CrossCorrelation::CorrelateDirect: non-positive length");

    for (int j = 0; j < n_lag; ++j) {
        const int k = lag_start + j;
        // 0 <= n < len_a and 0 <= n + k < len_b
        const int n_lo = std::max(0, -k);
        const int n_hi = std::min(len_a, len_b - k);
        real_t sum = 0.0;
        for (int nn = n_lo; nn < n_hi; ++nn) {
            sum += a[nn] * b[nn + k];
        }
        out[j] = scale * sum;
    }
}

}  // namespace SEM
