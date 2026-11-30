// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCNoiseModel.cpp
 * @brief Whitened cc_pair misfit with the low-rank jitter correction.
 *
 * The transforms go through RealFft (pocketfft, or FFTW with SEM_USE_FFTW),
 * which keeps the backend out of this file and its header.
 */

#include "srcrecv/CCNoiseModel.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#include "srcrecv/inversion/RealFft.hpp"

namespace SEM {

namespace {

int NextPow2(int n) {
    int p = 1;
    while (p < n) p *= 2;
    return p;
}

}  // namespace

// ---------------------------------------------------------------------------
// Impl: one real transform of length nfft and its scratch, the gain g(f) on
// that grid, sqrt(w), and the whitened jitter directions with the Cholesky
// factor of M = I + V^T V.
// ---------------------------------------------------------------------------

struct CCNoiseModel::Impl {
    int n_lag = 0;
    int nfft = 0;
    int n_freq = 0;                       // nfft/2 + 1
    std::vector<real_t> gain;             // [n_freq]
    std::vector<real_t> sqrt_w;           // [n_lag]
    int rank = 0;
    std::vector<real_t> V;                // rank rows of n_lag: column j of V
    std::vector<double> L;                // [rank * rank], lower Cholesky of M

    std::unique_ptr<RealFft> fft;

    void Allocate() {
        n_freq = nfft / 2 + 1;
        fft = std::make_unique<RealFft>(nfft);
    }

    std::complex<double> Get(int k) const {
        const std::complex<real_t> c = fft->Spectrum()[k];
        return {static_cast<double>(c.real()), static_cast<double>(c.imag())};
    }
    void Set(int k, std::complex<double> v) {
        fft->Spectrum()[k] = {static_cast<real_t>(v.real()),
                              static_cast<real_t>(v.imag())};
    }

    /// Real() <- x zero-padded, then Spectrum() <- rfft(Real()).
    void Forward(const real_t* x) {
        real_t* r = fft->Real();
        for (int n = 0; n < nfft; ++n) r[n] = n < n_lag ? x[n] : real_t{0};
        fft->Forward();
    }

    /// out[0..n_lag) <- irfft(Spectrum())[0..n_lag), normalised. The imaginary
    /// parts at DC and Nyquist are dropped first, as a real inverse transform
    /// must.
    void Inverse(real_t* out) {
        Set(0, Get(0).real());
        Set(n_freq - 1, Get(n_freq - 1).real());
        fft->Inverse();
        const real_t* r = fft->Real();
        const real_t s = real_t{1} / static_cast<real_t>(nfft);
        for (int n = 0; n < n_lag; ++n) out[n] = r[n] * s;
    }

    void Whiten(const real_t* x, real_t* y) {
        Forward(x);
        for (int k = 0; k < n_freq; ++k) {
            Set(k, Get(k) * static_cast<double>(gain[static_cast<size_t>(k)]));
        }
        Inverse(y);
    }
};

// ---------------------------------------------------------------------------

std::vector<std::vector<double>> CCNoiseModel::JitterBasis(
    const std::vector<double>& f, const CCJitter& jitter) {
    MFEM_VERIFY(jitter.width > 0.0 && jitter.band_lo < jitter.band_hi,
        "CCNoiseModel: jitter needs width > 0 and band_lo < band_hi");
    // Centres band_lo + j*width up to band_hi, computed by multiplication so
    // the count is the same as the writer's arange(lo, hi + 1e-9, width).
    std::vector<double> centres;
    for (int j = 0;; ++j) {
        const double c = jitter.band_lo + j * jitter.width;
        if (!(c < jitter.band_hi + 1e-9)) break;
        centres.push_back(c);
    }
    const double sigma = 0.6 * jitter.width;
    std::vector<std::vector<double>> phi(centres.size(),
                                         std::vector<double>(f.size(), 0.0));
    for (size_t k = 0; k < f.size(); ++k) {
        if (f[k] < jitter.band_lo || f[k] > jitter.band_hi) continue;
        double ss = 0.0;
        for (size_t j = 0; j < centres.size(); ++j) {
            const double u = (f[k] - centres[j]) / sigma;
            phi[j][k] = std::exp(-0.5 * u * u);
            ss += phi[j][k] * phi[j][k];
        }
        const double norm = std::sqrt(ss);
        for (size_t j = 0; j < centres.size(); ++j) phi[j][k] /= norm;
    }
    return phi;
}

CCNoiseModel::CCNoiseModel(int n_lag, real_t dt_lag,
                           const std::vector<double>& psd, double df,
                           const std::vector<real_t>& weight,
                           const std::vector<real_t>& cc_obs,
                           const CCJitter* jitter)
    : impl_(std::make_unique<Impl>()) {
    MFEM_VERIFY(n_lag >= 1, "CCNoiseModel: n_lag must be >= 1, got " << n_lag);
    MFEM_VERIFY(dt_lag > 0, "CCNoiseModel: dt_lag must be positive");
    MFEM_VERIFY(df > 0.0, "CCNoiseModel: df must be positive");
    MFEM_VERIFY(psd.size() >= 2, "CCNoiseModel: the spectrum needs >= 2 entries");
    MFEM_VERIFY(static_cast<int>(weight.size()) == n_lag,
        "CCNoiseModel: weight has " << weight.size() << " entries, expected "
        << n_lag);

    Impl& m = *impl_;
    m.n_lag = n_lag;
    // Linear, not circular: twice the lag axis keeps the filter's two tails
    // from wrapping onto each other. A power of two keeps the transform
    // length a plain function of n_lag, which the writer's prototype shares.
    m.nfft = NextPow2(2 * n_lag);
    m.Allocate();

    // g(f) = 1/sqrt(P(f)/dt_lag): P is in C^2 s, P/dt_lag the per-sample
    // power. Linear interpolation, and 0 past the last entry -- a frequency
    // the file does not describe is a frequency it does not use.
    //
    // Only between two entries that are both in use. 0 is the format's "not
    // used", not a power: interpolating from the last used entry towards it
    // gives a P that falls to 0 across one file bin, and so a gain that grows
    // without bound at whichever transform bins land there -- 560 times the
    // band's on the cc_gradient_fd fixture, where float rounding of dt_lag
    // moved one bin from exactly on the unused entry to just short of it.
    const int np = static_cast<int>(psd.size());
    m.gain.assign(static_cast<size_t>(m.n_freq), real_t{0});
    for (int k = 0; k < m.n_freq; ++k) {
        const double f = k / (m.nfft * static_cast<double>(dt_lag));
        const double pos = f / df;
        const int i = static_cast<int>(std::floor(pos));
        double p = 0.0;
        if (i < np - 1 && psd[static_cast<size_t>(i)] > 0.0
                       && psd[static_cast<size_t>(i + 1)] > 0.0) {
            p = psd[static_cast<size_t>(i)]
              + (pos - i) * (psd[static_cast<size_t>(i + 1)]
                             - psd[static_cast<size_t>(i)]);
        } else if (i <= np - 1 && pos == static_cast<double>(i)) {
            p = psd[static_cast<size_t>(i)];
        }
        if (p > 0.0) {
            m.gain[static_cast<size_t>(k)] = static_cast<real_t>(
                1.0 / std::sqrt(p / static_cast<double>(dt_lag)));
        }
    }

    m.sqrt_w.resize(static_cast<size_t>(n_lag));
    for (int k = 0; k < n_lag; ++k) {
        m.sqrt_w[static_cast<size_t>(k)] = std::sqrt(weight[static_cast<size_t>(k)]);
    }

    if (!jitter) return;
    MFEM_VERIFY(jitter->var >= 0.0, "CCNoiseModel: jitter variance is negative");
    MFEM_VERIFY(static_cast<int>(cc_obs.size()) == n_lag,
        "CCNoiseModel: observed row has " << cc_obs.size()
        << " entries, expected " << n_lag);

    std::vector<double> f(static_cast<size_t>(m.n_freq));
    for (int k = 0; k < m.n_freq; ++k) {
        f[static_cast<size_t>(k)] = k / (m.nfft * static_cast<double>(dt_lag));
    }
    const auto phi = JitterBasis(f, *jitter);

    m.Forward(cc_obs.data());
    std::vector<std::complex<double>> cobs(static_cast<size_t>(m.n_freq));
    for (int k = 0; k < m.n_freq; ++k) cobs[static_cast<size_t>(k)] = m.Get(k);

    m.rank = 2 * static_cast<int>(phi.size());
    m.V.assign(static_cast<size_t>(m.rank) * n_lag, real_t{0});
    std::vector<real_t> u(static_cast<size_t>(n_lag));
    const double amp = std::sqrt(jitter->var);
    int col = 0;
    for (const auto& p : phi) {
        for (const std::complex<double> c : {std::complex<double>(1.0, 0.0),
                                             std::complex<double>(0.0, 1.0)}) {
            // U column: the error a unit coefficient makes in the correlation.
            for (int k = 0; k < m.n_freq; ++k) {
                m.Set(k, c * p[static_cast<size_t>(k)] * cobs[static_cast<size_t>(k)]);
            }
            m.Inverse(u.data());
            real_t* v = &m.V[static_cast<size_t>(col) * n_lag];
            m.Whiten(u.data(), v);
            for (int k = 0; k < n_lag; ++k) {
                v[k] = static_cast<real_t>(amp * static_cast<double>(m.sqrt_w[k] * v[k]));
            }
            ++col;
        }
    }

    // M = I + V^T V, then its Cholesky factor. M is SPD by construction; a
    // failure here is a non-finite input, not a near-singular model.
    const int r = m.rank;
    std::vector<double> M(static_cast<size_t>(r) * r, 0.0);
    for (int a = 0; a < r; ++a) {
        for (int b = 0; b <= a; ++b) {
            double s = (a == b) ? 1.0 : 0.0;
            const real_t* va = &m.V[static_cast<size_t>(a) * n_lag];
            const real_t* vb = &m.V[static_cast<size_t>(b) * n_lag];
            for (int k = 0; k < n_lag; ++k) {
                s += static_cast<double>(va[k]) * static_cast<double>(vb[k]);
            }
            M[static_cast<size_t>(a) * r + b] = s;
            M[static_cast<size_t>(b) * r + a] = s;
        }
    }
    m.L.assign(static_cast<size_t>(r) * r, 0.0);
    for (int a = 0; a < r; ++a) {
        for (int b = 0; b <= a; ++b) {
            double s = M[static_cast<size_t>(a) * r + b];
            for (int k = 0; k < b; ++k) {
                s -= m.L[static_cast<size_t>(a) * r + k] *
                     m.L[static_cast<size_t>(b) * r + k];
            }
            if (a == b) {
                MFEM_VERIFY(s > 0.0 && std::isfinite(s),
                    "CCNoiseModel: I + V^T V is not positive definite");
                m.L[static_cast<size_t>(a) * r + a] = std::sqrt(s);
            } else {
                m.L[static_cast<size_t>(a) * r + b] =
                    s / m.L[static_cast<size_t>(b) * r + b];
            }
        }
    }
}

CCNoiseModel::~CCNoiseModel() = default;

int CCNoiseModel::NumLags() const { return impl_->n_lag; }
int CCNoiseModel::TransformLength() const { return impl_->nfft; }
int CCNoiseModel::NumJitterDirections() const { return impl_->rank; }

void CCNoiseModel::Whiten(const real_t* x, real_t* y) const {
    impl_->Whiten(x, y);
}

double CCNoiseModel::Misfit(const real_t* dC, real_t* grad) const {
    Impl& m = *impl_;
    const int n = m.n_lag;
    const int r = m.rank;
    std::vector<real_t> y(static_cast<size_t>(n));
    m.Whiten(dC, y.data());

    std::vector<double> z(static_cast<size_t>(n));
    double zz = 0.0;
    for (int k = 0; k < n; ++k) {
        z[k] = static_cast<double>(m.sqrt_w[k]) * static_cast<double>(y[k]);
        zz += z[k] * z[k];
    }
    double J = 0.5 * zz;

    if (r > 0) {
        // b = V^T z; c = M^{-1} b by the two triangular solves.
        std::vector<double> b(static_cast<size_t>(r)), c(static_cast<size_t>(r));
        for (int a = 0; a < r; ++a) {
            const real_t* va = &m.V[static_cast<size_t>(a) * n];
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += static_cast<double>(va[k]) * z[k];
            b[a] = s;
        }
        for (int a = 0; a < r; ++a) {
            double s = b[a];
            for (int k = 0; k < a; ++k) s -= m.L[static_cast<size_t>(a) * r + k] * c[k];
            c[a] = s / m.L[static_cast<size_t>(a) * r + a];
        }
        for (int a = r - 1; a >= 0; --a) {
            double s = c[a];
            for (int k = a + 1; k < r; ++k) s -= m.L[static_cast<size_t>(k) * r + a] * c[k];
            c[a] = s / m.L[static_cast<size_t>(a) * r + a];
        }
        double bc = 0.0;
        for (int a = 0; a < r; ++a) bc += b[a] * c[a];
        J -= 0.5 * bc;
        // z <- z - V c, the residual the gradient is built from.
        for (int a = 0; a < r; ++a) {
            const real_t* va = &m.V[static_cast<size_t>(a) * n];
            for (int k = 0; k < n; ++k) z[k] -= c[a] * static_cast<double>(va[k]);
        }
    }

    if (grad) {
        std::vector<real_t> t(static_cast<size_t>(n));
        for (int k = 0; k < n; ++k) {
            t[k] = static_cast<real_t>(static_cast<double>(m.sqrt_w[k]) * z[k]);
        }
        m.Whiten(t.data(), grad);
    }
    return J;
}

}  // namespace SEM
