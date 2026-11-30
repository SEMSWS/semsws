// SPDX-License-Identifier: GPL-3.0-or-later
// cc_noise_model_test — CCNoiseModel against an independent dense reference.
//
// The reference shares nothing with the implementation: the transforms are
// direct sums rather than FFTs, the basis is rebuilt from its definition here,
// and the low-rank inverse is a dense solve of (I + V V^T) rather than the
// Woodbury identity. Agreement therefore checks the padding, the
// interpolation of the spectrum, the real-transform conventions at DC and
// Nyquist, the basis and the identity all at once.

#include "srcrecv/CCNoiseModel.hpp"

#include <cmath>
#include <complex>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

const int kNLag = 47;
const double kDtLag = 1e-3;
const int kNfft = 128;              // next power of two >= 2 * kNLag
const double kPi = 3.14159265358979323846;

// Background spectrum on a grid that does not line up with the transform's,
// zero below 60 Hz and above 400 Hz: both edges are then interpolated, and
// the frequencies past the last entry must come out unused.
const double kDf = 7.0;
const int kNFreq = 64;              // 0 .. 441 Hz, short of Nyquist (500 Hz)

std::vector<double> Psd() {
    std::vector<double> p(kNFreq, 0.0);
    for (int k = 0; k < kNFreq; ++k) {
        const double f = k * kDf;
        if (f >= 60.0 && f <= 400.0) {
            p[k] = 2e-9 * (1.0 + 0.6 * std::sin(f / 45.0));
        }
    }
    return p;
}

std::vector<real_t> Row(double a, double b, double c) {
    std::vector<real_t> v(kNLag);
    for (int k = 0; k < kNLag; ++k) {
        v[k] = static_cast<real_t>(a * std::sin(b * k + c) * std::exp(-0.03 * k)
                                   + 0.3 * a * std::cos(0.7 * b * k));
    }
    return v;
}

std::vector<real_t> Weight() {
    std::vector<real_t> w(kNLag);
    for (int k = 0; k < kNLag; ++k) {
        w[k] = static_cast<real_t>(0.3 + 0.7 * std::abs(std::sin(0.17 * k)));
    }
    return w;
}

// ---- reference transforms: numpy rfft / irfft conventions, by direct sums --
std::vector<std::complex<double>> Rfft(const std::vector<double>& x) {
    std::vector<std::complex<double>> X(kNfft / 2 + 1);
    for (int k = 0; k <= kNfft / 2; ++k) {
        std::complex<double> s = 0.0;
        for (size_t n = 0; n < x.size(); ++n) {
            s += x[n] * std::polar(1.0, -2.0 * kPi * k * static_cast<double>(n) / kNfft);
        }
        X[k] = s;
    }
    return X;
}

// Imaginary parts at DC and Nyquist are dropped, as numpy's irfft does.
std::vector<double> Irfft(const std::vector<std::complex<double>>& X) {
    std::vector<double> y(kNfft);
    for (int n = 0; n < kNfft; ++n) {
        double s = X[0].real() + X[kNfft / 2].real() * ((n % 2) ? -1.0 : 1.0);
        for (int k = 1; k < kNfft / 2; ++k) {
            s += 2.0 * (X[k] * std::polar(1.0, 2.0 * kPi * k * n / kNfft)).real();
        }
        y[n] = s / kNfft;
    }
    return y;
}

std::vector<double> Freqs() {
    std::vector<double> f(kNfft / 2 + 1);
    for (int k = 0; k <= kNfft / 2; ++k) f[k] = k / (kNfft * kDtLag);
    return f;
}

std::vector<double> Gain() {
    const std::vector<double> p = Psd();
    std::vector<double> g;
    for (double f : Freqs()) {
        double pf = 0.0;
        const double pos = f / kDf;
        const int i = static_cast<int>(std::floor(pos));
        // Interpolated only between two entries that are both in use: 0 is
        // the format's "not used", not a power, so a frequency between a
        // used entry and an unused one is itself unused.
        if (i < kNFreq - 1 && p[i] > 0.0 && p[i + 1] > 0.0) {
            pf = p[i] + (pos - i) * (p[i + 1] - p[i]);
        } else if (i <= kNFreq - 1 && pos == i && p[i] > 0.0) {
            pf = p[i];
        }
        g.push_back(pf > 0.0 ? 1.0 / std::sqrt(pf / kDtLag) : 0.0);
    }
    return g;
}

std::vector<double> WhitenRef(const std::vector<double>& x) {
    std::vector<std::complex<double>> X = Rfft(x);
    const std::vector<double> g = Gain();
    for (size_t k = 0; k < X.size(); ++k) X[k] *= g[k];
    std::vector<double> y = Irfft(X);
    y.resize(kNLag);
    return y;
}

const CCJitter kJitter{0.03, 60.0, 80.0, 350.0};

std::vector<std::vector<double>> BasisRef(const std::vector<double>& f) {
    std::vector<double> centres;
    for (double c = kJitter.band_lo; c <= kJitter.band_hi + 1e-9; c += kJitter.width) {
        centres.push_back(c);
    }
    std::vector<std::vector<double>> phi(centres.size(), std::vector<double>(f.size(), 0.0));
    for (size_t k = 0; k < f.size(); ++k) {
        if (f[k] < kJitter.band_lo || f[k] > kJitter.band_hi) continue;
        double ss = 0.0;
        for (size_t j = 0; j < centres.size(); ++j) {
            const double u = (f[k] - centres[j]) / (0.6 * kJitter.width);
            phi[j][k] = std::exp(-0.5 * u * u);
            ss += phi[j][k] * phi[j][k];
        }
        for (size_t j = 0; j < centres.size(); ++j) phi[j][k] /= std::sqrt(ss);
    }
    return phi;
}

// Dense solve, partial pivoting. n is small.
std::vector<double> Solve(std::vector<double> A, std::vector<double> b, int n) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r) {
            if (std::abs(A[r * n + c]) > std::abs(A[piv * n + c])) piv = r;
        }
        for (int k = 0; k < n; ++k) std::swap(A[c * n + k], A[piv * n + k]);
        std::swap(b[c], b[piv]);
        for (int r = c + 1; r < n; ++r) {
            const double m = A[r * n + c] / A[c * n + c];
            for (int k = c; k < n; ++k) A[r * n + k] -= m * A[c * n + k];
            b[r] -= m * b[c];
        }
    }
    std::vector<double> x(n);
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int k = r + 1; k < n; ++k) s -= A[r * n + k] * x[k];
        x[r] = s / A[r * n + r];
    }
    return x;
}

// J = 1/2 z^T (I + V V^T)^{-1} z, built densely from the definitions.
double MisfitRef(const std::vector<real_t>& dC, const std::vector<real_t>& w,
                 const std::vector<real_t>& obs, bool jitter) {
    std::vector<double> x(dC.begin(), dC.end());
    std::vector<double> y = WhitenRef(x);
    std::vector<double> z(kNLag);
    for (int k = 0; k < kNLag; ++k) z[k] = std::sqrt(static_cast<double>(w[k])) * y[k];

    std::vector<double> A(kNLag * kNLag, 0.0);
    for (int k = 0; k < kNLag; ++k) A[k * kNLag + k] = 1.0;
    if (jitter) {
        std::vector<double> o(obs.begin(), obs.end());
        const std::vector<std::complex<double>> Cf = Rfft(o);
        const auto phi = BasisRef(Freqs());
        for (const auto& p : phi) {
            for (std::complex<double> c : {std::complex<double>(1, 0),
                                           std::complex<double>(0, 1)}) {
                std::vector<std::complex<double>> X(Cf.size());
                for (size_t k = 0; k < X.size(); ++k) X[k] = c * p[k] * Cf[k];
                std::vector<double> u = Irfft(X);
                u.resize(kNLag);
                std::vector<double> v = WhitenRef(u);
                for (int k = 0; k < kNLag; ++k) {
                    v[k] *= std::sqrt(kJitter.var * static_cast<double>(w[k]));
                }
                for (int r = 0; r < kNLag; ++r) {
                    for (int s = 0; s < kNLag; ++s) A[r * kNLag + s] += v[r] * v[s];
                }
            }
        }
    }
    const std::vector<double> sol = Solve(A, z, kNLag);
    double J = 0.0;
    for (int k = 0; k < kNLag; ++k) J += 0.5 * z[k] * sol[k];
    return J;
}

double Tol() { return SemTestTol(1e-10); }

void TestWhitenMatchesReference() {
    const auto w = Weight();
    const auto obs = Row(3e-3, 1.2, 0.2);
    CCNoiseModel m(kNLag, static_cast<real_t>(kDtLag), Psd(), kDf, w, obs, nullptr);
    REQUIRE(m.TransformLength() == kNfft);
    REQUIRE(m.NumJitterDirections() == 0);
    const auto x = Row(3e-5, 0.9, 1.3);
    std::vector<real_t> y(kNLag);
    m.Whiten(x.data(), y.data());
    const std::vector<double> ref = WhitenRef(std::vector<double>(x.begin(), x.end()));
    double scale = 0.0;
    for (double v : ref) scale = std::max(scale, std::abs(v));
    REQUIRE(scale > 1e-3);
    for (int k = 0; k < kNLag; ++k) {
        REQUIRE(std::abs(static_cast<double>(y[k]) - ref[k]) <= SemTestTol(1e-11) * scale);
    }
}

// W is its own transpose: <W x, y> == <x, W y>.
void TestWhitenIsSymmetric() {
    CCNoiseModel m(kNLag, static_cast<real_t>(kDtLag), Psd(), kDf, Weight(),
                   Row(3e-3, 1.2, 0.2), nullptr);
    const auto x = Row(1.0, 0.31, 0.5);
    const auto y = Row(1.0, 1.7, 2.1);
    std::vector<real_t> wx(kNLag), wy(kNLag);
    m.Whiten(x.data(), wx.data());
    m.Whiten(y.data(), wy.data());
    double a = 0.0, b = 0.0, s = 0.0;
    for (int k = 0; k < kNLag; ++k) {
        a += static_cast<double>(wx[k]) * y[k];
        b += static_cast<double>(x[k]) * wy[k];
        s += std::abs(static_cast<double>(wx[k]) * y[k]);
    }
    REQUIRE(std::abs(a - b) <= SemTestTol(1e-12) * s);
}

void TestMisfitMatchesReference(bool jitter) {
    const auto w = Weight();
    const auto obs = Row(3e-3, 1.2, 0.2);
    CCNoiseModel m(kNLag, static_cast<real_t>(kDtLag), Psd(), kDf, w, obs,
                   jitter ? &kJitter : nullptr);
    if (jitter) {
        // 80..350 Hz at 60 Hz spacing: centres 80, 140, 200, 260, 320.
        REQUIRE(m.NumJitterDirections() == 10);
    }
    // With jitter, half of the observed row goes into the residual: that part
    // is an amplitude jitter, which the model must discount, so the check
    // below has something to see.
    std::vector<real_t> dC = Row(2e-3, 0.83, 0.9);
    if (jitter) {
        for (int k = 0; k < kNLag; ++k) dC[k] += real_t(0.5) * obs[k];
    }
    const double J = m.Misfit(dC.data(), nullptr);
    const double ref = MisfitRef(dC, w, obs, jitter);
    REQUIRE(ref > 1e-3);
    REQUIRE(std::abs(J - ref) <= Tol() * ref);
    if (jitter) {
        // The correction must actually do something here, or the comparison
        // above proves nothing about the low-rank part.
        REQUIRE(MisfitRef(dC, w, obs, false) > 1.05 * ref);
    }
}

void TestGradientByFiniteDifference(bool jitter) {
    const auto w = Weight();
    const auto obs = Row(3e-3, 1.2, 0.2);
    CCNoiseModel m(kNLag, static_cast<real_t>(kDtLag), Psd(), kDf, w, obs,
                   jitter ? &kJitter : nullptr);
    std::vector<real_t> dC = Row(2e-3, 0.83, 0.9);
    std::vector<real_t> g(kNLag);
    m.Misfit(dC.data(), g.data());
    const double h_frac = std::max(1e-6, std::cbrt(static_cast<double>(
                              std::numeric_limits<real_t>::epsilon())));
    const real_t h = static_cast<real_t>(2e-3 * h_frac);
    for (int k : {0, 5, 23, 40, kNLag - 1}) {
        std::vector<real_t> p = dC, q = dC;
        p[k] += h;
        q[k] -= h;
        const double fd = (m.Misfit(p.data(), nullptr) - m.Misfit(q.data(), nullptr))
                        / (2.0 * static_cast<double>(h));
        const double scale = std::max(std::abs(fd), std::abs(static_cast<double>(g[k])));
        REQUIRE(scale > 0.0);
        const double tol = (std::numeric_limits<real_t>::epsilon() > 1e-10) ? 2e-3 : 1e-6;
        REQUIRE(std::abs(fd - static_cast<double>(g[k])) <= tol * scale);
    }
}

// sum_j phi_j^2 == 1 inside the band and phi == 0 outside it.
// A transform frequency just short of the first unused entry. Interpolating
// towards that 0 gives a power a hundred times below the band's and a gain
// ten times above it; the frequency has to come out unused instead.
void TestEdgeOfSupportIsUnused() {
    // 7.8125 Hz transform spacing against a 7.9 Hz file grid: entry 10 is the
    // last in use (79 Hz), and bin 11 (85.94 Hz) sits at pos 10.88, just short
    // of the unused entry 11 (86.9 Hz).
    const double df = 7.9;
    std::vector<double> psd(40, 0.0);
    for (int k = 2; k <= 10; ++k) psd[k] = 3e-9 * (1.0 + 0.2 * k);
    std::vector<real_t> w(kNLag, real_t(1)), obs(kNLag, real_t(0));
    CCNoiseModel m(kNLag, static_cast<real_t>(kDtLag), psd, df, w, obs, nullptr);
    std::vector<real_t> x(kNLag, real_t(0)), y(kNLag);
    x[kNLag / 3] = real_t(1);
    m.Whiten(x.data(), y.data());
    // Reference: bins 3..10 in use (bin 2 at 15.6 Hz is pos 1.98, between the
    // unused entry 1 and entry 2), bin 11 not.
    std::vector<std::complex<double>> X(kNfft / 2 + 1, 0.0);
    for (int k = 0; k <= kNfft / 2; ++k) {
        const double f = k / (kNfft * kDtLag), pos = f / df;
        const int i = static_cast<int>(std::floor(pos));
        if (i + 1 < static_cast<int>(psd.size()) && psd[i] > 0.0 && psd[i + 1] > 0.0) {
            const double p = psd[i] + (pos - i) * (psd[i + 1] - psd[i]);
            X[k] = std::polar(1.0 / std::sqrt(p / kDtLag), -2.0 * kPi * k * (kNLag / 3) / kNfft);
        }
    }
    const std::vector<double> ref = Irfft(X);
    double scale = 0.0;
    for (int n = 0; n < kNLag; ++n) scale = std::max(scale, std::abs(ref[n]));
    REQUIRE(scale > 0.0);
    for (int n = 0; n < kNLag; ++n) {
        REQUIRE(std::abs(static_cast<double>(y[n]) - ref[n]) <= SemTestTol(1e-11) * scale);
    }
}

void TestJitterBasisPartition() {
    std::vector<double> f;
    for (int k = 0; k <= 500; ++k) f.push_back(k * 1.0);
    const auto phi = CCNoiseModel::JitterBasis(f, kJitter);
    REQUIRE(phi.size() == 5);
    for (size_t k = 0; k < f.size(); ++k) {
        double ss = 0.0;
        for (const auto& p : phi) ss += p[k] * p[k];
        if (f[k] >= kJitter.band_lo && f[k] <= kJitter.band_hi) {
            REQUIRE(std::abs(ss - 1.0) < 1e-12);
        } else {
            REQUIRE(ss == 0.0);
        }
    }
}

}  // namespace

int main() {
    TestEdgeOfSupportIsUnused();
    TestWhitenMatchesReference();
    TestWhitenIsSymmetric();
    TestMisfitMatchesReference(false);
    TestMisfitMatchesReference(true);
    TestGradientByFiniteDifference(false);
    TestGradientByFiniteDifference(true);
    TestJitterBasisPartition();
    std::printf("cc_noise_model_test: OK\n");
    return 0;
}
