// SPDX-License-Identifier: GPL-3.0-or-later
// envelope_misfit_test — the envelope misfit of a channel and its gradient.
//
// Checks, on windowed 5 Hz wavelets sampled like the Nankai data:
//   * the Hilbert transform is exactly antisymmetric, <H x, y> = -<x, H y>,
//     which is what makes the adjoint source the gradient of J;
//   * the envelope of a Gaussian-windowed cosine is its Gaussian, and the
//     transform of the cosine is the sine, away from the ends;
//   * J = 0 when the synthetic equals the observed, and J grows monotonically
//     with a time shift out to 0.4 s, four half-periods, where L2 has turned
//     back after one;
//   * the adjoint source matches a central finite difference of J along
//     random directions, plain and normalised, one and three components, with
//     a non-trivial weight;
//   * normalised, J is blind to the synthetic's amplitude: J(c s) = J(s);
//   * the Gauss-Newton term: J_lin along ds is 1/2 |dE|^2 with dE the central
//     difference of the envelope, and its adjoint source is the transpose of
//     that linearisation, <-density(ds), v> dt = <w dE(ds), dE(v)>.

#include "srcrecv/EnvelopeMisfit.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using mfem::real_t;

namespace {

/// Exact to rounding in double, held to what a real_t transform carries.
double Exact(double tol) {
    return std::max(tol, 1e2 * static_cast<double>(std::numeric_limits<real_t>::epsilon()));
}

/// A finite difference of a J whose envelopes carry real_t rounding. In double
/// that is far below `tol`. In single the transforms behind J round over all
/// kN samples, and on Miyabi-C the best of the steps scattered from 1e-5 to
/// 4e-4 against sqrt(eps) = 3.5e-4; cbrt(eps) = 4.9e-3 holds it.
double Fd(double tol) {
    const double eps = static_cast<double>(std::numeric_limits<real_t>::epsilon());
    return std::max(tol, sizeof(real_t) == sizeof(float) ? std::cbrt(eps) : std::sqrt(eps));
}

constexpr double kDt = 0.004;
constexpr int kN = 1000;

std::vector<double> Wavelet(double shift, double amp = 1.0, bool sine = true) {
    std::vector<double> x(kN);
    for (int i = 0; i < kN; ++i) {
        const double t = i * kDt - 2.0 - shift;
        const double carrier = sine ? std::sin(2 * M_PI * 5.0 * t) : std::cos(2 * M_PI * 5.0 * t);
        x[i] = amp * carrier * std::exp(-t * t / (2 * 0.3 * 0.3));
    }
    return x;
}

std::vector<double> Weight(int ncomp) {
    std::vector<double> w(static_cast<size_t>(ncomp) * kN);
    for (int c = 0; c < ncomp; ++c) {
        for (int i = 0; i < kN; ++i) {
            const double t = i * kDt;
            w[static_cast<size_t>(c) * kN + i] = (t > 0.6 && t < 3.4)
                ? (1.0 + 0.5 * c) * (0.6 + 0.4 * std::cos(3.0 * t)) : 0.0;
        }
    }
    return w;
}

EnvelopeTraces Traces(int ncomp, double shift) {
    EnvelopeTraces tr;
    tr.ncomp = ncomp;
    tr.n = kN;
    tr.dt = kDt;
    for (int c = 0; c < ncomp; ++c) {
        const auto d = Wavelet(0.0, 1.0 + c);
        const auto s = Wavelet(shift + 0.01 * c, 0.8 + 0.3 * c);
        tr.d.insert(tr.d.end(), d.begin(), d.end());
        tr.s.insert(tr.s.end(), s.begin(), s.end());
    }
    tr.w = Weight(ncomp);
    return tr;
}

std::vector<double> Random(size_t m, unsigned seed, double scale) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> g(0.0, scale);
    std::vector<double> v(m);
    for (double& x : v) { x = g(gen); }
    return v;
}

double DotDt(const std::vector<double>& a, const std::vector<double>& b) {
    double v = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { v += a[i] * b[i]; }
    return v * kDt;
}

/// The envelopes of every component of tr.s, with the eps EnvelopeMisfit uses.
std::vector<double> Envelopes(const EnvelopeTraces& tr, const std::vector<double>& s) {
    std::vector<double> out;
    for (int c = 0; c < tr.ncomp; ++c) {
        const double* d = &tr.d[static_cast<size_t>(c) * tr.n];
        const auto ed = Envelope(d, tr.n, 0.0);
        const double eps = 1e-3 * *std::max_element(ed.begin(), ed.end());
        const auto e = Envelope(&s[static_cast<size_t>(c) * tr.n], tr.n, eps);
        out.insert(out.end(), e.begin(), e.end());
    }
    return out;
}

void TestHilbert() {
    const auto x = Random(kN, 1, 1.0), y = Random(kN, 2, 1.0);
    std::vector<double> hx(kN), hy(kN);
    Hilbert(x.data(), kN, hx.data());
    Hilbert(y.data(), kN, hy.data());
    const double a = DotDt(hx, y), b = DotDt(x, hy);
    REQUIRE(std::abs(a + b) <= Exact(1e-12) * std::sqrt(DotDt(hx, hx) * DotDt(y, y)));

    // A Gaussian-windowed cosine, 3.3 periods of window: H gives the sine and
    // the envelope the window, to the window's own leakage.
    const auto c = Wavelet(0.0, 1.0, false), s = Wavelet(0.0, 1.0, true);
    std::vector<double> hc(kN);
    Hilbert(c.data(), kN, hc.data());
    const auto e = Envelope(c.data(), kN, 0.0);
    double worst_h = 0.0, worst_e = 0.0;
    for (int i = 0; i < kN; ++i) {
        const double t = i * kDt - 2.0;
        if (std::abs(t) > 0.6) continue;
        worst_h = std::max(worst_h, std::abs(hc[i] - s[i]));
        worst_e = std::max(worst_e, std::abs(e[i] - std::exp(-t * t / (2 * 0.3 * 0.3))));
    }
    REQUIRE(worst_h < 1e-3);
    REQUIRE(worst_e < 1e-3);
}

void TestShift() {
    EnvelopeTraces tr = Traces(1, 0.0);
    tr.s = tr.d;
    REQUIRE(EnvelopeMisfit(tr, false, nullptr) < 1e-30);
    REQUIRE(EnvelopeMisfit(tr, true, nullptr) < Exact(1e-14));
    for (bool normalize : {false, true}) {
        double prev = 0.0;
        for (int k = 1; k <= 20; ++k) {
            tr.s = Wavelet(0.02 * k);
            const double j = EnvelopeMisfit(tr, normalize, nullptr);
            REQUIRE(j > prev);
            prev = j;
        }
    }
    // L2 of the same shifts turns back after half a period (0.1 s).
    double l2_half = 0.0, l2_whole = 0.0;
    for (double shift : {0.1, 0.2}) {
        const auto s = Wavelet(shift);
        double v = 0.0;
        for (int i = 0; i < kN; ++i) { v += 0.5 * tr.w[i] * (s[i] - tr.d[i]) * (s[i] - tr.d[i]); }
        (shift < 0.15 ? l2_half : l2_whole) = v;
    }
    REQUIRE(l2_whole < l2_half);
}

void TestGradient(int ncomp, bool normalize) {
    const EnvelopeTraces tr = Traces(ncomp, 0.07);
    std::vector<double> density;
    EnvelopeMisfit(tr, normalize, &density);
    for (unsigned seed : {3u, 4u, 5u}) {
        const auto v = Random(tr.s.size(), seed, 1.0);
        double best = 1.0;
        // The central difference is second order; the best of three steps
        // stands clear of both truncation and rounding.
        for (double h : {1e-3, 1e-4, 1e-5}) {
            EnvelopeTraces p = tr, m = tr;
            for (size_t i = 0; i < v.size(); ++i) {
                p.s[i] += h * v[i];
                m.s[i] -= h * v[i];
            }
            const double fd = (EnvelopeMisfit(p, normalize, nullptr)
                               - EnvelopeMisfit(m, normalize, nullptr)) / (2 * h);
            const double an = -DotDt(density, v);
            best = std::min(best, std::abs(fd - an) / std::max(std::abs(an), 1e-300));
        }
        REQUIRE(best < Fd(1e-6));
    }
}

void TestScaleBlind() {
    EnvelopeTraces tr = Traces(3, 0.05);
    const double j = EnvelopeMisfit(tr, true, nullptr);
    for (double& x : tr.s) { x *= 7.5; }
    // The eps is the observed's, so only it moves J: 1e-3 of the peak.
    REQUIRE(std::abs(EnvelopeMisfit(tr, true, nullptr) - j) <= 1e-4 * j);
}

void TestLinearized(int ncomp, bool normalize) {
    const EnvelopeTraces tr = Traces(ncomp, 0.07);
    const auto ds = Random(tr.s.size(), 7, 1.0), v = Random(tr.s.size(), 8, 1.0);
    std::vector<double> density;
    const double got = EnvelopeLinearized(tr, ds, normalize, &density);
    const double cross_got = -DotDt(density, v);
    // dE by central differences. A random direction meets the quiet samples,
    // where E is eps and the envelope bends on the scale eps, so the best of
    // several steps is taken, as in TestGradient.
    double best_j = 1.0, best_x = 1.0;
    for (double h : {1e-4, 1e-5, 1e-6, 1e-7}) {
        auto dE = [&](const std::vector<double>& dir) {
            std::vector<double> sp = tr.s, sm = tr.s;
            for (size_t i = 0; i < dir.size(); ++i) { sp[i] += h * dir[i]; sm[i] -= h * dir[i]; }
            const auto ep = Envelopes(tr, sp), em = Envelopes(tr, sm);
            std::vector<double> out(ep.size());
            for (size_t i = 0; i < ep.size(); ++i) { out[i] = (ep[i] - em[i]) / (2 * h); }
            if (normalize) {
                // dÊ = (dE - Ê <Ê, dE>) / N, the norm's derivative taken out.
                const auto e = Envelopes(tr, tr.s);
                double nn = 0.0, ed = 0.0;
                for (size_t i = 0; i < e.size(); ++i) { nn += tr.w[i] * e[i] * e[i] * kDt; }
                const double n = std::sqrt(nn);
                for (size_t i = 0; i < e.size(); ++i) { ed += tr.w[i] * e[i] / n * out[i] * kDt; }
                for (size_t i = 0; i < e.size(); ++i) { out[i] = (out[i] - e[i] / n * ed) / n; }
            }
            return out;
        };
        const auto a = dE(ds), b = dE(v);
        double want = 0.0, cross = 0.0, bb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            want += 0.5 * tr.w[i] * a[i] * a[i] * kDt;
            cross += tr.w[i] * a[i] * b[i] * kDt;
            bb += tr.w[i] * b[i] * b[i] * kDt;
        }
        best_j = std::min(best_j, std::abs(got - want) / want);
        // Against |dE(ds)| |dE(v)|: the cross term can cancel to near zero,
        // and its own relative error then says nothing.
        best_x = std::min(best_x, std::abs(cross_got - cross) / std::sqrt(2.0 * want * bb));
    }
    REQUIRE(best_j < Fd(1e-6));
    REQUIRE(best_x < Fd(1e-6));
}

}  // namespace

int main() {
    TestHilbert();
    TestShift();
    for (int ncomp : {1, 3}) {
        for (bool normalize : {false, true}) {
            TestGradient(ncomp, normalize);
            TestLinearized(ncomp, normalize);
        }
    }
    TestScaleBlind();
    return 0;
}
