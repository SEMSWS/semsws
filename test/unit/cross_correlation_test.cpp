// SPDX-License-Identifier: GPL-3.0-or-later
// cross_correlation_test — CrossCorrelation against a direct O(n²) reference,
// plus the padding rule that keeps a circular wrap from corrupting the
// adjoint-source kernel.

#include "srcrecv/CrossCorrelation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#include "Require.hpp"
using SEM::CrossCorrelation;
using SEM::real_t;

namespace {

// Deterministic pseudo-random traces: a fixed seed keeps a failure
// reproducible without carrying a fixture file around.
std::vector<real_t> RandomTrace(std::mt19937& rng, int n) {
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<real_t> x(n);
    for (int i = 0; i < n; ++i) x[i] = static_cast<real_t>(dist(rng));
    return x;
}

// Tolerance has to track real_t: float carries ~7 decimal digits, and an
// FFT of length N accumulates roughly sqrt(N) rounding steps.
real_t Tolerance(int n_fft, real_t magnitude) {
    const real_t eps = std::numeric_limits<real_t>::epsilon();
    return 32.0 * eps * std::sqrt(static_cast<real_t>(n_fft)) *
           std::max(magnitude, real_t{1.0});
}

real_t MaxAbs(const std::vector<real_t>& v) {
    real_t m = 0.0;
    for (real_t x : v) m = std::max(m, std::abs(x));
    return m;
}

void CheckClose(const std::vector<real_t>& got,
                const std::vector<real_t>& want,
                real_t tol, const char* what) {
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) {
        const real_t err = std::abs(got[i] - want[i]);
        if (err > tol) {
            std::fprintf(stderr,
                "FAIL %s: index %zu got %.9g want %.9g (err %.3g > tol %.3g)\n",
                what, i, static_cast<double>(got[i]),
                static_cast<double>(want[i]),
                static_cast<double>(err), static_cast<double>(tol));
            std::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------

// The padding rule itself, independent of any transform.
void TestRequiredTransformLength() {
    for (int nt : {1, 2, 3, 17, 64, 100, 257, 1000}) {
        const int n = CrossCorrelation::RequiredTransformLength(nt);
        REQUIRE(n >= 3 * nt - 2);          // the 3T rule
        REQUIRE(CrossCorrelation::NextFastSize(n) == n);   // already fast
    }

    // NextFastSize returns 7-smooth numbers, monotonically and without
    // overshooting a value that is already smooth.
    REQUIRE(CrossCorrelation::NextFastSize(1) == 1);
    REQUIRE(CrossCorrelation::NextFastSize(2) == 2);
    REQUIRE(CrossCorrelation::NextFastSize(11) == 12);
    REQUIRE(CrossCorrelation::NextFastSize(96) == 96);
    for (int n = 1; n < 500; ++n) {
        const int f = CrossCorrelation::NextFastSize(n);
        REQUIRE(f >= n);
        int m = f;
        for (int p : {2, 3, 5, 7}) while (m % p == 0) m /= p;
        REQUIRE(m == 1);
    }
}

// Forward measurement: C[k] = Σ_n u_A[n] u_B[n+k] over the full lag range.
void TestForwardCorrelationMatchesDirect(std::mt19937& rng) {
    for (int nt : {1, 2, 5, 33, 64, 129}) {
        const auto a = RandomTrace(rng, nt);
        const auto b = RandomTrace(rng, nt);
        const real_t dt = 0.0007;

        CrossCorrelation cc(nt);
        const int ha = cc.AddSignal(a.data(), nt);
        const int hb = cc.AddSignal(b.data(), nt);
        REQUIRE(cc.NumSignals() == 2);
        REQUIRE(cc.CanCorrelate(ha, hb));

        const int lag_start = -(nt - 1);
        const int n_lag = 2 * nt - 1;

        std::vector<real_t> got(n_lag), want(n_lag);
        cc.Correlate(ha, hb, lag_start, n_lag, dt, got.data());
        CrossCorrelation::CorrelateDirect(a.data(), nt, b.data(), nt,
                                          lag_start, n_lag, dt, want.data());
        CheckClose(got, want, Tolerance(cc.TransformLength(), MaxAbs(want)),
                   "forward correlation vs direct");
    }
}

// Adjoint kernel: g_A[n] = Σ_k ΔC[k] u_B[n+k]. This is the case that needs 3T
// — a length-(2nt-1) sequence correlated against a length-nt trace.
void TestAdjointKernelMatchesDirect(std::mt19937& rng) {
    for (int nt : {4, 16, 65}) {
        const int n_lag = 2 * nt - 1;
        const auto dC = RandomTrace(rng, n_lag);
        const auto b  = RandomTrace(rng, nt);
        const real_t dt_lag = 0.0007;

        CrossCorrelation cc(nt);
        const int hd = cc.AddSignal(dC.data(), n_lag);
        const int hb = cc.AddSignal(b.data(), nt);
        REQUIRE(cc.CanCorrelate(hd, hb));

        // g_A lives on physical time t = 0 .. nt-1: the [0, T] restriction of
        // a kernel whose bare support is [-T, 2T].
        std::vector<real_t> got(nt), want(nt);
        cc.Correlate(hd, hb, 0, nt, dt_lag, got.data());
        CrossCorrelation::CorrelateDirect(dC.data(), n_lag, b.data(), nt,
                                          0, nt, dt_lag, want.data());
        CheckClose(got, want, Tolerance(cc.TransformLength(), MaxAbs(want)),
                   "adjoint kernel vs direct");
    }
}

// A sub-window of the lag axis (rule C3) must agree with the same slice of the
// full-range result.
void TestLagSubWindow(std::mt19937& rng) {
    const int nt = 96;
    const auto a = RandomTrace(rng, nt);
    const auto b = RandomTrace(rng, nt);

    CrossCorrelation cc(nt);
    const int ha = cc.AddSignal(a.data(), nt);
    const int hb = cc.AddSignal(b.data(), nt);

    std::vector<real_t> full(2 * nt - 1);
    cc.Correlate(ha, hb, -(nt - 1), 2 * nt - 1, 1.0, full.data());

    const int lag_start = -20;
    const int n_lag = 47;
    std::vector<real_t> window(n_lag);
    cc.Correlate(ha, hb, lag_start, n_lag, 1.0, window.data());

    std::vector<real_t> want(full.begin() + (lag_start + nt - 1),
                             full.begin() + (lag_start + nt - 1) + n_lag);
    CheckClose(window, want, Tolerance(cc.TransformLength(), MaxAbs(want)),
               "lag sub-window vs full-range slice");
}

// Argument order: for u_B(t) = u_A(t - shift) with shift > 0, C must peak at
// lag = +shift. Getting this backwards silently mirrors every measurement.
void TestPositiveLagMeansBIsLater() {
    const int nt = 200;
    const int shift = 17;
    std::vector<real_t> a(nt, 0.0), b(nt, 0.0);
    // A short ricker-ish bump, well inside the window.
    for (int i = 0; i < 21; ++i) {
        const real_t t = static_cast<real_t>(i - 10) / 3.0;
        const real_t v = (1.0 - 2.0 * t * t) * std::exp(-t * t);
        a[40 + i] = v;
        b[40 + shift + i] = v;
    }

    CrossCorrelation cc(nt);
    const int ha = cc.AddSignal(a.data(), nt);
    const int hb = cc.AddSignal(b.data(), nt);

    const int lag_start = -(nt - 1);
    const int n_lag = 2 * nt - 1;
    std::vector<real_t> c(n_lag);
    cc.Correlate(ha, hb, lag_start, n_lag, 1.0, c.data());

    int arg_max = 0;
    for (int j = 1; j < n_lag; ++j) if (c[j] > c[arg_max]) arg_max = j;
    REQUIRE(lag_start + arg_max == shift);
}

// The wrap trap. Two halves:
//   (a) an undersized transform is rejected, not silently wrapped;
//   (b) had it not been rejected, the answer really would have been wrong —
//       so the guard is not vacuous.
void TestUndersizedTransformIsRejected(std::mt19937& rng) {
    const int nt = 32;
    const int n_lag = 2 * nt - 1;
    const auto dC = RandomTrace(rng, n_lag);
    const auto b  = RandomTrace(rng, nt);

    // 2*nt-1 is enough for trace-vs-trace but NOT for ΔC-vs-trace, which is
    // exactly the mistake the 3T rule exists to prevent.
    const int too_short = 2 * nt - 1;
    REQUIRE(too_short < 3 * nt - 2);
    REQUIRE(CrossCorrelation::RequiredTransformLength(nt) >= 3 * nt - 2);

    CrossCorrelation undersized(nt, too_short);
    const int hd = undersized.AddSignal(dC.data(), n_lag);
    const int hb = undersized.AddSignal(b.data(), nt);
    // (a) detected
    REQUIRE(!undersized.CanCorrelate(hd, hb));
    // A trace-vs-trace correlation still fits in the same short transform,
    // so the rejection is specific to the aliasing case, not blanket.
    const int hb2 = undersized.AddSignal(b.data(), nt);
    REQUIRE(undersized.CanCorrelate(hb, hb2));

    // (b) show the wrap would have corrupted the result: compare the direct
    // linear correlation against a cyclic one of length `too_short`.
    std::vector<real_t> linear(nt);
    CrossCorrelation::CorrelateDirect(dC.data(), n_lag, b.data(), nt,
                                      0, nt, 1.0, linear.data());

    std::vector<real_t> cyclic(nt, 0.0);
    for (int k = 0; k < nt; ++k) {
        real_t sum = 0.0;
        for (int n = 0; n < n_lag; ++n) {
            const int idx = (n + k) % too_short;   // the wrap
            if (idx < nt) sum += dC[n] * b[idx];
        }
        cyclic[k] = sum;
    }

    real_t max_diff = 0.0;
    for (int k = 0; k < nt; ++k) {
        max_diff = std::max(max_diff, std::abs(cyclic[k] - linear[k]));
    }
    // Not a rounding difference — whole tail contributions folded back in.
    REQUIRE(max_diff > 1e-3 * std::max(MaxAbs(linear), real_t{1e-6}));

    // And the properly sized instance gets it right.
    CrossCorrelation sized(nt);
    const int sd = sized.AddSignal(dC.data(), n_lag);
    const int sb = sized.AddSignal(b.data(), nt);
    REQUIRE(sized.CanCorrelate(sd, sb));
    std::vector<real_t> got(nt);
    sized.Correlate(sd, sb, 0, nt, 1.0, got.data());
    CheckClose(got, linear,
               Tolerance(sized.TransformLength(), MaxAbs(linear)),
               "correctly padded kernel vs direct");
}

// Zero-padding, not wrapping: a signal shorter than the transform must behave
// as if the tail were genuinely zero.
void TestShortSignalIsZeroPadded(std::mt19937& rng) {
    const int nt = 40;
    const int len_a = 11;
    const auto a_short = RandomTrace(rng, len_a);
    const auto b = RandomTrace(rng, nt);

    std::vector<real_t> a_padded(a_short);
    a_padded.resize(nt, 0.0);

    CrossCorrelation cc(nt);
    const int hs = cc.AddSignal(a_short.data(), len_a);
    const int hp = cc.AddSignal(a_padded.data(), nt);
    const int hb = cc.AddSignal(b.data(), nt);

    std::vector<real_t> from_short(nt), from_padded(nt);
    cc.Correlate(hs, hb, 0, nt, 1.0, from_short.data());
    cc.Correlate(hp, hb, 0, nt, 1.0, from_padded.data());
    CheckClose(from_short, from_padded,
               Tolerance(cc.TransformLength(), MaxAbs(from_padded)),
               "explicit zero padding vs registered short length");
}

// The short transform, nt + max_lag: every lag of a window within +-max_lag of
// two traces, and the adjoint kernels of a residual on that window, against the
// direct sums; one sample shorter is refused wherever it would alias.
void TestLagWindowTransform(std::mt19937& rng) {
    const int nt = 60;
    const struct { int start, n; } windows[] = {
        {-59, 119}, {-20, 41}, {-31, 12}, {7, 30}, {0, 1}, {-59, 3}, {40, 20}};
    for (const auto& w : windows) {
        const int end = w.start + w.n - 1;
        const int max_lag = std::max(std::abs(w.start), std::abs(end));
        const int length = CrossCorrelation::RequiredTransformLength(nt, max_lag);
        REQUIRE(length >= nt + max_lag && length <= CrossCorrelation::RequiredTransformLength(nt));
        const auto a = RandomTrace(rng, nt);
        const auto b = RandomTrace(rng, nt);
        const auto dC = RandomTrace(rng, w.n);
        for (const bool exact : {true, false}) {
            // At nt + max_lag itself too, which need not be a fast size.
            CrossCorrelation cc(nt, exact ? nt + max_lag : length);
            const int ha = cc.AddSignal(a.data(), nt);
            const int hb = cc.AddSignal(b.data(), nt);
            const int hd = cc.AddSignal(dC.data(), w.n);
            auto check = [&](int h, const std::vector<real_t>& x, int lag0, int n) {
                std::vector<real_t> got(n), want(n);
                REQUIRE(cc.CanCorrelate(h, hb, lag0, n));
                cc.Correlate(h, hb, lag0, n, 1.0, got.data());
                CrossCorrelation::CorrelateDirect(x.data(), static_cast<int>(x.size()),
                                                  b.data(), nt, lag0, n, 1.0, want.data());
                CheckClose(got, want, Tolerance(length, MaxAbs(want) + real_t(1)),
                           "lag window");
            };
            check(ha, a, w.start, w.n);
            // CCPairMisfit::PrepareAdjoint's two kernels.
            for (const int offset : {w.start, -end}) {
                const int lo = std::max(0, -offset - w.n + 1);
                const int hi = std::min(nt, nt - offset);
                if (lo < hi) { check(hd, dC, lo + offset, hi - lo); }
            }
        }
        if (max_lag == 0) { continue; }   // a trace does not fit in nt - 1
        CrossCorrelation one_short(nt, nt + max_lag - 1);
        const int ha = one_short.AddSignal(a.data(), nt);
        const int hb = one_short.AddSignal(b.data(), nt);
        REQUIRE(!one_short.CanCorrelate(ha, hb, w.start, w.n));
    }
}

// A handle's signal replaced is the one correlated, whatever its length, and
// the others are untouched.
void TestSetSignal(std::mt19937& rng) {
    const int nt = 48;
    const auto a = RandomTrace(rng, nt);
    const auto b = RandomTrace(rng, nt);
    const auto c = RandomTrace(rng, 17);
    CrossCorrelation cc(nt), fresh(nt);
    const int h = cc.AddSignal(a.data(), nt);
    const int hb = cc.AddSignal(b.data(), nt);
    cc.SetSignal(h, c.data(), 17);
    REQUIRE(cc.NumSignals() == 2);
    const int fc = fresh.AddSignal(c.data(), 17);
    const int fb = fresh.AddSignal(b.data(), nt);
    std::vector<real_t> got(nt), want(nt);
    cc.Correlate(h, hb, 0, nt, 1.0, got.data());
    fresh.Correlate(fc, fb, 0, nt, 1.0, want.data());
    for (int k = 0; k < nt; ++k) { REQUIRE(got[k] == want[k]); }
}

void TestClear(std::mt19937& rng) {
    const int nt = 8;
    const auto a = RandomTrace(rng, nt);
    CrossCorrelation cc(nt);
    cc.AddSignal(a.data(), nt);
    cc.AddSignal(a.data(), nt);
    REQUIRE(cc.NumSignals() == 2);
    cc.Clear();
    REQUIRE(cc.NumSignals() == 0);
    const int h = cc.AddSignal(a.data(), nt);
    REQUIRE(h == 0);
}

}  // namespace

int main() {
    std::mt19937 rng(20260803u);

    TestRequiredTransformLength();
    TestForwardCorrelationMatchesDirect(rng);
    TestAdjointKernelMatchesDirect(rng);
    TestLagSubWindow(rng);
    TestPositiveLagMeansBIsLater();
    TestUndersizedTransformIsRejected(rng);
    TestShortSignalIsZeroPadded(rng);
    TestLagWindowTransform(rng);
    TestSetSignal(rng);
    TestClear(rng);

    std::printf("cross_correlation_test: OK\n");
    return 0;
}
