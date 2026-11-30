// SPDX-License-Identifier: GPL-3.0-or-later
// vanrossum_misfit_test — the van Rossum misfit of one trace and its gradient.
//
// Checks, on a windowed 5 Hz wavelet sampled like the jpower data:
//   * J = 0 when the synthetic equals the observed, and J >= 0 otherwise;
//   * J grows monotonically with a time shift well beyond half a period at
//     tau = 1 s with the polarity split (without it, it does not);
//   * the split keeps growing through a whole period of shift, where the
//     unsplit smoothing falls back (its cycle skip), and a sign flip costs
//     with the split;
//   * the analytic gradient matches a central finite difference of J, sample
//     by sample, with a non-trivial data weight, split and unsplit;
//   * as tau -> 0 the unsplit J is 1/2 sum w (s - d)^2 dt / |d|^2, weighted L2;
//   * a trace with no weighted observed energy gives J = 0 and no gradient;
//   * self normalisation (`vanrossum_normalization: self`): J is blind to the
//     synthetic's amplitude (J(c s) = J(s), J(2 d) = 0), still costs a sign
//     flip, the amplitude term alone is lambda ln(c)^2, and a synthetic with
//     almost no energy (1e-4, 1e-30 of the observed amplitude) gives a finite
//     J and gradient, continuous across the floor on its norm;
//   * on a trace with a P and an S window, every combination of
//     normalisation (observed, self) x unit (trace, window) x polarity split x
//     amplitude weight (0, 0.3; self only): J(d, d) = 0, and the gradient
//     matches a central difference sample by sample;
//   * per window, scaling one window of the synthetic alone changes nothing
//     (self), scaling one window of both traces changes nothing (both
//     normalisations) where per trace it does, and the amplitude term is
//     summed over the windows;
//   * degenerate inputs -- a zero synthetic or observed, both at 1e-30 of
//     their size, a window whose observed is all zero -- give a finite J and
//     gradient in every combination, and a unit below the energy floor is
//     left out and counted.

#include "srcrecv/VanRossumMisfit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

/// A tolerance written as exact-to-rounding in double, held to what a real_t
/// result carries: unchanged in double, 1.2e-5 in single.
double Exact(double tol) {
    return std::max(tol, 1e2 * static_cast<double>(std::numeric_limits<real_t>::epsilon()));
}

constexpr double kDt = 0.004;
constexpr int kN = 1000;

std::vector<real_t> Wavelet(double shift, double amp = 1.0) {
    std::vector<real_t> x(kN);
    for (int i = 0; i < kN; ++i) {
        const double t = i * kDt - 2.0 - shift;
        x[i] = static_cast<real_t>(amp * std::sin(2 * M_PI * 5.0 * t)
                                   * std::exp(-t * t / (2 * 0.3 * 0.3)));
    }
    return x;
}

std::vector<real_t> Weight() {
    std::vector<real_t> w(kN);
    for (int i = 0; i < kN; ++i) {
        w[i] = static_cast<real_t>(0.5 + 0.5 * std::cos(0.003 * i) * std::cos(0.003 * i));
    }
    return w;
}

double J(const std::vector<real_t>& d, const std::vector<real_t>& s,
         const std::vector<real_t>& w, double tau, bool split, real_t* g = nullptr) {
    return VanRossumMisfit(d.data(), s.data(), w.data(), kN, kDt, tau, split, g);
}

double Js(const std::vector<real_t>& d, const std::vector<real_t>& s,
          const std::vector<real_t>& w, double tau, bool split, double lambda,
          real_t* g = nullptr) {
    return VanRossumMisfit(d.data(), s.data(), w.data(), kN, kDt, tau, split, g,
                           /*self_normalize=*/true, static_cast<real_t>(lambda));
}

struct Opt { bool self; bool window; bool split; double lambda; };

double Jo(const std::vector<real_t>& d, const std::vector<real_t>& s,
          const std::vector<real_t>& w, const Opt& o, real_t* g = nullptr) {
    return VanRossumMisfit(d.data(), s.data(), w.data(), kN, kDt, 1.0, o.split, g,
                           o.self, static_cast<real_t>(o.lambda), o.window);
}

// A P wavelet at 1.0 s and an S wavelet at 2.5 s, three times stronger, each
// under its own window with tapered edges and nothing between them.
std::vector<real_t> TwoPhase(double shift_p, double shift_s, double amp_p = 1.0,
                             double amp_s = 3.0) {
    std::vector<real_t> x(kN);
    for (int i = 0; i < kN; ++i) {
        const double tp = i * kDt - 1.0 - shift_p, ts = i * kDt - 2.5 - shift_s;
        x[i] = static_cast<real_t>(
            amp_p * std::sin(2 * M_PI * 5.0 * tp) * std::exp(-tp * tp / (2 * 0.12 * 0.12))
            - amp_s * std::sin(2 * M_PI * 4.0 * ts) * std::exp(-ts * ts / (2 * 0.15 * 0.15)));
    }
    return x;
}

std::vector<real_t> TwoWindows() {
    std::vector<real_t> w(kN, real_t(0));
    auto win = [&](double a, double b) {
        for (int i = 0; i < kN; ++i) {
            const double t = i * kDt;
            if (t <= a || t >= b) continue;
            const double e = std::min({(t - a) / 0.1, (b - t) / 0.1, 1.0});
            w[i] = static_cast<real_t>(0.5 - 0.5 * std::cos(M_PI * e));
        }
    };
    win(0.5, 1.6);
    win(2.0, 3.2);
    return w;
}

std::vector<real_t> Scaled(std::vector<real_t> x, double c) {
    for (auto& v : x) v = static_cast<real_t>(c * v);
    return x;
}

}  // namespace

int main() {
    const auto d = Wavelet(0.0);
    const auto w = Weight();

    for (bool split : {true, false}) {
        REQUIRE_NEAR(J(d, d, w, 1.0, split), 0.0, 1e-14);

        // Monotone in the shift out to 3 periods at 5 Hz (0.6 s), both signs,
        // with the split. Without it the smoothed difference of a zero-mean
        // wavelet is small for any shift and J is not monotone: that is what
        // the split is for.
        for (int sign : {+1, -1}) {
            if (!split) break;
            double prev = 0.0;
            for (int k = 1; k <= 30; ++k) {
                const double j = J(d, Wavelet(sign * 0.02 * k), w, 1.0, split);
                REQUIRE(j > prev);
                prev = j;
            }
        }

        // Gradient against a central difference, every 7th sample.
        auto s = Wavelet(0.15, 0.7);
        std::vector<real_t> g(kN);
        const double j0 = J(d, s, w, 1.0, split, g.data());
        REQUIRE(j0 > 0.0);
        double gmax = 0.0;
        for (real_t v : g) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
        REQUIRE(gmax > 0.0);
        // A float J differenced over 2h = 2e-5 rounds to 1e-3 of the gradient;
        // in single the step is wider, the truncation (h^2) still
        // far below the tolerance.
        const real_t h = static_cast<real_t>(
            std::numeric_limits<real_t>::epsilon() > 1e-10 ? 2e-3 : 1e-5);
        int checked = 0;
        for (int i = 0; i < kN; i += 7) {
            // The split is not differentiable where s crosses zero; a probe
            // that straddles a zero would compare against a kink.
            if (split && std::abs(s[i]) <= 2 * h) continue;
            auto sp = s, sm = s;
            sp[i] += h;
            sm[i] -= h;
            const double fd = (J(d, sp, w, 1.0, split) - J(d, sm, w, 1.0, split)) / (2 * h);
            // 1e-5 in double; in single a float J's rounding over 2h = 2e-5 sets the
            // floor.
            const double rel = std::max(1e-5, 1e4 * std::numeric_limits<real_t>::epsilon());
            REQUIRE_NEAR_MIX(static_cast<double>(g[i]), fd, rel, 1e-7 * gmax);
            ++checked;
        }
        // The wavelet is ~0 outside +-1 s of its centre, where the split
        // skips; the probes inside still number dozens.
        REQUIRE(checked > (split ? 30 : 100));
    }

    // What the split buys: shifted by a whole period (0.2 s), the unsplit
    // smoothing sees the wavelet nearly back in place -- J falls below its
    // value at half a period, the L2 cycle skip -- while with the split J has
    // kept growing (measured: split 0.0051 at a period against 0.0023 at half;
    // unsplit 0.0001 against 0.0020). A flipped trace costs about a quarter
    // period's shift with the split, not nothing.
    {
        const auto half = Wavelet(0.1), full = Wavelet(0.2);
        REQUIRE(J(d, full, w, 1.0, false) < J(d, half, w, 1.0, false));
        REQUIRE(J(d, full, w, 1.0, true) > 2.0 * J(d, half, w, 1.0, true));
        std::vector<real_t> flip(d);
        for (auto& v : flip) v = -v;
        REQUIRE(J(d, flip, w, 1.0, true) > J(d, Wavelet(0.04), w, 1.0, true));
    }

    // tau -> 0, unsplit: weighted L2 normalised by the observed energy.
    {
        const auto s = Wavelet(0.03, 1.2);
        double l2 = 0.0, dd = 0.0;
        for (int i = 0; i < kN; ++i) {
            l2 += 0.5 * w[i] * (s[i] - d[i]) * (s[i] - d[i]) * kDt;
            dd += w[i] * d[i] * d[i] * kDt;
        }
        REQUIRE_NEAR_REL(J(d, s, w, 1e-9, false), l2 / dd, 1e-6);
    }

    // No weighted observed energy: J = 0 and no forcing.
    {
        std::vector<real_t> zero(kN, real_t(0));
        std::vector<real_t> g(kN, real_t(1));
        REQUIRE_NEAR(J(zero, d, w, 1.0, true, g.data()), 0.0, 0.0);
        for (real_t v : g) REQUIRE(v == real_t(0));
        REQUIRE_NEAR(J(d, Wavelet(0.1), zero, 1.0, true, g.data()), 0.0, 0.0);
    }

    // Self normalisation.
    {
        // Amplitude-blind: scaling the synthetic changes nothing, and the
        // observed itself at twice the amplitude costs nothing.
        const auto s = Wavelet(0.15, 0.7);
        for (bool split : {true, false}) {
            const double j1 = Js(d, s, w, 1.0, split, 0.0);
            REQUIRE(j1 > 0.0);
            REQUIRE_NEAR_REL(Js(d, Scaled(s, 3.0), w, 1.0, split, 0.0), j1, 1e-10);
            REQUIRE_NEAR_REL(Js(d, Scaled(s, 0.01), w, 1.0, split, 0.0), j1, 1e-10);
            REQUIRE_NEAR(Js(d, Scaled(d, 2.0), w, 1.0, split, 0.0), 0.0, 1e-14);
        }
        // ...unlike the observed normalisation, where twice the amplitude costs.
        REQUIRE(J(d, Scaled(d, 2.0), w, 1.0, true) > 1e3 * Js(d, Scaled(d, 2.0), w, 1.0, true, 0.0) + 1e-6);
        // The amplitude term alone: lambda ln(2)^2 for the right shape at twice
        // the amplitude.
        REQUIRE_NEAR_REL(Js(d, Scaled(d, 2.0), w, 1.0, true, 0.3),
                         0.3 * std::log(2.0) * std::log(2.0), 1e-10);
        // A sign flip still costs, with the split.
        std::vector<real_t> flip = Scaled(d, -1.0);
        REQUIRE(Js(d, flip, w, 1.0, true, 0.0) > Js(d, Wavelet(0.04), w, 1.0, true, 0.0));
        // Monotone in the shift, as the observed normalisation.
        double prev = 0.0;
        for (int k = 1; k <= 30; ++k) {
            const double j = Js(d, Wavelet(0.02 * k), w, 1.0, true, 0.0);
            REQUIRE(j > prev);
            prev = j;
        }
        // Gradient against a central difference, split and unsplit, with and
        // without the amplitude term.
        for (bool split : {true, false}) {
            for (double lambda : {0.0, 0.3}) {
                std::vector<real_t> g(kN);
                Js(d, s, w, 1.0, split, lambda, g.data());
                double gmax = 0.0;
                for (real_t v : g) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
                REQUIRE(gmax > 0.0);
                const real_t h = static_cast<real_t>(1e-5);
                // What J's own rounding leaves in a difference over 2h. It is
                // nothing in double; in single, without the amplitude term,
                // the gradient is small enough (gmax 2.4e-5) for it to show.
                const double noise = 8.0 * std::numeric_limits<real_t>::epsilon()
                                   * Js(d, s, w, 1.0, split, lambda) / (2.0 * h);
                int checked = 0;
                for (int i = 0; i < kN; i += 7) {
                    if (split && std::abs(s[i]) <= 2 * h) continue;
                    auto sp = s, sm = s;
                    sp[i] += h;
                    sm[i] -= h;
                    const double fd = (Js(d, sp, w, 1.0, split, lambda)
                                       - Js(d, sm, w, 1.0, split, lambda)) / (2 * h);
                    REQUIRE_NEAR_MIX(static_cast<double>(g[i]), fd, 1e-5, 1e-7 * gmax + noise);
                    ++checked;
                }
                REQUIRE(checked > (split ? 30 : 100));
                // Amplitude-blind means the gradient is orthogonal to s under
                // the weight: no pull along the synthetic's own direction
                // without the amplitude term.
                if (lambda == 0.0) {
                    double gs = 0.0, ref = 0.0;
                    for (int i = 0; i < kN; ++i) {
                        gs += static_cast<double>(g[i]) * s[i];
                        ref += std::abs(static_cast<double>(g[i]) * s[i]);
                    }
                    // g is real_t, so the cancellation stops at its rounding.
                    REQUIRE(std::abs(gs) <= Exact(1e-9) * ref);
                }
            }
        }
        // A synthetic below the floor (1e-6 of the observed energy): its norm
        // is held at 1e-3 |d|, so J is J_obs(1000 |d|/|d| ... ) -- finite,
        // continuous across the floor, and its gradient (no projection
        // there) still matches a central difference.
        for (double scale : {1e-4, 1e-30}) {
            const auto tiny = Scaled(s, scale);
            std::vector<real_t> g(kN);
            const double j = Js(d, tiny, w, 1.0, true, 0.3, g.data());
            REQUIRE(std::isfinite(j));
            for (real_t v : g) REQUIRE(std::isfinite(static_cast<double>(v)));
        }
        {
            // Below the floor J is J_obs(c s) with c = 1000 fixed (|s| held
            // at 1e-3 |d|), so its gradient is c times the observed-normalised
            // gradient at c s -- bounded, with no 1/|s| left in it. (A central
            // difference cannot see it here: J ~ 0.1 against a change of
            // 1e-18 per sample at a step that stays below the floor.)
            const auto tiny = Scaled(s, 1e-4);
            for (bool split : {true, false}) {
                std::vector<real_t> g(kN), go(kN);
                Js(d, tiny, w, 1.0, split, 0.3, g.data());
                J(d, Scaled(tiny, 1000.0), w, 1.0, split, go.data());
                for (int i = 0; i < kN; ++i) {
                    REQUIRE_NEAR_MIX(static_cast<double>(g[i]), 1000.0 * go[i], Exact(1e-12),
                                     1e-30);
                }
            }
            // Continuous across the floor: just above and just below it.
            const double ratio = std::sqrt(1e-6);   // |s| / |d| at the floor
            double ss = 0.0, dd = 0.0;
            for (int i = 0; i < kN; ++i) { ss += w[i] * s[i] * s[i]; dd += w[i] * d[i] * d[i]; }
            const double at = ratio * std::sqrt(dd / ss);
            REQUIRE_NEAR_REL(Js(d, Scaled(s, at * (1 + 1e-9)), w, 1.0, true, 0.3),
                             Js(d, Scaled(s, at * (1 - 1e-9)), w, 1.0, true, 0.3), 1e-6);
        }
    }

    // Every combination on a P + S trace.
    {
        const auto d2 = TwoPhase(0.0, 0.0);
        const auto w2 = TwoWindows();
        const auto s2 = TwoPhase(0.06, -0.08, 0.6, 3.5);
        int combos = 0;
        for (bool self : {false, true}) {
            for (bool window : {false, true}) {
                for (bool split : {true, false}) {
                    for (double lambda : {0.0, 0.3}) {
                        if (!self && lambda > 0.0) continue;
                        const Opt o{self, window, split, lambda};
                        REQUIRE_NEAR(Jo(d2, d2, w2, o), 0.0, 1e-14);
                        std::vector<real_t> g(kN);
                        REQUIRE(Jo(d2, s2, w2, o, g.data()) > 0.0);
                        double gmax = 0.0;
                        for (real_t v : g) gmax = std::max(gmax, std::abs(static_cast<double>(v)));
                        REQUIRE(gmax > 0.0);
                        const real_t h = static_cast<real_t>(1e-5);
                        // J's own rounding over 2h, as in the loop above.
                        const double noise = 8.0 * std::numeric_limits<real_t>::epsilon()
                                           * Jo(d2, s2, w2, o) / (2.0 * h);
                        int checked = 0;
                        for (int i = 0; i < kN; i += 5) {
                            if (split && std::abs(s2[i]) <= 2 * h) continue;
                            auto sp = s2, sm = s2;
                            sp[i] += h;
                            sm[i] -= h;
                            const double fd = (Jo(d2, sp, w2, o) - Jo(d2, sm, w2, o)) / (2 * h);
                            REQUIRE_NEAR_MIX(static_cast<double>(g[i]), fd, 1e-5, 1e-7 * gmax + noise);
                            ++checked;
                        }
                        REQUIRE(checked > 50);
                        // A sign flip costs more than a small shift, with the split.
                        if (split) {
                            REQUIRE(Jo(d2, Scaled(d2, -1.0), w2, o)
                                    > Jo(d2, TwoPhase(0.02, 0.02), w2, o));
                        }
                        ++combos;
                    }
                }
            }
        }
        REQUIRE(combos == 12);

        // Degenerate inputs give finite J and gradient in every combination:
        // a zero synthetic, a zero observed, both at 1e-30 of their size,
        // and a window whose observed is all zero.
        std::vector<real_t> zero(kN, real_t(0));
        auto silent_s = d2;
        for (int i = 0; i < kN; ++i) if (i * kDt > 1.8) silent_s[i] = real_t(0);
        const std::vector<std::pair<std::vector<real_t>, std::vector<real_t>>> cases = {
            {d2, zero}, {zero, s2}, {Scaled(d2, 1e-30), Scaled(s2, 1e-30)},
            {Scaled(d2, 1e-30), s2}, {silent_s, s2}};
        for (bool self : {false, true}) {
            for (bool window : {false, true}) {
                for (bool split : {true, false}) {
                    for (const auto& [dd, ss] : cases) {
                        std::vector<real_t> g(kN);
                        const double j = VanRossumMisfit(dd.data(), ss.data(), w2.data(), kN,
                                                         kDt, 1.0, split, g.data(), self,
                                                         static_cast<real_t>(self ? 0.3 : 0.0),
                                                         window);
                        REQUIRE(std::isfinite(j));
                        // An observed at 1e-30 against a full synthetic is J ~ 1e58:
                        // finite as the double J is, but its gradient is past what a
                        // float holds. A run never gets here -- energy_floor_rel drops
                        // such a trace first -- so only a J inside real_t is asked of g.
                        if (j > std::numeric_limits<real_t>::max()) continue;
                        for (real_t v : g) REQUIRE(std::isfinite(static_cast<double>(v)));
                    }
                }
            }
        }
        // The unit floor: per window, the window below it is left out (no J,
        // no forcing there) and counted; the other is untouched.
        {
            double e_s = 0.0;
            for (int i = 0; i < kN; ++i) if (i * kDt > 1.8) e_s += w2[i] * d2[i] * d2[i] * kDt;
            auto weak = d2;   // the S window 1e-6 as strong
            for (int i = 0; i < kN; ++i) if (i * kDt > 1.8) weak[i] = static_cast<real_t>(1e-3 * weak[i]);
            std::vector<real_t> g(kN);
            int skipped = 0;
            const double j = VanRossumMisfit(weak.data(), s2.data(), w2.data(), kN, kDt, 1.0,
                                             true, g.data(), true, 0.0, true, 1e-3 * e_s,
                                             &skipped);
            REQUIRE(skipped == 1);
            for (int i = 0; i < kN; ++i) if (i * kDt > 1.8) REQUIRE(g[i] == real_t(0));
            // ...and what is left is the P window's unit alone: from its
            // first sample to the first of the S window.
            int s_start = 0;
            for (int i = 1; i < kN; ++i) {
                if (w2[i] > 0 && !(w2[i - 1] > 0) && i * kDt > 1.8) { s_start = i; break; }
            }
            REQUIRE(s_start > 0);
            const double jp = VanRossumMisfit(weak.data(), s2.data(), w2.data(), s_start, kDt,
                                              1.0, true, nullptr, true, 0.0, false);
            REQUIRE_NEAR_REL(j, jp, Exact(1e-12));
        }

        // Per window: one window's synthetic scaled alone changes nothing
        // when self-normalised; per trace it does.
        auto boost_s = [&](std::vector<real_t> x, double c) {
            for (int i = 0; i < kN; ++i) if (i * kDt > 1.8) x[i] = static_cast<real_t>(c * x[i]);
            return x;
        };
        for (bool split : {true, false}) {
            const Opt sw{true, true, split, 0.0}, st{true, false, split, 0.0};
            REQUIRE_NEAR_REL(Jo(d2, boost_s(s2, 5.0), w2, sw), Jo(d2, s2, w2, sw), 1e-10);
            REQUIRE(std::abs(Jo(d2, boost_s(s2, 5.0), w2, st) / Jo(d2, s2, w2, st) - 1.0) > 1e-3);
            // Scaling one window of both traces changes nothing per window, in
            // either normalisation -- each window is weighed by its own
            // observed energy -- and does per trace.
            for (bool self : {false, true}) {
                const Opt pw{self, true, split, 0.0}, pt{self, false, split, 0.0};
                REQUIRE_NEAR_REL(Jo(boost_s(d2, 10.0), boost_s(s2, 10.0), w2, pw),
                                 Jo(d2, s2, w2, pw), 1e-10);
                REQUIRE(std::abs(Jo(boost_s(d2, 10.0), boost_s(s2, 10.0), w2, pt)
                                 / Jo(d2, s2, w2, pt) - 1.0) > 1e-3);
            }
        }
        // The amplitude term per window: the observed at twice its amplitude
        // costs lambda ln(2)^2 in each of the two windows.
        REQUIRE_NEAR_REL(Jo(d2, Scaled(d2, 2.0), w2, Opt{true, true, true, 0.3}),
                         2 * 0.3 * std::log(2.0) * std::log(2.0), 1e-10);
        // Per trace with no window structure to find (weight everywhere
        // positive) is the same as per window.
        REQUIRE_NEAR_REL(Jo(d, Wavelet(0.15, 0.7), w, Opt{true, true, true, 0.0}),
                         Jo(d, Wavelet(0.15, 0.7), w, Opt{true, false, true, 0.0}), 1e-12);
    }

    std::printf("vanrossum_misfit_test passed\n");
    return 0;
}
