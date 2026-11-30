// SPDX-License-Identifier: GPL-3.0-or-later
// observed_resampler_alias_test -- what the Lanczos resampler passes and what
// it folds back, against the ratio of the two steps.
//
// Synthetics are written on an observation file's grid, which is usually
// coarser than the run's (dt_obs = R dt_run). The kernel is stretched by R,
// a windowed sinc cut at the coarse grid's Nyquist f_N. Measured here for a
// range of R: the gain of a tone below f_N, and the amplitude a tone above
// f_N leaves at its alias 2 f_N - f.

#include "srcrecv/ObservedResampler.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#include "Require.hpp"

using SEM::ObservedResampler;
using SEM::real_t;

namespace {

/// Least-squares amplitude of a tone of frequency f in x (grid dt), away
/// from the ends.
double Amplitude(const std::vector<real_t>& x, double dt, double f, int skip) {
    double cc = 0, ss = 0, cs = 0, xc = 0, xs = 0;
    for (int i = skip; i < static_cast<int>(x.size()) - skip; ++i) {
        const double c = std::cos(2 * M_PI * f * i * dt), s = std::sin(2 * M_PI * f * i * dt);
        cc += c * c; ss += s * s; cs += c * s; xc += x[i] * c; xs += x[i] * s;
    }
    const double det = cc * ss - cs * cs;
    return std::hypot((xc * ss - xs * cs) / det, (xs * cc - xc * cs) / det);
}

/// The coarse grid's response to a tone at q f_N on a grid R times finer:
/// its gain below f_N, the amplitude left at its alias above.
double Response(double R, double q) {
    const double dt = 1.0, fN = 0.5 / dt, f = q * fN, fine = dt / R;
    const int n = 3000, n_src = static_cast<int>(n * R) + 64;
    std::vector<real_t> src(static_cast<size_t>(n_src)), dst(static_cast<size_t>(n));
    for (int i = 0; i < n_src; ++i) { src[i] = std::sin(2 * M_PI * f * i * fine + 0.3); }
    ObservedResampler::Resample(src.data(), n_src, fine, 0, dst.data(), n, dt, 0,
                                ObservedResampler::Method::Lanczos, 8);
    return Amplitude(dst, dt, q < 1 ? f : 2 * fN - f, 100);
}

}  // namespace

int main() {
    const double ratios[] = {1.5, 2.0, 3.0, 4.0, 7.3, 10.0};
    const double qs[] = {0.5, 0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.5};
    std::printf("gain below f_N / leak at the alias above it, by R = dt_obs / dt_run\n");
    std::printf("   R ");
    for (double q : qs) { std::printf("  %5.2f fN", q); }
    std::printf("\n");
    for (double R : ratios) {
        std::printf("%5.1f", R);
        for (double q : qs) {
            const double r = Response(R, q);
            std::printf("  %8.5f", r);
            // The kernel scales with R, so its response does not depend on it.
            REQUIRE(std::abs(r - Response(2.0, q)) < 2e-3);
            // Below 0.8 f_N a tone keeps its amplitude to 1.2%; from 1.2 f_N
            // up at most 1.2% of it is folded back. Between the two is the
            // window's transition: 0.9 f_N keeps 90%, 1.05 f_N folds 27%.
            if (q <= 0.8) { REQUIRE(std::abs(r - 1.0) < 1.2e-2); }
            if (q >= 1.2) { REQUIRE(r < 1.2e-2); }
        }
        std::printf("\n");
    }
    return 0;
}
