// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file VanRossumMisfit.cpp
 * @brief vanrossum misfit of one component trace; see VanRossumMisfit.hpp.
 */

#include "srcrecv/VanRossumMisfit.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace SEM {

namespace {
// Weighted synthetic energy, relative to the observed, that the
// self-normalised misfit's denominator never goes below: |s| is replaced by
// max(|s|, 1e-3 |d|), so a synthetic with almost no energy in the unit is
// not blown up by 1/|s| (at most 1000x) and J stays continuous.
constexpr double kSyntheticFloor = 1.0e-6;

// y = F x, the causal exponential smoother, in place.
void Smooth(std::vector<double>& x, double a) {
    double y = 0.0;
    for (double& v : x) {
        y = (1.0 - a) * v + a * y;
        v = y;
    }
}

// z = F^T g, the same recursion run backwards, in place.
void SmoothTranspose(std::vector<double>& g, double a) {
    double z = 0.0;
    for (auto it = g.rbegin(); it != g.rend(); ++it) {
        z = (1.0 - a) * *it + a * z;
        *it = z;
    }
}

// J with the synthetic and the observed both divided by the observed norm
// (the original definition); see VanRossumMisfit.hpp.
double ObservedNormalised(const real_t* d, const real_t* s, const real_t* w, int n,
                          real_t dt, real_t tau, bool polarity_split, real_t* grad) {
    if (grad) std::fill(grad, grad + n, real_t(0));
    if (n <= 0) return 0.0;

    double dd = 0.0;
    for (int t = 0; t < n; ++t) dd += static_cast<double>(w[t]) * d[t] * d[t] * dt;
    if (!(dd > 0.0)) return 0.0;
    const double inv = 1.0 / std::sqrt(dd);
    const double a = std::exp(-static_cast<double>(dt) / tau);

    std::vector<double> sw(n), dw(n);
    for (int t = 0; t < n; ++t) {
        const double r = std::sqrt(std::max(static_cast<double>(w[t]), 0.0));
        sw[t] = r * s[t];
        dw[t] = r * d[t];
    }

    double J = 0.0;
    const int parts = polarity_split ? 2 : 1;
    for (int p = 0; p < parts; ++p) {
        const double sign = (p == 0) ? 1.0 : -1.0;
        std::vector<double> y(n);
        for (int t = 0; t < n; ++t) {
            y[t] = polarity_split
                ? (std::max(sign * sw[t], 0.0) - std::max(sign * dw[t], 0.0)) * inv
                : (sw[t] - dw[t]) * inv;
        }
        Smooth(y, a);
        for (int t = 0; t < n; ++t) J += 0.5 * y[t] * y[t] * dt;
        if (!grad) continue;
        for (int t = 0; t < n; ++t) y[t] *= dt;
        SmoothTranspose(y, a);
        for (int t = 0; t < n; ++t) {
            const double r = std::sqrt(std::max(static_cast<double>(w[t]), 0.0)) * inv;
            const double active = polarity_split ? ((sign * sw[t] > 0.0) ? sign : 0.0) : 1.0;
            grad[t] += static_cast<real_t>(r * active * y[t]);
        }
    }
    return J;
}

// The Gauss-Newton term of ObservedNormalised at s along ds: with r = F x(s)
// the residual, R = F Dx its derivative (Dx the active polarity mask, from s),
// returns 1/2 |R ds|^2 dt and, in hds, R^T R ds dt -- the gradient code above
// with x replaced by Dx ds.
double ObservedNormalisedGN(const real_t* d, const real_t* s, const real_t* ds,
                            const real_t* w, int n, real_t dt, real_t tau,
                            bool polarity_split, real_t* hds) {
    std::fill(hds, hds + n, real_t(0));
    if (n <= 0) return 0.0;
    double dd = 0.0;
    for (int t = 0; t < n; ++t) dd += static_cast<double>(w[t]) * d[t] * d[t] * dt;
    if (!(dd > 0.0)) return 0.0;
    const double inv = 1.0 / std::sqrt(dd);
    const double a = std::exp(-static_cast<double>(dt) / tau);

    double J = 0.0;
    const int parts = polarity_split ? 2 : 1;
    for (int p = 0; p < parts; ++p) {
        const double sign = (p == 0) ? 1.0 : -1.0;
        std::vector<double> y(n), active(n);
        for (int t = 0; t < n; ++t) {
            const double r = std::sqrt(std::max(static_cast<double>(w[t]), 0.0));
            active[t] = polarity_split ? ((sign * r * s[t] > 0.0) ? sign : 0.0) : 1.0;
            y[t] = active[t] * r * ds[t] * inv;
        }
        Smooth(y, a);
        for (int t = 0; t < n; ++t) J += 0.5 * y[t] * y[t] * dt;
        for (int t = 0; t < n; ++t) y[t] *= dt;
        SmoothTranspose(y, a);
        for (int t = 0; t < n; ++t) {
            const double r = std::sqrt(std::max(static_cast<double>(w[t]), 0.0)) * inv;
            hds[t] += static_cast<real_t>(r * active[t] * y[t]);
        }
    }
    return J;
}

// Whether a unit is left out by the energy floor; see Unit().
bool BelowFloor(const real_t* d, const real_t* w, int n, real_t dt, double min_energy) {
    if (!(min_energy > 0.0)) return false;
    double e = 0.0;
    bool weighted = false;
    for (int t = 0; t < n; ++t) {
        e += static_cast<double>(w[t]) * d[t] * d[t] * dt;
        weighted = weighted || w[t] > real_t(0);
    }
    return weighted && e < min_energy;
}

// The Gauss-Newton term of one unit. J_self(s) = J_obs(c(s) s) + lambda lr^2:
// the residual of the first part is linearised through u = c s, du = c P ds,
// P ds = ds - s <s, ds>_w / |s|^2 (du = c ds below the floor, where c is a
// constant), and the amplitude term's residual sqrt(2 lambda) lr through
// d lr = <s, ds>_w / |s|^2 (0 below the floor).
double UnitGN(const real_t* d, const real_t* s, const real_t* ds, const real_t* w,
              int n, real_t dt, real_t tau, bool polarity_split, real_t* hds,
              bool self_normalize, real_t amplitude_weight, double min_energy) {
    std::fill(hds, hds + n, real_t(0));
    if (n <= 0 || BelowFloor(d, w, n, dt, min_energy)) return 0.0;
    if (!self_normalize) {
        return ObservedNormalisedGN(d, s, ds, w, n, dt, tau, polarity_split, hds);
    }
    double dd = 0.0, ss = 0.0, sds = 0.0;
    for (int t = 0; t < n; ++t) {
        dd += static_cast<double>(w[t]) * d[t] * d[t] * dt;
        ss += static_cast<double>(w[t]) * s[t] * s[t] * dt;
        sds += static_cast<double>(w[t]) * s[t] * ds[t] * dt;
    }
    if (!(dd > 0.0)) return 0.0;
    const bool floored = !(ss > kSyntheticFloor * dd);
    const double se = floored ? kSyntheticFloor * dd : ss;
    const double c = std::sqrt(dd / se);
    const double proj = floored ? 0.0 : sds / ss;
    std::vector<real_t> u(n), du(n), g(n);
    for (int t = 0; t < n; ++t) {
        u[t] = static_cast<real_t>(c * s[t]);
        du[t] = static_cast<real_t>(c * (ds[t] - s[t] * proj));
    }
    double J = ObservedNormalisedGN(d, u.data(), du.data(), w, n, dt, tau,
                                    polarity_split, g.data());
    // d lr = proj; the amplitude residual sqrt(2 lambda) lr.
    const double lam = static_cast<double>(amplitude_weight);
    J += lam * proj * proj;
    double gs = 0.0;
    for (int t = 0; t < n; ++t) gs += static_cast<double>(g[t]) * s[t];
    for (int t = 0; t < n; ++t) {
        const double ws = floored ? 0.0 : static_cast<double>(w[t]) * s[t] * dt / ss;
        hds[t] = static_cast<real_t>(c * (g[t] - ws * gs) + 2.0 * lam * proj * ws);
    }
    return J;
}

// Window k owns the samples from its first one up to the first of window
// k + 1; see VanRossumMisfit().
std::vector<int> WindowStarts(const real_t* w, int n) {
    std::vector<int> starts;
    for (int t = 0; t < n; ++t) {
        if (w[t] > real_t(0) && (t == 0 || !(w[t - 1] > real_t(0)))) starts.push_back(t);
    }
    return starts;
}

// One normalisation unit: the trace, or one window of it.
double Unit(const real_t* d, const real_t* s, const real_t* w, int n,
            real_t dt, real_t tau, bool polarity_split, real_t* grad,
            bool self_normalize, real_t amplitude_weight, double min_energy,
            int* skipped) {
    if (n <= 0) return 0.0;
    // A unit whose weighted observed energy is below the floor is left out:
    // dividing by its norm would make noise count as much as signal.
    if (BelowFloor(d, w, n, dt, min_energy)) {
        if (grad) std::fill(grad, grad + n, real_t(0));
        if (skipped) ++*skipped;
        return 0.0;
    }
    if (!self_normalize) {
        return ObservedNormalised(d, s, w, n, dt, tau, polarity_split, grad);
    }
    if (grad) std::fill(grad, grad + n, real_t(0));
    if (n <= 0) return 0.0;
    double dd = 0.0, ss = 0.0;
    for (int t = 0; t < n; ++t) {
        dd += static_cast<double>(w[t]) * d[t] * d[t] * dt;
        ss += static_cast<double>(w[t]) * s[t] * s[t] * dt;
    }
    if (!(dd > 0.0)) return 0.0;
    // J_self(s) = J_obs(c s), c = |d| / max(|s|, floor). Above the floor the
    // chain rule through c gives the projection; below it c is a constant and
    // the gradient is c g, bounded by the floor.
    const bool floored = !(ss > kSyntheticFloor * dd);
    const double se = floored ? kSyntheticFloor * dd : ss;
    const double c = std::sqrt(dd / se);
    std::vector<real_t> u(n), g(grad ? n : 0);
    for (int t = 0; t < n; ++t) u[t] = static_cast<real_t>(c * s[t]);
    double J = ObservedNormalised(d, u.data(), w, n, dt, tau, polarity_split,
                                  grad ? g.data() : nullptr);
    const double lr = 0.5 * std::log(se / dd);          // ln(|s| / |d|), floored
    J += static_cast<double>(amplitude_weight) * lr * lr;
    if (grad) {
        double gs = 0.0;
        for (int t = 0; t < n; ++t) gs += static_cast<double>(g[t]) * s[t];
        const double amp = 2.0 * static_cast<double>(amplitude_weight) * lr;
        for (int t = 0; t < n; ++t) {
            const double ws = floored ? 0.0 : static_cast<double>(w[t]) * s[t] * dt / ss;
            grad[t] = static_cast<real_t>(c * (g[t] - ws * gs) + amp * ws);
        }
    }
    return J;
}
}  // namespace

double VanRossumMisfit(const real_t* d, const real_t* s, const real_t* w, int n,
                       real_t dt, real_t tau, bool polarity_split, real_t* grad,
                       bool self_normalize, real_t amplitude_weight, bool per_window,
                       double min_unit_energy, int* skipped_units) {
    MFEM_VERIFY(tau > real_t(0) && dt > real_t(0),
                "VanRossumMisfit: tau and dt must be positive");
    MFEM_VERIFY(amplitude_weight >= real_t(0),
                "VanRossumMisfit: amplitude_weight must be non-negative");
    if (!per_window) {
        return Unit(d, s, w, n, dt, tau, polarity_split, grad, self_normalize,
                    amplitude_weight, min_unit_energy, skipped_units);
    }
    if (grad) std::fill(grad, grad + n, real_t(0));
    // Windows: the runs of samples with a positive weight. Window k owns the
    // samples from its first one up to the first of window k + 1 (the last up
    // to the trace end), so its smoothed tail stays its own and the units
    // partition the trace; the smoother starts afresh in each.
    const std::vector<int> starts = WindowStarts(w, n);
    double J = 0.0;
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const int a = starts[k];
        const int b = (k + 1 < starts.size()) ? starts[k + 1] : n;
        J += Unit(d + a, s + a, w + a, b - a, dt, tau, polarity_split,
                  grad ? grad + a : nullptr, self_normalize, amplitude_weight,
                  min_unit_energy, skipped_units);
    }
    return J;
}

double VanRossumGaussNewton(const real_t* d, const real_t* s, const real_t* ds,
                            const real_t* w, int n, real_t dt, real_t tau,
                            bool polarity_split, real_t* hds, bool self_normalize,
                            real_t amplitude_weight, bool per_window,
                            double min_unit_energy) {
    MFEM_VERIFY(tau > real_t(0) && dt > real_t(0),
                "VanRossumGaussNewton: tau and dt must be positive");
    MFEM_VERIFY(amplitude_weight >= real_t(0),
                "VanRossumGaussNewton: amplitude_weight must be non-negative");
    if (!per_window) {
        return UnitGN(d, s, ds, w, n, dt, tau, polarity_split, hds, self_normalize,
                      amplitude_weight, min_unit_energy);
    }
    std::fill(hds, hds + n, real_t(0));
    const std::vector<int> starts = WindowStarts(w, n);
    double J = 0.0;
    for (std::size_t k = 0; k < starts.size(); ++k) {
        const int a = starts[k];
        const int b = (k + 1 < starts.size()) ? starts[k + 1] : n;
        J += UnitGN(d + a, s + a, ds + a, w + a, b - a, dt, tau, polarity_split,
                    hds + a, self_normalize, amplitude_weight, min_unit_energy);
    }
    return J;
}

}  // namespace SEM
