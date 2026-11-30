// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConstantQFit.cpp
 * @brief The least-squares fit of a constant Q, its cache and its diagnostic
 */

#include "material/attenuation/ConstantQFit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace SEM {

namespace {

using Vec = std::vector<double>;

/// n values from a to b in geometric progression; their middle if n is 1.
Vec Geometric(double a, double b, int n) {
    if (n == 1) { return {std::sqrt(a * b)}; }
    Vec v(n);
    for (int i = 0; i < n; ++i) { v[i] = a * std::pow(b / a, double(i) / (n - 1)); }
    return v;
}

/// Im of i x / (1 + i x): the loss of one mechanism at x = omega tau. Re is x
/// times it.
double Loss(double x) { return x / (1.0 + x * x); }

/**
 * The part of the fit that Q does not enter, for one (N, f_min, f_max).
 *
 * With e = 1/Q the equations are (D - e E) kappa = e 1, where row k and column
 * l of D and E are Loss(x) and x Loss(x) at x = omega_k tau_l. In y = R kappa,
 * D = P R with P orthonormal, they are (P - e W) y = e 1 with W = E R^-1,
 * whose normal equations
 *
 *     (I - e B + e^2 C) y = e (g - e h),
 *     B = P^T W + W^T P,  C = W^T W,  g = P^T 1,  h = W^T 1
 *
 * stay close to the identity however close to dependent the columns of D are.
 * A fit at a new Q is then one small Cholesky solve; its derivative in e is
 * another right-hand side.
 */
struct Band {
    int n;
    double f_min, f_max;
    Vec tau;             ///< relaxation times
    Vec mid;             ///< x Loss(x) at the middle of the band
    Vec r, b, c, g, h;   ///< above; matrices by rows, b and c their lower half
    Vec chol;            ///< Cholesky factor, its diagonal inverted
    Vec kappa, dkappa;   ///< what Solve found

    Band(int N, double f_lo, double f_hi)
        : n(N), f_min(f_lo), f_max(f_hi), tau(N), mid(N), r(N * N), b(N * N),
          c(N * N), g(N), h(N), chol(N * N), kappa(N), dkappa(N) {
        const double lo = 2.0 * M_PI * f_lo, hi = 2.0 * M_PI * f_hi;
        const Vec theta = Geometric(lo, hi, N);
        const Vec omega = Geometric(lo, hi, std::max(3, 2 * N - 1));
        const int m = static_cast<int>(omega.size());
        // Columns of P and W, over the m frequencies.
        std::vector<Vec> p(N, Vec(m)), w(N, Vec(m));
        for (int l = 0; l < N; ++l) {
            tau[l] = 1.0 / theta[l];
            const double x0 = std::sqrt(lo * hi) * tau[l];
            mid[l] = x0 * Loss(x0);
            for (int k = 0; k < m; ++k) {
                const double x = omega[k] * tau[l];
                p[l][k] = Loss(x);
                w[l][k] = x * Loss(x);
            }
        }
        auto dot = [](const Vec& u, const Vec& v) {
            double s = 0.0;
            for (size_t k = 0; k < u.size(); ++k) { s += u[k] * v[k]; }
            return s;
        };
        for (int l = 0; l < N; ++l) {
            for (int pass = 0; pass < 2; ++pass) {   // orthogonal to rounding
                for (int j = 0; j < l; ++j) {
                    const double t = dot(p[j], p[l]);
                    r[j * N + l] += t;
                    for (int k = 0; k < m; ++k) { p[l][k] -= t * p[j][k]; }
                }
            }
            const double length = std::sqrt(dot(p[l], p[l]));
            r[l * N + l] = length;
            for (int k = 0; k < m; ++k) {
                for (int j = 0; j < l; ++j) { w[l][k] -= r[j * N + l] * w[j][k]; }
                g[l] += p[l][k] /= length;
                h[l] += w[l][k] /= length;
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                b[i * N + j] = dot(p[i], w[j]) + dot(w[i], p[j]);
                c[i * N + j] = dot(w[i], w[j]);
            }
        }
    }

    /// kappa at 1/Q = e, and dkappa = d kappa / de if asked for.
    void Solve(double e, bool derivative) {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                const int ij = i * n + j;
                double s = (i == j) - e * (b[ij] - e * c[ij]);
                for (int k = 0; k < j; ++k) { s -= chol[i * n + k] * chol[j * n + k]; }
                chol[ij] = i == j ? 1.0 / std::sqrt(s) : s * chol[j * n + j];
            }
            kappa[i] = e * (g[i] - e * h[i]);
        }
        Cholesky(kappa);   // y, until the end
        if (derivative) {
            for (int i = 0; i < n; ++i) {
                dkappa[i] = g[i] - 2.0 * e * h[i];
                for (int j = 0; j < n; ++j) {
                    const int ij = i >= j ? i * n + j : j * n + i;
                    dkappa[i] += (b[ij] - 2.0 * e * c[ij]) * kappa[j];
                }
            }
            Cholesky(dkappa);
            BackSubstitute(dkappa);
        }
        BackSubstitute(kappa);
    }

    void Cholesky(Vec& v) const {
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < i; ++k) { v[i] -= chol[i * n + k] * v[k]; }
            v[i] *= chol[i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            for (int k = i + 1; k < n; ++k) { v[i] -= chol[k * n + i] * v[k]; }
            v[i] *= chol[i * n + i];
        }
    }

    void BackSubstitute(Vec& v) const {
        for (int i = n - 1; i >= 0; --i) {
            for (int k = i + 1; k < n; ++k) { v[i] -= r[i * n + k] * v[k]; }
            v[i] /= r[i * n + i];
        }
    }
};

/// Made once per band: a run has one, or one per domain.
Band& BandFor(int N, double f_min, double f_max) {
    static std::vector<Band> bands;
    for (Band& b : bands) {
        if (b.n == N && b.f_min == f_min && b.f_max == f_max) { return b; }
    }
    if (N < 1 || !(f_min > 0.0) || !(f_max > f_min)) {
        throw std::invalid_argument("constant-Q fit: " + std::to_string(N)
            + " mechanisms over [" + std::to_string(f_min) + ", "
            + std::to_string(f_max) + "] Hz");
    }
    return bands.emplace_back(N, f_min, f_max);
}

void Fit(QFit& out, int N, double Q, double f_min, double f_max, bool derivatives) {
    if (!(Q > 0.0)) {
        throw std::invalid_argument("constant-Q fit: Q must be positive, got "
                                    + std::to_string(Q));
    }
    Band& band = BandFor(N, f_min, f_max);
    band.Solve(1.0 / Q, derivatives);

    // Over M_R: M_U = 1 + sum kappa, which is S/N too, and Re M(omega0) =
    // 1 + sum kappa mid; their derivatives in 1/Q.
    double mu = 1.0, re = 1.0, dmu = 0.0, dre = 0.0;
    for (int l = 0; l < N; ++l) {
        mu += band.kappa[l];
        re += band.kappa[l] * band.mid[l];
        dmu += band.dkappa[l];
        dre += band.dkappa[l] * band.mid[l];
    }
    out.unrelaxed_correction = real_t(mu / re);
    out.d_unrelaxed_correction_d_qinv =
        derivatives ? real_t((dmu * re - mu * dre) / (re * re)) : real_t(0);
    out.qinv_derivatives = derivatives;

    for (auto* v : {&out.tau_sigma, &out.tau_epsilon, &out.phi, &out.beta,
                    &out.norm_factor}) {
        v->resize(N);
    }
    for (auto* v : {&out.d_tau_epsilon_d_qinv, &out.d_norm_factor_d_qinv}) {
        v->resize(derivatives ? N : 0);
    }
    for (int l = 0; l < N; ++l) {
        const double tau = band.tau[l], beta = N * band.kappa[l];
        out.tau_sigma[l] = real_t(tau);
        out.tau_epsilon[l] = real_t(tau * (1.0 + beta));
        out.phi[l] = real_t(beta / (1.0 + beta));
        out.beta[l] = real_t(beta);
        out.norm_factor[l] = real_t(band.kappa[l] / (tau * mu));
        if (derivatives) {
            const double dk = band.dkappa[l];
            out.d_tau_epsilon_d_qinv[l] = real_t(tau * N * dk);
            out.d_norm_factor_d_qinv[l] =
                real_t((dk * mu - band.kappa[l] * dmu) / (mu * mu * tau));
        }
    }
}

/// The cache: a key may be in any of the kWays places of its set, and a new
/// one takes the place of one there when they are full.
struct CacheEntry {
    int N = 0;   ///< 0: empty
    bool derivatives = false;
    double q = 0.0, f_min = 0.0, f_max = 0.0;
    QFit fit;

    bool Is(int n, double q_, double lo, double hi, bool d) const {
        return N == n && q == q_ && f_min == lo && f_max == hi && derivatives == d;
    }
};

constexpr int kWays = 4;
std::array<CacheEntry, 4096> cache;
size_t cache_hits = 0, cache_misses = 0;

CacheEntry* CacheSet(double q, double f_min, int N, bool derivatives) {
    std::uint64_t a, b;
    std::memcpy(&a, &q, sizeof a);
    std::memcpy(&b, &f_min, sizeof b);
    const std::uint64_t mixed =
        (a ^ (b << 1) ^ std::uint64_t(2 * N + derivatives)) * 0x9E3779B97F4A7C15ULL;
    return &cache[(mixed >> 54) * kWays];   // 1024 sets
}

const std::vector<real_t>& WithDerivatives(const QFit& p, const std::vector<real_t>& v) {
    if (!p.qinv_derivatives) {
        throw std::invalid_argument(
            "constant-Q fit: made without its derivatives in 1/Q, which are read here");
    }
    return v;
}

}  // namespace

const std::vector<real_t>& NormFactors(const QFit& p) {
    return WithDerivatives(p, p.norm_factor);
}

const std::vector<real_t>& DNormFactorDQinv(const QFit& p) {
    return WithDerivatives(p, p.d_norm_factor_d_qinv);
}

QFit FitConstantQ(int N, real_t Q, real_t f_min, real_t f_max, bool derivatives) {
    QFit fit;
    Fit(fit, N, Q, f_min, f_max, derivatives);
    return fit;
}

void FitConstantQCached(QFit& out, int N, real_t Q, real_t f_min, real_t f_max,
                        bool derivatives) {
    const double q = std::round(double(Q) * 1.0e6);
    CacheEntry* set = CacheSet(q, f_min, N, derivatives);
    for (int w = 0; w < kWays; ++w) {
        if (set[w].Is(N, q, f_min, f_max, derivatives)) {
            ++cache_hits;
            out = set[w].fit;
            return;
        }
    }
    CacheEntry* e = std::find_if(set, set + kWays, [](const CacheEntry& c) { return c.N == 0; });
    if (e == set + kWays) { e = set + cache_misses % kWays; }
    ++cache_misses;
    e->N = 0;   // should the fit throw
    Fit(e->fit, N, Q, f_min, f_max, derivatives);
    e->derivatives = derivatives;
    e->q = q;
    e->f_min = f_min;
    e->f_max = f_max;
    e->N = N;
    out = e->fit;
}

void ClearQFitCache() {
    cache.fill({});
    cache_hits = cache_misses = 0;
}

std::pair<size_t, size_t> QFitCacheStats() { return {cache_hits, cache_misses}; }

void WriteQApproximationFile(const std::string& filepath, int N, real_t Qkappa,
                             real_t Qmu, real_t f0) {
    const double f_min = QFitBandMin(f0), f_max = QFitBandMax(f0);
    const Vec freq = Geometric(f_min, f_max, 201);
    struct Channel {
        const char* name;
        double q;
        QFit fit;
        Vec qinv;
        double rms;   // of Q times 1/Q against 1, per cent
    };
    std::vector<Channel> channels;
    auto add = [&](const char* name, real_t q) {
        Channel c{name, double(q), FitConstantQ(N, q, f_min, f_max, false), {}, 0.0};
        for (double f : freq) {
            double re = 1.0, im = 0.0;
            for (int l = 0; l < N; ++l) {
                const double x = 2.0 * M_PI * f * c.fit.tau_sigma[l];
                const double loss = c.fit.beta[l] / N * Loss(x);
                re += x * loss;
                im += loss;
            }
            c.qinv.push_back(im / re);
            c.rms += std::pow(c.q * im / re - 1.0, 2);
        }
        c.rms = 100.0 * std::sqrt(c.rms / freq.size());
        channels.push_back(std::move(c));
    };
    add("kappa", Qkappa);
    if (Qmu > 0) { add("mu", Qmu); }

    std::ofstream os(filepath);
    if (!os) { return; }
    os << std::scientific << std::setprecision(6)
       << "# 1/Q of " << N << " Zener mechanisms, fitted to a constant over ["
       << f_min << ", " << f_max << "] Hz\n";
    for (const Channel& c : channels) {
        os << "# " << c.name << ": Q = " << c.q << ", rms misfit " << c.rms << " %\n";
        for (const auto& [label, times] :
             {std::pair("tau_sigma", &c.fit.tau_sigma),
              std::pair("tau_epsilon", &c.fit.tau_epsilon)}) {
            os << "#   " << label << " (s):";
            for (real_t t : *times) { os << " " << t; }
            os << "\n";
        }
    }
    os << "# frequency(Hz)";
    for (const Channel& c : channels) {
        os << "\tQinv_" << c.name << "\tQinv_target_" << c.name;
    }
    os << "\n";
    for (size_t i = 0; i < freq.size(); ++i) {
        os << freq[i];
        for (const Channel& c : channels) { os << "\t" << c.qinv[i] << "\t" << 1.0 / c.q; }
        os << "\n";
    }
}

}  // namespace SEM
