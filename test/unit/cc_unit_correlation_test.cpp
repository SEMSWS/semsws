// SPDX-License-Identifier: GPL-3.0-or-later
// cc_unit_correlation_test — the normalised cc_pair residual's algebra.
//
// CCUnitCorrelation holds n = C/|C| of one pair's synthetic and gives the
// residual r = n - C_obs/|C_obs|, its first-order change dr = P dC/|C| and the
// adjoint g = w P x/|C| (P x = x - n <n, x>, <x, y> = sum w x y dt_lag). On
// random correlations, weights with zeros in them, and at the size of a
// correlation of two strains (1e-12), where a float's squared norm would
// underflow:
//
//   * J = 1/2 |r|^2 = 1 - <n, C_obs>/|C_obs|, and does not change when either
//     correlation is scaled;
//   * the gradient: sum_k g(r)[k] d[k] dt_lag is the central difference of J
//     along d;
//   * the linearisation: dr is the central difference of r along d;
//   * the Gauss-Newton product: sum g(dr(d1)) d2 dt_lag is symmetric in d1
//     and d2, and twice the returned 1/2 |dr|^2 when d1 = d2;
//   * the floor: a correlation with no norm above it holds nothing.

#include "srcrecv/CCUnitCorrelation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

const int kNLag = 63;
const real_t kDtLag = real_t(2.5e-4);
const double kSize = 1e-12;

bool Single() { return std::numeric_limits<real_t>::epsilon() > 1e-10; }

// How far the adjoint may stand from a central difference, relative: the
// difference's truncation (h^2) and, in single, J's rounding over 2h.
double FdTol() { return Single() ? 2e-3 : 1e-6; }
// Two routes to one number.
double SameTol() { return Single() ? 1e-5 : 1e-12; }
// The step of a central difference, relative: near eps^(1/3).
double Step() {
    return std::max(1e-4, std::cbrt(static_cast<double>(
                              std::numeric_limits<real_t>::epsilon())));
}

std::vector<real_t> Random(std::mt19937& rng, double size) {
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<real_t> x(kNLag);
    for (auto& v : x) v = static_cast<real_t>(size * g(rng));
    return x;
}

std::vector<real_t> Weight(std::mt19937& rng) {
    std::uniform_real_distribution<double> u(0.2, 1.0);
    std::vector<real_t> w(kNLag);
    for (int k = 0; k < kNLag; ++k) {
        // A muted stretch, as a lag window leaves.
        w[k] = (k > 40 && k < 48) ? real_t(0) : static_cast<real_t>(u(rng));
    }
    return w;
}

std::vector<real_t> Axpy(const std::vector<real_t>& x, double a, const std::vector<real_t>& d) {
    std::vector<real_t> y(x.size());
    for (size_t k = 0; k < x.size(); ++k) {
        y[k] = static_cast<real_t>(static_cast<double>(x[k]) + a * d[k]);
    }
    return y;
}

double Dot(const std::vector<real_t>& a, const std::vector<real_t>& b) {
    double s = 0.0;
    for (size_t k = 0; k < a.size(); ++k) s += static_cast<double>(a[k]) * b[k];
    return s * static_cast<double>(kDtLag);
}

double WDot(const std::vector<real_t>& a, const std::vector<real_t>& b,
            const std::vector<real_t>& w) {
    double s = 0.0;
    for (size_t k = 0; k < a.size(); ++k) s += static_cast<double>(w[k]) * a[k] * b[k];
    return s * static_cast<double>(kDtLag);
}

/// J of the synthetic `c` against `obs`, and r into `r`.
double Misfit(const std::vector<real_t>& c, const std::vector<real_t>& obs,
              const std::vector<real_t>& w, std::vector<real_t>* r = nullptr) {
    CCUnitCorrelation u;
    REQUIRE(u.Set(c.data(), w.data(), kNLag, kDtLag, 0.0));
    std::vector<real_t> scratch(kNLag);
    return u.Residual(obs.data(), CCWeightedNorm(obs.data(), w.data(), kNLag, kDtLag),
                      w.data(), r ? r->data() : scratch.data());
}

void CheckOne(unsigned seed) {
    std::mt19937 rng(seed);
    const auto w = Weight(rng);
    // The observation near the synthetic, so the residual is not of order
    // one, as in an inversion; and a second one that is not.
    const auto c = Random(rng, kSize);
    const auto obs_far = Random(rng, 3e3 * kSize);
    const auto obs = Axpy(c, 0.3, Random(rng, kSize));

    for (const auto* o : {&obs, &obs_far}) {
        CCUnitCorrelation u;
        REQUIRE(u.Set(c.data(), w.data(), kNLag, kDtLag, 0.0));
        REQUIRE_NEAR_REL(u.Norm(), std::sqrt(WDot(c, c, w)), SameTol());
        const double no = CCWeightedNorm(o->data(), w.data(), kNLag, kDtLag);
        std::vector<real_t> r(kNLag);
        const double J = u.Residual(o->data(), no, w.data(), r.data());

        // 1/2 |r|^2 = 1 - cos, and blind to either amplitude.
        const double cosine = WDot(c, *o, w) / (u.Norm() * no);
        REQUIRE_NEAR_MIX(J, 1.0 - cosine, SameTol(), SameTol());
        REQUIRE_NEAR_MIX(J, 0.5 * WDot(r, r, w), SameTol(), SameTol());
        std::vector<real_t> c2(c), o2(*o);
        for (auto& v : c2) v *= real_t(37.0);
        for (auto& v : o2) v *= real_t(0.002);
        REQUIRE_NEAR_MIX(Misfit(c2, o2, w), J, SameTol(), SameTol());

        // The gradient along three directions.
        std::vector<real_t> g(kNLag);
        u.Adjoint(r.data(), w.data(), g.data());
        for (int t = 0; t < 3; ++t) {
            const auto d = Random(rng, kSize);
            const double h = Step();
            const double fd = (Misfit(Axpy(c, h, d), *o, w)
                               - Misfit(Axpy(c, -h, d), *o, w)) / (2.0 * h);
            const double adj = Dot(g, d);
            REQUIRE(std::abs(fd) > 1e-6);
            REQUIRE_NEAR_MIX(adj, fd, FdTol(), 0.0);
        }

        // The linearisation: dr against the central difference of r.
        const auto d1 = Random(rng, kSize);
        const auto d2 = Random(rng, kSize);
        std::vector<real_t> dr1(kNLag), dr2(kNLag), rp(kNLag), rm(kNLag);
        const double J1 = u.Linearize(d1.data(), w.data(), dr1.data());
        u.Linearize(d2.data(), w.data(), dr2.data());
        const double h = Step();
        Misfit(Axpy(c, h, d1), *o, w, &rp);
        Misfit(Axpy(c, -h, d1), *o, w, &rm);
        double row = 0.0;
        for (int k = 0; k < kNLag; ++k) row = std::max(row, std::abs(static_cast<double>(dr1[k])));
        REQUIRE(row > 1e-3);
        for (int k = 0; k < kNLag; ++k) {
            const double fd = (static_cast<double>(rp[k]) - rm[k]) / (2.0 * h);
            REQUIRE_NEAR(dr1[k], fd, FdTol() * row);
        }
        REQUIRE_NEAR_MIX(J1, 0.5 * WDot(dr1, dr1, w), SameTol(), 0.0);

        // The Gauss-Newton product: symmetric, and <d, H d> = 2 J_lin.
        std::vector<real_t> g1(kNLag), g2(kNLag);
        u.Adjoint(dr1.data(), w.data(), g1.data());
        u.Adjoint(dr2.data(), w.data(), g2.data());
        REQUIRE_NEAR_MIX(Dot(g1, d2), Dot(g2, d1), SameTol(),
                         SameTol() * std::sqrt(Dot(g1, d1) * Dot(g2, d2)));
        REQUIRE_NEAR_MIX(Dot(g1, d1), 2.0 * J1, SameTol(), 0.0);
        // Along the synthetic itself nothing changes: a scaled C is the same
        // shape.
        std::vector<real_t> dr0(kNLag);
        REQUIRE_NEAR(u.Linearize(c.data(), w.data(), dr0.data()), 0.0, SameTol() * J1);
    }
}

void CheckFloor() {
    std::mt19937 rng(7);
    const auto w = Weight(rng);
    const std::vector<real_t> zero(kNLag, real_t(0));
    CCUnitCorrelation u;
    REQUIRE(!u.Set(zero.data(), w.data(), kNLag, kDtLag, 0.0));
    REQUIRE(u.Empty());
    REQUIRE(u.Norm() == 0.0);
    const auto c = Random(rng, kSize);
    const double norm = CCWeightedNorm(c.data(), w.data(), kNLag, kDtLag);
    REQUIRE(!u.Set(c.data(), w.data(), kNLag, kDtLag, 2.0 * norm));
    REQUIRE(u.Empty());
    REQUIRE(u.Set(c.data(), w.data(), kNLag, kDtLag, 0.5 * norm));
    REQUIRE(!u.Empty());
    // Only the weighted lags count: a correlation living where w = 0 has none.
    std::vector<real_t> muted(kNLag, real_t(0));
    muted[44] = real_t(1);
    REQUIRE(!u.Set(muted.data(), w.data(), kNLag, kDtLag, 0.0));
}

}  // namespace

int main() {
    for (unsigned seed : {1u, 2u, 3u, 4u}) CheckOne(seed);
    CheckFloor();
    std::printf("cc_unit_correlation_test: OK\n");
    return 0;
}
