// SPDX-License-Identifier: GPL-3.0-or-later
// isotropic_chain_rule_test — the isotropic media's ChainToParameters.
//
// Fed one raw sum at a time, the kernel rule returns the derivative of that
// sum's variable with respect to each parameter, checked against a central
// difference of the map itself. The pseudo-Hessian's rule must return the
// square of that same coefficient for a velocity; for rho, the illumination of
// rho's own path alone: rho^-2 of it in a fluid, the bare sum in a solid, and
// nothing of the modulus paths.

#include "material/IsotropicChainRule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

#include "Require.hpp"

using namespace SEM;

namespace {

const double kTol = std::max(1e-7, 200.0 * std::numeric_limits<real_t>::epsilon());

double Central(const std::function<double(std::vector<double>)>& f, std::vector<double> p, int j)
{
    const double h = 1e-5 * p[j];
    std::vector<double> a = p, b = p;
    a[j] += h;
    b[j] -= h;
    return (f(a) - f(b)) / (2.0 * h);
}

void Close(double got, double want, double scale)
{
    if (!(std::abs(got - want) <= kTol * scale)) {
        std::fprintf(stderr, "got %.12e want %.12e\n", got, want);
        REQUIRE(false);
    }
}

void Acoustic(double c)
{
    const std::vector<double> p = {1800.0, 1100.0};   // vp, rho
    // What the bare sums are against: minus 1/kappa_U and minus 1/rho.
    const std::function<double(std::vector<double>)> var[2] = {
        [c](std::vector<double> q) { return -1.0 / (c * q[1] * q[0] * q[0]); },
        [](std::vector<double> q) { return -1.0 / q[1]; }};
    const real_t kappa = c * p[1] * p[0] * p[0], ir = 1.0 / p[1], corr = c;
    for (int k = 0; k < 2; k++) {
        const real_t s[2] = {real_t(k == 0), real_t(k == 1)};
        std::vector<mfem::Vector> out, hess;
        AcousticChainToParameters(1, &kappa, &ir, &corr, &s[0], &s[1], false, out);
        AcousticChainToParameters(1, &kappa, &ir, &corr, &s[0], &s[1], true, hess);
        for (int j = 0; j < 2; j++) {
            const double d = Central(var[k], p, j);
            const double scale = std::abs(var[k](p) / p[j]);
            Close(out[j](0), d, scale);
            // rho's own path (1/rho) to the first power, the modulus path not.
            const double h = j < 1 ? d * d : (k == 1 ? std::abs(d) : 0.0);
            Close(hess[j](0), h, j < 1 ? scale * scale : scale);
        }
    }
}

template <int Dim>
void Elastic(double ck, double cm)
{
    const std::vector<double> p = {3000.0, 1700.0, 2400.0};   // vp, vs, rho
    auto mu_u = [cm](const std::vector<double>& q) { return cm * q[2] * q[1] * q[1]; };
    auto lam_u = [=](const std::vector<double>& q) {
        const double mu = q[2] * q[1] * q[1];
        const double kappa = q[2] * q[0] * q[0] - (Dim == 2 ? 1.0 : 4.0 / 3.0) * mu;
        return ck * kappa - (Dim == 2 ? 1.0 : 2.0 / 3.0) * cm * mu;
    };
    const std::function<double(std::vector<double>)> var[3] = {
        lam_u, mu_u, [](std::vector<double> q) { return q[2]; }};
    const real_t lam = lam_u(p), mu = mu_u(p), rho = p[2], c_k = ck, c_m = cm;
    for (int k = 0; k < 3; k++) {
        const real_t s[3] = {real_t(k == 0), real_t(k == 1), real_t(k == 2)};
        std::vector<mfem::Vector> out, hess;
        ElasticChainToParameters<Dim>(1, &lam, &mu, &rho, &c_k, &c_m, &s[0], &s[1], &s[2],
                                      false, out);
        ElasticChainToParameters<Dim>(1, &lam, &mu, &rho, &c_k, &c_m, &s[0], &s[1], &s[2],
                                      true, hess);
        for (int j = 0; j < 3; j++) {
            const double d = Central(var[k], p, j);
            const double scale = std::abs(var[k](p) / p[j]);
            Close(out[j](0), d, scale);
            const double h = j < 2 ? d * d : (k == 2 ? 1.0 : 0.0);
            Close(hess[j](0), h, j < 2 ? scale * scale : 1.0);
        }
    }
}

}  // namespace

int main()
{
    for (double c : {1.0, 1.13}) { Acoustic(c); }
    for (double ck : {1.0, 1.13}) {
        for (double cm : {1.0, 1.21}) {
            Elastic<2>(ck, cm);
            Elastic<3>(ck, cm);
        }
    }
    std::printf("isotropic_chain_rule_test passed\n");
    return 0;
}
