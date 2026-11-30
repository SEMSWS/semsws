// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file attenuation_moduli_consistency_test.cpp
 * @brief The three stored elastic moduli must stay mutually consistent after
 *        `ApplyAttenuationCorrection()`.
 *
 * `kappa` and `mu` are scaled by *different* per-point factors, c_kappa and
 * c_mu, so `lambda` cannot be left alone and cannot be scaled either: it has to
 * be re-formed from the corrected pair, so that
 *
 *     lambda = kappa - mu        (2D)
 *     lambda = kappa - (2/3) mu  (3D)
 *
 * The operator reads `lambda` only on the pure-elastic branch where c = 1, so
 * its readers under attenuation are the sensitivity kernel's Save-time chain
 * rule, which reconstructs (Vp, Vs) from (lambda_u, mu_u, c_kappa, c_mu), and
 * the CFL bound.
 *
 * Qkappa != Qmu below on purpose. At c_kappa == c_mu the stale lambda is off by
 * exactly that one factor, so simply scaling it would pass; with the two
 * unequal, no scaling can, and lambda genuinely has to be re-formed. Both
 * checks are kept because the identity alone would also hold if lambda and
 * kappa were both left uncorrected -- the round trip is what pins the values.
 */

#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include <cmath>
#include <cstdio>

using namespace SEM;

namespace {

int g_failures = 0;

/// The moduli are constant across the field, so a broken invariant fails at
/// every GLL point. Report the first few and keep counting.
void Check(bool ok, const char* what, double got, double want, double tol) {
    if (!ok) {
        if (g_failures < 5) {
            std::fprintf(stderr, "FAIL %s: got %.12g want %.12g (tol %.3g)\n",
                         what, got, want, tol);
        }
        ++g_failures;
    }
}

constexpr real_t kVp = 3000.0, kVs = 1732.0, kRho = 2500.0;
constexpr real_t kQkappa = 20.0, kQmu = 200.0;   // deliberately unequal
constexpr real_t kF0 = 20.0;
constexpr int kNUnits = 3;
constexpr real_t kTol = 1e-9;

/// Reproduces the Save-time reconstruction in IsotropicElasticSensitivity2D:
/// given the stored (unrelaxed) moduli and the corrections, recover the
/// velocities the user supplied.
void CheckRoundTrip2D(real_t lam_u, real_t mu_u, real_t ck, real_t cm) {
    const real_t mu_user  = mu_u / cm;
    const real_t kappa_u  = lam_u + mu_u;
    const real_t lam_user = kappa_u / ck - mu_user;
    const real_t vp = std::sqrt((lam_user + 2.0 * mu_user) / kRho);
    const real_t vs = std::sqrt(mu_user / kRho);
    Check(std::abs(vp / kVp - 1.0) < kTol, "2D Vp round trip", vp, kVp, kTol);
    Check(std::abs(vs / kVs - 1.0) < kTol, "2D Vs round trip", vs, kVs, kTol);
}

void CheckRoundTrip3D(real_t lam_u, real_t mu_u, real_t ck, real_t cm) {
    const real_t mu_user  = mu_u / cm;
    const real_t kappa_u  = lam_u + (2.0 / 3.0) * mu_u;
    const real_t lam_user = kappa_u / ck - (2.0 / 3.0) * mu_user;
    const real_t vp = std::sqrt((lam_user + 2.0 * mu_user) / kRho);
    const real_t vs = std::sqrt(mu_user / kRho);
    Check(std::abs(vp / kVp - 1.0) < kTol, "3D Vp round trip", vp, kVp, kTol);
    Check(std::abs(vs / kVs - 1.0) < kTol, "3D Vs round trip", vs, kVs, kTol);
}

void Test2D() {
    const real_t mu = kRho * kVs * kVs;
    const real_t lambda = kRho * kVp * kVp - 2.0 * mu;

    IsotropicElasticMaterial m(/*ne=*/2, /*ngll=*/4);
    m.Lambda().SetConstant(lambda);
    m.Mu().SetConstant(mu);
    m.Rho().SetConstant(kRho);
    m.ComputeKappaFromLambdaMu();
    m.AllocateAttenuationFields(kF0, kNUnits);
    m.Qkappa().SetConstant(kQkappa);
    m.Qmu().SetConstant(kQmu);
    m.ApplyAttenuationCorrection();

    const real_t* lam_d = m.Lambda().Data().HostRead();
    const real_t* mu_d  = m.Mu().Data().HostRead();
    const real_t* kap_d = m.Kappa().Data().HostRead();
    const real_t* ck_d  = m.UnrelaxedCorrectionKappa()->Data().HostRead();
    const real_t* cm_d  = m.UnrelaxedCorrectionMu()->Data().HostRead();

    // Guards the guard: if the two corrections ever collapsed to each other or
    // to 1, everything below would pass vacuously.
    Check(ck_d[0] > 1.0 && cm_d[0] > 1.0 &&
          std::abs(ck_d[0] / cm_d[0] - 1.0) > 1e-3,
          "2D corrections are distinct and non-trivial", ck_d[0], cm_d[0], 0.0);

    for (int i = 0; i < m.Lambda().Size(); ++i) {
        const real_t want = kap_d[i] - mu_d[i];
        Check(std::abs(lam_d[i] / want - 1.0) < kTol,
              "2D lambda == kappa - mu", lam_d[i], want, kTol);
    }
    CheckRoundTrip2D(lam_d[0], mu_d[0], ck_d[0], cm_d[0]);

    // The resolution checks read the slowest wave, and its wavelength is the
    // medium's at f0: the user's Vs, not the faster unrelaxed one.
    Check(std::abs(m.GetMinVelocity() / kVs - 1.0) < kTol,
          "2D GetMinVelocity is the relaxed Vs", m.GetMinVelocity(), kVs, kTol);
    Check(std::abs(m.GetElementMinVelocity(1) / kVs - 1.0) < kTol,
          "2D GetElementMinVelocity is the relaxed Vs",
          m.GetElementMinVelocity(1), kVs, kTol);
}

void Test3D() {
    const real_t mu = kRho * kVs * kVs;
    const real_t lambda = kRho * kVp * kVp - 2.0 * mu;

    IsotropicElasticMaterial3D m(/*ne=*/2, /*ngll=*/4);
    m.Lambda().SetConstant(lambda);
    m.Mu().SetConstant(mu);
    m.Rho().SetConstant(kRho);
    m.ComputeKappaFromLambdaMu();
    m.AllocateAttenuationFields(kF0, kNUnits);
    m.Qkappa().SetConstant(kQkappa);
    m.Qmu().SetConstant(kQmu);
    m.ApplyAttenuationCorrection();

    const real_t* lam_d = m.Lambda().Data().HostRead();
    const real_t* mu_d  = m.Mu().Data().HostRead();
    const real_t* kap_d = m.Kappa().Data().HostRead();
    const real_t* ck_d  = m.UnrelaxedCorrectionKappa()->Data().HostRead();
    const real_t* cm_d  = m.UnrelaxedCorrectionMu()->Data().HostRead();

    // The same guard the 2D case carries, for the same reason: with
    // ck == cm == 1 the moduli come back uncorrected, and both checks below
    // are satisfied by the identity -- `ComputeKappaFromLambdaMu` built
    // lambda == kappa - (2/3) mu, and the round trip divides by one.
    Check(ck_d[0] > 1.0 && cm_d[0] > 1.0 &&
          std::abs(ck_d[0] / cm_d[0] - 1.0) > 1e-3,
          "3D corrections are distinct and non-trivial", ck_d[0], cm_d[0], 0.0);

    for (int i = 0; i < m.Lambda().Size(); ++i) {
        const real_t want = kap_d[i] - (2.0 / 3.0) * mu_d[i];
        Check(std::abs(lam_d[i] / want - 1.0) < kTol,
              "3D lambda == kappa - (2/3) mu", lam_d[i], want, kTol);
    }
    CheckRoundTrip3D(lam_d[0], mu_d[0], ck_d[0], cm_d[0]);

    // The resolution checks read the slowest wave, and its wavelength is the
    // medium's at f0: the user's Vs, not the faster unrelaxed one.
    Check(std::abs(m.GetMinVelocity() / kVs - 1.0) < kTol,
          "3D GetMinVelocity is the relaxed Vs", m.GetMinVelocity(), kVs, kTol);
    Check(std::abs(m.GetElementMinVelocity(1) / kVs - 1.0) < kTol,
          "3D GetElementMinVelocity is the relaxed Vs",
          m.GetElementMinVelocity(1), kVs, kTol);
}

}  // namespace

int main() {
    Test2D();
    Test3D();
    if (g_failures == 0) {
        std::printf("attenuation_moduli_consistency_test: all checks passed\n");
    } else {
        std::fprintf(stderr, "%d checks failed\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
