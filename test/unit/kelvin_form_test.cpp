// SPDX-License-Identifier: GPL-3.0-or-later
// kelvin_form_test — the velocity bounds and the nearest isotropic medium of
// the general-stiffness solid, 2D and 3D.
//
//   - NearestIsotropic2D returns an isotropic tensor unchanged, and for an
//     anisotropic one the projection is orthogonal: the remainder has no
//     isotropic part.
//   - VelocityBounds brackets every phase velocity, found by sampling the
//     Christoffel matrix over directions, for tilted VTI media from weak to
//     strong anisotropy, and is exact for an isotropic tensor.
//   - A stiffness that is not positive definite has a negative smallest
//     Kelvin eigenvalue.

#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/KelvinForm.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

#include "Require.hpp"

using namespace SEM;

namespace {

constexpr double kRho = 2500.0;

/// The relative accuracy a value that passed through real_t keeps: the
/// nearest isotropic lambda and mu are real_t, so in single every bound built
/// on them carries a few units of float rounding.
const double kTiny = 100.0 * std::numeric_limits<real_t>::epsilon();

/// Voigt moduli (c11 c13 c15 c33 c35 c55) of a VTI medium (Thomsen) turned
/// by `tilt_deg` in the plane, rotated in the Kelvin form.
void TiltedVTI(double vp0, double vs0, double eps, double delta, double tilt_deg,
               double c[6]) {
    const double c33 = kRho * vp0 * vp0, c55 = kRho * vs0 * vs0;
    const double c11 = c33 * (1.0 + 2.0 * eps);
    const double c13 = std::sqrt((c33 - c55) * (c33 * (1.0 + 2.0 * delta) - c55)) - c55;
    const double r2 = std::sqrt(2.0);
    const double k[3][3] = {{c11, c13, 0.0}, {c13, c33, 0.0}, {0.0, 0.0, 2.0 * c55}};
    const double t = tilt_deg * M_PI / 180.0, cs = std::cos(t), sn = std::sin(t);
    const double q[3][3] = {{cs * cs, sn * sn, r2 * cs * sn},
                            {sn * sn, cs * cs, -r2 * cs * sn},
                            {-r2 * cs * sn, r2 * cs * sn, cs * cs - sn * sn}};
    double out[3][3] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) out[i][j] += q[i][a] * k[a][b] * q[j][b];
    c[0] = out[0][0]; c[1] = out[0][1]; c[2] = out[0][2] / r2;
    c[3] = out[1][1]; c[4] = out[1][2] / r2; c[5] = out[2][2] / 2.0;
}

/// Extremes of the Christoffel eigenvalues over 3600 directions.
void SampledVelocities(const double c[6], double& vmin, double& vmax) {
    double lmin = 1e300, lmax = 0.0;
    for (int k = 0; k < 3600; k++) {
        const double t = M_PI * k / 3600.0, n1 = std::cos(t), n2 = std::sin(t);
        const double g11 = c[0] * n1 * n1 + 2.0 * c[2] * n1 * n2 + c[5] * n2 * n2;
        const double g22 = c[5] * n1 * n1 + 2.0 * c[4] * n1 * n2 + c[3] * n2 * n2;
        const double g12 = c[2] * n1 * n1 + (c[1] + c[5]) * n1 * n2 + c[4] * n2 * n2;
        const double h = 0.5 * (g11 - g22), r = std::sqrt(h * h + g12 * g12);
        lmin = std::fmin(lmin, 0.5 * (g11 + g22) - r);
        lmax = std::fmax(lmax, 0.5 * (g11 + g22) + r);
    }
    vmin = std::sqrt(lmin / kRho);
    vmax = std::sqrt(lmax / kRho);
}

void Bounds(const double c[6], double& vmin, double& vmax, double& kmin) {
    real_t cr[6];
    for (int k = 0; k < 6; k++) { cr[k] = static_cast<real_t>(c[k]); }
    real_t lam, mu;
    NearestIsotropic2D(cr, lam, mu);
    double km[9];
    kelvin::Matrix2D(c, km);
    kelvin::VelocityBounds(km, 2, lam, mu, kRho, vmin, vmax, kmin);
}

void TestNearestIsotropic() {
    const double lam = 7.5e9, mu = 7.5e9;
    const real_t iso[6] = {real_t(lam + 2 * mu), real_t(lam), 0, real_t(lam + 2 * mu), 0,
                           real_t(mu)};
    real_t l, m;
    NearestIsotropic2D(iso, l, m);
    REQUIRE_NEAR_MIX(l, lam, kTiny, 0.0);
    REQUIRE_NEAR_MIX(m, mu, kTiny, 0.0);

    // Orthogonality: the remainder of a tilted VTI tensor has no isotropic
    // part, i.e. projecting it again gives zero.
    double c[6];
    TiltedVTI(3000.0, 1732.0, 0.15, 0.05, 30.0, c);
    real_t cr[6];
    for (int k = 0; k < 6; k++) { cr[k] = static_cast<real_t>(c[k]); }
    NearestIsotropic2D(cr, l, m);
    const real_t rest[6] = {cr[0] - (l + 2 * m), cr[1] - l, cr[2], cr[3] - (l + 2 * m),
                            cr[4], cr[5] - m};
    real_t l2, m2;
    NearestIsotropic2D(rest, l2, m2);
    REQUIRE_NEAR(l2, 0.0, kTiny * c[0]);
    REQUIRE_NEAR(m2, 0.0, kTiny * c[0]);
}

void TestVelocityBounds() {
    struct Case { double vp0, vs0, eps, delta, tilt; };
    const Case cases[] = {{3000.0, 1732.0, 0.0, 0.0, 0.0},
                          {3000.0, 1732.0, 0.15, 0.05, 30.0},
                          {3000.0, 1732.0, 0.4, 0.2, 30.0},
                          {2000.0, 500.0, 0.1, 0.05, 60.0},
                          {1800.0, 400.0, -0.1, -0.05, 15.0}};
    for (const Case& k : cases) {
        double c[6], smin, smax, bmin, bmax, kmin;
        TiltedVTI(k.vp0, k.vs0, k.eps, k.delta, k.tilt, c);
        SampledVelocities(c, smin, smax);
        Bounds(c, bmin, bmax, kmin);
        std::printf("eps %+.2f delta %+.2f tilt %4.0f: vmax %.1f <= %.1f, vmin %.1f >= %.1f\n",
                    k.eps, k.delta, k.tilt, smax, bmax, smin, bmin);
        REQUIRE(kmin > 0.0);
        // Bounds, safe side (sampling can only miss an extreme, never pass it).
        REQUIRE(bmax >= smax * (1.0 - kTiny));
        REQUIRE(bmin <= smin * (1.0 + kTiny));
        // And tight: within 2% here (1.2% the loosest, the eps < 0 case).
        REQUIRE(bmax <= 1.02 * smax);
        REQUIRE(bmin >= 0.98 * smin);
    }
    // Exact for an isotropic tensor.
    double c[6], bmin, bmax, kmin;
    TiltedVTI(3000.0, 1732.0, 0.0, 0.0, 0.0, c);
    Bounds(c, bmin, bmax, kmin);
    REQUIRE_NEAR_MIX(bmax, 3000.0, kTiny, 0.0);
    REQUIRE_NEAR_MIX(bmin, 1732.0, kTiny, 0.0);
}

void TestNotPositiveDefinite() {
    // c13 larger than sqrt(c11 c33): a direction of strain with negative energy.
    const double c[6] = {2.0e10, 2.5e10, 0.0, 2.0e10, 0.0, 5.0e9};
    double vmin, vmax, kmin;
    Bounds(c, vmin, vmax, kmin);
    REQUIRE(kmin < 0.0);
}

// ---- 3D --------------------------------------------------------------------

/// Kelvin basis of symmetric 3 x 3 tensors in Voigt order (xx yy zz yz xz xy).
void KelvinBasis(double E[6][3][3]) {
    const double h = 1.0 / std::sqrt(2.0);
    for (int a = 0; a < 6; a++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) E[a][i][j] = 0.0;
    E[0][0][0] = E[1][1][1] = E[2][2][2] = 1.0;
    E[3][1][2] = E[3][2][1] = h;
    E[4][0][2] = E[4][2][0] = h;
    E[5][0][1] = E[5][1][0] = h;
}

/// The 21 Voigt moduli of a VTI medium (Thomsen, gamma for SH) whose axis is
/// turned by `tilt_deg` about y and then `azimuth_deg` about z.
void TiltedVTI3D(double vp0, double vs0, double eps, double delta, double gamma,
                 double tilt_deg, double azimuth_deg, double c[21]) {
    const double c33 = kRho * vp0 * vp0, c44 = kRho * vs0 * vs0;
    const double c11 = c33 * (1.0 + 2.0 * eps), c66 = c44 * (1.0 + 2.0 * gamma);
    const double c13 = std::sqrt((c33 - c44) * (c33 * (1.0 + 2.0 * delta) - c44)) - c44;
    const double c12 = c11 - 2.0 * c66;
    double k[6][6] = {};
    k[0][0] = k[1][1] = c11; k[2][2] = c33;
    k[0][1] = k[1][0] = c12;
    k[0][2] = k[2][0] = k[1][2] = k[2][1] = c13;
    k[3][3] = k[4][4] = 2.0 * c44; k[5][5] = 2.0 * c66;
    const double t = tilt_deg * M_PI / 180.0, a = azimuth_deg * M_PI / 180.0;
    const double ry[3][3] = {{std::cos(t), 0, std::sin(t)}, {0, 1, 0}, {-std::sin(t), 0, std::cos(t)}};
    const double rz[3][3] = {{std::cos(a), -std::sin(a), 0}, {std::sin(a), std::cos(a), 0}, {0, 0, 1}};
    double r[3][3] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int m = 0; m < 3; m++) r[i][j] += rz[i][m] * ry[m][j];
    double E[6][3][3];
    KelvinBasis(E);
    // Q_ab = E_a : (R E_b R^T), the rotation acting on Kelvin vectors.
    double q[6][6] = {};
    for (int A = 0; A < 6; A++)
        for (int B = 0; B < 6; B++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    double rer = 0.0;
                    for (int m = 0; m < 3; m++)
                        for (int n = 0; n < 3; n++) rer += r[i][m] * E[B][m][n] * r[j][n];
                    q[A][B] += E[A][i][j] * rer;
                }
    double kr[6][6] = {};
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            for (int m = 0; m < 6; m++)
                for (int n = 0; n < 6; n++) kr[i][j] += q[i][m] * k[m][n] * q[j][n];
    int p = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++, p++) {
            const double s = (i >= 3 ? std::sqrt(2.0) : 1.0) * (j >= 3 ? std::sqrt(2.0) : 1.0);
            c[p] = kr[i][j] / s;
        }
}

/// Extremes of the Christoffel eigenvalues over 20000 directions on the sphere.
void SampledVelocities3D(const double c[21], double& vmin, double& vmax) {
    double k[36];
    kelvin::Matrix(c, 3, k);
    double E[6][3][3];
    KelvinBasis(E);
    // Full tensor C_ijkl = sum_ab K_ab E_a,ij E_b,kl.
    double C[3][3][3][3] = {};
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 6; b++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    for (int l = 0; l < 3; l++)
                        for (int m = 0; m < 3; m++)
                            C[i][j][l][m] += k[a * 6 + b] * E[a][i][j] * E[b][l][m];
    double lmin = 1e300, lmax = 0.0;
    const int n = 20000;
    for (int s = 0; s < n; s++) {
        const double z = 1.0 - (2.0 * s + 1.0) / n, rr = std::sqrt(1.0 - z * z);
        const double ph = s * M_PI * (3.0 - std::sqrt(5.0));
        const double nv[3] = {rr * std::cos(ph), rr * std::sin(ph), z};
        double g[9] = {};
        for (int i = 0; i < 3; i++)
            for (int l = 0; l < 3; l++)
                for (int j = 0; j < 3; j++)
                    for (int m = 0; m < 3; m++) g[i * 3 + l] += C[i][j][l][m] * nv[j] * nv[m];
        double gmin, gmax;
        kelvin::EigenRange(g, 3, gmin, gmax);
        lmin = std::fmin(lmin, gmin);
        lmax = std::fmax(lmax, gmax);
    }
    vmin = std::sqrt(lmin / kRho);
    vmax = std::sqrt(lmax / kRho);
}

void TestNearestIsotropic3D() {
    const double lam = 7.5e9, mu = 7.5e9;
    double c[21] = {};
    c[0] = c[6] = c[11] = lam + 2 * mu;    // c11 c22 c33
    c[1] = c[2] = c[7] = lam;              // c12 c13 c23
    c[15] = c[18] = c[20] = mu;            // c44 c55 c66
    real_t cr[21];
    for (int k = 0; k < 21; k++) { cr[k] = static_cast<real_t>(c[k]); }
    real_t l, m;
    NearestIsotropic(cr, 3, l, m);
    REQUIRE_NEAR_MIX(l, lam, kTiny, 0.0);
    REQUIRE_NEAR_MIX(m, mu, kTiny, 0.0);

    // Orthogonality on a tilted, azimuthally turned VTI tensor.
    TiltedVTI3D(3000.0, 1732.0, 0.15, 0.05, 0.1, 40.0, 25.0, c);
    for (int k = 0; k < 21; k++) { cr[k] = static_cast<real_t>(c[k]); }
    NearestIsotropic(cr, 3, l, m);
    real_t rest[21];
    for (int k = 0; k < 21; k++) { rest[k] = cr[k]; }
    rest[0] -= l + 2 * m; rest[6] -= l + 2 * m; rest[11] -= l + 2 * m;
    rest[1] -= l; rest[2] -= l; rest[7] -= l;
    rest[15] -= m; rest[18] -= m; rest[20] -= m;
    real_t l2, m2;
    NearestIsotropic(rest, 3, l2, m2);
    REQUIRE_NEAR(l2, 0.0, kTiny * c[0]);
    REQUIRE_NEAR(m2, 0.0, kTiny * c[0]);
}

void TestVelocityBounds3D() {
    struct Case { double vp0, vs0, eps, delta, gamma, tilt, az; };
    const Case cases[] = {{3000.0, 1732.0, 0.0, 0.0, 0.0, 0.0, 0.0},
                          {3000.0, 1732.0, 0.15, 0.05, 0.1, 40.0, 25.0},
                          {2000.0, 500.0, 0.1, 0.05, 0.08, 90.0, 30.0}};
    for (const Case& k : cases) {
        double c[21], smin, smax, bmin, bmax, kmin;
        TiltedVTI3D(k.vp0, k.vs0, k.eps, k.delta, k.gamma, k.tilt, k.az, c);
        SampledVelocities3D(c, smin, smax);
        real_t cr[21];
        for (int m = 0; m < 21; m++) { cr[m] = static_cast<real_t>(c[m]); }
        real_t lam, mu;
        NearestIsotropic(cr, 3, lam, mu);
        double km[36];
        kelvin::Matrix(c, 3, km);
        kelvin::VelocityBounds(km, 3, lam, mu, kRho, bmin, bmax, kmin);
        std::printf("3D eps %+.2f tilt %3.0f az %3.0f: vmax %.1f <= %.1f, vmin %.1f >= %.1f\n",
                    k.eps, k.tilt, k.az, smax, bmax, smin, bmin);
        REQUIRE(kmin > 0.0);
        REQUIRE(bmax >= smax * (1.0 - kTiny));
        REQUIRE(bmin <= smin * (1.0 + kTiny));
        // Looser than 2D: the remainder's spectral radius also counts
        // directions of dC that no qP polarisation sees (3% the loosest here).
        REQUIRE(bmax <= 1.05 * smax);
        REQUIRE(bmin >= 0.95 * smin);
    }
}

}  // namespace

int main() {
    TestNearestIsotropic();
    TestVelocityBounds();
    TestNotPositiveDefinite();
    TestNearestIsotropic3D();
    TestVelocityBounds3D();
    std::printf("kelvin_form_test: ok\n");
    return 0;
}
