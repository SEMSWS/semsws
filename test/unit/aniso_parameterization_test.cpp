// SPDX-License-Identifier: GPL-3.0-or-later
// aniso_parameterization_test — the maps from the user's anisotropic
// parameters to the Voigt moduli, and their hand-written derivatives.
//
//   - thomsen: no anisotropy gives the isotropic tensor whatever the tilt;
//     an untilted medium has c33 = rho vp0^2, c11 = c33 (1 + 2 eps); an axis
//     tilted 90 degrees towards +x (or +y) puts c33's value on c11 (c22);
//     the 2D tensor is the 3D one's x-z plane.
//   - azimuthal: every form the parameters are defined by comes back, with
//     psi the azimuth from north (+y) towards east (+x) -- the qP, SV, SH
//     and F forms (Montagner & Nataf's terms) and the three that couple the
//     vertical to the horizontal (the odd terms); the map is one-to-one.
//   - against SPECFEM3D's model_aniso.f90 (devel 7e77ed7), written out here
//     independently: its 13 terms equal ours; its eight odd terms are other
//     combinations of the same eight moduli, related to ours by fixed
//     factors, which are checked.
//   - azimuth_reference turns the medium: psi is then measured from it.
//   - The derivatives agree with central differences.

#include "material/anisotropic_elastic/Parameterization.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

constexpr double kRho = 2500.0;
constexpr double kDeg = M_PI / 180.0;

/// The engineering strain (Voigt) of (a b)_sym.
void Strain(const double a[3], const double b[3], double e[6]) {
    e[0] = a[0] * b[0]; e[1] = a[1] * b[1]; e[2] = a[2] * b[2];
    e[3] = a[1] * b[2] + a[2] * b[1];
    e[4] = a[0] * b[2] + a[2] * b[0];
    e[5] = a[0] * b[1] + a[1] * b[0];
}

/// (a b)_sym : C : (c d)_sym for the 21 moduli in (x, y, z).
double Form(const double cv[21], const double a[3], const double b[3],
            const double c[3], const double d[3]) {
    double e[6], f[6], M[6][6];
    Strain(a, b, e);
    Strain(c, d, f);
    int p = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++, p++) { M[i][j] = M[j][i] = cv[p]; }
    double s = 0.0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) { s += e[i] * M[i][j] * f[j]; }
    return s;
}

void TestThomsen() {
    const double vp = 3000.0, vs = 1732.0;
    const double lam = kRho * (vp * vp - 2 * vs * vs), mu = kRho * vs * vs;
    double c[21];
    const double iso[8] = {vp, vs, 0.0, 0.0, 0.0, 37.0, 111.0, kRho};
    aniso::ToVoigt("thomsen", 3, iso, 0.0, c);
    REQUIRE_NEAR_MIX(c[0], lam + 2 * mu, 1e-12, 1e-3);
    REQUIRE_NEAR_MIX(c[1], lam, 1e-12, 1e-3);
    REQUIRE_NEAR_MIX(c[15], mu, 1e-12, 1e-3);
    REQUIRE_NEAR(c[3], 0.0, 1e-3);
    const double eps = 0.15, delta = 0.05, gamma = 0.1;
    double q[8] = {vp, vs, eps, delta, gamma, 0.0, 0.0, kRho};
    aniso::ToVoigt("thomsen", 3, q, 0.0, c);
    REQUIRE_NEAR_MIX(c[11], kRho * vp * vp, 1e-12, 0.0);
    REQUIRE_NEAR_MIX(c[0], kRho * vp * vp * (1 + 2 * eps), 1e-12, 0.0);
    REQUIRE_NEAR_MIX(c[20], mu * (1 + 2 * gamma), 1e-12, 0.0);
    q[5] = 90.0; q[6] = 90.0;   // axis along +x
    aniso::ToVoigt("thomsen", 3, q, 0.0, c);
    REQUIRE_NEAR_MIX(c[0], kRho * vp * vp, 1e-9, 0.0);
    REQUIRE_NEAR_MIX(c[11], kRho * vp * vp * (1 + 2 * eps), 1e-9, 0.0);
    q[6] = 0.0;                 // ... along +y
    aniso::ToVoigt("thomsen", 3, q, 0.0, c);
    REQUIRE_NEAR_MIX(c[6], kRho * vp * vp, 1e-9, 0.0);
    // 2D is the x-z plane of 3D, the axis leaning towards +x; and the tilted
    // medium of the 2D tests (the SPECFEM2D comparison): c15 = -1.957e9.
    const double p2[6] = {vp, vs, eps, delta, 30.0, kRho};
    double c2[6];
    aniso::ToVoigt("thomsen", 2, p2, 0.0, c2);
    const double p3[8] = {vp, vs, eps, delta, 0.0, 30.0, 90.0, kRho};
    double c3[21];
    aniso::ToVoigt("thomsen", 3, p3, 0.0, c3);
    const int idx[6] = {0, 2, 4, 11, 13, 18};
    for (int k = 0; k < 6; k++) { REQUIRE_NEAR_MIX(c2[k], c3[idx[k]], 1e-12, 1e-3); }
    REQUIRE_NEAR_MIX(c2[2], -1.9570639058931575e9, 1e-9, 0.0);
}

/// An azimuthal medium with every term non-zero (rho last).
std::vector<double> AzimuthalMedium() {
    return {2.9e10, 2.5e10, 9.0e9, 7.5e9, 8.0e9,
            1.2e9, -0.7e9, 0.6e9, 0.35e9, 0.2e9, -0.1e9, 0.15e9, -0.05e9,
            0.1e9, 0.05e9, -0.08e9, 0.07e9, -0.02e9, 0.04e9, 0.03e9, -0.06e9,
            kRho};
}

void TestAzimuthalForms(double ref_deg) {
    const std::vector<double> p = AzimuthalMedium();
    const double A = p[0], C = p[1], F = p[2], L = p[3], N = p[4];
    const double Bc = p[5], Bs = p[6], Gc = p[7], Gs = p[8], Hc = p[9], Hs = p[10];
    const double Ec = p[11], Es = p[12];
    const double P1c = p[13], P1s = p[14], P3c = p[15], P3s = p[16];
    const double T1c = p[17], T1s = p[18], V1c = p[19], V1s = p[20];
    double c[21];
    aniso::ToVoigt("azimuthal", 3, p.data(), ref_deg, c);
    // The local down, in (x, y, z) = (east, north, up).
    const double down[3] = {0.0, 0.0, -1.0};
    for (int k = 0; k < 36; k++) {
        const double psi = k * 10.0 * kDeg;
        const double az = psi + ref_deg * kDeg;          // from north
        const double n[3] = {std::sin(az), std::cos(az), 0.0};
        const double t[3] = {std::cos(az), -std::sin(az), 0.0};   // local (-sin, cos) in (N, E)
        const double c2 = std::cos(2 * psi), s2 = std::sin(2 * psi);
        const double c4 = std::cos(4 * psi), s4 = std::sin(4 * psi);
        const double c1 = std::cos(psi), s1 = std::sin(psi);
        const double c3 = std::cos(3 * psi), s3 = std::sin(3 * psi);
        const double tol = 1e-12 * A;
        REQUIRE_NEAR(Form(c, n, n, n, n), A + Bc * c2 + Bs * s2 + Ec * c4 + Es * s4, tol);
        REQUIRE_NEAR(Form(c, down, n, down, n), L + Gc * c2 + Gs * s2, tol);
        REQUIRE_NEAR(Form(c, t, n, t, n), N - Ec * c4 - Es * s4, tol);
        REQUIRE_NEAR(Form(c, n, n, down, down), F + Hc * c2 + Hs * s2, tol);
        REQUIRE_NEAR(Form(c, down, down, down, down), C, tol);
        REQUIRE_NEAR(Form(c, n, n, down, n), P1c * c1 + P1s * s1 + P3c * c3 + P3s * s3, tol);
        REQUIRE_NEAR(Form(c, t, n, down, n), T1c * c1 + T1s * s1 + P3s * c3 - P3c * s3, tol);
        REQUIRE_NEAR(Form(c, down, down, down, n), V1c * c1 + V1s * s1, tol);
    }
}

void TestAzimuthalOneToOne() {
    const std::vector<double> p = AzimuthalMedium();
    double c[21], jac[21 * 22];
    aniso::VoigtAndJacobian("azimuthal", 3, p.data(), 0.0, c, jac);
    std::vector<double> m(21 * 21);
    for (int i = 0; i < 21; i++)
        for (int j = 0; j < 21; j++) { m[i * 21 + j] = jac[i * 22 + j]; }
    for (int col = 0; col < 21; col++) {
        int piv = col;
        for (int r = col + 1; r < 21; r++)
            if (std::fabs(m[r * 21 + col]) > std::fabs(m[piv * 21 + col])) { piv = r; }
        REQUIRE(std::fabs(m[piv * 21 + col]) > 1e-6);
        for (int j = 0; j < 21; j++) { std::swap(m[col * 21 + j], m[piv * 21 + j]); }
        for (int r = col + 1; r < 21; r++) {
            const double f = m[r * 21 + col] / m[col * 21 + col];
            for (int j = col; j < 21; j++) { m[r * 21 + j] -= f * m[col * 21 + j]; }
        }
    }
}

/// SPECFEM3D's model_aniso.f90, its terms (A C F L N Bc Bs Gc Gs Hc Hs Ec
/// Es C1p C1sv C1sh S1p S1sv S1sh C3 S3) to its moduli in (x east, y north,
/// z up), as that routine writes them.
void SpecfemModuli(const std::map<std::string, double>& t, double c[21]) {
    auto g = [&](const char* k) { auto it = t.find(k); return it == t.end() ? 0.0 : it->second; };
    const double A = g("A"), C = g("C"), F = g("F"), L = g("L"), N = g("N");
    const double Bc = g("Bc"), Bs = g("Bs"), Gc = g("Gc"), Gs = g("Gs");
    const double Hc = g("Hc"), Hs = g("Hs"), Ec = g("Ec"), Es = g("Es");
    const double C1p = g("C1p"), C1sv = g("C1sv"), C1sh = g("C1sh");
    const double S1p = g("S1p"), S1sv = g("S1sv"), S1sh = g("S1sh");
    const double C3 = g("C3"), S3 = g("S3");
    const double d11 = A + Ec + Bc, d12 = A - 2 * N - Ec, d13 = F + Hc;
    const double d14 = S3 + 2 * S1sh + 2 * S1p, d15 = 2 * C1p + C3, d16 = -Bs / 2 - Es;
    const double d22 = A + Ec - Bc, d23 = F - Hc, d24 = 2 * S1p - S3;
    const double d25 = 2 * C1p - 2 * C1sh - C3, d26 = -Bs / 2 + Es, d33 = C;
    const double d34 = 2 * (S1p - S1sv), d35 = 2 * (C1p - C1sv), d36 = -Hs;
    const double d44 = L - Gc, d45 = -Gs, d46 = C1sh - C3, d55 = L + Gc;
    const double d56 = S3 - S1sh, d66 = N - Ec;
    const double out[21] = {d22, d12, d23, -d25, d24, -d26, d11, d13, -d15, d14, -d16,
                            d33, -d35, d34, -d36, d55, -d45, d56, d44, -d46, d66};
    for (int k = 0; k < 21; k++) { c[k] = out[k]; }
}

void TestAgainstSpecfem() {
    // Our names in order (rho aside), and SPECFEM's.
    const char* ours[21] = {"a", "c", "f", "l", "n", "bc", "bs", "gc", "gs", "hc", "hs",
                            "ec", "es", "p1c", "p1s", "p3c", "p3s", "t1c", "t1s",
                            "v1c", "v1s"};
    // 13 terms: SPECFEM's X is our x.
    const char* even[13] = {"A", "C", "F", "L", "N", "Bc", "Bs", "Gc", "Gs", "Hc",
                            "Hs", "Ec", "Es"};
    for (int j = 0; j < 13; j++) {
        std::vector<double> p(22, 0.0);
        p[j] = 1.0e9;
        p[21] = kRho;
        double cs[21], co[21];
        SpecfemModuli({{even[j], 1.0e9}}, cs);
        aniso::ToVoigt("azimuthal", 3, p.data(), 0.0, co);
        for (int k = 0; k < 21; k++) { REQUIRE_NEAR(co[k], cs[k], 1e-6); }
        (void)ours;
    }
    // The odd terms: each of SPECFEM's is a fixed combination of ours.
    //   C1p -> p1c = 2, v1c = 2      C1sv -> v1c = -2     C1sh -> t1s = -1
    //   S1p -> p1s = -2, v1s = -2    S1sv -> v1s = 2      S1sh -> t1c = 1
    //   C3  -> p3c = 1               S3  -> p3s = -1
    struct Odd { const char* name; std::map<int, double> ours; };
    const Odd odd[8] = {{"C1p", {{13, 2.0}, {19, 2.0}}}, {"C1sv", {{19, -2.0}}},
                        {"C1sh", {{18, -1.0}}}, {"S1p", {{14, -2.0}, {20, -2.0}}},
                        {"S1sv", {{20, 2.0}}}, {"S1sh", {{17, 1.0}}},
                        {"C3", {{15, 1.0}}}, {"S3", {{16, -1.0}}}};
    for (const Odd& o : odd) {
        std::vector<double> p(22, 0.0);
        for (const auto& kv : o.ours) { p[kv.first] = kv.second * 1.0e9; }
        p[21] = kRho;
        double cs[21], co[21];
        SpecfemModuli({{o.name, 1.0e9}}, cs);
        aniso::ToVoigt("azimuthal", 3, p.data(), 0.0, co);
        for (int k = 0; k < 21; k++) { REQUIRE_NEAR(co[k], cs[k], 1e-6); }
    }
}

void TestJacobian(const char* param, int dim, std::vector<double> p, double ref) {
    const int np = static_cast<int>(p.size());
    const int nc = AnisotropicModuliCount(dim);
    std::vector<double> c(nc), jac(nc * np), cp(nc), cm(nc);
    aniso::VoigtAndJacobian(param, dim, p.data(), ref, c.data(), jac.data());
    double cmax = 0.0;
    for (double v : c) { cmax = std::fmax(cmax, std::fabs(v)); }
    for (int j = 0; j < np; j++) {
        const double h = 1e-5 * std::fmax(std::fabs(p[j]), 1.0);
        std::vector<double> q = p;
        q[j] = p[j] + h;
        aniso::ToVoigt(param, dim, q.data(), ref, cp.data());
        q[j] = p[j] - h;
        aniso::ToVoigt(param, dim, q.data(), ref, cm.data());
        const double scale = std::fmax(std::fabs(p[j]), 1.0);
        for (int k = 0; k < nc; k++) {
            const double fd = (cp[k] - cm[k]) / (2 * h);
            // On the tensor's scale per unit of the parameter.
            REQUIRE_NEAR(jac[k * np + j] * scale, fd * scale, 1e-6 * cmax);
        }
    }
}

/// The count the per-point paths use is the length of the names list, for
/// every parameterization in both dimensions (azimuthal is 3D only).
void TestParameterCount() {
    for (const char* param : {"voigt", "thomsen", "azimuthal"}) {
        for (int dim : {2, 3}) {
            if (std::string(param) == "azimuthal" && dim == 2) { continue; }
            REQUIRE(AnisotropicParameterCount(param, dim)
                    == static_cast<int>(AnisotropicParameterNames(param, dim).size()));
        }
    }
}

}  // namespace

int main() {
    TestParameterCount();
    TestThomsen();
    TestAzimuthalForms(0.0);
    TestAzimuthalForms(30.0);
    TestAzimuthalOneToOne();
    TestAgainstSpecfem();
    TestJacobian("voigt", 3, std::vector<double>(22, 1.0e9), 0.0);
    TestJacobian("thomsen", 2, {3000.0, 1732.0, 0.15, 0.05, 30.0, kRho}, 0.0);
    TestJacobian("thomsen", 3, {3000.0, 1732.0, 0.15, 0.05, 0.1, 40.0, 65.0, kRho}, 15.0);
    TestJacobian("azimuthal", 3, AzimuthalMedium(), 15.0);
    std::printf("aniso_parameterization_test: ok\n");
    return 0;
}
