// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Parameterization.hpp
 * @brief The maps from a user's anisotropic parameters to the Voigt moduli,
 *        and their derivatives
 *
 * The solver works in the Voigt moduli c_IJ (AnisotropicElasticMaterial.hpp).
 * A parameterization p -> (c, rho) sits outside it together with its
 * derivative dc/dp, which is all the rest needs: the material is built from
 * c(p), the kernels in p are K_p = sum_k dc_k/dp K_ck (+ K_rho for rho), and
 * a Born perturbation dp is dc = (dc/dp) dp. Parameter names and order are
 * AnisotropicParameterNames() (common/AnisotropicModuli.hpp), rho last.
 * Every derivative below is written out; aniso_parameterization_test checks
 * them against central differences.
 *
 * voigt
 *   c = p, dc/dp the identity.
 *
 * thomsen  (Thomsen 1986)
 *   A transversely isotropic medium about its axis, in the axis frame
 *     c33 = rho vp0^2, c44 = c55 = rho vs0^2,
 *     c11 = c22 = c33 (1 + 2 eps), c66 = c44 (1 + 2 gamma), c12 = c11 - 2 c66,
 *     c13 = c23 = S - c44,  S = sqrt((c33 - c44)(c33 (1 + 2 delta) - c44)),
 *   turned so that the axis, tilted by `tilt` from the vertical, leans
 *   towards the azimuth `azimuth` (from +y towards +x): R = Rz(90 - azimuth)
 *   Ry(tilt). The rotation acts on the Kelvin form, C = Q K Q^T with
 *   Q_ab = E_a : (R E_b R^T) for the orthonormal Kelvin basis E, so
 *     dC/dp     = Q (dK/dp) Q^T                     for the axis-frame p,
 *     dC/dangle = Q' K Q^T + Q K Q'^T,  Q'_ab = E_a : (R' E_b R^T + R E_b R'^T).
 *   In 2D the axis tilts in the plane towards +x (azimuth 90, gamma 0) and
 *   the moduli are the plane's.
 *
 * azimuthal  (Montagner & Nataf 1986; the odd terms below are defined here)
 *   In the local frame (1 north, 2 east, 3 down) and for horizontal
 *   propagation along n = (cos psi, sin psi, 0), psi from north towards east,
 *   with t = (-sin psi, cos psi, 0) and e3 the vertical, the moduli give
 *     n n : C : n n = A + Bc cos2psi + Bs sin2psi + Ec cos4psi + Es sin4psi
 *     e3 n : C : e3 n = L + Gc cos2psi + Gs sin2psi
 *     t n : C : t n = N - Ec cos4psi - Es sin4psi
 *     n n : C : e3 e3 = F + Hc cos2psi + Hs sin2psi,   C3333 = C
 *   which is
 *     A = (3 C11 + 3 C22 + 2 C12 + 4 C66)/8   Bc = (C11 - C22)/2   Bs = C16 + C26
 *     N = (C11 + C22 - 2 C12 + 4 C66)/8       Ec = (C11 + C22 - 2 C12 - 4 C66)/8
 *     Es = (C16 - C26)/2   L = (C44 + C55)/2   Gc = (C55 - C44)/2   Gs = C45
 *     F = (C13 + C23)/2   Hc = (C13 - C23)/2   Hs = C36   C = C33.
 *   The eight moduli these leave (C14 C15 C24 C25 C34 C35 C46 C56) couple
 *   the vertical to the horizontal and vary with psi and 3 psi:
 *     n n : C : e3 n = P1c cos psi + P1s sin psi + P3c cos3psi + P3s sin3psi
 *     t n : C : e3 n = T1c cos psi + T1s sin psi + (P3s cos3psi - P3c sin3psi)
 *     e3 e3 : C : e3 n = V1c cos psi + V1s sin psi
 *   (the 3 psi part of the second is the first's turned, so these are eight
 *   numbers), the parameters p1c p1s p3c p3s t1c t1s v1c v1s:
 *     P1c = (3 C15 + C25 + 2 C46)/4   P1s = (C14 + 3 C24 + 2 C56)/4
 *     P3c = (C15 - C25 - 2 C46)/4     P3s = (C14 - C24 + 2 C56)/4
 *     T1c = (C24 - C14 + 2 C56)/4     T1s = (C25 - C15 - 2 C46)/4
 *     V1c = C35                       V1s = C34.
 *   They do not enter the phase velocity of a surface wave at first order
 *   (which sees only 2 psi and 4 psi) but do its polarisation. The map
 *   inverts to the moduli in closed form (below), it is linear, so dc/dp is
 *   a constant matrix, and the local frame is turned to the mesh's (x east,
 *   y north, z up) as a rotation. 3D only.
 *
 * `azimuth_reference` (degrees, 3D; thomsen and azimuthal) turns the whole
 * medium about the vertical: azimuths are then measured from that direction
 * (clockwise from +y) instead of from +y.
 */

#ifndef SEM_ANISOTROPIC_PARAMETERIZATION_HPP
#define SEM_ANISOTROPIC_PARAMETERIZATION_HPP

#include "common/AnisotropicModuli.hpp"
#include <cmath>
#include <string>
#include <vector>

namespace SEM {
namespace aniso {

namespace detail {

constexpr double kDeg = M_PI / 180.0;

/// Kelvin basis of symmetric 3 x 3 tensors in Voigt order xx yy zz yz xz xy.
inline void KelvinBasis(double E[6][3][3]) {
    const double h = 1.0 / std::sqrt(2.0);
    for (int a = 0; a < 6; a++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) { E[a][i][j] = 0.0; }
    E[0][0][0] = E[1][1][1] = E[2][2][2] = 1.0;
    E[3][1][2] = E[3][2][1] = h;
    E[4][0][2] = E[4][2][0] = h;
    E[5][0][1] = E[5][1][0] = h;
}

/// 21 Voigt moduli <-> the 6 x 6 Kelvin matrix (shear rows/columns x sqrt 2).
inline void ToKelvin(const double c[21], double k[6][6]) {
    const double s[6] = {1, 1, 1, std::sqrt(2.0), std::sqrt(2.0), std::sqrt(2.0)};
    int p = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++, p++) { k[i][j] = k[j][i] = c[p] * s[i] * s[j]; }
}
inline void FromKelvin(const double k[6][6], double c[21]) {
    const double s[6] = {1, 1, 1, std::sqrt(2.0), std::sqrt(2.0), std::sqrt(2.0)};
    int p = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++, p++) { c[p] = k[i][j] / (s[i] * s[j]); }
}

/// Q_ab = E_a : (r E_b s^T): with s = r the Kelvin form of the rotation r;
/// Q(r', r) + Q(r, r') is its derivative along r'.
inline void KelvinQ(const double r[3][3], const double s[3][3], double q[6][6]) {
    // Built once: this runs several times per point of every model.
    struct Basis { double E[6][3][3]; Basis() { KelvinBasis(E); } };
    static const Basis basis;
    const auto& E = basis.E;
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 6; b++) {
            double acc = 0.0;
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    if (E[a][i][j] == 0.0) { continue; }
                    for (int m = 0; m < 3; m++)
                        for (int n = 0; n < 3; n++) {
                            if (E[b][m][n] != 0.0) {
                                acc += E[a][i][j] * r[i][m] * E[b][m][n] * s[j][n];
                            }
                        }
                }
            q[a][b] = acc;
        }
}

/// out = a k b^T for 6 x 6 matrices.
inline void Sandwich(const double a[6][6], const double k[6][6], const double b[6][6],
                     double out[6][6]) {
    double t[6][6];
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double acc = 0.0;
            for (int m = 0; m < 6; m++) { acc += a[i][m] * k[m][j]; }
            t[i][j] = acc;
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            double acc = 0.0;
            for (int m = 0; m < 6; m++) { acc += t[i][m] * b[j][m]; }
            out[i][j] = acc;
        }
}

/// The moduli c rotated by r: Q c Q^T in the Kelvin form.
inline void Rotate(const double r[3][3], double c[21]) {
    double q[6][6], k[6][6], out[6][6];
    KelvinQ(r, r, q);
    ToKelvin(c, k);
    Sandwich(q, k, q, out);
    FromKelvin(out, c);
}

inline void Mul(const double a[3][3], const double b[3][3], double out[3][3]) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double acc = 0.0;
            for (int m = 0; m < 3; m++) { acc += a[i][m] * b[m][j]; }
            out[i][j] = acc;
        }
}

/// Rotation about z by `a` (radians, counter-clockwise seen from +z), and
/// its derivative in a.
inline void RotZ(double a, double r[3][3], double dr[3][3]) {
    const double c = std::cos(a), s = std::sin(a);
    const double R[3][3] = {{c, -s, 0}, {s, c, 0}, {0, 0, 1}};
    const double D[3][3] = {{-s, -c, 0}, {c, -s, 0}, {0, 0, 0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) { r[i][j] = R[i][j]; dr[i][j] = D[i][j]; }
}

/// Rotation about y by `t` (z towards +x), and its derivative in t.
inline void RotY(double t, double r[3][3], double dr[3][3]) {
    const double c = std::cos(t), s = std::sin(t);
    const double R[3][3] = {{c, 0, s}, {0, 1, 0}, {-s, 0, c}};
    const double D[3][3] = {{-s, 0, c}, {0, 0, 0}, {-c, 0, -s}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) { r[i][j] = R[i][j]; dr[i][j] = D[i][j]; }
}

/// The turn by azimuth_reference: clockwise seen from above by `ref_deg`.
inline void ReferenceTurn(double ref_deg, double r[3][3]) {
    double dr[3][3];
    RotZ(-ref_deg * kDeg, r, dr);
}

/// The 2D moduli (x, z vertical, xz) of the 3D ones.
inline void PlaneOf3D(const double c3[21], double* c2) {
    // 3D order index of (i, j): c11 0, c13 2, c15 4, c33 11, c35 13, c55 18.
    c2[0] = c3[0]; c2[1] = c3[2]; c2[2] = c3[4];
    c2[3] = c3[11]; c2[4] = c3[13]; c2[5] = c3[18];
}

// ---- thomsen ---------------------------------------------------------------

/// Axis-frame VTI moduli (21, 3D order) of (vp0, vs0, eps, delta, gamma, rho)
/// and, if `d` is given, their derivatives d[j][k] in that same order.
inline void ThomsenLocal(const double q[6], double c[21], double d[6][21]) {
    const double vp = q[0], vs = q[1], eps = q[2], delta = q[3], gamma = q[4], rho = q[5];
    const double c33 = rho * vp * vp, c44 = rho * vs * vs;
    const double c11 = c33 * (1 + 2 * eps), c66 = c44 * (1 + 2 * gamma);
    const double a = c33 - c44, b = c33 * (1 + 2 * delta) - c44;
    const double S = std::sqrt(a * b);
    for (int k = 0; k < 21; k++) { c[k] = 0.0; }
    // 3D order: c11 0, c12 1, c13 2, c22 6, c23 7, c33 11, c44 15, c55 18, c66 20
    c[0] = c[6] = c11;
    c[1] = c11 - 2 * c66;
    c[2] = c[7] = S - c44;
    c[11] = c33;
    c[15] = c[18] = c44;
    c[20] = c66;
    if (!d) { return; }
    for (int j = 0; j < 6; j++) {
        // derivatives of c33, c44, eps, delta, gamma along parameter j
        const double dc33 = j == 0 ? 2 * rho * vp : j == 5 ? vp * vp : 0.0;
        const double dc44 = j == 1 ? 2 * rho * vs : j == 5 ? vs * vs : 0.0;
        const double de = j == 2 ? 1.0 : 0.0, dd = j == 3 ? 1.0 : 0.0, dg = j == 4 ? 1.0 : 0.0;
        const double dc11 = (1 + 2 * eps) * dc33 + 2 * c33 * de;
        const double dc66 = (1 + 2 * gamma) * dc44 + 2 * c44 * dg;
        const double da = dc33 - dc44;
        const double db = (1 + 2 * delta) * dc33 + 2 * c33 * dd - dc44;
        const double dS = (b * da + a * db) / (2 * S);
        for (int k = 0; k < 21; k++) { d[j][k] = 0.0; }
        d[j][0] = d[j][6] = dc11;
        d[j][1] = dc11 - 2 * dc66;
        d[j][2] = d[j][7] = dS - dc44;
        d[j][11] = dc33;
        d[j][15] = d[j][18] = dc44;
        d[j][20] = dc66;
    }
}

/// Thomsen in 3D: moduli and, if `jac`, dc/dp (21 x 8 for vp0 vs0 epsilon
/// delta gamma tilt azimuth rho).
inline void Thomsen3D(const double* p, double ref_deg, double c[21], double* jac) {
    const double q[6] = {p[0], p[1], p[2], p[3], p[4], p[7]};
    double cl[21], dl[6][21];
    ThomsenLocal(q, cl, jac ? dl : nullptr);
    double ry[3][3], dry[3][3], rz[3][3], drz[3][3], rref[3][3];
    RotY(p[5] * kDeg, ry, dry);
    RotZ((90.0 - p[6]) * kDeg, rz, drz);
    ReferenceTurn(ref_deg, rref);
    double t[3][3], r[3][3];
    Mul(rref, rz, t);
    Mul(t, ry, r);
    double Q[6][6], K[6][6], out[6][6];
    KelvinQ(r, r, Q);
    ToKelvin(cl, K);
    Sandwich(Q, K, Q, out);
    FromKelvin(out, c);
    if (!jac) { return; }
    const int np = 8;
    // the axis-frame parameters: Q dK Q^T
    const int col[6] = {0, 1, 2, 3, 4, 7};
    for (int j = 0; j < 6; j++) {
        double dK[6][6], dc[21];
        ToKelvin(dl[j], dK);
        Sandwich(Q, dK, Q, out);
        FromKelvin(out, dc);
        for (int k = 0; k < 21; k++) { jac[k * np + col[j]] = dc[k]; }
    }
    // the angles: Q' K Q^T + Q K Q'^T, Q' = Q(r', r) + Q(r, r')
    auto angle = [&](const double dr[3][3], int jcol) {
        double q1[6][6], q2[6][6], dQ[6][6], a1[6][6], a2[6][6], dc[21];
        KelvinQ(dr, r, q1);
        KelvinQ(r, dr, q2);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) { dQ[i][j] = q1[i][j] + q2[i][j]; }
        Sandwich(dQ, K, Q, a1);
        Sandwich(Q, K, dQ, a2);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) { a1[i][j] += a2[i][j]; }
        FromKelvin(a1, dc);
        for (int k = 0; k < 21; k++) { jac[k * np + jcol] = dc[k]; }
    };
    double drt[3][3], drp[3][3], u[3][3];
    // d/dtilt (degrees): rref rz ry' kDeg
    Mul(t, dry, drt);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) { drt[i][j] *= kDeg; }
    angle(drt, 5);
    // d/dazimuth (degrees): rref rz' ry * d(90 - az)/daz = -kDeg
    Mul(rref, drz, u);
    Mul(u, ry, drp);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) { drp[i][j] *= -kDeg; }
    angle(drp, 6);
}

// ---- azimuthal ----------------------------------------------------------------

/// Montagner & Nataf's terms (and the eight odd ones) to the 21 moduli in the
/// local (north, east, down) frame: the inverse of the definitions above.
inline void AzimuthalLocal(const double* p, double c[21]) {
    const double A = p[0], C = p[1], F = p[2], L = p[3], N = p[4];
    const double Bc = p[5], Bs = p[6], Gc = p[7], Gs = p[8], Hc = p[9], Hs = p[10];
    const double Ec = p[11], Es = p[12];
    const double P1c = p[13], P1s = p[14], P3c = p[15], P3s = p[16];
    const double T1c = p[17], T1s = p[18], V1c = p[19], V1s = p[20];
    double M[6][6] = {};
    auto set = [&](int i, int j, double v) { M[i - 1][j - 1] = M[j - 1][i - 1] = v; };
    // From A + Ec = (C11 + C22)/2, Bc = (C11 - C22)/2, A - 2N - Ec = C12,
    // N - Ec = C66, Bs = C16 + C26, Es = (C16 - C26)/2:
    set(1, 1, A + Bc + Ec);
    set(2, 2, A - Bc + Ec);
    set(1, 2, A - 2 * N - Ec);
    set(6, 6, N - Ec);
    set(1, 6, Bs / 2 + Es);
    set(2, 6, Bs / 2 - Es);
    set(1, 3, F + Hc);
    set(2, 3, F - Hc);
    set(3, 6, Hs);
    set(3, 3, C);
    set(4, 4, L - Gc);
    set(5, 5, L + Gc);
    set(4, 5, Gs);
    // The odd terms, solved for the eight moduli they hold.
    set(1, 5, P1c + P3c);
    set(2, 5, P1c - P3c + 2 * T1s);
    set(4, 6, -(P3c + T1s));
    set(2, 4, P1s - P3s);
    set(5, 6, P3s + T1c);
    set(1, 4, P1s + P3s - 2 * T1c);
    set(3, 5, V1c);
    set(3, 4, V1s);
    int q = 0;
    for (int i = 0; i < 6; i++)
        for (int j = i; j < 6; j++, q++) { c[q] = M[i][j]; }
}

/// Azimuthal in 3D: the local moduli turned to (x east, y north, z up) --
/// x = local 2, y = local 1, z = -local 3 -- and by azimuth_reference.
inline void Azimuthal3D(const double* p, double ref_deg, double c[21]) {
    AzimuthalLocal(p, c);
    const double toENU[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, -1}};
    double rref[3][3], r[3][3];
    ReferenceTurn(ref_deg, rref);
    Mul(rref, toENU, r);
    Rotate(r, c);
}

}  // namespace detail

/// c(p) (c in AnisotropicModuliNames(dim) order; p with rho last) and, if
/// `jac` is given, dc/dp: nc x np, row k = modulus, column j = parameter.
inline void VoigtAndJacobian(AnisoParam kind, int np, int dim, const double* p,
                             double ref_deg, double* c, double* jac) {
    const int nc = AnisotropicModuliCount(dim);
    if (jac) {
        for (int k = 0; k < nc * np; k++) { jac[k] = 0.0; }
    }
    if (kind == AnisoParam::Voigt) {
        for (int k = 0; k < nc; k++) {
            c[k] = p[k];
            if (jac) { jac[k * np + k] = 1.0; }
        }
        return;
    }
    if (kind == AnisoParam::Thomsen) {
        if (dim == 3) {
            detail::Thomsen3D(p, ref_deg, c, jac);
            return;
        }
        // 2D: vp0 vs0 epsilon delta tilt rho, as 3D with gamma 0 and the
        // axis leaning towards +x (azimuth 90), the plane's moduli taken.
        const double p3[8] = {p[0], p[1], p[2], p[3], 0.0, p[4], 90.0, p[5]};
        double c3[21], j3[21 * 8];
        detail::Thomsen3D(p3, 0.0, c3, jac ? j3 : nullptr);
        detail::PlaneOf3D(c3, c);
        if (!jac) { return; }
        const int from[6] = {0, 1, 2, 3, 5, 7};   // 3D columns of the 2D parameters
        for (int j = 0; j < 6; j++) {
            double col3[21], col2[6];
            for (int k = 0; k < 21; k++) { col3[k] = j3[k * 8 + from[j]]; }
            detail::PlaneOf3D(col3, col2);
            for (int k = 0; k < 6; k++) { jac[k * np + j] = col2[k]; }
        }
        return;
    }
    // azimuthal (3D): linear, so column j is the map of the j-th unit vector.
    detail::Azimuthal3D(p, ref_deg, c);
    if (!jac) { return; }
    for (int j = 0; j + 1 < np; j++) {
        double e[22] = {};
        e[j] = 1.0;
        double cj[21];
        detail::Azimuthal3D(e, ref_deg, cj);
        for (int k = 0; k < 21; k++) { jac[k * np + j] = cj[k]; }
    }
}

/// The same by name, with its parameter count, for the callers outside the
/// per-point paths.
inline void VoigtAndJacobian(const std::string& param, int dim, const double* p,
                             double ref_deg, double* c, double* jac) {
    VoigtAndJacobian(ParseAnisoParam(param), AnisotropicParameterCount(param, dim),
                     dim, p, ref_deg, c, jac);
}

/// The parameters of an isotropic medium (lambda, mu, rho) in `param`, rho
/// last: what an isotropic source -- a 1D Earth model, CRUST1.0, an isotropic
/// geographic model -- fills an anisotropic material with.
inline void IsotropicParameters(const std::string& param, int dim, double lambda,
                                double mu, double rho, double* p) {
    const int np = AnisotropicParameterCount(param, dim);
    for (int j = 0; j < np; j++) { p[j] = 0.0; }
    p[np - 1] = rho;
    if (param == "voigt") {
        // c_II = lambda + 2 mu (normal), c_IJ = lambda between normals, c_II =
        // mu (shear), in the upper-triangle order.
        const int n = dim == 2 ? 3 : 6;
        int q = 0;
        for (int i = 0; i < n; i++)
            for (int j = i; j < n; j++, q++) {
                if (i < dim && j < dim) { p[q] = (i == j) ? lambda + 2 * mu : lambda; }
                else if (i == j) { p[q] = mu; }
            }
        return;
    }
    if (param == "thomsen") {
        p[0] = std::sqrt((lambda + 2 * mu) / rho);
        p[1] = std::sqrt(mu / rho);
        return;   // eps, delta, gamma, tilt, azimuth zero
    }
    // azimuthal: A = C = lambda + 2 mu, F = lambda, L = N = mu
    p[0] = lambda + 2 * mu;
    p[1] = lambda + 2 * mu;
    p[2] = lambda;
    p[3] = mu;
    p[4] = mu;
}

/// c(p) alone.
inline void ToVoigt(const std::string& param, int dim, const double* p, double ref_deg,
                    double* c) {
    VoigtAndJacobian(param, dim, p, ref_deg, c, nullptr);
}

}  // namespace aniso
}  // namespace SEM

#endif  // SEM_ANISOTROPIC_PARAMETERIZATION_HPP
