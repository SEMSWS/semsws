// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file KelvinForm.hpp
 * @brief The stiffness in the Kelvin (Mandel) form, for 2D and 3D alike
 *
 * Voigt moduli with the shear rows and columns scaled by sqrt(2) (and the
 * shear-shear block by 2) form a symmetric matrix whose eigenvalues are the
 * medium's eigenstiffnesses. Two facts the materials use, the same in either
 * dimension:
 *
 *  - The medium is stable iff that matrix is positive definite.
 *  - For a direction n and polarisation a (unit vectors) every phase
 *    velocity is rho v^2 = E : C : E with E = (a n)_sym, |E|^2 = (1 +
 *    (a.n)^2) / 2 in [1/2, 1]. Splitting C into its nearest isotropic part
 *    (lambda, mu) and dC, the isotropic part gives exactly lambda (a.n)^2 +
 *    mu (1 + (a.n)^2), between mu and lambda + 2 mu, and |E : dC : E| <= d,
 *    d the spectral radius of dC. So
 *
 *        max(mu - d, lambda_min / 2) <= rho v^2 <= min(lambda + 2 mu + d, lambda_max)
 *
 *    for every direction, with no sampling: exact for an isotropic tensor,
 *    in 2D within 0.1% of the sampled extremes for tilted VTI media with
 *    eps up to 0.4 (1.2% for eps = -0.1), in 3D the minimum exact and the
 *    maximum 3-4% high for tilted VTI (kelvin_form_test): the remainder's
 *    radius also counts directions of dC no qP wave sees, which costs the
 *    CFL check a little margin and never safety. VelocityBounds() evaluates
 *    it, in 2D or 3D.
 */

#ifndef SEM_KELVIN_FORM_HPP
#define SEM_KELVIN_FORM_HPP

#include <cmath>

#include <mfem.hpp>   // MFEM_HOST_DEVICE: every function here runs on the device too

namespace SEM {
namespace kelvin {

/// Smallest and largest eigenvalue of the symmetric n x n matrix `a`
/// (row-major, n <= 6), by cyclic Jacobi rotations. `a` is overwritten.
MFEM_HOST_DEVICE inline void EigenRange(double* a, int n, double& lmin, double& lmax) {
    for (int sweep = 0; sweep < 50; sweep++) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; i++) {
            diag += a[i * n + i] * a[i * n + i];
            for (int j = i + 1; j < n; j++) { off += a[i * n + j] * a[i * n + j]; }
        }
        if (off <= 1e-30 * diag) { break; }
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                const double apq = a[p * n + q];
                if (apq == 0.0) { continue; }
                const double theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0)
                                 / (fabs(theta) + sqrt(theta * theta + 1.0));
                const double c = 1.0 / sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < n; k++) {
                    const double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; k++) {
                    const double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    lmin = lmax = a[0];
    for (int i = 1; i < n; i++) {
        lmin = fmin(lmin, a[i * n + i]);
        lmax = fmax(lmax, a[i * n + i]);
    }
}

/// The Kelvin matrix (row-major, 3 x 3 in 2D, 6 x 6 in 3D) of the Voigt
/// moduli `c`, given as the upper triangle row by row -- the order of
/// AnisotropicModuliNames(dim): the normal components first (2 in 2D, 3 in
/// 3D), then the shear ones, whose rows and columns carry sqrt(2).
template <typename T>
MFEM_HOST_DEVICE inline void Matrix(const T* c, int dim, double* k) {
    const int n = dim == 2 ? 3 : 6;
    const double r2 = sqrt(2.0);
    int p = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++, p++) {
            const double s = (i >= dim ? r2 : 1.0) * (j >= dim ? r2 : 1.0);
            k[i * n + j] = k[j * n + i] = s * static_cast<double>(c[p]);
        }
    }
}

/// The 2D call.
template <typename T>
MFEM_HOST_DEVICE inline void Matrix2D(const T c[6], double k[9]) { Matrix(c, 2, k); }

/// Bounds on every phase velocity of the medium whose Kelvin matrix is `k`
/// (dim = 2: 3 x 3, dim = 3: 6 x 6, normal components first), with
/// (lambda, mu) its nearest isotropic medium and density rho (see the file
/// comment). Also returns the smallest Kelvin eigenvalue, for the positive
/// definiteness check. `k` is left unchanged.
MFEM_HOST_DEVICE inline void VelocityBounds(const double* k, int dim, double lambda, double mu,
                           double rho, double& vmin, double& vmax, double& kmin) {
    const int n = dim == 2 ? 3 : 6;
    double a[36], d[36];
    for (int i = 0; i < n * n; i++) { a[i] = k[i]; d[i] = k[i]; }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double iso = 0.0;
            if (i < dim && j < dim) { iso = lambda + (i == j ? 2.0 * mu : 0.0); }
            else if (i == j) { iso = 2.0 * mu; }
            d[i * n + j] -= iso;
        }
    }
    double kmax, dmin, dmax;
    EigenRange(a, n, kmin, kmax);
    EigenRange(d, n, dmin, dmax);
    const double r = fmax(fabs(dmin), fabs(dmax));
    const double upper = fmin(lambda + 2.0 * mu + r, kmax);
    const double lower = fmax(mu - r, 0.5 * kmin);
    vmax = sqrt(upper / rho);
    vmin = sqrt(fmax(lower, 0.0) / rho);
}

/// The nearest isotropic medium (Fedorov; Browaeys & Chevrot): kappa from
/// the normal block, mu from the trace, lambda = kappa - 2 mu / dim.
template <typename T>
MFEM_HOST_DEVICE inline void NearestIsotropic(const T* c, int dim, double& lambda,
                                              double& mu) {
    const int n = dim == 2 ? 3 : 6;
    double k[36];
    Matrix(c, dim, k);
    double normal = 0.0, trace = 0.0;
    for (int i = 0; i < n; i++) {
        trace += k[i * n + i];
        if (i < dim) {
            for (int j = 0; j < dim; j++) { normal += k[i * n + j]; }
        }
    }
    const double kappa = normal / (dim * dim);
    mu = (trace - normal / dim) / (2.0 * (n - 1));
    lambda = kappa - 2.0 * mu / dim;
}

/// The Voigt moduli of P_vol (kappa = 1) and of 2 P_dev (mu = 1): the
/// directions in which an isotropic kappa and mu move a tensor.
MFEM_HOST_DEVICE inline void IsotropicDirections(int dim, double* vol, double* dev) {
    const int n = dim == 2 ? 3 : 6;
    int p = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i; j < n; j++, p++) {
            const bool normal = i < dim && j < dim;
            vol[p] = normal ? 1.0 : 0.0;
            dev[p] = normal ? 2.0 * ((i == j ? 1.0 : 0.0) - 1.0 / dim) : (i == j ? 1.0 : 0.0);
        }
    }
}

}  // namespace kelvin
}  // namespace SEM

#endif  // SEM_KELVIN_FORM_HPP
