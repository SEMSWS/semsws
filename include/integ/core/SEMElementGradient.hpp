// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMElementGradient.hpp
 * @brief The reference gradient at one GLL point of fields held in shared
 *        memory, the k loop every element kernel runs.
 *
 * The sensitivity kernels and the field DFTs take the gradient the same way:
 * per point, the 1D derivative matrix against each tensor line of the element,
 *
 *   d/dxi  f(ix, iy[, iz]) = sum_k f(k, iy[, iz]) l'_k(xi_ix)
 *   d/deta f(ix, iy[, iz]) = sum_k f(ix, k[, iz]) l'_k(xi_iy)     (and zeta)
 *
 * with s_dshape[ix][k] = l'_k(xi_ix) and the fields [iy][ix] / [iz][iy][ix]
 * in shared memory (SharedFields2D/3D, SharedBasis), or any accessor of the
 * same shape -- the DFTs read the global field through the gather map. NF
 * fields share one k loop, so the basis is read once a
 * k for all of them, and each sum is kept in a local of its own until the
 * loop ends: summed into an aggregate's members, g++ SLP-vectorizes the
 * unrolled loop into separate multiplies and adds, which round differently
 * from the scalar loop's fused multiply-adds. The physical gradient is then
 * the inverse Jacobian's (VectorGradient2D/3D).
 *
 * The stiffness skeletons (SEMElementKernel.hpp) keep their own loops, which
 * are faster for the 3D anisotropic kernels.
 */

#ifndef SEM_ELEMENT_GRADIENT_HPP
#define SEM_ELEMENT_GRADIENT_HPP

#include "common/GpuMacros.hpp"
#include <mfem.hpp>

namespace SEM {

/// NF fields of an element in shared memory, [iy][ix] each: s(f, ix, iy).
template <int NGLL, int NF>
struct SharedFields2D {
    const real_t (*f[NF])[NGLL];
    SEM_KERNEL_INLINE real_t operator()(int i, int ix, int iy) const { return f[i][iy][ix]; }
};

/// NF fields of an element in shared memory, [iz][iy][ix] each.
template <int NGLL, int NF>
struct SharedFields3D {
    const real_t (*f[NF])[NGLL][NGLL];
    SEM_KERNEL_INLINE real_t operator()(int i, int ix, int iy, int iz) const
    {
        return f[i][iz][iy][ix];
    }
};

/// The 1D basis derivative in shared memory, s_dshape[i][k] = l'_k(xi_i).
template <int NGLL>
struct SharedBasis {
    const real_t (*h)[NGLL];
    SEM_KERNEL_INLINE real_t operator()(int i, int k) const { return h[i][k]; }
};

/// NF fields read from global vectors through a 2D gather map (Reshape'd
/// [ngll, ngll, ne]), at element e: s(f, ix, iy) = u[f][map(ix, iy, e)].
template <int NF, class Map>
struct GatheredFields2D {
    const real_t* u[NF];
    Map map;
    int e;
    SEM_KERNEL_INLINE real_t operator()(int i, int ix, int iy) const { return u[i][map(ix, iy, e)]; }
};

/// The basis derivative as SEMGeometry's view holds it, dshape(k, i) = l'_k(xi_i).
template <class View>
struct ViewBasis {
    View dshape;
    SEM_KERNEL_INLINE real_t operator()(int i, int k) const { return dshape(k, i); }
};

/// d_xi[f], d_eta[f] at (ix, iy) of NF fields, n points a line: s(f, ix, iy)
/// the fields, hp(i, k) = l'_k(xi_i) the basis.
template <int NF, class Fields, class Basis>
SEM_KERNEL_INLINE void ReferenceGradient2D(int n, const Fields& s, const Basis& hp, int ix,
                                           int iy, real_t (&d_xi)[NF], real_t (&d_eta)[NF])
{
    real_t a[NF], b[NF];
    for (int f = 0; f < NF; ++f) { a[f] = 0; b[f] = 0; }
    SEM_NOUNROLL
    for (int k = 0; k < n; ++k) {
        const real_t hp_x = hp(ix, k);
        for (int f = 0; f < NF; ++f) { a[f] += s(f, k, iy) * hp_x; }
        const real_t hp_y = hp(iy, k);
        for (int f = 0; f < NF; ++f) { b[f] += s(f, ix, k) * hp_y; }
    }
    for (int f = 0; f < NF; ++f) { d_xi[f] = a[f]; d_eta[f] = b[f]; }
}

/// d_xi[f], d_eta[f], d_zeta[f] at (ix, iy, iz) of NF fields s(f, ix, iy, iz).
template <int NF, class Fields, class Basis>
SEM_KERNEL_INLINE void ReferenceGradient3D(int n, const Fields& s, const Basis& hp, int ix,
                                           int iy, int iz, real_t (&d_xi)[NF],
                                           real_t (&d_eta)[NF], real_t (&d_zeta)[NF])
{
    real_t a[NF], b[NF], c[NF];
    for (int f = 0; f < NF; ++f) { a[f] = 0; b[f] = 0; c[f] = 0; }
    SEM_NOUNROLL
    for (int k = 0; k < n; ++k) {
        const real_t hp_x = hp(ix, k);
        for (int f = 0; f < NF; ++f) { a[f] += s(f, k, iy, iz) * hp_x; }
        const real_t hp_y = hp(iy, k);
        for (int f = 0; f < NF; ++f) { b[f] += s(f, ix, k, iz) * hp_y; }
        const real_t hp_z = hp(iz, k);
        for (int f = 0; f < NF; ++f) { c[f] += s(f, ix, iy, k) * hp_z; }
    }
    for (int f = 0; f < NF; ++f) { d_xi[f] = a[f]; d_eta[f] = b[f]; d_zeta[f] = c[f]; }
}

}  // namespace SEM

#endif  // SEM_ELEMENT_GRADIENT_HPP
