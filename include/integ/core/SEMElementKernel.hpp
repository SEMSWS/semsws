// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMElementKernel.hpp
 * @brief The element loop every SEM stiffness kernel shares, one per shape.
 *
 * A stiffness action -K u is the same sequence for every physics: gather the
 * element's nodal values into shared memory, take the reference gradient with
 * the 1D derivative matrix, map it to the physical frame with the inverse
 * Jacobian, apply the constitutive law, pull the result back through
 * invJ^T * detJ, take the weighted divergence with the transposed derivative
 * matrix, and scatter the negated force with an atomic add. Only the
 * constitutive step differs, so it is the only thing a physics writes: a
 * small `Law` struct of device views, passed by value into the forall and
 * inlined at its one call site.
 *
 * Four skeletons, one per shape:
 *
 *   SEMScalarKernel2D / SEMScalarKernel3D   one unknown per node (acoustic)
 *   SEMVectorKernel2D / SEMVectorKernel3D   Dim unknowns per node (elastic)
 *
 * Law hooks (all `SEM_KERNEL_INLINE ... const`, so they inline into the loop):
 *
 *   vector:  void Stress(ix, iy, [iz,] e, const VectorGradient{2,3}D& g,
 *                        Stress{2,3}D& s)
 *            the stress from the displacement gradient at one GLL point. g
 *            carries the reference gradient and the inverse Jacobian, with
 *            the physical gradient as member functions; a law that keeps
 *            memory variables reads and updates them here.
 *   scalar:  real_t Force(ix, iy, [iz,] e, sum_x, sum_y, [sum_z,] wx, wy, [wz])
 *            what this point adds to f, minus sign included, from the
 *            reference divergence sums and the GLL weights of the point.
 *            The flux itself is not the law's: it is the integrator's
 *            precomputed metric D = detJ (1/rho) invJ invJ^T
 *            (AcousticFluxMetric in SEMGeometry.hpp) times the reference
 *            gradient, which the scalar skeletons read in place of invJ.
 *
 * Every product and sum keeps its order and grouping (D is formed in double
 * and rounded once), the k loops are SEM_NOUNROLL (see GpuMacros.hpp), and
 * the scalar force belongs to the law because the 3D
 * viscoacoustic kernel weights as `(sum_x * wy) * wz` and the others as
 * `sum_x * (wy * wz)`. The same source arithmetic is not enough where the
 * compiler contracts a*b+c into an FMA (g++ does by default): which products
 * it fuses depends on the shape of the code around them, so the gradient is
 * summed in locals and every hook is force-inlined (SEM_KERNEL_INLINE).
 *
 * Each skeleton is a free function template so its extended
 * `__host__ __device__` lambda is legal under nvcc (it may not live in a
 * private or protected member function), and each physics instantiates it
 * from its own translation unit, which keeps the heavy compiles split.
 *
 * Basis layout, the same for every skeleton. dshape(k, ix) = l'_k(xi_ix),
 * the derivative of the k-th 1D Lagrange basis at the ix-th GLL node. The
 * data is stored row-major in geom.dxshape[ngll * ngll]:
 *   dxshape[i * ngll + j] = l'_j(xi_i)
 * (SEMGeometry: CalcDShape at IntPoint(i) with lex[j] = (j,0[,0]); the
 * tensor-product basis makes dshape_mat(lex[j], 0) reduce to l'_j(xi_i)).
 * MFEM's Reshape is column-major, view(a, b) = data[a + b * ngll], so
 *   dshape(k, ix)   = data[ix * ngll + k] = l'_k(xi_ix)        (gradient)
 *   dshape_w(ix, k) = data[k * ngll + ix] = l'_ix(xi_k) * w_k  (divergence)
 * with dxshape_w[i * ngll + j] = l'_j(xi_i) * w_i. The same 1D basis serves
 * every direction. Shared copies are s_dshape[ix][k] = dshape(k, ix) for the
 * gradient and s_dshape_w[k][ix] = dshape_w(ix, k) for the divergence.
 *
 * Shared arrays are [iz][iy][ix]: ix innermost, so the threads of a warp
 * (MFEM_FOREACH_THREAD(x) varies fastest) touch consecutive words.
 *
 * Inverse Jacobian, packed with detJ per point (SEMGeometry), read by the
 * vector skeletons:
 *   2D  invJPacked(comp, ix, iy, e):  0=dxi/dx, 1=deta/dy, 2=dxi/dy,
 *                                     3=deta/dx, 4=detJ -- NOT row-major
 *   3D  invJPacked(comp, ix, iy, iz, e):  0-8 = invJ row-major,
 *                                     invJ[i][j] = j_{3i+j}, 9 = detJ
 */

#ifndef SEM_ELEMENT_KERNEL_HPP
#define SEM_ELEMENT_KERNEL_HPP

#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>
#include <type_traits>

namespace SEM {

/// Reference displacement gradient at one GLL point and the inverse Jacobian
/// there (packed 2D slots: j0=dxi/dx, j1=deta/dy, j2=dxi/dy, j3=deta/dx).
struct VectorGradient2D {
    real_t dux_xi, dux_eta;
    real_t duy_xi, duy_eta;
    real_t j0, j1, j2, j3;

    SEM_KERNEL_INLINE real_t dux_dx() const { return dux_xi * j0 + dux_eta * j3; }
    SEM_KERNEL_INLINE real_t dux_dy() const { return dux_xi * j2 + dux_eta * j1; }
    SEM_KERNEL_INLINE real_t duy_dx() const { return duy_xi * j0 + duy_eta * j3; }
    SEM_KERNEL_INLINE real_t duy_dy() const { return duy_xi * j2 + duy_eta * j1; }
};

/// Reference displacement gradient at one GLL point and the row-major
/// inverse Jacobian there. The physical gradient is grad u = J^{-T} grad_ref u,
/// so d/dx_c takes column c of invJ: du/dx = du/dxi j0 + du/deta j3 + du/dzeta j6.
struct VectorGradient3D {
    real_t dux_xi, dux_eta, dux_zeta;
    real_t duy_xi, duy_eta, duy_zeta;
    real_t duz_xi, duz_eta, duz_zeta;
    real_t j0, j1, j2, j3, j4, j5, j6, j7, j8;

    SEM_KERNEL_INLINE real_t dux_x() const { return dux_xi * j0 + dux_eta * j3 + dux_zeta * j6; }
    SEM_KERNEL_INLINE real_t dux_y() const { return dux_xi * j1 + dux_eta * j4 + dux_zeta * j7; }
    SEM_KERNEL_INLINE real_t dux_z() const { return dux_xi * j2 + dux_eta * j5 + dux_zeta * j8; }
    SEM_KERNEL_INLINE real_t duy_x() const { return duy_xi * j0 + duy_eta * j3 + duy_zeta * j6; }
    SEM_KERNEL_INLINE real_t duy_y() const { return duy_xi * j1 + duy_eta * j4 + duy_zeta * j7; }
    SEM_KERNEL_INLINE real_t duy_z() const { return duy_xi * j2 + duy_eta * j5 + duy_zeta * j8; }
    SEM_KERNEL_INLINE real_t duz_x() const { return duz_xi * j0 + duz_eta * j3 + duz_zeta * j6; }
    SEM_KERNEL_INLINE real_t duz_y() const { return duz_xi * j1 + duz_eta * j4 + duz_zeta * j7; }
    SEM_KERNEL_INLINE real_t duz_z() const { return duz_xi * j2 + duz_eta * j5 + duz_zeta * j8; }
};

struct Stress2D { real_t xx, yy, xy; };
struct Stress3D { real_t xx, yy, zz, xy, xz, yz; };

/// Elements per thread block in the 2D skeletons. One element is NGLL^2
/// threads, which at the orders in use (NGLL 5-8: 25-64) is under a warp or
/// a wavefront, so with one element a block the GPU leaves lanes idle and
/// runs out of resident blocks before it runs out of threads. Batching
/// elements along the block's z dimension fills a block to about 128 threads
/// -- four warps, two wavefronts -- and stops there: a larger block only
/// coarsens the scheduling and multiplies the shared memory per block, which
/// lowers occupancy instead of raising it. From NGLL = 12 on one element
/// already fills the block and the batch is 1, as before. Shared memory is
/// at most 6 * 128 per-element arrays' worth plus the basis, a few KB, so
/// the batch never moves the shared-memory limit on NGLL (GpuMacros.hpp).
constexpr int SEMElementBatch2D(int ngll)
{
    return ngll * ngll >= 128 ? 1 : 128 / (ngll * ngll);
}

// =============================================================================
// Scalar 2D
// =============================================================================

template <int NGLL, class Law>
void SEMScalarKernel2D(const SEMGeometry2D& geom, const SEMDofOrdering2D& dofs,
                       const int ne, const mfem::Vector& metric,
                       const mfem::Vector& p, mfem::Vector& f, const Law law)
{
    static_assert(std::is_trivially_copyable<Law>::value,
                  "a Law is copied into the device kernel by value");
    const real_t* d_p = p.Read();
    real_t* d_f = f.ReadWrite();
    const auto gather_map = dofs.ViewGatherMap();
    // (0 = D_xi_xi, 1 = D_eta_eta, 2 = D_xi_eta, ix, iy, e)
    const auto D = mfem::Reshape(metric.Read(), 3, NGLL, NGLL, ne);
    const auto dshape = geom.ViewDShape();
    const auto dshape_w = geom.ViewDShapeW();
    const auto wgll = geom.ViewWgll();

    constexpr int BZ = SEMElementBatch2D(NGLL);
    // ei is the element of this z slice of the block (MFEM numbers it
    // blockIdx.x * BZ + tz and drops the slices past ne); the per-element
    // shared arrays are indexed by the slice, the basis is one per block.
    mfem::forall_2D_batch(ne, NGLL, NGLL, BZ, [=] MFEM_HOST_DEVICE (int ei)
    {
        const int tz = MFEM_THREAD_ID(z);
        MFEM_SHARED real_t s_pot_b[BZ][NGLL][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];
        MFEM_SHARED real_t s_dshape_w[NGLL][NGLL];
        MFEM_SHARED real_t s_flux_b[BZ][2][NGLL][NGLL];
        auto& s_pot = s_pot_b[tz];
        auto& s_flux = s_flux_b[tz];

        // The basis is one per block: the first slice loads it.
        if (tz == 0)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    s_dshape[ix][iy] = dshape(iy, ix);
                    s_dshape_w[ix][iy] = dshape_w(iy, ix);
                }
            }
        }
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                s_pot[iy][ix] = d_p[gather_map(ix, iy, ei)];
            }
        }
        MFEM_SYNC_THREAD;

        // Gradient -> weak-form flux D grad_ref p
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                real_t dp_xi = 0, dp_eta = 0;
                SEM_NOUNROLL
                for (int k = 0; k < NGLL; k++)
                {
                    const real_t hp_x = s_dshape[ix][k];
                    dp_xi += s_pot[iy][k] * hp_x;
                    const real_t hp_y = s_dshape[iy][k];
                    dp_eta += s_pot[k][ix] * hp_y;
                }

                const real_t d_xx = D(0, ix, iy, ei);
                const real_t d_yy = D(1, ix, iy, ei);
                const real_t d_xy = D(2, ix, iy, ei);
                s_flux[0][iy][ix] = d_xx * dp_xi + d_xy * dp_eta;
                s_flux[1][iy][ix] = d_xy * dp_xi + d_yy * dp_eta;
            }
        }
        MFEM_SYNC_THREAD;

        // Divergence with the weighted derivative, then the law's force
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                real_t sum_x = 0, sum_y = 0;
                SEM_NOUNROLL
                for (int k = 0; k < NGLL; k++)
                {
                    const real_t hpw_x = s_dshape_w[k][ix];
                    sum_x += s_flux[0][iy][k] * hpw_x;
                    const real_t hpw_y = s_dshape_w[k][iy];
                    sum_y += s_flux[1][k][ix] * hpw_y;
                }
                const real_t wy = wgll(iy);
                const real_t wx = wgll(ix);
                AtomicAdd(d_f[gather_map(ix, iy, ei)],
                          law.Force(ix, iy, ei, sum_x, sum_y, wx, wy));
            }
        }
    });
}

// =============================================================================
// Scalar 3D
// =============================================================================

template <int NGLL, class Law>
void SEMScalarKernel3D(const SEMGeometry3D& geom, const SEMDofOrdering3D& dofs,
                       const int ne, const mfem::Vector& metric,
                       const mfem::Vector& p, mfem::Vector& f, const Law law)
{
    static_assert(std::is_trivially_copyable<Law>::value,
                  "a Law is copied into the device kernel by value");
    const real_t* d_p = p.Read();
    real_t* d_f = f.ReadWrite();
    const auto gather_map = dofs.ViewGatherMap();
    // (0-2 = D_xi_xi, D_eta_eta, D_zeta_zeta, 3-5 = D_xi_eta, D_xi_zeta,
    //  D_eta_zeta, ix, iy, iz, e)
    const auto D = mfem::Reshape(metric.Read(), 6, NGLL, NGLL, NGLL, ne);
    const auto dshape = geom.ViewDShape();
    const auto dshape_w = geom.ViewDShapeW();
    const auto wgll = geom.ViewWgll();

    mfem::forall_3D(ne, NGLL, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei)
    {
        MFEM_SHARED real_t s_pot[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];
        MFEM_SHARED real_t s_dshape_w[NGLL][NGLL];
        MFEM_SHARED real_t s_flux[3][NGLL][NGLL][NGLL];

        // The basis is 2D: the z = 0 plane of threads loads it.
        if (MFEM_THREAD_ID(z) == 0)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    s_dshape[ix][iy]   = dshape(iy, ix);
                    s_dshape_w[ix][iy] = dshape_w(iy, ix);
                }
            }
        }
        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    s_pot[iz][iy][ix] = d_p[gather_map(ix, iy, iz, ei)];
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Gradient -> weak-form flux D grad_ref p
        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    real_t dchi_dxi = 0, dchi_deta = 0, dchi_dgamma = 0;
                    SEM_NOUNROLL
                    for (int k = 0; k < NGLL; k++)
                    {
                        const real_t hp_x = s_dshape[ix][k];
                        dchi_dxi    += s_pot[iz][iy][k] * hp_x;
                        const real_t hp_y = s_dshape[iy][k];
                        dchi_deta   += s_pot[iz][k][ix] * hp_y;
                        const real_t hp_z = s_dshape[iz][k];
                        dchi_dgamma += s_pot[k][iy][ix] * hp_z;
                    }

                    const real_t d_xx = D(0, ix, iy, iz, ei);
                    const real_t d_yy = D(1, ix, iy, iz, ei);
                    const real_t d_zz = D(2, ix, iy, iz, ei);
                    const real_t d_xy = D(3, ix, iy, iz, ei);
                    const real_t d_xz = D(4, ix, iy, iz, ei);
                    const real_t d_yz = D(5, ix, iy, iz, ei);
                    s_flux[0][iz][iy][ix] = d_xx * dchi_dxi + d_xy * dchi_deta + d_xz * dchi_dgamma;
                    s_flux[1][iz][iy][ix] = d_xy * dchi_dxi + d_yy * dchi_deta + d_yz * dchi_dgamma;
                    s_flux[2][iz][iy][ix] = d_xz * dchi_dxi + d_yz * dchi_deta + d_zz * dchi_dgamma;
                }
            }
        }
        MFEM_SYNC_THREAD;

        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    real_t sum_x = 0, sum_y = 0, sum_z = 0;
                    SEM_NOUNROLL
                    for (int k = 0; k < NGLL; k++)
                    {
                        sum_x += s_flux[0][iz][iy][k] * s_dshape_w[k][ix];
                        sum_y += s_flux[1][iz][k][ix] * s_dshape_w[k][iy];
                        sum_z += s_flux[2][k][iy][ix] * s_dshape_w[k][iz];
                    }
                    const real_t wx = wgll(ix);
                    const real_t wy = wgll(iy);
                    const real_t wz = wgll(iz);
                    AtomicAdd(d_f[gather_map(ix, iy, iz, ei)],
                              law.Force(ix, iy, iz, ei, sum_x, sum_y, sum_z, wx, wy, wz));
                }
            }
        }
    });
}

// =============================================================================
// Vector 2D
// =============================================================================

template <int NGLL, class Law>
void SEMVectorKernel2D(const SEMGeometry2D& geom, const SEMDofOrdering2D& dofs,
                       const int ne, const mfem::Vector& u, mfem::Vector& f,
                       const Law law)
{
    static_assert(std::is_trivially_copyable<Law>::value,
                  "a Law is copied into the device kernel by value");
    const real_t* d_u = u.Read();
    real_t* d_f = f.ReadWrite();
    // One map, the x component's vdof; y (and z) sit a fixed offset on.
    const auto gather_map = dofs.ViewGatherMap();
    const int off_y = dofs.ComponentOffset();
    const auto invJPacked = geom.ViewInvJPacked();
    const auto dshape = geom.ViewDShape();
    const auto dshape_w = geom.ViewDShapeW();
    const auto wgll = geom.ViewWgll();

    constexpr int BZ = SEMElementBatch2D(NGLL);
    // As in SEMScalarKernel2D: ei is this z slice's element, the
    // per-element shared arrays are indexed by the slice.
    mfem::forall_2D_batch(ne, NGLL, NGLL, BZ, [=] MFEM_HOST_DEVICE (int ei)
    {
        const int tz = MFEM_THREAD_ID(z);
        MFEM_SHARED real_t s_disp_x_b[BZ][NGLL][NGLL];
        MFEM_SHARED real_t s_disp_y_b[BZ][NGLL][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];
        MFEM_SHARED real_t s_dshape_w[NGLL][NGLL];
        // sigma . invJ^T detJ: [0,1] = xi row of (x, y), [2,3] = eta row
        MFEM_SHARED real_t s_coeff_b[BZ][4][NGLL][NGLL];
        auto& s_disp_x = s_disp_x_b[tz];
        auto& s_disp_y = s_disp_y_b[tz];
        auto& s_coeff = s_coeff_b[tz];

        // The basis is one per block: the first slice loads it.
        if (tz == 0)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    s_dshape[ix][iy] = dshape(iy, ix);
                    s_dshape_w[ix][iy] = dshape_w(iy, ix);
                }
            }
        }
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                const int g = gather_map(ix, iy, ei);
                s_disp_x[iy][ix] = d_u[g];
                s_disp_y[iy][ix] = d_u[g + off_y];
            }
        }
        MFEM_SYNC_THREAD;

        // Gradient -> stress -> weak-form coefficients, in one phase so the
        // gradient and invJ stay in registers across the law.
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                // Summed in locals and only then packed into g, as in 3D
                // (SEMVectorKernel3D says why).
                real_t dux_xi = 0, dux_eta = 0;
                real_t duy_xi = 0, duy_eta = 0;
                SEM_NOUNROLL
                for (int k = 0; k < NGLL; k++)
                {
                    const real_t hp_x = s_dshape[ix][k];
                    dux_xi += s_disp_x[iy][k] * hp_x;
                    duy_xi += s_disp_y[iy][k] * hp_x;
                    const real_t hp_y = s_dshape[iy][k];
                    dux_eta += s_disp_x[k][ix] * hp_y;
                    duy_eta += s_disp_y[k][ix] * hp_y;
                }

                const VectorGradient2D g{dux_xi, dux_eta, duy_xi, duy_eta,
                                         invJPacked(0, ix, iy, ei),
                                         invJPacked(1, ix, iy, ei),
                                         invJPacked(2, ix, iy, ei),
                                         invJPacked(3, ix, iy, ei)};
                const real_t w = invJPacked(4, ix, iy, ei);

                Stress2D s;
                law.Stress(ix, iy, ei, g, s);

                s_coeff[0][iy][ix] = (s.xx * g.j0 + s.xy * g.j2) * w;
                s_coeff[1][iy][ix] = (s.xy * g.j0 + s.yy * g.j2) * w;
                s_coeff[2][iy][ix] = (s.xx * g.j3 + s.xy * g.j1) * w;
                s_coeff[3][iy][ix] = (s.xy * g.j3 + s.yy * g.j1) * w;
            }
        }
        MFEM_SYNC_THREAD;

        // Divergence (transpose of the gradient), GLL weights, scatter. The
        // atomic add is needed on the GPU, where neighbouring elements share
        // boundary DOFs; the force is negated here so -K u needs no pass of
        // its own.
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                real_t tmpx_x = 0, tmpx_y = 0;
                real_t tmpy_x = 0, tmpy_y = 0;
                SEM_NOUNROLL
                for (int k = 0; k < NGLL; k++)
                {
                    const real_t hpw_x = s_dshape_w[k][ix];
                    tmpx_x += s_coeff[0][iy][k] * hpw_x;
                    tmpy_x += s_coeff[1][iy][k] * hpw_x;
                    const real_t hpw_y = s_dshape_w[k][iy];
                    tmpx_y += s_coeff[2][k][ix] * hpw_y;
                    tmpy_y += s_coeff[3][k][ix] * hpw_y;
                }
                const real_t wy = wgll(iy);
                const real_t wx = wgll(ix);
                const real_t fx = tmpx_x * wy + tmpx_y * wx;
                const real_t fy = tmpy_x * wy + tmpy_y * wx;
                const int g = gather_map(ix, iy, ei);
                AtomicAdd(d_f[g], -fx);
                AtomicAdd(d_f[g + off_y], -fy);
            }
        }
    });
}

// =============================================================================
// Vector 3D
// =============================================================================

template <int NGLL, class Law>
void SEMVectorKernel3D(const SEMGeometry3D& geom, const SEMDofOrdering3D& dofs,
                       const int ne, const mfem::Vector& u, mfem::Vector& f,
                       const Law law)
{
    static_assert(std::is_trivially_copyable<Law>::value,
                  "a Law is copied into the device kernel by value");
    const real_t* d_u = u.Read();
    real_t* d_f = f.ReadWrite();
    // One map, the x component's vdof; y and z sit fixed offsets on.
    const auto gather_map = dofs.ViewGatherMap();
    const int off_y = dofs.ComponentOffset();
    const int off_z = 2 * dofs.ComponentOffset();
    const auto invJPacked = geom.ViewInvJPacked();
    const auto dshape = geom.ViewDShape();
    const auto dshape_w = geom.ViewDShapeW();
    const auto wgll = geom.ViewWgll();

    mfem::forall_3D(ne, NGLL, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei)
    {
        MFEM_SHARED real_t s_disp_x[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_disp_y[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_disp_z[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];
        MFEM_SHARED real_t s_dshape_w[NGLL][NGLL];
        // sigma . invJ^T detJ, slot by (component, direction):
        //            xi  eta  zeta
        //   x         0    3    4
        //   y         5    1    6
        //   z         7    8    2
        MFEM_SHARED real_t s_coeff[9][NGLL][NGLL][NGLL];

        // The basis is 2D: the z = 0 plane of threads loads it.
        if (MFEM_THREAD_ID(z) == 0)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    s_dshape[ix][iy] = dshape(iy, ix);
                    s_dshape_w[ix][iy] = dshape_w(iy, ix);
                }
            }
        }
        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    const int g = gather_map(ix, iy, iz, ei);
                    s_disp_x[iz][iy][ix] = d_u[g];
                    s_disp_y[iz][iy][ix] = d_u[g + off_y];
                    s_disp_z[iz][iy][ix] = d_u[g + off_z];
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Gradient -> stress -> weak-form coefficients, in one phase so the
        // gradient and invJ stay in registers across the law.
        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    // Summed in locals and only then packed into g: summed
                    // into g's members, the unrolled loop is SLP-vectorized
                    // by g++ into separate multiplies and adds, which round
                    // differently from the scalar loop's fused multiply-adds.
                    real_t dux_xi = 0, dux_eta = 0, dux_zeta = 0;
                    real_t duy_xi = 0, duy_eta = 0, duy_zeta = 0;
                    real_t duz_xi = 0, duz_eta = 0, duz_zeta = 0;
                    SEM_NOUNROLL
                    for (int k = 0; k < NGLL; k++)
                    {
                        const real_t hp_x = s_dshape[ix][k];
                        dux_xi   += s_disp_x[iz][iy][k] * hp_x;
                        duy_xi   += s_disp_y[iz][iy][k] * hp_x;
                        duz_xi   += s_disp_z[iz][iy][k] * hp_x;
                        const real_t hp_y = s_dshape[iy][k];
                        dux_eta  += s_disp_x[iz][k][ix] * hp_y;
                        duy_eta  += s_disp_y[iz][k][ix] * hp_y;
                        duz_eta  += s_disp_z[iz][k][ix] * hp_y;
                        const real_t hp_z = s_dshape[iz][k];
                        dux_zeta += s_disp_x[k][iy][ix] * hp_z;
                        duy_zeta += s_disp_y[k][iy][ix] * hp_z;
                        duz_zeta += s_disp_z[k][iy][ix] * hp_z;
                    }

                    const VectorGradient3D g{
                        dux_xi, dux_eta, dux_zeta,
                        duy_xi, duy_eta, duy_zeta,
                        duz_xi, duz_eta, duz_zeta,
                        invJPacked(0, ix, iy, iz, ei), invJPacked(1, ix, iy, iz, ei),
                        invJPacked(2, ix, iy, iz, ei), invJPacked(3, ix, iy, iz, ei),
                        invJPacked(4, ix, iy, iz, ei), invJPacked(5, ix, iy, iz, ei),
                        invJPacked(6, ix, iy, iz, ei), invJPacked(7, ix, iy, iz, ei),
                        invJPacked(8, ix, iy, iz, ei)};

                    Stress3D s;
                    law.Stress(ix, iy, iz, ei, g, s);

                    const real_t w = invJPacked(9, ix, iy, iz, ei);
                    const real_t j0 = g.j0, j1 = g.j1, j2 = g.j2;
                    const real_t j3 = g.j3, j4 = g.j4, j5 = g.j5;
                    const real_t j6 = g.j6, j7 = g.j7, j8 = g.j8;
                    s_coeff[0][iz][iy][ix] = (s.xx * j0 + s.xy * j1 + s.xz * j2) * w;
                    s_coeff[5][iz][iy][ix] = (s.xy * j0 + s.yy * j1 + s.yz * j2) * w;
                    s_coeff[7][iz][iy][ix] = (s.xz * j0 + s.yz * j1 + s.zz * j2) * w;
                    s_coeff[3][iz][iy][ix] = (s.xx * j3 + s.xy * j4 + s.xz * j5) * w;
                    s_coeff[1][iz][iy][ix] = (s.xy * j3 + s.yy * j4 + s.yz * j5) * w;
                    s_coeff[8][iz][iy][ix] = (s.xz * j3 + s.yz * j4 + s.zz * j5) * w;
                    s_coeff[4][iz][iy][ix] = (s.xx * j6 + s.xy * j7 + s.xz * j8) * w;
                    s_coeff[6][iz][iy][ix] = (s.xy * j6 + s.yy * j7 + s.yz * j8) * w;
                    s_coeff[2][iz][iy][ix] = (s.xz * j6 + s.yz * j7 + s.zz * j8) * w;
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Divergence (transpose of the gradient), GLL weights, scatter. The
        // atomic add is needed on the GPU, where neighbouring elements share
        // boundary DOFs; the force is negated here so -K u needs no pass of
        // its own.
        MFEM_FOREACH_THREAD(iz, z, NGLL)
        {
            MFEM_FOREACH_THREAD(iy, y, NGLL)
            {
                MFEM_FOREACH_THREAD(ix, x, NGLL)
                {
                    real_t tmpx_x = 0, tmpx_y = 0, tmpx_z = 0;
                    real_t tmpy_x = 0, tmpy_y = 0, tmpy_z = 0;
                    real_t tmpz_x = 0, tmpz_y = 0, tmpz_z = 0;
                    SEM_NOUNROLL
                    for (int k = 0; k < NGLL; k++)
                    {
                        // s_coeff[.][iz][iy][k] runs along x, [iz][k][ix]
                        // along y, [k][iy][ix] along z.
                        const real_t hpw_x = s_dshape_w[k][ix];
                        tmpx_x += s_coeff[0][iz][iy][k] * hpw_x;
                        tmpy_x += s_coeff[5][iz][iy][k] * hpw_x;
                        tmpz_x += s_coeff[7][iz][iy][k] * hpw_x;
                        const real_t hpw_y = s_dshape_w[k][iy];
                        tmpx_y += s_coeff[3][iz][k][ix] * hpw_y;
                        tmpy_y += s_coeff[1][iz][k][ix] * hpw_y;
                        tmpz_y += s_coeff[8][iz][k][ix] * hpw_y;
                        const real_t hpw_z = s_dshape_w[k][iz];
                        tmpx_z += s_coeff[4][k][iy][ix] * hpw_z;
                        tmpy_z += s_coeff[6][k][iy][ix] * hpw_z;
                        tmpz_z += s_coeff[2][k][iy][ix] * hpw_z;
                    }
                    const real_t wyz = wgll(iy) * wgll(iz);
                    const real_t wxz = wgll(ix) * wgll(iz);
                    const real_t wxy = wgll(ix) * wgll(iy);
                    const real_t fx = tmpx_x * wyz + tmpx_y * wxz + tmpx_z * wxy;
                    const real_t fy = tmpy_x * wyz + tmpy_y * wxz + tmpy_z * wxy;
                    const real_t fz = tmpz_x * wyz + tmpz_y * wxz + tmpz_z * wxy;
                    const int g = gather_map(ix, iy, iz, ei);
                    AtomicAdd(d_f[g], -fx);
                    AtomicAdd(d_f[g + off_y], -fy);
                    AtomicAdd(d_f[g + off_z], -fz);
                }
            }
        }
    });
}

}  // namespace SEM

#endif  // SEM_ELEMENT_KERNEL_HPP
