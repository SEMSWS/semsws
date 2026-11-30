// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticSensitivity3D.cpp
 * @brief Hand-written sensitivity kernel for 3D isotropic elastic media.
 *
 * Same structure as IsotropicElasticSensitivity2D with forall_3D, vector
 * (ux, uy, uz) gathers, divergence = 3-term sum, strain contraction over
 * the full symmetric 3×3 tensor (6 independent components), and the scalar
 * ρ-path built from ü·λ*.
 */

#include "fwi/IsotropicElasticSensitivity3D.hpp"
#include "fwi/ElasticMemorySensitivity.hpp"
#include "util/FESOrder.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>
#include "material/ADIOS2IO.hpp"
#include "material/attenuation/ConstantQFit.hpp"

#include <type_traits>
#include <vector>

#include <cmath>
#include <iomanip>
#include <sstream>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

IsotropicElasticSensitivity3D::IsotropicElasticSensitivity3D(
    ParFiniteElementSpace& fes,
    const IsotropicElasticMaterial3D& material,
    bool q_kernel)
    : material_(material), fes_(&fes)
{
    const int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_   = fes.GetParMesh()->GetNE();

    const int total_gll = ngll_ * ngll_ * ngll_ * ne_;

    geom_ = SharedGeometry(fes, own_geom_);
    dofs_ = SharedDofs(fes, own_dofs_);

    auto alloc_dev = [&](Vector& v) {
        v.SetSize(total_gll);
        v.UseDevice(true);
    };

    alloc_dev(k_lambda_); k_lambda_ = 0.0;
    alloc_dev(k_mu_);     k_mu_     = 0.0;
    alloc_dev(k_rho_);    k_rho_    = 0.0;
    alloc_dev(h_lambda_); h_lambda_ = 0.0;
    alloc_dev(h_mu_);     h_mu_     = 0.0;
    alloc_dev(h_rho_);    h_rho_    = 0.0;

    has_q_ = q_kernel && material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    if (has_q_) { InitQCoefficients(); }
}

// =============================================================================
// InitQCoefficients — terms (1)+(2) of dJ/d(1/Q)
//
// Q_KERNEL.md sections 3 and 4. These are the unrelaxed moduli moving with Q:
// the existing moduli gradient contracted with dM_u/d(1/Q), applied once in
// Save(). No accumulation.
//
// Derived from the arrays' FD-verified meaning rather than from the Lagrange
// multiplier's sign convention, which is what section 4 warns about. k_lambda
// is dJ/d lambda_u at fixed mu_u and k_mu is dJ/d mu_u at fixed lambda_u, so
// changing variables with lambda_u = kappa_u - (2/3) mu_u:
//
//   dJ/d kappa_u |_mu  = k_lambda            (d lambda_u/d kappa_u = 1)
//   dJ/d mu_u    |_kap = k_mu - (2/3) k_lambda   (d lambda_u/d mu_u = -2/3)
//
// The second is where 3D differs from 2D, which has kappa = lambda + mu and
// hence k_mu - k_lambda.
//
// Then kappa_u = U_kappa(1/Qkappa) * kappa_user with U a function of Q alone,
// so d kappa_u/d(1/Q) = (dU/d(1/Q)) * kappa_user, and likewise for mu. What is
// stored here is that scalar; Save() applies it to the moduli kernels.
//
// Term (3) -- the relaxation weights moving -- accumulates onto the adjoint
// memory every step (AccumulateKernel, ElasticMemorySensitivity3D) with the
// ratios built here.
// =============================================================================

void IsotropicElasticSensitivity3D::InitQCoefficients()
{
    n_units_ = material_.AttenuationNumUnits();
    const int total_gll = ngll_ * ngll_ * ngll_ * ne_;
    k_qkappa_.SetSize(total_gll); k_qkappa_.UseDevice(true); k_qkappa_ = 0.0;
    k_qmu_.SetSize(total_gll);    k_qmu_.UseDevice(true);    k_qmu_    = 0.0;

    // Both stored moduli are unrelaxed; kappa = lambda + 2 mu/3 in 3D. The
    // memory coupling folds in mu_U, not 2 mu_U as in 2D: here the factor 2
    // sits inside the deviatoric contraction (AccumulateKernel).
    const real_t* lam_d = material_.Lambda().Data().HostRead();
    const real_t* mu_d  = material_.Mu().Data().HostRead();
    std::vector<real_t> kappa_u(total_gll);
    for (int i = 0; i < total_gll; ++i) { kappa_u[i] = lam_d[i] + (2.0 / 3.0) * mu_d[i]; }
    InitElasticQTables<3>(total_gll, n_units_, material_.AttenuationF0(), kappa_u.data(), mu_d,
                          material_.UnrelaxedCorrectionKappa()->Data().HostRead(),
                          material_.UnrelaxedCorrectionMu()->Data().HostRead(),
                          material_.Qkappa().Data().HostRead(), material_.Qmu().Data().HostRead(),
                          coeff_qk_, coeff_qm_, q_ratio_kappa_, q_ratio_mu_);
}


// =============================================================================
// Reset / ResetHessian
// =============================================================================

void IsotropicElasticSensitivity3D::Reset() {
    k_lambda_ = 0.0; k_mu_ = 0.0; k_rho_ = 0.0;
    if (has_q_) { k_qkappa_ = 0.0; k_qmu_ = 0.0; }
}

void IsotropicElasticSensitivity3D::ResetHessian() {
    h_lambda_ = 0.0; h_mu_ = 0.0; h_rho_ = 0.0;
}

void IsotropicElasticSensitivity3D::DropHessian() {
    hessian_ = false;
    h_lambda_.Destroy();
    h_mu_.Destroy();
    h_rho_.Destroy();
}

// =============================================================================
// Accumulate (NGLL dispatch)
// =============================================================================

void IsotropicElasticSensitivity3D::Accumulate(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att)
{
    // [6, ngll, ngll, ngll, ne] per field; state is
    // [M_packed (x n_units) | strain_old], as ViscoelasticMemory packs it, and
    // no larger than one field means no memory state.
    const int per_field = 6 * ngll_ * ngll_ * ngll_ * ne_;
    if (att && att->fwd_mem.Size() > per_field) {
        MFEM_VERIFY(att->fwd_mem.Size() % per_field == 0,
                    "IsotropicElasticSensitivity3D: attenuation state of "
                    << att->fwd_mem.Size() << " does not match 6*ngll^3*ne*(n_units+1) "
                    << "with ngll=" << ngll_ << " ne=" << ne_);
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, att,
                             std::true_type{});
    } else {
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, nullptr,
                             std::false_type{});
    }
}


// The SLS memory term in K_lambda and K_mu (AccumulateKernel with attenuation)
//
// The viscoelastic stress the operator forms (Visco_IsotropicElasticKernels3D)
// is, per relaxation unit l,
//
//   sxx = k ekk + 2u d11          - sum_l (k m1 + u m2)
//   syy = k ekk + 2u d22          - sum_l (k m1 + u m3)
//   szz = k ekk - 2u (d11 + d22)  - sum_l (k m1 - u (m2 + m3))
//   sxy = 2u d12 - sum_l u m4,  sxz = 2u d13 - sum_l u m5,
//   syz = 2u d23 - sum_l u m6
//
// with k = kappa = lambda + 2 mu/3, d_ii the deviatoric strain (d11 = e11 -
// ekk/3) and d33 = -(d11 + d22). So the memory state is the deviatoric tensor
//
//   Mdev = [[m2, m4, m5], [m4, m3, m6], [m5, m6, -(m2+m3)]]
//
// which is trace-free by construction, and
//
//   sigma_ij = kappa (ekk - sum m1) delta_ij + mu (2 d_ij - sum Mdev_ij).
//
// Contracting with the adjoint strain, and using that both (2d - sum Mdev)
// and Mdev are trace-free so only the deviatoric part of eps* survives:
//
//   sigma:eps* = kappa (ekk - sum m1) ekk* + mu (2 d - sum Mdev) : d*
//
// Differentiating at fixed density, with d kappa/d lambda = 1 and
// d kappa/d mu = 2/3:
//
//   d/d lambda = (ekk - sum m1) ekk*
//   d/d mu     = (2/3)(ekk - sum m1) ekk* + (2 d - sum Mdev) : d*
//
// The elastic terms form only the m = 0 parts, -(div u)(div l) dt and
// -2 eps:eps' dt. 2 eps:eps' expands to
// (2/3) ekk ekk* + 4 d11 d11* + 4 d22 d22* + 2 d11 d22* + 2 d22 d11*
// + 4 (d12 d12* + d13 d13* + d23 d23*), which is exactly the m = 0 part of
// the mu line above — so the kernels and this correction are consistent and
// only the memory sums are added here.
//
// The memory contraction, written out with d33* = -(d11* + d22*):
//
//   Mdev : d* = m2 d11* + m3 d22* - (m2+m3) d33*
//               + 2 (m4 d12* + m5 d13* + m6 d23*)
//             = (2 m2 + m3) d11* + (m2 + 2 m3) d22*
//               + 2 (m4 d12* + m5 d13* + m6 d23*)
//
// Hence, with S_k the sum of m_k over the relaxation units,
//
//   K_lambda += S1 (div l) dt
//   K_mu     += [ (2/3) S1 (div l)
//                 + (2 S2 + S3) d11* + (S2 + 2 S3) d22*
//                 + 2 (S4 d12* + S5 d13* + S6 d23*) ] dt
//
// Three things differ from 2D:
//   1. The volumetric weight in the mu line is 2/3, not 1 (2D has
//      kappa = lambda + mu).
//   2. The deviatoric diagonals CROSS: S3 appears against d11* and S2
//      against d22*. That is d33 = -(d11 + d22) showing up, and it is the
//      `szz` asymmetry. In 2D d22 = -d11 collapses the same algebra to the
//      single term 2 S2 d11*, which is why the 2D loop looks diagonal.
//   3. There are three shear memory variables, not one.
//
// Two things are accumulated: the moduli term above, and term (3) of
// dJ/d(1/Q) (Q_KERNEL.md section 5), which contracts the ADJOINT memory
// `adj_mem` against the FORWARD strain -- the mirror image of the moduli
// term, which contracts the forward memory against the adjoint strain. Same
// bilinear form, roles swapped.
//
// Both terms are at the step's own index: the stress of step n reads the
// memory of step n, so M^n pairs with lambda^n and N^n with e(u^n), and
// AdjointSide::Accumulate hands over the adjoint field and memory as they
// are (AttenuationFields).
// =============================================================================

// =============================================================================
// AccumulateKernel<NGLL>
//
// Per-quadrature-point:
//   1. Load (ux, uy, uz) and (λ*x, λ*y, λ*z) into shared memory.
//   2. Compute 9 reference gradients → 9 physical gradients via packed invJ.
//   3. Divergences: ∇·u = ∂ux/∂x + ∂uy/∂y + ∂uz/∂z   (and same for λ*).
//      Strain contractions:
//          ε:ε' = Σ_i ε_ii·ε'_ii + 2 Σ_{i<j} ε_ij·ε'_ij
//      where ε_ij = (∂u_i/∂x_j + ∂u_j/∂x_i) / 2.
//   4. K_λ -= (∇·u)(∇·λ*) dt ; K_μ -= 2 ε:ε' dt ; K_ρ -= (a·λ*) dt.
//   5. With attenuation, the memory terms below, against the adjoint of the
//      same step and the forward gradient of step 2.
// =============================================================================

template <int NGLL, class Att>
void IsotropicElasticSensitivity3D::AccumulateKernel(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att, Att)
{
    constexpr bool ATT = Att::value;
    const int ne = ne_;

    const real_t* d_fwd_u = fwd_u.Read();
    const real_t* d_fwd_a = fwd_a.Read();
    const real_t* d_adj_u = adj_u.Read();

    real_t* d_k_lambda = k_lambda_.ReadWrite();
    real_t* d_k_mu     = k_mu_.ReadWrite();
    real_t* d_k_rho    = k_rho_.ReadWrite();
    real_t* d_h_lambda = hessian_ ? h_lambda_.ReadWrite() : nullptr;
    real_t* d_h_mu     = hessian_ ? h_mu_.ReadWrite() : nullptr;
    real_t* d_h_rho    = hessian_ ? h_rho_.ReadWrite() : nullptr;

    // The memory state, [6, ngll, ngll, ngll, ne, n_units], and the step's
    // adjoint. Term (3): `adj_mem` is the adjoint memory the sweep carries,
    // with the same packing, so it indexes identically.
    const int n_units = ATT ? att->fwd_mem.Size() / (6 * NGLL * NGLL * NGLL * ne) - 1 : 0;
    const real_t* d_adj_p = ATT ? att->adj_p.Read() : nullptr;
    const bool do_q = ATT && has_q_ && att->adj_mem.Size() == att->fwd_mem.Size()
                      && n_units == n_units_;
    const ElasticMemorySensitivity3D mem_sens{
        ATT ? att->fwd_mem.Read() : nullptr,
        do_q ? att->adj_mem.Read() : nullptr,
        do_q ? q_ratio_kappa_.Read() : nullptr,
        do_q ? q_ratio_mu_.Read() : nullptr,
        d_k_lambda, d_k_mu,
        do_q ? k_qkappa_.ReadWrite() : nullptr,
        do_q ? k_qmu_.ReadWrite() : nullptr,
        n_units, 6 * NGLL * NGLL * NGLL * ne};

    auto gmap = dofs_->ViewGatherMap();
    const int off_y = dofs_->ComponentOffset();
    const int off_z = 2 * dofs_->ComponentOffset();
    auto invJP  = geom_->ViewInvJPacked();
    auto dshape = geom_->ViewDShape();

    mfem::forall_3D(ne, NGLL, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei)
    {
        // Every variable the attenuation branches read is named here, outside
        // them: nvcc refuses an extended lambda's first capture of a variable
        // inside an `if constexpr`. Naming one generates no code.
        (void)d_adj_p; (void)mem_sens;

        MFEM_SHARED real_t s_ux[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_uy[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_uz[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_lx[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_ly[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_lz[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_px[Att::value ? NGLL : 1][NGLL][NGLL];
        MFEM_SHARED real_t s_py[Att::value ? NGLL : 1][NGLL][NGLL];
        MFEM_SHARED real_t s_pz[Att::value ? NGLL : 1][NGLL][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];

        if (MFEM_THREAD_ID(z) == 0) {
            MFEM_FOREACH_THREAD(iy, y, NGLL) {
                MFEM_FOREACH_THREAD(ix, x, NGLL) {
                    s_dshape[ix][iy] = dshape(iy, ix);
                }
            }
        }

        MFEM_FOREACH_THREAD(iz, z, NGLL) {
            MFEM_FOREACH_THREAD(iy, y, NGLL) {
                MFEM_FOREACH_THREAD(ix, x, NGLL) {
                    const int gx = gmap(ix, iy, iz, ei);
                    const int gy = gmap(ix, iy, iz, ei) + off_y;
                    const int gz = gmap(ix, iy, iz, ei) + off_z;
                    s_ux[iz][iy][ix] = d_fwd_u[gx];
                    s_uy[iz][iy][ix] = d_fwd_u[gy];
                    s_uz[iz][iy][ix] = d_fwd_u[gz];
                    s_lx[iz][iy][ix] = d_adj_u[gx];
                    s_ly[iz][iy][ix] = d_adj_u[gy];
                    s_lz[iz][iy][ix] = d_adj_u[gz];
                    if constexpr (Att::value) {
                        s_px[iz][iy][ix] = d_adj_p[gx];
                        s_py[iz][iy][ix] = d_adj_p[gy];
                        s_pz[iz][iy][ix] = d_adj_p[gz];
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        MFEM_FOREACH_THREAD(iz, z, NGLL) {
            MFEM_FOREACH_THREAD(iy, y, NGLL) {
                MFEM_FOREACH_THREAD(ix, x, NGLL) {
                    real_t g_xi[6], g_eta[6], g_zeta[6];
                    ReferenceGradient3D(NGLL, SharedFields3D<NGLL, 6>{{s_ux, s_uy, s_uz, s_lx, s_ly, s_lz}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, iz, g_xi, g_eta, g_zeta);
                    const real_t dux_xi = g_xi[0], dux_eta = g_eta[0], dux_zeta = g_zeta[0];
                    const real_t duy_xi = g_xi[1], duy_eta = g_eta[1], duy_zeta = g_zeta[1];
                    const real_t duz_xi = g_xi[2], duz_eta = g_eta[2], duz_zeta = g_zeta[2];
                    const real_t dlx_xi = g_xi[3], dlx_eta = g_eta[3], dlx_zeta = g_zeta[3];
                    const real_t dly_xi = g_xi[4], dly_eta = g_eta[4], dly_zeta = g_zeta[4];
                    const real_t dlz_xi = g_xi[5], dlz_eta = g_eta[5], dlz_zeta = g_zeta[5];

                    // Packed invJ (0-8 row-major, 9 = detJ).
                    const real_t j0 = invJP(0, ix, iy, iz, ei);
                    const real_t j1 = invJP(1, ix, iy, iz, ei);
                    const real_t j2 = invJP(2, ix, iy, iz, ei);
                    const real_t j3 = invJP(3, ix, iy, iz, ei);
                    const real_t j4 = invJP(4, ix, iy, iz, ei);
                    const real_t j5 = invJP(5, ix, iy, iz, ei);
                    const real_t j6 = invJP(6, ix, iy, iz, ei);
                    const real_t j7 = invJP(7, ix, iy, iz, ei);
                    const real_t j8 = invJP(8, ix, iy, iz, ei);

                    // See IsotropicElasticSensitivity2D.cpp for the nvcc
                    // restriction this works around (no nested extended
                    // __host__ __device__ lambdas, no reference captures).
                    auto to_phys = [=]
                        (real_t dxi, real_t deta, real_t dzeta,
                         real_t& dx, real_t& dy, real_t& dz) {
                            dx = dxi * j0 + deta * j3 + dzeta * j6;
                            dy = dxi * j1 + deta * j4 + dzeta * j7;
                            dz = dxi * j2 + deta * j5 + dzeta * j8;
                        };

                    real_t dux_dx, dux_dy, dux_dz;
                    real_t duy_dx, duy_dy, duy_dz;
                    real_t duz_dx, duz_dy, duz_dz;
                    real_t dlx_dx, dlx_dy, dlx_dz;
                    real_t dly_dx, dly_dy, dly_dz;
                    real_t dlz_dx, dlz_dy, dlz_dz;
                    to_phys(dux_xi, dux_eta, dux_zeta, dux_dx, dux_dy, dux_dz);
                    to_phys(duy_xi, duy_eta, duy_zeta, duy_dx, duy_dy, duy_dz);
                    to_phys(duz_xi, duz_eta, duz_zeta, duz_dx, duz_dy, duz_dz);
                    to_phys(dlx_xi, dlx_eta, dlx_zeta, dlx_dx, dlx_dy, dlx_dz);
                    to_phys(dly_xi, dly_eta, dly_zeta, dly_dx, dly_dy, dly_dz);
                    to_phys(dlz_xi, dlz_eta, dlz_zeta, dlz_dx, dlz_dy, dlz_dz);

                    // Divergences.
                    const real_t div_u = dux_dx + duy_dy + duz_dz;
                    const real_t div_l = dlx_dx + dly_dy + dlz_dz;

                    // Off-diagonal symmetric strain entries.
                    const real_t exy_u = 0.5 * (dux_dy + duy_dx);
                    const real_t exz_u = 0.5 * (dux_dz + duz_dx);
                    const real_t eyz_u = 0.5 * (duy_dz + duz_dy);
                    const real_t exy_l = 0.5 * (dlx_dy + dly_dx);
                    const real_t exz_l = 0.5 * (dlx_dz + dlz_dx);
                    const real_t eyz_l = 0.5 * (dly_dz + dlz_dy);

                    // ε(u):ε(λ*) full contraction.
                    const real_t eps_eps =
                        dux_dx * dlx_dx + duy_dy * dly_dy + duz_dz * dlz_dz
                        + 2.0 * (exy_u * exy_l + exz_u * exz_l + eyz_u * eyz_l);

                    // Forward self-contraction for pseudo-Hessian.
                    const real_t eps_sq_u =
                        dux_dx * dux_dx + duy_dy * duy_dy + duz_dz * duz_dz
                        + 2.0 * (exy_u * exy_u + exz_u * exz_u + eyz_u * eyz_u);

                    const int gx = gmap(ix, iy, iz, ei);
                    const int gy = gmap(ix, iy, iz, ei) + off_y;
                    const int gz = gmap(ix, iy, iz, ei) + off_z;
                    const real_t ax = d_fwd_a[gx];
                    const real_t ay = d_fwd_a[gy];
                    const real_t az = d_fwd_a[gz];
                    const real_t lx = d_adj_u[gx];
                    const real_t ly = d_adj_u[gy];
                    const real_t lz = d_adj_u[gz];

                    const int loc =
                        ix + iy * NGLL + iz * NGLL * NGLL
                        + ei * NGLL * NGLL * NGLL;

                    d_k_lambda[loc] -= div_u * div_l * dt;
                    d_k_mu[loc]     -= 2.0 * eps_eps * dt;
                    d_k_rho[loc]    -= (ax * lx + ay * ly + az * lz) * dt;

                    if (d_h_lambda) { d_h_lambda[loc] += div_u * div_u * dt; }
                    if (d_h_mu) { d_h_mu[loc] += 2.0 * eps_sq_u * dt; }
                    if (d_h_rho) { d_h_rho[loc] += (ax * ax + ay * ay + az * az) * dt; }

                    if constexpr (Att::value) {
                        // The memory term's adjoint gradient, same construction.
                        real_t p_xi[3], p_eta[3], p_zeta[3];
                        ReferenceGradient3D(NGLL, SharedFields3D<NGLL, 3>{{s_px, s_py, s_pz}},
                                            SharedBasis<NGLL>{s_dshape}, ix, iy, iz, p_xi, p_eta, p_zeta);
                        const real_t dpx_xi = p_xi[0], dpx_eta = p_eta[0], dpx_zeta = p_zeta[0];
                        const real_t dpy_xi = p_xi[1], dpy_eta = p_eta[1], dpy_zeta = p_zeta[1];
                        const real_t dpz_xi = p_xi[2], dpz_eta = p_eta[2], dpz_zeta = p_zeta[2];
                        real_t dpx_dx, dpx_dy, dpx_dz;
                        real_t dpy_dx, dpy_dy, dpy_dz;
                        real_t dpz_dx, dpz_dy, dpz_dz;
                        to_phys(dpx_xi, dpx_eta, dpx_zeta, dpx_dx, dpx_dy, dpx_dz);
                        to_phys(dpy_xi, dpy_eta, dpy_zeta, dpy_dx, dpy_dy, dpy_dz);
                        to_phys(dpz_xi, dpz_eta, dpz_zeta, dpz_dx, dpz_dy, dpz_dz);

                        const real_t dp[3][3] = {{dpx_dx, dpx_dy, dpx_dz},
                                                 {dpy_dx, dpy_dy, dpy_dz},
                                                 {dpz_dx, dpz_dy, dpz_dz}};
                        const real_t du[3][3] = {{dux_dx, dux_dy, dux_dz},
                                                 {duy_dx, duy_dy, duy_dz},
                                                 {duz_dx, duz_dy, duz_dz}};
                        mem_sens.Accumulate(loc, dp, du, dt);
                    }
                }
            }
        }
    });
}

// =============================================================================
// Save — the material's chain rule (λ, μ, ρ) → (Vp, Vs, ρ), 3D form (κ = λ + 2μ/3)
// =============================================================================

void IsotropicElasticSensitivity3D::Save(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector k_lambda_si = InUnits(k_lambda_, KernelUnit(0));
    const Vector k_mu_si = InUnits(k_mu_, KernelUnit(0));
    const Vector k_rho_si = InUnits(k_rho_, KernelUnit(2));
    const Vector k_qkappa_si = InUnits(k_qkappa_, KernelUnit(0));
    const Vector k_qmu_si = InUnits(k_qmu_, KernelUnit(0));

    const int total = ngll_ * ngll_ * ngll_ * ne_;

    const real_t* h_klam  = k_lambda_si.HostRead();
    const real_t* h_kmu   = k_mu_si.HostRead();
    MPI_Comm comm = fes_->GetComm();
    // To the material's parameters (vp, vs, rho), K_rho at fixed velocities.
    std::vector<Vector> kp;
    material_.ChainToParameters(h_klam, h_kmu, k_rho_si.HostRead(), /*hessian=*/false, kp);

    WriteParameters<3>(dir + "/kernel_", material_.ParameterNames(), kp, source_id, ne_, comm);

    if (!has_q_) { return; }

    // dJ/d(1/Q), terms (1)+(2) only. The unrelaxed correction moving the
    // stored moduli, as a chain rule on the moduli kernels:
    // lambda_u = kappa_u - (2/3) mu_u, so at fixed mu_u dJ/dkappa_u is
    // k_lambda, and at fixed kappa_u dJ/dmu_u is k_mu - (2/3) k_lambda.
    // InitQCoefficients has the derivation.
    //
    // k_q* carry term (3), the memory-constraint part accumulated per step in
    // AccumulateKernel; the chain-rule part above is terms (1)+(2).
    // Q_KERNEL.md section 3 for the split.
    MaterialField3D qk_field(ne_, ngll_, ngll_, ngll_);
    MaterialField3D qm_field(ne_, ngll_, ngll_, ngll_);
    const real_t* h_kqk = k_qkappa_si.HostRead();
    const real_t* h_kqm = k_qmu_si.HostRead();
    const real_t* h_cqk = coeff_qk_.HostRead();
    const real_t* h_cqm = coeff_qm_.HostRead();
    real_t* h_qk = qk_field.HostWrite();
    real_t* h_qm = qm_field.HostWrite();
    for (int i = 0; i < total; ++i) {
        h_qk[i] = h_kqk[i] + h_cqk[i] * h_klam[i];
        h_qm[i] = h_kqm[i] + h_cqm[i] * (h_kmu[i] - (2.0 / 3.0) * h_klam[i]);
    }
    // Named for the model field they differentiate, so the pairing
    // update_model needs -- model X.bp stepped by kernel_X.bp -- is the one
    // the names make obvious. Q_PARAMETERISATION.md.
    const std::string suffix = SourceSuffix(source_id);
    WriteField(dir + "/kernel_qinv_kappa" + suffix + ".bp", "data", qk_field, comm);
    WriteField(dir + "/kernel_qinv_mu"    + suffix + ".bp", "data", qm_field, comm);
}

void IsotropicElasticSensitivity3D::SaveHessian(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    if (!hessian_) { return; }
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector h_lambda_si = InUnits(h_lambda_, HessianUnit(0));
    const Vector h_mu_si = InUnits(h_mu_, HessianUnit(0));
    const Vector h_rho_si = InUnits(h_rho_, HessianUnit(2));

    std::vector<Vector> hp;
    material_.ChainToParameters(h_lambda_si.HostRead(), h_mu_si.HostRead(),
                                h_rho_si.HostRead(), /*hessian=*/true, hp);

    WriteParameters<3>(dir + "/hessian_", material_.ParameterNames(), hp, source_id, ne_,
                       fes_->GetComm());
}

// =============================================================================
// NGLL instantiations
// =============================================================================

#define INSTANTIATE_ELASTIC_SENS_3D(NGLL) \
    template void IsotropicElasticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void IsotropicElasticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ELASTIC_SENS_3D)

#undef INSTANTIATE_ELASTIC_SENS_3D

}  // namespace SEM
