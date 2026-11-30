// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticSensitivity2D.cpp
 * @brief Hand-written sensitivity kernel for 2D isotropic elastic media.
 *
 * See the header for the math. Implementation follows the acoustic hand
 * version (3-phase tensor-product kernel with shared memory, one
 * `AccumulateKernel<NGLL>` doing everything), but with vector (u_x, u_y)
 * gathers, the divergence + full strain contractions, and a scalar
 * ρ-path (ü · λ^*) instead of the acoustic gradient-product form.
 *
 * Save() applies the material's chain rule (λ, μ, ρ) → (Vp, Vs, ρ) so the BP output
 * is directly consumable by downstream tools (sem_viz, etc).
 */

#include "fwi/IsotropicElasticSensitivity2D.hpp"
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

IsotropicElasticSensitivity2D::IsotropicElasticSensitivity2D(
    ParFiniteElementSpace& fes,
    const IsotropicElasticMaterial& material,
    bool q_kernel)
    : material_(material), fes_(&fes)
{
    const int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_   = fes.GetParMesh()->GetNE();

    const int total_gll = ngll_ * ngll_ * ne_;

    // Geometry + DOF ordering — vector version: the x map and the
    // component offset on the vdim=2 space.
    geom_ = SharedGeometry(fes, own_geom_);
    dofs_ = SharedDofs(fes, own_dofs_);

    auto alloc_dev = [&](Vector& v) {
        v.SetSize(total_gll);
        v.UseDevice(true);
    };


    alloc_dev(k_lambda_); k_lambda_ = 0.0;
    alloc_dev(k_mu_);     k_mu_     = 0.0;
    alloc_dev(k_rho_);    k_rho_    = 0.0;

    has_q_ = q_kernel && material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    if (has_q_) { InitQCoefficients(); }

    alloc_dev(h_lambda_); h_lambda_ = 0.0;
    alloc_dev(h_mu_);     h_mu_     = 0.0;
    alloc_dev(h_rho_);    h_rho_    = 0.0;
}

// =============================================================================
// InitQCoefficients — the Q-derivative tables
//
// Two things are cached here, both pure functions of Q (see
// Q_KERNEL.md section 2 for why nothing else in the recursion
// carries Q):
//
//   coeff_q*      dU/d(1/Q) * M_user, the Save-time factor on the moduli
//                 kernels. This is the term published Q kernels omit.
//   q_ratio_*     r_l = (dsc_l/deps)/sc_l per relaxation unit. sc_l =
//                 strain_coeff_l * norm_factor_l and only norm_factor carries
//                 Q, so the ratio reduces to (dnorm_l/deps)/norm_l -- no dt,
//                 no strain_coeff, and no division by anything O(1/Q) at
//                 accumulation time -- stored with the memory coupling folded
//                 in (κ_U, 2 μ_U) by InitElasticQTables.
//
// The fit band matches ApplyAttenuationCorrection: [0.1 f0, 10 f0].
// =============================================================================

void IsotropicElasticSensitivity2D::InitQCoefficients()
{
    n_units_ = material_.AttenuationNumUnits();
    const int total_gll = ngll_ * ngll_ * ne_;

    k_qkappa_.SetSize(total_gll); k_qkappa_.UseDevice(true); k_qkappa_ = 0.0;
    k_qmu_.SetSize(total_gll);    k_qmu_.UseDevice(true);    k_qmu_    = 0.0;

    // Both stored moduli are unrelaxed; kappa = lambda + mu in 2D.
    const real_t* lam_d = material_.Lambda().Data().HostRead();
    const real_t* mu_d  = material_.Mu().Data().HostRead();
    std::vector<real_t> kappa_u(total_gll);
    for (int i = 0; i < total_gll; ++i) { kappa_u[i] = lam_d[i] + mu_d[i]; }
    InitElasticQTables<2>(total_gll, n_units_, material_.AttenuationF0(), kappa_u.data(), mu_d,
                          material_.UnrelaxedCorrectionKappa()->Data().HostRead(),
                          material_.UnrelaxedCorrectionMu()->Data().HostRead(),
                          material_.Qkappa().Data().HostRead(), material_.Qmu().Data().HostRead(),
                          coeff_qk_, coeff_qm_, q_ratio_kappa_, q_ratio_mu_);
}


// =============================================================================
// Reset / ResetHessian
// =============================================================================

void IsotropicElasticSensitivity2D::Reset() {
    k_lambda_ = 0.0;
    k_mu_     = 0.0;
    k_rho_    = 0.0;
    if (has_q_) {
        k_qkappa_ = 0.0;
        k_qmu_    = 0.0;
    }
}

void IsotropicElasticSensitivity2D::ResetHessian() {
    h_lambda_ = 0.0;
    h_mu_     = 0.0;
    h_rho_    = 0.0;
}

void IsotropicElasticSensitivity2D::DropHessian() {
    hessian_ = false;
    h_lambda_.Destroy();
    h_mu_.Destroy();
    h_rho_.Destroy();
}

// =============================================================================
// Accumulate (dispatch to NGLL-specialized GPU kernel)
// =============================================================================

void IsotropicElasticSensitivity2D::Accumulate(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att)
{
    // State is [M_packed (3*ngll^2*ne*n_units) | strain_old (3*ngll^2*ne)];
    // no larger than one field means no memory state.
    const int per_field = 3 * ngll_ * ngll_ * ne_;
    if (att && att->fwd_mem.Size() > per_field) {
        MFEM_VERIFY(att->fwd_mem.Size() % per_field == 0,
                    "IsotropicElasticSensitivity2D: attenuation state of "
                    << att->fwd_mem.Size() << " does not match 3*ngll^2*ne*(n_units+1) "
                    << "with ngll=" << ngll_ << " ne=" << ne_);
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, att,
                          std::true_type{});
    } else {
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, nullptr,
                          std::false_type{});
    }
}

// =============================================================================
// AccumulateKernel<NGLL>
//
//   K_λ += -(∇·u)(∇·λ^*) · dt
//   K_μ += -2 ε(u):ε(λ^*) · dt
//   K_ρ += -(u_ẍ·λ^*_x + u_ÿ·λ^*_y) · dt
//
// Plus the pseudo-Hessian forward-illumination counterparts.
//
// With attenuation, the memory term the moduli kernels were missing, from the
// same element pass. Under attenuation the stress is
//   sigma_xx = kappa*ekk + 2*mu*d11 - sum_l (kappa*m1_l + mu*m2_l)
// so kappa multiplies BOTH ekk and -sum_l m1_l, and
//   d sigma / d lambda = ekk - sum_l m1_l          (kappa = lambda + mu in 2D)
// The terms above only ever form `ekk`, i.e. `div_u`. The correction is
// therefore
//   K_lambda += (sum_l m1_l) * div(adjoint) * dt
// which exactly cancels the missing piece of `-(ekk - sum m1) * div_l * dt`.
//
// The mu path needs the deviatoric memory components as well. Decomposing the
// contraction that the kernels actually integrate, with ekk*, d11*, d12* the
// adjoint volumetric and deviatoric strains,
//   sigma:eps* = kappa (ekk - sum m1) ekk*
//              + 2 mu (2 d11 - sum m2) d11* + 2 mu (2 d12 - sum m3) d12*
// so, at kappa = lambda + mu,
//   d/d lambda = (ekk - sum m1) ekk*
//   d/d mu     = (ekk - sum m1) ekk* + 2(2 d11 - sum m2) d11*
//                                    + 2(2 d12 - sum m3) d12*
// The m = 0 part of the second line is ekk ekk* + 4 d11 d11* + 4 d12 d12*,
// which is exactly the `2 eps:eps` formed above, so only the memory sums are
// added. The adjoint they contract against is `att->adj_p` (AttenuationFields),
// the step's own: the stress of step n reads the memory of step n, so M^n
// pairs with lambda^n. The forward gradient is the one already formed.
// =============================================================================

template <int NGLL, class Att>
void IsotropicElasticSensitivity2D::AccumulateKernel(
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

    // The memory state, [3, ngll, ngll, ne, n_units], and the step's adjoint.
    // Q kernels, memory-constraint part (Q_KERNEL.md section 5):
    //   dJ/deps += dt * sum_l r_l * < D N_l, e(u) >
    // with D already folded into r_l at setup. N is the adjoint memory the
    // sweep carries, at the same step as e(u).
    const int n_units = ATT ? att->fwd_mem.Size() / (3 * NGLL * NGLL * ne) - 1 : 0;
    const real_t* d_adj_p = ATT ? att->adj_p.Read() : nullptr;
    const bool do_q = ATT && has_q_ && att->adj_mem.Size() == att->fwd_mem.Size()
                      && n_units == n_units_;
    const ElasticMemorySensitivity2D mem_sens{
        ATT ? att->fwd_mem.Read() : nullptr,
        do_q ? att->adj_mem.Read() : nullptr,
        do_q ? q_ratio_kappa_.Read() : nullptr,
        do_q ? q_ratio_mu_.Read() : nullptr,
        d_k_lambda, d_k_mu,
        do_q ? k_qkappa_.ReadWrite() : nullptr,
        do_q ? k_qmu_.ReadWrite() : nullptr,
        n_units, 3 * NGLL * NGLL * ne};

    auto gmap = dofs_->ViewGatherMap();
    const int off_y = dofs_->ComponentOffset();
    auto invJP  = geom_->ViewInvJPacked();
    auto dshape = geom_->ViewDShape();

    mfem::forall_2D(ne, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei)
    {
        // Every variable the attenuation branches read is named here, outside
        // them: nvcc refuses an extended lambda's first capture of a variable
        // inside an `if constexpr`. Naming one generates no code.
        (void)d_adj_p; (void)mem_sens;

        // ---- Shared memory ---------------------------------------------------
        MFEM_SHARED real_t s_ux[NGLL][NGLL];
        MFEM_SHARED real_t s_uy[NGLL][NGLL];
        MFEM_SHARED real_t s_lx[NGLL][NGLL];
        MFEM_SHARED real_t s_ly[NGLL][NGLL];
        MFEM_SHARED real_t s_px[Att::value ? NGLL : 1][NGLL];
        MFEM_SHARED real_t s_py[Att::value ? NGLL : 1][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];

        // ---- Phase 1: basis derivatives -------------------------------------
        if (MFEM_THREAD_ID(y) == 0) {
            MFEM_FOREACH_THREAD(ix, x, NGLL) {
                for (int k = 0; k < NGLL; ++k) s_dshape[ix][k] = dshape(k, ix);
            }
        }

        // ---- Phase 2: gather forward u and adjoint λ^* ----------------------
        MFEM_FOREACH_THREAD(iy, y, NGLL) {
            MFEM_FOREACH_THREAD(ix, x, NGLL) {
                const int gx = gmap(ix, iy, ei);
                const int gy = gmap(ix, iy, ei) + off_y;
                s_ux[iy][ix] = d_fwd_u[gx];
                s_uy[iy][ix] = d_fwd_u[gy];
                s_lx[iy][ix] = d_adj_u[gx];
                s_ly[iy][ix] = d_adj_u[gy];
                if constexpr (Att::value) {
                    s_px[iy][ix] = d_adj_p[gx];
                    s_py[iy][ix] = d_adj_p[gy];
                }
            }
        }
        MFEM_SYNC_THREAD;

        // ---- Phase 3: compute grads, contractions, accumulate ---------------
        MFEM_FOREACH_THREAD(iy, y, NGLL) {
            MFEM_FOREACH_THREAD(ix, x, NGLL) {

                // Reference gradients of forward and adjoint components.
                real_t d_xi[4], d_eta[4];
                ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 4>{{s_ux, s_uy, s_lx, s_ly}},
                                    SharedBasis<NGLL>{s_dshape}, ix, iy, d_xi, d_eta);
                const real_t dux_xi = d_xi[0], dux_eta = d_eta[0];
                const real_t duy_xi = d_xi[1], duy_eta = d_eta[1];
                const real_t dlx_xi = d_xi[2], dlx_eta = d_eta[2];
                const real_t dly_xi = d_xi[3], dly_eta = d_eta[3];

                // Inverse Jacobian entries (reference → physical).
                const real_t j0 = invJP(0, ix, iy, ei);
                const real_t j1 = invJP(1, ix, iy, ei);
                const real_t j2 = invJP(2, ix, iy, ei);
                const real_t j3 = invJP(3, ix, iy, ei);

                // No MFEM_HOST_DEVICE: nvcc forbids defining an extended
                // __host__ __device__ lambda inside another (we're already
                // inside forall_2D's lambda). The inner lambda still runs
                // on device because the surrounding context already is.
                // [=] instead of [&]: extended host/device lambdas cannot
                // capture by reference, and j0..j3 are const scalars.
                auto to_phys = [=]
                    (real_t d_xi, real_t d_eta, real_t& d_x, real_t& d_y) {
                        d_x = d_xi * j0 + d_eta * j3;
                        d_y = d_xi * j2 + d_eta * j1;
                    };

                real_t dux_dx, dux_dy, duy_dx, duy_dy;
                real_t dlx_dx, dlx_dy, dly_dx, dly_dy;
                to_phys(dux_xi, dux_eta, dux_dx, dux_dy);
                to_phys(duy_xi, duy_eta, duy_dx, duy_dy);
                to_phys(dlx_xi, dlx_eta, dlx_dx, dlx_dy);
                to_phys(dly_xi, dly_eta, dly_dx, dly_dy);

                // Divergences.
                const real_t div_u = dux_dx + duy_dy;
                const real_t div_l = dlx_dx + dly_dy;

                // Strain–strain contraction ε(u):ε(λ^*).
                // ε_xx = ∂u_x/∂x, ε_yy = ∂u_y/∂y,
                // ε_xy = ½(∂u_x/∂y + ∂u_y/∂x).
                // ε:ε' = ε_xx·ε'_xx + 2 ε_xy·ε'_xy + ε_yy·ε'_yy.
                const real_t exy_u = 0.5 * (dux_dy + duy_dx);
                const real_t exy_l = 0.5 * (dlx_dy + dly_dx);
                const real_t eps_eps =
                    dux_dx * dlx_dx + duy_dy * dly_dy + 2.0 * exy_u * exy_l;

                // Forward self-contraction for pseudo-Hessian.
                const real_t exy_u_sq = exy_u * exy_u;
                const real_t eps_sq_u =
                    dux_dx * dux_dx + duy_dy * duy_dy + 2.0 * exy_u_sq;

                // Gradient (K_ρ) needs forward acceleration · adjoint u.
                const int gx = gmap(ix, iy, ei);
                const int gy = gmap(ix, iy, ei) + off_y;
                const real_t ax = d_fwd_a[gx];
                const real_t ay = d_fwd_a[gy];
                const real_t lx = d_adj_u[gx];
                const real_t ly = d_adj_u[gy];

                const int loc = ix + iy * NGLL + ei * NGLL * NGLL;

                // Gradient kernels (note signs: -= ...).
                d_k_lambda[loc] -= div_u * div_l * dt;
                d_k_mu[loc]     -= 2.0 * eps_eps * dt;
                d_k_rho[loc]    -= (ax * lx + ay * ly) * dt;

                // Pseudo-Hessians (positive forward-illumination form).
                if (d_h_lambda) { d_h_lambda[loc] += div_u * div_u * dt; }
                if (d_h_mu) { d_h_mu[loc] += 2.0 * eps_sq_u * dt; }
                if (d_h_rho) { d_h_rho[loc] += (ax * ax + ay * ay) * dt; }

                if constexpr (Att::value) {
                    // The memory term's adjoint: divergence and deviatoric strain.
                    real_t p_xi[2], p_eta[2];
                    ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 2>{{s_px, s_py}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, p_xi, p_eta);
                    const real_t dpx_xi = p_xi[0], dpx_eta = p_eta[0];
                    const real_t dpy_xi = p_xi[1], dpy_eta = p_eta[1];
                    real_t dpx_dx, dpx_dy, dpy_dx, dpy_dy;
                    to_phys(dpx_xi, dpx_eta, dpx_dx, dpx_dy);
                    to_phys(dpy_xi, dpy_eta, dpy_dx, dpy_dy);
                    mem_sens.Accumulate(loc, dpx_dx, dpx_dy, dpy_dx, dpy_dy,
                                        dux_dx, dux_dy, duy_dx, duy_dy, dt);
                }
            }
        }
    });
}

// =============================================================================
// Save — chain rule (λ, μ, ρ) → (Vp, Vs, ρ)
// =============================================================================

void IsotropicElasticSensitivity2D::Save(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector k_lambda_si = InUnits(k_lambda_, KernelUnit(0));
    const Vector k_mu_si = InUnits(k_mu_, KernelUnit(0));
    const Vector k_rho_si = InUnits(k_rho_, KernelUnit(2));
    const Vector k_qkappa_si = InUnits(k_qkappa_, KernelUnit(0));
    const Vector k_qmu_si = InUnits(k_qmu_, KernelUnit(0));

    const int total = ngll_ * ngll_ * ne_;

    const real_t* h_klam  = k_lambda_si.HostRead();
    const real_t* h_kmu   = k_mu_si.HostRead();
    MPI_Comm comm = fes_->GetComm();
    // To the material's parameters (vp, vs, rho), K_rho at fixed velocities.
    std::vector<Vector> kp;
    material_.ChainToParameters(h_klam, h_kmu, k_rho_si.HostRead(), /*hessian=*/false, kp);

    WriteParameters<2>(dir + "/kernel_", material_.ParameterNames(), kp, source_id, ne_, comm);

    if (!has_q_) return;

    // dJ/d(1/Q). k_q* carries the memory-constraint part; the rest is the
    // unrelaxed correction moving the stored moduli, which is a chain rule on
    // the moduli kernels. lambda_u = kappa_u - mu_u, so at fixed mu_u
    // dJ/dkappa_u is k_lambda, and at fixed kappa_u dJ/dmu_u is k_mu - k_lambda.
    MaterialField qk_field(ne_, ngll_, ngll_);
    MaterialField qm_field(ne_, ngll_, ngll_);
    const real_t* h_kqk = k_qkappa_si.HostRead();
    const real_t* h_kqm = k_qmu_si.HostRead();
    const real_t* h_cqk = coeff_qk_.HostRead();
    const real_t* h_cqm = coeff_qm_.HostRead();
    real_t* h_qk = qk_field.HostWrite();
    real_t* h_qm = qm_field.HostWrite();
    for (int i = 0; i < total; ++i) {
        h_qk[i] = h_kqk[i] + h_cqk[i] * h_klam[i];
        h_qm[i] = h_kqm[i] + h_cqm[i] * (h_kmu[i] - h_klam[i]);
    }
    // Named for the model field they differentiate, so that the pairing
    // update_model needs -- model X.bp stepped by kernel_X.bp -- is the one
    // the names make obvious. Q_PARAMETERISATION.md.
    const std::string suffix = SourceSuffix(source_id);
    WriteField(dir + "/kernel_qinv_kappa" + suffix + ".bp", "data", qk_field, comm);
    WriteField(dir + "/kernel_qinv_mu"    + suffix + ".bp", "data", qm_field, comm);
}

void IsotropicElasticSensitivity2D::SaveHessian(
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

    WriteParameters<2>(dir + "/hessian_", material_.ParameterNames(), hp, source_id, ne_,
                       fes_->GetComm());
}

// =============================================================================
// Explicit NGLL instantiations
// =============================================================================

#define INSTANTIATE_ELASTIC_SENS_2D(NGLL) \
    template void IsotropicElasticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void IsotropicElasticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ELASTIC_SENS_2D)

#undef INSTANTIATE_ELASTIC_SENS_2D

}  // namespace SEM
