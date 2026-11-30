// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticSensitivity2D.cpp
 * @brief Sensitivity kernel implementation for 2D isotropic acoustic media
 *
 * Vp kernel: K_Vp += -2/(ρ·Vp³) · p̈_fwd · p_adj · dt
 * ρ  kernel: K_ρ  += -(1/ρ²) · ∇p_fwd · ∇p_adj · dt   (dJ/dρ at fixed κ)
 *            saved at fixed Vp: K_ρ + (Vp/2ρ)·K_Vp, the pair update_model steps
 *
 * Pseudo-Hessian accumulated as raw forward illumination; chain-rule coefficient²
 * applied at SaveHessian time.
 *   H_Vp_raw += p̈_fwd² · dt           saved as H_Vp = 4/(ρ²·Vp⁶) · H_Vp_raw
 *   H_ρ_raw  += |∇p_fwd|² · dt        saved as (1/ρ²) · H_ρ_raw
 * Both by the material's ChainToParameters (IsotropicChainRule.hpp).
 */

#include "fwi/IsotropicAcousticSensitivity2D.hpp"
#include "util/FESOrder.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>
#include "material/ADIOS2IO.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include <sstream>
#include <iomanip>
#include <cmath>
#include <type_traits>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

IsotropicAcousticSensitivity2D::IsotropicAcousticSensitivity2D(
    ParFiniteElementSpace& fes,
    const IsotropicAcousticMaterial& material, bool q_kernel)
    : material_(material), fes_(&fes)
{
    int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_ = fes.GetParMesh()->GetNE();

    int total_gll = ngll_ * ngll_ * ne_;

    // Compute geometry and DOF ordering
    geom_ = SharedGeometry(fes, own_geom_);
    dofs_ = SharedDofs(fes, own_dofs_);

    // Initialize kernels to zero
    vp_kernel_.SetSize(total_gll);
    vp_kernel_.UseDevice(true);
    vp_kernel_ = 0.0;

    rho_kernel_.SetSize(total_gll);
    rho_kernel_.UseDevice(true);
    rho_kernel_ = 0.0;

    // Initialize pseudo-Hessian to zero
    vp_hessian_.SetSize(total_gll);
    vp_hessian_.UseDevice(true);
    vp_hessian_ = 0.0;

    rho_hessian_.SetSize(total_gll);
    rho_hessian_.UseDevice(true);
    rho_hessian_ = 0.0;

    // Memory-term state. Q is kept on the host: the tables are built once,
    // and everything the accumulation touches is device-resident after that.
    has_mem_ = material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    q_out_ = has_mem_ && q_kernel;
    auto alloc = [&](Vector& v, int n) {
        v.SetSize(n); v.UseDevice(true); v = 0.0;
    };
    if (has_mem_) {
        n_units_ = material.AttenuationNumUnits();
        f0_ = material.AttenuationF0();
        qk_.SetSize(total_gll);
        const real_t* d_qk = material.Qkappa().Data().HostRead();
        real_t* h_qk = qk_.HostWrite();
        for (int i = 0; i < total_gll; ++i) h_qk[i] = d_qk[i];

    }
    if (q_out_) {
        alloc(k_qk_, total_gll);
        alloc(coeff_qk_, total_gll);

        // Save-time factor. kappa reaches the acoustic system through the mass
        // matrix, and kappa_u = U(1/Q) kappa_user, so perturbing Q moves the
        // stored modulus as well as the relaxation weights:
        //     dJ/d(1/Q)|_U = (dJ/dkappa_u) kappa_user dU/d(1/Q)
        // with dJ/dkappa_u = K_vp / (dkappa_u/dVp) = K_vp / (2 U rho Vp), so
        // kappa_user = rho Vp^2 collapses the factor to Vp dU / (2 U). This is
        // the term published Q kernels omit; dropping the elastic version of
        // it reverses the sign of kernel_qinv_kappa.
        const real_t* h_qk = qk_.HostRead();
        const real_t* h_kap = material.Kappa().Data().HostRead();
        const real_t* h_ir  = material.InvRho().Data().HostRead();
        const real_t* h_c   = material.UnrelaxedCorrectionKappa()->Data().HostRead();
        real_t* h_cqk = coeff_qk_.HostWrite();
        const real_t fmin = QFitBandMin(f0_), fmax = QFitBandMax(f0_);
        QFitMemo fit(n_units_, fmin, fmax);
        for (int i = 0; i < total_gll; ++i) {
            const real_t U = h_c[i];
            const real_t vp_user = std::sqrt((h_kap[i] / U) * h_ir[i]);
            const QFit& p = fit.At(h_qk[i]).p;
            h_cqk[i] = p.d_unrelaxed_correction_d_qinv * vp_user / (2.0 * U);
        }
    }
}

// =============================================================================
// Reset
// =============================================================================

void IsotropicAcousticSensitivity2D::Reset() {
    vp_kernel_ = 0.0;
    rho_kernel_ = 0.0;
    // xi is a per-sweep quantity: its terminal condition is zero at t = T.
    if (has_mem_) {
        mult_.Reset();
        if (q_out_) { k_qk_ = 0.0; }
    }
}

void IsotropicAcousticSensitivity2D::ResetHessian() {
    vp_hessian_ = 0.0;
    rho_hessian_ = 0.0;
}

void IsotropicAcousticSensitivity2D::DropHessian() {
    hessian_ = false;
    vp_hessian_.Destroy();
    rho_hessian_.Destroy();
}

// =============================================================================
// Accumulate (dispatch to GPU/CPU kernels)
// =============================================================================

void IsotropicAcousticSensitivity2D::Accumulate(
    const Vector& fwd_p, const Vector& fwd_a,
    const Vector& adj_p, real_t dt, const AttenuationFields* att)
{
    if (att && has_mem_) {
        if (!mult_.Built()) {
            mult_.Build(*fes_, dofs_->gather_map.HostRead(), GllMeasure(*geom_),
                        qk_.HostRead(), n_units_, f0_, dt, q_out_);
        }
        // State is [mem | R_old]. R_old holds the step's assembled
        // right-hand side, -G, which is exactly the drive the memory
        // constraint carries. So the Q term needs nothing plumbed to it that
        // is not already here.
        MFEM_VERIFY(att->fwd_mem.Size() == mult_.NumNodes() * (n_units_ + 1),
            "IsotropicAcousticSensitivity2D: attenuation state of "
            << att->fwd_mem.Size() << " does not match vsize*(n_units+1)");
        mult_.Advance(att->adj_p);
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_p, fwd_a, adj_p, dt, att,
                          std::true_type{});
    } else {
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_p, fwd_a, adj_p, dt, nullptr,
                          std::false_type{});
    }
}

// =============================================================================
// AccumulateKernel<NGLL> -- every term of one step, one element pass
//
//   K_Vp += -2/(ρ·Vp³) · p̈_fwd · p_adj · dt         (pointwise)
//   K_ρ  += -(1/ρ²) · ∇p_fwd · ∇p_adj · dt           [d(1/ρ)/dρ = -1/ρ²]
//
// and with attenuation, in the same pass:
//
//   K_ρ  += -(1/ρ²) · ∇p_fwd · ∇Xi · dt
//   dJ/d(1/Q) += sum_l (r_l sc_l) S_l G / V · dt     (pointwise)
//
// The memory relaxes the assembled right-hand side R (stiffness and
// interface; the point sources go in after it), so every parameter R depends
// on is paired with lambda + Xi rather than lambda alone. The source's kappa
// stays with lambda alone, through a - M^-1 F (AdjointSide::TakeForward). The force of step n reads the memory
// of step n, so the recursion takes the step's own adjoint, lambda^n, and
// Xi^n is the multiplier the forward step n just replayed pairs with.
//
// The multipliers, xi_l^n = alpha_l xi_l^{n+1} - lambda^n, S_l and Xi, are
// advanced node by node before this pass (AcousticMemoryMultipliers).
//
// dJ/d(1/Q) is a *nodal product*, not a gradient: 1/Q at point p enters
// through the node's c_l = sum_p w_p sc_{l,p} / V, the volume-weighted mean
// over the points sharing it (NodalMeans), which multiplies that node's drive
// alone. So dc_l/d(1/Q_p) = w_p r_l sc_{l,p} / V, and dividing out w_p, which
// field_dot applies again, leaves r_l sc_l S_l G / V at the point, G = -R.
// =============================================================================

template <int NGLL, class Att>
void IsotropicAcousticSensitivity2D::AccumulateKernel(
    const Vector& fwd_p, const Vector& fwd_a,
    const Vector& adj_p, real_t dt, const AttenuationFields* att, Att)
{
    constexpr bool ATT = Att::value;
    const int ne = ne_;
    const int n_units = n_units_;

    const real_t* d_fwd_p = fwd_p.Read();
    const real_t* d_fwd_a = fwd_a.Read();
    const real_t* d_adj_p = adj_p.Read();
    real_t* d_vp_kernel  = vp_kernel_.ReadWrite();
    real_t* d_rho_kernel = rho_kernel_.ReadWrite();
    real_t* d_vp_hessian  = hessian_ ? vp_hessian_.ReadWrite() : nullptr;
    real_t* d_rho_hessian = hessian_ ? rho_hessian_.ReadWrite() : nullptr;

    auto gather_map = dofs_->ViewGatherMap();
    auto invJPacked = geom_->ViewInvJPacked();
    auto dshape = geom_->ViewDShape();

    // Memory state, all nodal: Xi and the S_l (AcousticMemoryMultipliers),
    // the forward's R_old after its mem, and V.
    const int n_nodes = mult_.NumNodes();
    const real_t* d_X   = ATT ? mult_.X.Read() : nullptr;
    // The Q kernel's terms ride along only when it is wanted.
    const bool do_q = ATT && q_out_;
    const real_t* d_rold = do_q ? att->fwd_mem.Read() + n_nodes * n_units : nullptr;
    const real_t* d_S   = do_q ? mult_.S.Read() : nullptr;
    const real_t* d_vol = do_q ? mult_.vol.Read() : nullptr;
    const real_t* d_rsc = do_q ? mult_.rsc.Read() : nullptr;
    real_t* d_kqk = do_q ? k_qk_.ReadWrite() : nullptr;

    mfem::forall_2D(ne, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei)
    {
        // Every variable the attenuation branches read is named here, outside
        // them: nvcc refuses an extended lambda's first capture of a variable
        // inside an `if constexpr`. Naming one generates no code.
        (void)d_X; (void)d_rold; (void)d_S; (void)d_vol; (void)d_rsc;
        (void)d_kqk; (void)do_q; (void)n_nodes; (void)n_units;

        // Shared memory for element wavefields
        MFEM_SHARED real_t s_fwd[NGLL][NGLL];
        MFEM_SHARED real_t s_adj[NGLL][NGLL];
        MFEM_SHARED real_t s_xi[Att::value ? NGLL : 1][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];

        // Phase 1: Load basis functions
        if (MFEM_THREAD_ID(y) == 0)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                for (int k = 0; k < NGLL; k++)
                {
                    s_dshape[ix][k] = dshape(k, ix);
                }
            }
        }

        // Phase 2: Gather wavefields (and Xi) to shared memory
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                const int gll_idx = gather_map(ix, iy, ei);
                s_fwd[iy][ix] = d_fwd_p[gll_idx];
                s_adj[iy][ix] = d_adj_p[gll_idx];
                if constexpr (Att::value) { s_xi[iy][ix] = d_X[gll_idx]; }
            }
        }
        MFEM_SYNC_THREAD;

        // Phase 3: Compute gradients and accumulate kernel + Hessian
        MFEM_FOREACH_THREAD(iy, y, NGLL)
        {
            MFEM_FOREACH_THREAD(ix, x, NGLL)
            {
                const int gll_idx = gather_map(ix, iy, ei);
                const int local_idx = ix + iy * NGLL + ei * NGLL * NGLL;

                // Vp: a pointwise product (its factor is applied at Save).
                const real_t a_fwd = d_fwd_a[gll_idx];
                const real_t p_adj = s_adj[iy][ix];
                d_vp_kernel[local_idx] -= a_fwd * p_adj * dt;
                if (d_vp_hessian) { d_vp_hessian[local_idx] += a_fwd * a_fwd * dt; }

                // Reference gradients of the forward and adjoint wavefields
                real_t g_xi[2], g_eta[2];
                ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 2>{{s_fwd, s_adj}},
                                    SharedBasis<NGLL>{s_dshape}, ix, iy, g_xi, g_eta);
                const real_t dfwd_xi = g_xi[0], dfwd_eta = g_eta[0];
                const real_t dadj_xi = g_xi[1], dadj_eta = g_eta[1];

                // Inverse Jacobian: reference → physical
                const real_t j0 = invJPacked(0, ix, iy, ei);
                const real_t j1 = invJPacked(1, ix, iy, ei);
                const real_t j2 = invJPacked(2, ix, iy, ei);
                const real_t j3 = invJPacked(3, ix, iy, ei);

                // Physical gradients: ∇p_fwd
                const real_t dfwd_dx = dfwd_xi * j0 + dfwd_eta * j3;
                const real_t dfwd_dy = dfwd_xi * j2 + dfwd_eta * j1;

                // Physical gradients: ∇p_adj
                const real_t dadj_dx = dadj_xi * j0 + dadj_eta * j3;
                const real_t dadj_dy = dadj_xi * j2 + dadj_eta * j1;

                // Dot product: ∇p_fwd · ∇p_adj
                const real_t grad_dot = dfwd_dx * dadj_dx + dfwd_dy * dadj_dy;

                d_rho_kernel[local_idx] -= grad_dot * dt;

                const real_t fwd_grad_sq = dfwd_dx * dfwd_dx + dfwd_dy * dfwd_dy;
                if (d_rho_hessian) { d_rho_hessian[local_idx] += fwd_grad_sq * dt; }

                if constexpr (Att::value)
                {
                    // The memory path: the same rho kernel against Xi.
                    real_t x_xi[1], x_eta[1];
                    ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 1>{{s_xi}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, x_xi, x_eta);
                    const real_t dxi_xi = x_xi[0], dxi_eta = x_eta[0];
                    const real_t dxi_dx = dxi_xi * j0 + dxi_eta * j3;
                    const real_t dxi_dy = dxi_xi * j2 + dxi_eta * j1;
                    const real_t xi_dot = dfwd_dx * dxi_dx + dfwd_dy * dxi_dy;
                    d_rho_kernel[local_idx] -= xi_dot * dt;

                    if (do_q) {
                        // dJ/d(1/Q), with G = -R_old.
                        real_t xir = 0.0;
                        for (int l = 0; l < n_units; l++) {
                            xir += d_rsc[l + n_units * local_idx] * d_S[gll_idx + n_nodes * l];
                        }
                        d_kqk[local_idx] -= xir * d_rold[gll_idx] / d_vol[gll_idx] * dt;
                    }
                }
            }
        }
    });
}

// =============================================================================
// Save kernels to files
// =============================================================================

void IsotropicAcousticSensitivity2D::Save(
    const std::string& dir, ParMesh& mesh, int source_id)
{
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector vp_kernel_si = InUnits(vp_kernel_, KernelUnit(2));
    const Vector rho_kernel_si = InUnits(rho_kernel_, KernelUnit(0));
    MPI_Comm comm = fes_->GetComm();

    // K_Vp, and K_ρ at fixed Vp, the variable update_model steps.
    std::vector<Vector> kp;
    material_.ChainToParameters(vp_kernel_si.HostRead(), rho_kernel_si.HostRead(),
                                /*hessian=*/false, kp);
    WriteParameters<2>(dir + "/kernel_", material_.ParameterNames(), kp, source_id, ne_, comm);

    if (!q_out_) return;

    // dJ/d(1/Qkappa): the accumulated memory-constraint part, plus dU/d(1/Q)
    // moving the stored modulus, which is a chain rule on K_vp. Named for the
    // model field it differentiates, so model X.bp stepped by kernel_X.bp
    // holds; Q_PARAMETERISATION.md.
    MaterialField qk_field(ne_, ngll_, ngll_);
    const int total = k_qk_.Size();
    const Vector k_qk_si = InUnits(k_qk_, KernelUnit(0) * StiffnessUnit());
    const real_t* h_kqk = k_qk_si.HostRead();
    const real_t* h_cqk = coeff_qk_.HostRead();
    const real_t* h_kvp = kp[0].HostRead();
    real_t* h_qk = qk_field.HostWrite();
    for (int i = 0; i < total; ++i) {
        h_qk[i] = h_kqk[i] + h_cqk[i] * h_kvp[i];
    }
    WriteField(dir + "/kernel_qinv_kappa" + SourceSuffix(source_id) + ".bp", "data", qk_field, comm);
}

// =============================================================================
// Save pseudo-Hessian to files
// =============================================================================

void IsotropicAcousticSensitivity2D::SaveHessian(
    const std::string& dir, ParMesh& mesh, int source_id)
{
    if (!hessian_) { return; }
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector vp_hessian_si = InUnits(vp_hessian_, HessianUnit(2));
    const Vector rho_hessian_si = InUnits(rho_hessian_, HessianUnit(0));

    std::vector<Vector> hp;
    material_.ChainToParameters(vp_hessian_si.HostRead(), rho_hessian_si.HostRead(),
                                /*hessian=*/true, hp);
    WriteParameters<2>(dir + "/hessian_", material_.ParameterNames(), hp, source_id, ne_,
                       fes_->GetComm());
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

#define INSTANTIATE_ACOUSTIC_SENS_2D(NGLL) \
    template void IsotropicAcousticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void IsotropicAcousticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ACOUSTIC_SENS_2D)

#undef INSTANTIATE_ACOUSTIC_SENS_2D

}  // namespace SEM
