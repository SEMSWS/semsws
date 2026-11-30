// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticSensitivity3D.cpp
 * @brief Hand-written sensitivity kernel for 3D isotropic acoustic.
 *
 * Mass path (K_Vp): K_Vp -= 2/(ρ·Vp³) · p̈_fwd · p_adj · dt     (pointwise)
 * Stiffness path (K_ρ): K_ρ -= (1/ρ²) · ∇p_fwd · ∇p_adj · dt    (3-component)
 *
 * Same structure as `IsotropicAcousticSensitivity2D.cpp` with `forall_3D`,
 * 3-axis reference gradient, and 10-entry invJPacked.
 */

#include "fwi/IsotropicAcousticSensitivity3D.hpp"
#include "util/FESOrder.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>
#include "material/ADIOS2IO.hpp"
#include "material/attenuation/ConstantQFit.hpp"

#include <cmath>
#include <type_traits>
#include <iomanip>
#include <sstream>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

IsotropicAcousticSensitivity3D::IsotropicAcousticSensitivity3D(
    ParFiniteElementSpace& fes,
    const IsotropicAcousticMaterial3D& material, bool q_kernel)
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


    alloc_dev(vp_kernel_);  vp_kernel_  = 0.0;
    alloc_dev(rho_kernel_); rho_kernel_ = 0.0;
    alloc_dev(vp_hessian_); vp_hessian_ = 0.0;
    alloc_dev(rho_hessian_); rho_hessian_ = 0.0;

    // Memory-term state; see the 2D constructor for the Save-time factor.
    has_mem_ = material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    q_out_ = has_mem_ && q_kernel;
    if (!has_mem_) return;
    n_units_ = material.AttenuationNumUnits();
    f0_ = material.AttenuationF0();
    qk_.SetSize(total_gll);
    {
        const real_t* d_qk = material.Qkappa().Data().HostRead();
        real_t* h_qk = qk_.HostWrite();
        for (int i = 0; i < total_gll; ++i) h_qk[i] = d_qk[i];
    }
    auto alloc = [&](Vector& v, int n) {
        v.SetSize(n); v.UseDevice(true); v = 0.0;
    };
    if (!q_out_) return;
    alloc(k_qk_, total_gll);
    alloc(coeff_qk_, total_gll);

    const real_t* h_qk  = qk_.HostRead();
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

// =============================================================================
// Reset
// =============================================================================

void IsotropicAcousticSensitivity3D::Reset() {
    vp_kernel_  = 0.0;
    rho_kernel_ = 0.0;
    // xi is a per-sweep quantity: its terminal condition is zero at t = T.
    if (has_mem_) {
        mult_.Reset();
        if (q_out_) { k_qk_ = 0.0; }
    }
}

void IsotropicAcousticSensitivity3D::ResetHessian() {
    vp_hessian_  = 0.0;
    rho_hessian_ = 0.0;
}

void IsotropicAcousticSensitivity3D::DropHessian() {
    hessian_ = false;
    vp_hessian_.Destroy();
    rho_hessian_.Destroy();
}

// =============================================================================
// Accumulate (dispatch)
// =============================================================================

void IsotropicAcousticSensitivity3D::Accumulate(
    const Vector& fwd_p, const Vector& fwd_a,
    const Vector& adj_p, real_t dt, const AttenuationFields* att)
{
    if (att && has_mem_) {
        if (!mult_.Built()) {
            mult_.Build(*fes_, dofs_->gather_map.HostRead(), GllMeasure(*geom_),
                        qk_.HostRead(), n_units_, f0_, dt, q_out_);
        }
        // State is [mem | R_old], R_old = -G (RelaxAssembledRHS).
        MFEM_VERIFY(att->fwd_mem.Size() == mult_.NumNodes() * (n_units_ + 1),
            "IsotropicAcousticSensitivity3D: attenuation state of "
            << att->fwd_mem.Size() << " does not match vsize*(n_units+1)");
        mult_.Advance(att->adj_p);
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_p, fwd_a, adj_p, dt, att,
                             std::true_type{});
    } else {
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_p, fwd_a, adj_p, dt, nullptr,
                             std::false_type{});
    }
}

// =============================================================================
// AccumulateKernel<NGLL> -- every term of one step, one element pass
//
//   K_Vp -= 2/(ρ·Vp³) · p̈_fwd · p_adj · dt   (pointwise)
//   K_ρ  -= (1/ρ²) · ∇p_fwd · ∇p_adj · dt     (3-axis gradient)
//
// and with attenuation the rho kernel against Xi and the nodal 1/Q product,
// as in IsotropicAcousticSensitivity2D::AccumulateKernel.
// =============================================================================

template <int NGLL, class Att>
void IsotropicAcousticSensitivity3D::AccumulateKernel(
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
    real_t* d_vp_hessian = hessian_ ? vp_hessian_.ReadWrite() : nullptr;
    real_t* d_rho_hess   = hessian_ ? rho_hessian_.ReadWrite() : nullptr;

    auto gather_map = dofs_->ViewGatherMap();
    auto invJP      = geom_->ViewInvJPacked();
    auto dshape     = geom_->ViewDShape();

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

    mfem::forall_3D(ne, NGLL, NGLL, NGLL, [=] MFEM_HOST_DEVICE (int ei) {
        // Every variable the attenuation branches read is named here, outside
        // them: nvcc refuses an extended lambda's first capture of a variable
        // inside an `if constexpr`. Naming one generates no code.
        (void)d_X; (void)d_rold; (void)d_S; (void)d_vol; (void)d_rsc;
        (void)d_kqk; (void)do_q; (void)n_nodes; (void)n_units;

        MFEM_SHARED real_t s_fwd[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_adj[NGLL][NGLL][NGLL];
        MFEM_SHARED real_t s_xi[Att::value ? NGLL : 1][NGLL][NGLL];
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
                    const int gll_idx = gather_map(ix, iy, iz, ei);
                    s_fwd[iz][iy][ix] = d_fwd_p[gll_idx];
                    s_adj[iz][iy][ix] = d_adj_p[gll_idx];
                    if constexpr (Att::value) { s_xi[iz][iy][ix] = d_X[gll_idx]; }
                }
            }
        }
        MFEM_SYNC_THREAD;

        MFEM_FOREACH_THREAD(iz, z, NGLL) {
            MFEM_FOREACH_THREAD(iy, y, NGLL) {
                MFEM_FOREACH_THREAD(ix, x, NGLL) {
                    const int gll_idx   = gather_map(ix, iy, iz, ei);
                    const int local_idx =
                        ix + iy * NGLL + iz * NGLL * NGLL
                        + ei * NGLL * NGLL * NGLL;

                    // Vp: a pointwise product (its factor is applied at Save).
                    const real_t a_fwd = d_fwd_a[gll_idx];
                    const real_t p_adj = s_adj[iz][iy][ix];
                    d_vp_kernel[local_idx] -= a_fwd * p_adj * dt;
                    if (d_vp_hessian) { d_vp_hessian[local_idx] += a_fwd * a_fwd * dt; }


                    real_t g_xi[2], g_eta[2], g_zeta[2];
                    ReferenceGradient3D(NGLL, SharedFields3D<NGLL, 2>{{s_fwd, s_adj}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, iz, g_xi, g_eta, g_zeta);
                    const real_t dfwd_xi = g_xi[0], dfwd_eta = g_eta[0], dfwd_zeta = g_zeta[0];
                    const real_t dadj_xi = g_xi[1], dadj_eta = g_eta[1], dadj_zeta = g_zeta[1];

                    // Packed invJ: comp 0-8 = invJ row-major, 9 = detJ.
                    const real_t j0 = invJP(0, ix, iy, iz, ei);
                    const real_t j1 = invJP(1, ix, iy, iz, ei);
                    const real_t j2 = invJP(2, ix, iy, iz, ei);
                    const real_t j3 = invJP(3, ix, iy, iz, ei);
                    const real_t j4 = invJP(4, ix, iy, iz, ei);
                    const real_t j5 = invJP(5, ix, iy, iz, ei);
                    const real_t j6 = invJP(6, ix, iy, iz, ei);
                    const real_t j7 = invJP(7, ix, iy, iz, ei);
                    const real_t j8 = invJP(8, ix, iy, iz, ei);

                    // Physical gradients (same transform as forward kernel).
                    const real_t dfwd_dx = dfwd_xi * j0 + dfwd_eta * j3 + dfwd_zeta * j6;
                    const real_t dfwd_dy = dfwd_xi * j1 + dfwd_eta * j4 + dfwd_zeta * j7;
                    const real_t dfwd_dz = dfwd_xi * j2 + dfwd_eta * j5 + dfwd_zeta * j8;
                    const real_t dadj_dx = dadj_xi * j0 + dadj_eta * j3 + dadj_zeta * j6;
                    const real_t dadj_dy = dadj_xi * j1 + dadj_eta * j4 + dadj_zeta * j7;
                    const real_t dadj_dz = dadj_xi * j2 + dadj_eta * j5 + dadj_zeta * j8;

                    const real_t grad_dot =
                        dfwd_dx * dadj_dx + dfwd_dy * dadj_dy + dfwd_dz * dadj_dz;
                    const real_t grad_sq_f =
                        dfwd_dx * dfwd_dx + dfwd_dy * dfwd_dy + dfwd_dz * dfwd_dz;

                    d_rho_kernel[local_idx] -= grad_dot * dt;
                    if (d_rho_hess) { d_rho_hess[local_idx] += grad_sq_f * dt; }

                    if constexpr (Att::value) {
                        // The memory path: the same rho kernel against Xi.
                        real_t x_xi[1], x_eta[1], x_zeta[1];
                        ReferenceGradient3D(NGLL, SharedFields3D<NGLL, 1>{{s_xi}},
                                            SharedBasis<NGLL>{s_dshape}, ix, iy, iz, x_xi, x_eta, x_zeta);
                        const real_t dxi_xi = x_xi[0], dxi_eta = x_eta[0], dxi_zeta = x_zeta[0];
                        const real_t dxi_dx = dxi_xi * j0 + dxi_eta * j3 + dxi_zeta * j6;
                        const real_t dxi_dy = dxi_xi * j1 + dxi_eta * j4 + dxi_zeta * j7;
                        const real_t dxi_dz = dxi_xi * j2 + dxi_eta * j5 + dxi_zeta * j8;
                        const real_t xi_dot =
                            dfwd_dx * dxi_dx + dfwd_dy * dxi_dy + dfwd_dz * dxi_dz;
                        d_rho_kernel[local_idx] -= xi_dot * dt;

                        if (do_q) {
                            // dJ/d(1/Q), with G = -R_old.
                            real_t xir = 0.0;
                            for (int l = 0; l < n_units; l++) {
                                xir += d_rsc[l + n_units * local_idx]
                                     * d_S[gll_idx + n_nodes * l];
                            }
                            d_kqk[local_idx] -= xir * d_rold[gll_idx] / d_vol[gll_idx] * dt;
                        }
                    }
                }
            }
        }
    });
}

// =============================================================================
// Save
// =============================================================================

void IsotropicAcousticSensitivity3D::Save(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector vp_kernel_si = InUnits(vp_kernel_, KernelUnit(2));
    const Vector rho_kernel_si = InUnits(rho_kernel_, KernelUnit(0));
    MPI_Comm comm = fes_->GetComm();

    // K_Vp, and K_ρ at fixed Vp, the variable update_model steps.
    std::vector<Vector> kp;
    material_.ChainToParameters(vp_kernel_si.HostRead(), rho_kernel_si.HostRead(),
                                /*hessian=*/false, kp);
    WriteParameters<3>(dir + "/kernel_", material_.ParameterNames(), kp, source_id, ne_, comm);

    if (!q_out_) return;

    // dJ/d(1/Qkappa): the memory-constraint part plus dU/d(1/Q) moving the
    // stored modulus, a chain rule on K_vp (see the 2D Save).
    MaterialField3D qk_field(ne_, ngll_, ngll_, ngll_);
    const int total = k_qk_.Size();
    const Vector k_qk_si = InUnits(k_qk_, KernelUnit(0) * StiffnessUnit());
    const real_t* h_kqk = k_qk_si.HostRead();
    const real_t* h_cqk = coeff_qk_.HostRead();
    const real_t* h_kvp = kp[0].HostRead();
    real_t* h_qk = qk_field.HostWrite();
    for (int i = 0; i < total; ++i) h_qk[i] = h_kqk[i] + h_cqk[i] * h_kvp[i];
    WriteField(dir + "/kernel_qinv_kappa" + SourceSuffix(source_id) + ".bp", "data", qk_field, comm);
}

void IsotropicAcousticSensitivity3D::SaveHessian(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    if (!hessian_) { return; }
    // Back to SI from a scaled run (simulation.scaling); 1 otherwise.
    const Vector vp_hessian_si = InUnits(vp_hessian_, HessianUnit(2));
    const Vector rho_hessian_si = InUnits(rho_hessian_, HessianUnit(0));

    std::vector<Vector> hp;
    material_.ChainToParameters(vp_hessian_si.HostRead(), rho_hessian_si.HostRead(),
                                /*hessian=*/true, hp);
    WriteParameters<3>(dir + "/hessian_", material_.ParameterNames(), hp, source_id, ne_,
                       fes_->GetComm());
}

// =============================================================================
// NGLL instantiations
// =============================================================================

#define INSTANTIATE_ACOUSTIC_SENS_3D(NGLL) \
    template void IsotropicAcousticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void IsotropicAcousticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ACOUSTIC_SENS_3D)

#undef INSTANTIATE_ACOUSTIC_SENS_3D

}  // namespace SEM
