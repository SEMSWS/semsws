// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticSensitivity3D.cpp
 * @brief Sensitivity kernels for the 3D general-stiffness elastic medium
 *
 * Same gather and gradient phases as IsotropicElasticSensitivity3D; see the
 * header for the contractions.
 */

#include "fwi/AnisotropicElasticSensitivity3D.hpp"
#include "fwi/AnisotropicAttenuationKernel.hpp"
#include "fwi/ElasticMemorySensitivity.hpp"
#include "common/AnisotropicModuli.hpp"
#include <type_traits>
#include <vector>
#include "material/MaterialField.hpp"
#include "util/FESOrder.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "common/GpuMacros.hpp"
#include "material/ADIOS2IO.hpp"
#include <mfem.hpp>
#include <iomanip>
#include <sstream>

namespace SEM {

AnisotropicElasticSensitivity3D::AnisotropicElasticSensitivity3D(
    ParFiniteElementSpace& fes, const AnisotropicElasticMaterial3D& material, bool q_kernel)
    : material_(material), fes_(&fes)
{
    const int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_   = fes.GetParMesh()->GetNE();
    npts_ = ngll_ * ngll_ * ngll_ * ne_;
    MFEM_VERIFY(static_cast<long long>(npts_) * kFields <= INT_MAX,
        "anisotropic 3D kernels: " << kFields << " fields on " << npts_
        << " points exceed the int32 limit of one vector; use more ranks");

    geom_ = SharedGeometry(fes, own_geom_);
    dofs_ = SharedDofs(fes, own_dofs_);

    if (material.HasLocalFrame()) {
        frame_.SetSize(9 * npts_);
        real_t* r = frame_.HostWrite();
        for (int i = 0; i < npts_; i++) {
            double ri[9];
            material.LocalFrame(i, ri);
            for (int k = 0; k < 9; k++) {
                r[9 * static_cast<size_t>(i) + k] = static_cast<real_t>(ri[k]);
            }
        }
        frame_.UseDevice(true);
    }

    k_.SetSize(kFields * npts_); k_.UseDevice(true); k_ = 0.0;
    h_.SetSize(kHessians * npts_); h_.UseDevice(true); h_ = 0.0;
    // The memory functionals are isotropic, so they apply to the local-frame
    // kernels of a globe unchanged.
    has_mem_ = material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    q_out_ = has_mem_ && q_kernel;
    if (has_mem_) {
        n_units_ = material.AttenuationNumUnits();
        for (Vector* v : {&k_lmem_, &k_mmem_}) {
            v->SetSize(npts_); v->UseDevice(true); *v = 0.0;
        }
    }
    if (q_out_) {
        for (Vector* v : {&k_qk_, &k_qm_}) {
            v->SetSize(npts_); v->UseDevice(true); *v = 0.0;
        }
        InitElasticQTables<3>(npts_, n_units_, material.AttenuationF0(),
                              material.Kappa().Data().HostRead(),
                              material.Mu().Data().HostRead(),
                              material.UnrelaxedCorrectionKappa()->Data().HostRead(),
                              material.UnrelaxedCorrectionMu()->Data().HostRead(),
                              material.Qkappa().Data().HostRead(),
                              material.Qmu().Data().HostRead(),
                              coeff_qk_, coeff_qm_, ratio_k_, ratio_m_);
    }
}

void AnisotropicElasticSensitivity3D::Reset() {
    k_ = 0.0;
    if (has_mem_) { k_lmem_ = 0.0; k_mmem_ = 0.0; }
    if (q_out_) { k_qk_ = 0.0; k_qm_ = 0.0; }
}

void AnisotropicElasticSensitivity3D::ResetHessian() {
    if (hessian_) { h_ = 0.0; }
}

void AnisotropicElasticSensitivity3D::DropHessian() {
    hessian_ = false;
    h_.Destroy();
}

void AnisotropicElasticSensitivity3D::Accumulate(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att)
{
    const int per_field = 6 * ngll_ * ngll_ * ngll_ * ne_;
    if (has_mem_ && att && att->fwd_mem.Size() > per_field) {
        MFEM_VERIFY(att->fwd_mem.Size() % per_field == 0,
                    "AnisotropicElasticSensitivity3D: attenuation state of "
                    << att->fwd_mem.Size() << " does not match 6*ngll^3*ne*(n_units+1)");
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, att,
                             std::true_type{});
    } else {
        SEM_DISPATCH_NGLL_3D(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, nullptr,
                             std::false_type{});
    }
}

// With attenuation, the isotropic solid's memory accumulation
// (IsotropicElasticSensitivity3D::AccumulateKernel) on the nearest isotropic
// medium, from the same element pass, against the adjoint of the
// same step (AttenuationFields). The memory functionals are isotropic, so they take the
// xyz strains even on a globe.
template <int NGLL, class Att>
void AnisotropicElasticSensitivity3D::AccumulateKernel(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att, Att)
{
    constexpr bool ATT = Att::value;
    const int ne = ne_;
    const int npts = npts_;
    const real_t* d_fwd_u = fwd_u.Read();
    const real_t* d_fwd_a = fwd_a.Read();
    const real_t* d_adj_u = adj_u.Read();
    real_t* d_k = k_.ReadWrite();
    real_t* d_h = hessian_ ? h_.ReadWrite() : nullptr;
    const real_t* d_r = frame_.Size() ? frame_.Read() : nullptr;

    // The memory state [6, ngll, ngll, ngll, ne, n_units] and the step's adjoint.
    const int n_units = ATT ? att->fwd_mem.Size() / (6 * npts) - 1 : 0;
    const real_t* d_adj_p = ATT ? att->adj_p.Read() : nullptr;
    const bool do_q = ATT && q_out_ && att->adj_mem.Size() == att->fwd_mem.Size()
                      && n_units == n_units_;
    const ElasticMemorySensitivity3D mem_sens{
        ATT ? att->fwd_mem.Read() : nullptr,
        do_q ? att->adj_mem.Read() : nullptr,
        do_q ? ratio_k_.Read() : nullptr,
        do_q ? ratio_m_.Read() : nullptr,
        ATT ? k_lmem_.ReadWrite() : nullptr,
        ATT ? k_mmem_.ReadWrite() : nullptr,
        do_q ? k_qk_.ReadWrite() : nullptr,
        do_q ? k_qm_.ReadWrite() : nullptr,
        n_units, 6 * npts};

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
                    real_t r_xi[6], r_eta[6], r_zeta[6];
                    ReferenceGradient3D(NGLL,
                                        SharedFields3D<NGLL, 6>{{s_ux, s_uy, s_uz,
                                                                 s_lx, s_ly, s_lz}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, iz,
                                        r_xi, r_eta, r_zeta);
                    real_t g[2][3][3];   // [field][component][reference direction]
                    for (int f = 0; f < 2; f++) {
                        for (int c = 0; c < 3; c++) {
                            g[f][c][0] = r_xi[3 * f + c];
                            g[f][c][1] = r_eta[3 * f + c];
                            g[f][c][2] = r_zeta[3 * f + c];
                        }
                    }
                    // Packed invJ (0-8 row-major, 9 = detJ): d/dx_c =
                    // sum_r d/dxi_r * invJ[r][c].
                    real_t jv[9];
                    for (int q = 0; q < 9; q++) { jv[q] = invJP(q, ix, iy, iz, ei); }
                    // Voigt strains, engineering shear: e[f][0..5] for the
                    // forward (f = 0) and adjoint (f = 1) fields.
                    const int loc = ix + NGLL * (iy + NGLL * (iz + NGLL * ei));
                    real_t e[2][6];
                    real_t dg[2][3][3];   // [field][component][physical direction]
                    for (int f = 0; f < 2; f++) {
                        real_t (&d)[3][3] = dg[f];
                        for (int a = 0; a < 3; a++) {
                            for (int c = 0; c < 3; c++) {
                                d[a][c] = g[f][a][0] * jv[c] + g[f][a][1] * jv[3 + c]
                                        + g[f][a][2] * jv[6 + c];
                            }
                        }
                        if (d_r) {
                            // On a globe, accumulate in the point's local
                            // frame (r^T eps r), not in xyz: rotating xyz
                            // kernels afterwards loses the shear part in
                            // single precision.
                            const real_t* r = d_r + 9 * loc;
                            real_t s[3][3], t[3][3];
                            for (int a = 0; a < 3; a++) {
                                for (int c = 0; c < 3; c++) {
                                    s[a][c] = real_t(0.5) * (d[a][c] + d[c][a]);
                                }
                            }
                            for (int a = 0; a < 3; a++) {
                                for (int j = 0; j < 3; j++) {
                                    t[a][j] = s[a][0] * r[j] + s[a][1] * r[3 + j]
                                            + s[a][2] * r[6 + j];
                                }
                            }
                            for (int i = 0; i < 3; i++) {
                                for (int j = 0; j < 3; j++) {
                                    s[i][j] = r[i] * t[0][j] + r[3 + i] * t[1][j]
                                            + r[6 + i] * t[2][j];
                                }
                            }
                            e[f][0] = s[0][0];
                            e[f][1] = s[1][1];
                            e[f][2] = s[2][2];
                            e[f][3] = s[1][2] + s[2][1];
                            e[f][4] = s[0][2] + s[2][0];
                            e[f][5] = s[0][1] + s[1][0];
                        } else {
                            e[f][0] = d[0][0];
                            e[f][1] = d[1][1];
                            e[f][2] = d[2][2];
                            e[f][3] = d[1][2] + d[2][1];
                            e[f][4] = d[0][2] + d[2][0];
                            e[f][5] = d[0][1] + d[1][0];
                        }
                    }

                    int p = 0;
                    for (int i = 0; i < 6; i++) {
                        for (int j = i; j < 6; j++, p++) {
                            const real_t prod = (i == j)
                                ? e[0][i] * e[1][i]
                                : e[0][i] * e[1][j] + e[0][j] * e[1][i];
                            d_k[loc + npts * p] -= prod * dt;
                        }
                    }
                    if (d_h) {
                        for (int i = 0; i < 6; i++) {
                            d_h[loc + npts * i] += e[0][i] * e[0][i] * dt;
                        }
                    }
                    const int gx = gmap(ix, iy, iz, ei);
                    const int gy = gmap(ix, iy, iz, ei) + off_y;
                    const int gz = gmap(ix, iy, iz, ei) + off_z;
                    const real_t ax = d_fwd_a[gx], ay = d_fwd_a[gy], az = d_fwd_a[gz];
                    d_k[loc + npts * 21] -=
                        (ax * d_adj_u[gx] + ay * d_adj_u[gy] + az * d_adj_u[gz]) * dt;
                    if (d_h) { d_h[loc + npts * 6] += (ax * ax + ay * ay + az * az) * dt; }

                    if constexpr (Att::value) {
                        real_t p_xi[3], p_eta[3], p_zeta[3];
                        ReferenceGradient3D(NGLL, SharedFields3D<NGLL, 3>{{s_px, s_py, s_pz}},
                                            SharedBasis<NGLL>{s_dshape}, ix, iy, iz,
                                            p_xi, p_eta, p_zeta);
                        real_t gp[3][3];   // [component][reference direction]
                        for (int c = 0; c < 3; c++) {
                            gp[c][0] = p_xi[c];
                            gp[c][1] = p_eta[c];
                            gp[c][2] = p_zeta[c];
                        }
                        real_t dp[3][3];
                        for (int a = 0; a < 3; a++) {
                            for (int c = 0; c < 3; c++) {
                                dp[a][c] = gp[a][0] * jv[c] + gp[a][1] * jv[3 + c]
                                         + gp[a][2] * jv[6 + c];
                            }
                        }
                        mem_sens.Accumulate(loc, dp, dg[0], dt);
                    }
                }
            }
        }
    });
}

void AnisotropicElasticSensitivity3D::SaveAll(
    const Vector& all, const std::string& prefix, bool hessian,
    const std::string& dir, int source_id)
{
    const std::string suffix = SourceSuffix(source_id);
    MPI_Comm comm = fes_->GetComm();
    // Back to SI from a scaled run (rho pairs with the acceleration), then to
    // the material's own parameters.
    const real_t* src = all.HostRead();
    std::vector<Vector> si(kFields);
    std::vector<const real_t*> kc(21);
    for (int k = 0; k < kFields; k++) {
        const double unit = hessian ? HessianUnit(k < 21 ? 0 : 2)
                                    : KernelUnit(k < 21 ? 0 : 2);
        si[k].SetSize(npts_);
        real_t* dst = si[k].HostWrite();
        const real_t u = static_cast<real_t>(unit);
        for (int i = 0; i < npts_; i++) { dst[i] = src[i + static_cast<size_t>(npts_) * k] * u; }
        if (k < 21) { kc[k] = si[k].HostRead(); }
    }
    if (has_mem_ && !hessian) {
        const Vector klm = InUnits(k_lmem_, KernelUnit(0));
        const Vector kmm = InUnits(k_mmem_, KernelUnit(0));
        if (q_out_) {
            // From the elastic moduli kernels, before the memory joins them.
            const Vector kqk = InUnits(k_qk_, KernelUnit(0));
            const Vector kqm = InUnits(k_qm_, KernelUnit(0));
            MaterialField3D qk(ne_, ngll_, ngll_, ngll_), qm(ne_, ngll_, ngll_, ngll_);
            aniso_q::QKernels<3>(npts_, kc, klm.HostRead(), kmm.HostRead(), kqk.HostRead(),
                                 kqm.HostRead(), coeff_qk_.HostRead(), coeff_qm_.HostRead(),
                                 qk.HostWrite(), qm.HostWrite());
            WriteField(dir + "/kernel_qinv_kappa" + suffix + ".bp", "data", qk, comm);
            WriteField(dir + "/kernel_qinv_mu" + suffix + ".bp", "data", qm, comm);
        }
        // The memory term into the moduli kernels.
        std::vector<real_t*> kw(21);
        for (int k = 0; k < 21; k++) { kw[k] = si[k].HostReadWrite(); kc[k] = kw[k]; }
        aniso_q::AddMemory<3>(npts_, kw, klm.HostRead(), kmm.HostRead());
    }
    std::vector<Vector> kp;
    // On a globe the moduli kernels were accumulated in the local frame
    // (AccumulateKernel), so they chain through the local Jacobian.
    material_.ChainToParameters(kc, si[21].HostRead(), hessian, kp,
                                /*local_moduli=*/frame_.Size() > 0);
    WriteParameters<3>(dir + "/" + prefix, material_.ParameterNames(), kp, source_id, ne_,
                       comm);
}

void AnisotropicElasticSensitivity3D::Save(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    SaveAll(k_, "kernel_", false, dir, source_id);
}

void AnisotropicElasticSensitivity3D::SaveHessian(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    if (!hessian_) { return; }
    // The 21 moduli's from the six self-contractions, in the kernels' (i, j >= i)
    // order: e_I^2 on the diagonal, e_I^2 + e_J^2 off it (the header).
    const size_t n = static_cast<size_t>(npts_);
    const real_t* hd = h_.HostRead();
    Vector all(kFields * npts_);
    real_t* a = all.HostWrite();
    int p = 0;
    for (int i = 0; i < 6; i++) {
        for (int j = i; j < 6; j++, p++) {
            for (size_t q = 0; q < n; q++) {
                a[q + n * p] = (i == j) ? hd[q + n * i] : hd[q + n * i] + hd[q + n * j];
            }
        }
    }
    for (size_t q = 0; q < n; q++) { a[q + n * 21] = hd[q + n * 6]; }
    SaveAll(all, "hessian_", true, dir, source_id);
}

#define INSTANTIATE_ANISO_SENS_3D(NGLL) \
    template void AnisotropicElasticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void AnisotropicElasticSensitivity3D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ANISO_SENS_3D)

#undef INSTANTIATE_ANISO_SENS_3D

}  // namespace SEM
