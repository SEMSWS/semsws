// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticSensitivity2D.cpp
 * @brief Sensitivity kernels for the 2D general-stiffness elastic medium
 *
 * Same gather and gradient phases as IsotropicElasticSensitivity2D; see the
 * header for the contractions.
 */

#include "fwi/AnisotropicElasticSensitivity2D.hpp"
#include "fwi/AnisotropicAttenuationKernel.hpp"
#include "fwi/ElasticMemorySensitivity.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/MaterialField.hpp"
#include <array>
#include <type_traits>
#include <vector>
#include "util/FESOrder.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "common/GpuMacros.hpp"
#include "material/ADIOS2IO.hpp"
#include <mfem.hpp>
#include <iomanip>
#include <sstream>

namespace SEM {

AnisotropicElasticSensitivity2D::AnisotropicElasticSensitivity2D(
    ParFiniteElementSpace& fes, const AnisotropicElasticMaterial& material, bool q_kernel)
    : material_(material), fes_(&fes)
{
    const int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_   = fes.GetParMesh()->GetNE();
    const int total_gll = ngll_ * ngll_ * ne_;

    geom_ = SharedGeometry(fes, own_geom_);
    dofs_ = SharedDofs(fes, own_dofs_);

    for (auto& v : k_) { v.SetSize(total_gll); v.UseDevice(true); v = 0.0; }
    for (auto& v : h_) { v.SetSize(total_gll); v.UseDevice(true); v = 0.0; }
    has_mem_ = material.HasAttenuation() && material.UnrelaxedCorrectionKappa();
    q_out_ = has_mem_ && q_kernel;
    if (has_mem_) {
        n_units_ = material.AttenuationNumUnits();
        for (Vector* v : {&k_lmem_, &k_mmem_}) {
            v->SetSize(total_gll); v->UseDevice(true); *v = 0.0;
        }
    }
    if (q_out_) {
        for (Vector* v : {&k_qk_, &k_qm_}) {
            v->SetSize(total_gll); v->UseDevice(true); *v = 0.0;
        }
        InitElasticQTables<2>(total_gll, n_units_, material.AttenuationF0(),
                              material.Kappa().Data().HostRead(),
                              material.Mu().Data().HostRead(),
                              material.UnrelaxedCorrectionKappa()->Data().HostRead(),
                              material.UnrelaxedCorrectionMu()->Data().HostRead(),
                              material.Qkappa().Data().HostRead(),
                              material.Qmu().Data().HostRead(),
                              coeff_qk_, coeff_qm_, ratio_k_, ratio_m_);
    }
}

void AnisotropicElasticSensitivity2D::Reset() {
    for (auto& v : k_) { v = 0.0; }
    if (has_mem_) { k_lmem_ = 0.0; k_mmem_ = 0.0; }
    if (q_out_) { k_qk_ = 0.0; k_qm_ = 0.0; }
}

void AnisotropicElasticSensitivity2D::ResetHessian() {
    if (!hessian_) { return; }
    for (auto& v : h_) { v = 0.0; }
}

void AnisotropicElasticSensitivity2D::DropHessian() {
    hessian_ = false;
    for (auto& v : h_) { v.Destroy(); }
}

void AnisotropicElasticSensitivity2D::Accumulate(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att)
{
    const int per_field = 3 * ngll_ * ngll_ * ne_;
    if (has_mem_ && att && att->fwd_mem.Size() > per_field) {
        MFEM_VERIFY(att->fwd_mem.Size() % per_field == 0,
                    "AnisotropicElasticSensitivity2D: attenuation state of "
                    << att->fwd_mem.Size() << " does not match 3*ngll^2*ne*(n_units+1)");
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, att,
                          std::true_type{});
    } else {
        SEM_DISPATCH_NGLL(ngll_, AccumulateKernel, fwd_u, fwd_a, adj_u, dt, nullptr,
                          std::false_type{});
    }
}

// With attenuation, the isotropic solid's memory accumulation
// (IsotropicElasticSensitivity2D::AccumulateKernel, VISCO_KERNEL_NOTES.md 3.3
// and Q_KERNEL.md) on the nearest isotropic medium -- the same memory state,
// the same indexing -- from the same element pass, against the adjoint of
// the same step (AttenuationFields).
template <int NGLL, class Att>
void AnisotropicElasticSensitivity2D::AccumulateKernel(
    const Vector& fwd_u, const Vector& fwd_a,
    const Vector& adj_u, real_t dt, const AttenuationFields* att, Att)
{
    constexpr bool ATT = Att::value;
    const int ne = ne_;
    const real_t* d_fwd_u = fwd_u.Read();
    const real_t* d_fwd_a = fwd_a.Read();
    const real_t* d_adj_u = adj_u.Read();

    real_t* k11 = k_[0].ReadWrite();
    real_t* k13 = k_[1].ReadWrite();
    real_t* k15 = k_[2].ReadWrite();
    real_t* k33 = k_[3].ReadWrite();
    real_t* k35 = k_[4].ReadWrite();
    real_t* k55 = k_[5].ReadWrite();
    real_t* krho = k_[6].ReadWrite();
    const bool hess = hessian_;
    real_t* hxx = hess ? h_[0].ReadWrite() : nullptr;
    real_t* hyy = hess ? h_[1].ReadWrite() : nullptr;
    real_t* hg  = hess ? h_[2].ReadWrite() : nullptr;
    real_t* hrho = hess ? h_[3].ReadWrite() : nullptr;

    // The memory state [3, ngll, ngll, ne, n_units] and the step's adjoint.
    const int n_units = ATT ? att->fwd_mem.Size() / (3 * NGLL * NGLL * ne) - 1 : 0;
    const real_t* d_adj_p = ATT ? att->adj_p.Read() : nullptr;
    const bool do_q = ATT && q_out_ && att->adj_mem.Size() == att->fwd_mem.Size()
                      && n_units == n_units_;
    const ElasticMemorySensitivity2D mem_sens{
        ATT ? att->fwd_mem.Read() : nullptr,
        do_q ? att->adj_mem.Read() : nullptr,
        do_q ? ratio_k_.Read() : nullptr,
        do_q ? ratio_m_.Read() : nullptr,
        ATT ? k_lmem_.ReadWrite() : nullptr,
        ATT ? k_mmem_.ReadWrite() : nullptr,
        do_q ? k_qk_.ReadWrite() : nullptr,
        do_q ? k_qm_.ReadWrite() : nullptr,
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

        MFEM_SHARED real_t s_ux[NGLL][NGLL];
        MFEM_SHARED real_t s_uy[NGLL][NGLL];
        MFEM_SHARED real_t s_lx[NGLL][NGLL];
        MFEM_SHARED real_t s_ly[NGLL][NGLL];
        MFEM_SHARED real_t s_px[Att::value ? NGLL : 1][NGLL];
        MFEM_SHARED real_t s_py[Att::value ? NGLL : 1][NGLL];
        MFEM_SHARED real_t s_dshape[NGLL][NGLL];

        if (MFEM_THREAD_ID(y) == 0) {
            MFEM_FOREACH_THREAD(ix, x, NGLL) {
                for (int k = 0; k < NGLL; ++k) s_dshape[ix][k] = dshape(k, ix);
            }
        }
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

        MFEM_FOREACH_THREAD(iy, y, NGLL) {
            MFEM_FOREACH_THREAD(ix, x, NGLL) {
                real_t d_xi[4], d_eta[4];
                ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 4>{{s_ux, s_uy, s_lx, s_ly}},
                                    SharedBasis<NGLL>{s_dshape}, ix, iy, d_xi, d_eta);
                const real_t dux_xi = d_xi[0], dux_eta = d_eta[0];
                const real_t duy_xi = d_xi[1], duy_eta = d_eta[1];
                const real_t dlx_xi = d_xi[2], dlx_eta = d_eta[2];
                const real_t dly_xi = d_xi[3], dly_eta = d_eta[3];
                // Packed slots: 0=dxi/dx, 1=deta/dy, 2=dxi/dy, 3=deta/dx.
                const real_t j0 = invJP(0, ix, iy, ei);
                const real_t j1 = invJP(1, ix, iy, ei);
                const real_t j2 = invJP(2, ix, iy, ei);
                const real_t j3 = invJP(3, ix, iy, ei);

                const real_t exx = dux_xi * j0 + dux_eta * j3;
                const real_t eyy = duy_xi * j2 + duy_eta * j1;
                const real_t g   = (dux_xi * j2 + dux_eta * j1)
                                 + (duy_xi * j0 + duy_eta * j3);
                const real_t lxx = dlx_xi * j0 + dlx_eta * j3;
                const real_t lyy = dly_xi * j2 + dly_eta * j1;
                const real_t lg  = (dlx_xi * j2 + dlx_eta * j1)
                                 + (dly_xi * j0 + dly_eta * j3);

                const int gx = gmap(ix, iy, ei);
                const int gy = gmap(ix, iy, ei) + off_y;
                const real_t ax = d_fwd_a[gx];
                const real_t ay = d_fwd_a[gy];

                const int loc = ix + iy * NGLL + ei * NGLL * NGLL;
                k11[loc] -= exx * lxx * dt;
                k13[loc] -= (exx * lyy + eyy * lxx) * dt;
                k15[loc] -= (g * lxx + exx * lg) * dt;
                k33[loc] -= eyy * lyy * dt;
                k35[loc] -= (g * lyy + eyy * lg) * dt;
                k55[loc] -= g * lg * dt;
                krho[loc] -= (ax * d_adj_u[gx] + ay * d_adj_u[gy]) * dt;

                if (hxx) {
                    hxx[loc] += exx * exx * dt;
                    hyy[loc] += eyy * eyy * dt;
                    hg[loc] += g * g * dt;
                    hrho[loc] += (ax * ax + ay * ay) * dt;
                }

                if constexpr (Att::value) {
                    real_t p_xi[2], p_eta[2];
                    ReferenceGradient2D(NGLL, SharedFields2D<NGLL, 2>{{s_px, s_py}},
                                        SharedBasis<NGLL>{s_dshape}, ix, iy, p_xi, p_eta);
                    const real_t dpx_xi = p_xi[0], dpx_eta = p_eta[0];
                    const real_t dpy_xi = p_xi[1], dpy_eta = p_eta[1];
                    const real_t dpx_dx = dpx_xi * j0 + dpx_eta * j3;
                    const real_t dpx_dy = dpx_xi * j2 + dpx_eta * j1;
                    const real_t dpy_dx = dpy_xi * j0 + dpy_eta * j3;
                    const real_t dpy_dy = dpy_xi * j2 + dpy_eta * j1;
                    mem_sens.Accumulate(loc, dpx_dx, dpx_dy, dpy_dx, dpy_dy, exx,
                                        dux_xi * j2 + dux_eta * j1,
                                        duy_xi * j0 + duy_eta * j3, eyy, dt);
                }
            }
        }
    });
}

void AnisotropicElasticSensitivity2D::SaveAll(
    const std::array<const Vector*, kFields>& all, bool hessian,
    const std::string& dir, int source_id)
{
    const std::string suffix = SourceSuffix(source_id);
    MPI_Comm comm = fes_->GetComm();
    // Back to SI from a scaled run (rho pairs with the acceleration), then to
    // the material's own parameters.
    std::vector<Vector> si(kFields);
    std::vector<const real_t*> kc(6);
    for (int k = 0; k < kFields; k++) {
        const double unit = hessian ? HessianUnit(k < 6 ? 0 : 2) : KernelUnit(k < 6 ? 0 : 2);
        si[k] = InUnits(*all[k], unit);
        if (k < 6) { kc[k] = si[k].HostRead(); }
    }
    if (has_mem_ && !hessian) {
        const int n = si[0].Size();
        const Vector klm = InUnits(k_lmem_, KernelUnit(0));
        const Vector kmm = InUnits(k_mmem_, KernelUnit(0));
        if (q_out_) {
            // From the elastic moduli kernels, before the memory joins them.
            const Vector kqk = InUnits(k_qk_, KernelUnit(0));
            const Vector kqm = InUnits(k_qm_, KernelUnit(0));
            MaterialField qk(ne_, ngll_, ngll_), qm(ne_, ngll_, ngll_);
            aniso_q::QKernels<2>(n, kc, klm.HostRead(), kmm.HostRead(), kqk.HostRead(),
                                 kqm.HostRead(), coeff_qk_.HostRead(), coeff_qm_.HostRead(),
                                 qk.HostWrite(), qm.HostWrite());
            WriteField(dir + "/kernel_qinv_kappa" + suffix + ".bp", "data", qk, comm);
            WriteField(dir + "/kernel_qinv_mu" + suffix + ".bp", "data", qm, comm);
        }
        // The memory term into the moduli kernels.
        std::vector<real_t*> kw(6);
        for (int k = 0; k < 6; k++) { kw[k] = si[k].HostReadWrite(); kc[k] = kw[k]; }
        aniso_q::AddMemory<2>(n, kw, klm.HostRead(), kmm.HostRead());
    }
    std::vector<Vector> kp;
    material_.ChainToParameters(kc, si[6].HostRead(), hessian, kp);
    WriteParameters<2>(dir + (hessian ? "/hessian_" : "/kernel_"), material_.ParameterNames(), kp, source_id, ne_,
                       comm);
}

void AnisotropicElasticSensitivity2D::Save(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    std::array<const Vector*, kFields> all;
    for (int k = 0; k < kFields; k++) { all[k] = &k_[k]; }
    SaveAll(all, false, dir, source_id);
}

void AnisotropicElasticSensitivity2D::SaveHessian(
    const std::string& dir, ParMesh& /*mesh*/, int source_id)
{
    if (!hessian_) { return; }
    // The moduli's from the self-contractions: c11 e_xx^2, c13 e_xx^2 + e_yy^2,
    // c15 g^2 + e_xx^2, c33 e_yy^2, c35 g^2 + e_yy^2, c55 g^2 (the header).
    const int n = h_[0].Size();
    const real_t* xx = h_[0].HostRead();
    const real_t* yy = h_[1].HostRead();
    const real_t* gg = h_[2].HostRead();
    Vector moduli[6];
    for (int k = 0; k < 6; k++) { moduli[k].SetSize(n); }
    real_t* h11 = moduli[0].HostWrite();
    real_t* h13 = moduli[1].HostWrite();
    real_t* h15 = moduli[2].HostWrite();
    real_t* h33 = moduli[3].HostWrite();
    real_t* h35 = moduli[4].HostWrite();
    real_t* h55 = moduli[5].HostWrite();
    for (int i = 0; i < n; i++) {
        h11[i] = xx[i];
        h13[i] = xx[i] + yy[i];
        h15[i] = gg[i] + xx[i];
        h33[i] = yy[i];
        h35[i] = gg[i] + yy[i];
        h55[i] = gg[i];
    }
    // rho's is the accumulator itself, not an alias of it: MFEM's debug device
    // protects the device pages a host read of an alias copied from, and the
    // accumulator's next device write is not told.
    std::array<const Vector*, kFields> all;
    for (int k = 0; k < 6; k++) { all[k] = &moduli[k]; }
    all[6] = &h_[3];
    SaveAll(all, true, dir, source_id);
}

#define INSTANTIATE_ANISO_SENS_2D(NGLL) \
    template void AnisotropicElasticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::false_type); \
    template void AnisotropicElasticSensitivity2D::AccumulateKernel<NGLL>( \
        const Vector&, const Vector&, const Vector&, real_t, \
        const AttenuationFields*, std::true_type);

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ANISO_SENS_2D)

#undef INSTANTIATE_ANISO_SENS_2D

}  // namespace SEM
