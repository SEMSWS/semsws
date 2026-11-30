// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PotentialDFT2D.cpp
 * @brief Running DFT of the acoustic potential at every GLL point (2D)
 *
 * See the header. The gradient is formed as StrainDFT2D forms the strain,
 * reference derivatives through the packed inverse Jacobian.
 */

#include "fwi/PotentialDFT2D.hpp"
#include "fwi/DFTFile.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "util/FESOrder.hpp"
#include "material/AcousticMaterialBase.hpp"

#include <cmath>
#include <utility>

namespace SEM {

namespace {

constexpr const char* kQuantityNames[PotentialDFT2D::kNumQuantities] = {
    "phi", "dphi_dx", "dphi_dy", "dv_dx", "dv_dy", "a_int"};

}  // namespace

namespace potential_dft {

template <class GMap, class InvJ, class DShape>
struct Fields {
    const real_t* p;
    const real_t* pv;
    const real_t* a;
    GMap gmap;
    InvJ invJP;
    DShape dshape;
    int ngll;

    SEM_KERNEL_INLINE void operator()(int loc, double* q, int n) const
    {
        const int ix = loc % ngll;
        const int iy = (loc / ngll) % ngll;
        const int ei = loc / (ngll * ngll);
        real_t r_xi[2], r_eta[2];
        ReferenceGradient2D(ngll, GatheredFields2D<2, GMap>{{p, pv}, gmap, ei},
                            ViewBasis<DShape>{dshape}, ix, iy, r_xi, r_eta);
        const real_t d_xi = r_xi[0], d_eta = r_eta[0];
        const real_t v_xi = r_xi[1], v_eta = r_eta[1];
        const real_t j0 = invJP(0, ix, iy, ei), j1 = invJP(1, ix, iy, ei);
        const real_t j2 = invJP(2, ix, iy, ei), j3 = invJP(3, ix, iy, ei);
        const int g = gmap(ix, iy, ei);
        q[0 * n] = p[g];
        q[1 * n] = d_xi * j0 + d_eta * j3;
        q[2 * n] = d_xi * j2 + d_eta * j1;
        q[3 * n] = v_xi * j0 + v_eta * j3;
        q[4 * n] = v_xi * j2 + v_eta * j1;
        q[5 * n] = a[g];
    }
};

struct SumsAt {
    DFTSums<3> phi, rest;   // quantities 0-2 and 3-5

    SEM_KERNEL_INLINE void Add(int p, const double* q, int n) const
    {
        AddPoint(phi, p, q, n);
        AddPoint(rest, p, q, n);
    }
    SEM_KERNEL_INLINE void AddAll(int npts, const double* q) const
    {
        AddPoints(phi, npts, q);
        AddPoints(rest, npts, q);
    }
};

struct Sums {
    const double* ph;
    double* re; double* im;
    int nf, npts;

    SEM_KERNEL_INLINE SumsAt At(int f) const
    {
        const size_t o = static_cast<size_t>(f) * npts;
        const size_t block = static_cast<size_t>(nf) * npts;
        const double c = ph[4 * f + 0], s = ph[4 * f + 1];
        return {{c, s, re + o, im + o, block, 0},
                {c, s, re + o + 3 * block, im + o + 3 * block, block, 3}};
    }
};

}  // namespace potential_dft

PotentialDFT2D::PotentialDFT2D(ParFiniteElementSpace& fes, std::vector<double> freqs,
                               int stride)
    : fes_(&fes), freqs_(std::move(freqs)), stride_(stride)
{
    MFEM_VERIFY(fes.GetVDim() == 1,
                "PotentialDFT2D: needs the scalar acoustic space, got vdim "
                << fes.GetVDim());
    MFEM_VERIFY(stride_ >= 1, "PotentialDFT2D: stride must be >= 1");
    MFEM_VERIFY(!freqs_.empty(), "PotentialDFT2D: no frequencies");

    const int order = SafeFESOrder(fes);
    ngll_ = order + 1;
    ne_ = fes.GetParMesh()->GetNE();
    npts_ = ngll_ * ngll_ * ne_;

    geom_.Compute(fes);
    dofs_ = SharedDofs(fes, own_dofs_);

    const size_t nf = freqs_.size();
    omega_.SetSize(static_cast<int>(nf));
    for (size_t f = 0; f < nf; ++f) { omega_[static_cast<int>(f)] = 2.0 * M_PI * freqs_[f]; }
    phase_.SetSize(static_cast<int>(4 * nf));
    ZeroedOnDevice(re_, static_cast<size_t>(kNumQuantities) * nf * npts_);
    ZeroedOnDevice(im_, re_.Size());
}

void PotentialDFT2D::Accumulate(int step, double t, double dt, const Vector& phi,
                                const Vector& vel, const Vector& a_int)
{
    if (step % stride_ != 0) return;
    const int ngll = ngll_;
    const int npts = npts_;
    const int nf = static_cast<int>(freqs_.size());
    DFTPhases(omega_, stride_ * dt, t, dt, phase_);
    auto gmap = dofs_->ViewGatherMap();
    auto invJP = geom_.ViewInvJPacked();
    auto dshape = geom_.ViewDShape();
    const potential_dft::Fields<decltype(gmap), decltype(invJP), decltype(dshape)> fields{
        phi.Read(), vel.Read(), a_int.Read(), gmap, invJP, dshape, ngll};
    const potential_dft::Sums sums{phase_.Read(), re_.ReadWrite(), im_.ReadWrite(), nf, npts};
    AccumulateDFT<kNumQuantities>(npts, nf, fields, sums, host_q_);
    ++n_accumulated_;
}

void PotentialDFT2D::Write(const std::string& path, double dt,
                           const AcousticMaterialBase2D* material) const
{
    const int npts = npts_;
    std::vector<double> wdet, xs, ys;
    DFTPointGeometry(*fes_, geom_, ngll_, wdet, xs, ys);

    std::vector<std::pair<std::string, std::vector<double>>> mats;
    if (material) {
        const real_t* k = material->Kappa().Data().HostRead();
        const real_t* ir = material->InvRho().Data().HostRead();
        const MaterialField* uc = material->UnrelaxedCorrectionKappa();
        const real_t* c = uc ? uc->Data().HostRead() : nullptr;
        std::vector<double> kap(npts), rho(npts), ck(npts, 1.0);
        for (int i = 0; i < npts; ++i) {
            kap[i] = k[i];
            rho[i] = 1.0 / ir[i];
            if (c) ck[i] = c[i];
        }
        mats.emplace_back("kappa_u", std::move(kap));
        mats.emplace_back("rho", std::move(rho));
        mats.emplace_back("c_kappa", std::move(ck));
    }

    // Each quantity carries its own time derivative's unit: scaled back
    // here, the block written as one in SI.
    std::vector<double> re = HostCopy(re_), im = HostCopy(im_);
    const size_t nf = freqs_.size();
    const double unit[kNumQuantities] = {phi_unit_, phi_unit_, phi_unit_,
                                         phi_unit_ / time_unit_, phi_unit_ / time_unit_,
                                         phi_unit_ / (time_unit_ * time_unit_)};
    for (int iq = 0; iq < kNumQuantities; ++iq) {
        for (size_t k = iq * nf * npts; k < (iq + 1) * nf * npts; ++k) {
            re[k] *= unit[iq];
            im[k] *= unit[iq];
        }
    }
    std::vector<DFTBlock> blocks = {{"", kNumQuantities, &re, &im}};

    DFTFileInfo info;
    info.frequencies = freqs_;
    info.quantities.assign(kQuantityNames, kQuantityNames + kNumQuantities);
    info.dt = dt;
    info.stride = stride_;
    info.ngll = ngll_;
    info.n_accumulated = n_accumulated_;
    info.field_unit = 1.0;
    WriteDFTFile(path, fes_->GetComm(), info, wdet, xs, ys, blocks, mats);
}

}  // namespace SEM
