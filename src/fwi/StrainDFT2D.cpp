// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file StrainDFT2D.cpp
 * @brief Running DFT of the strain field at every GLL point (2D elastic)
 *
 * See the header for what is accumulated and why. The strain is formed the way
 * IsotropicElasticSensitivity2D forms it (reference derivatives through the
 * packed inverse Jacobian), so a kernel assembled from these transforms and
 * one accumulated in the time domain differ only by the transform itself.
 */

#include "fwi/StrainDFT2D.hpp"
#include "fwi/DFTFile.hpp"
#include "integ/core/SEMElementGradient.hpp"
#include "util/FESOrder.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace SEM {

namespace {

constexpr const char* kQuantityNames[StrainDFT2D::kNumQuantities] = {
    "ekk_eff", "2d11_eff", "2d12_eff", "ekk", "d11", "d12"};

}  // namespace

namespace strain_dft {

// A point's values, as AccumulateDFT keeps them between its loops.
constexpr int kStrain = 0;    // ekk, d11, d12
constexpr int kMemory = 3;    // the memory sums m1, m2, m3
constexpr int kQMemory = 6;   // and weighted by r_l
constexpr int kDisp = 9;      // u_x, u_y
constexpr int kNumValues = 11;

// The strain is formed as IsotropicElasticSensitivity2D forms it, the memory
// sums in the packing its AccumulateKernel reads.
template <class GMap, class InvJ, class DShape>
struct Fields {
    const real_t* du;
    const real_t* dm;
    GMap gmap;
    InvJ invJP;
    DShape dshape;
    const double* rk;         // null without the Q memory
    const double* rm;
    int ngll, off_y, per_field, n_units;
    bool disp;

    SEM_KERNEL_INLINE void operator()(int loc, double* q, int n) const
    {
        const int ix = loc % ngll;
        const int iy = (loc / ngll) % ngll;
        const int ei = loc / (ngll * ngll);
        real_t d_xi[2], d_eta[2];
        ReferenceGradient2D(ngll, GatheredFields2D<2, GMap>{{du, du + off_y}, gmap, ei},
                            ViewBasis<DShape>{dshape}, ix, iy, d_xi, d_eta);
        const real_t dux_xi = d_xi[0], dux_eta = d_eta[0];
        const real_t duy_xi = d_xi[1], duy_eta = d_eta[1];
        const real_t j0 = invJP(0, ix, iy, ei);
        const real_t j1 = invJP(1, ix, iy, ei);
        const real_t j2 = invJP(2, ix, iy, ei);
        const real_t j3 = invJP(3, ix, iy, ei);
        const double dux_dx = dux_xi * j0 + dux_eta * j3;
        const double dux_dy = dux_xi * j2 + dux_eta * j1;
        const double duy_dx = duy_xi * j0 + duy_eta * j3;
        const double duy_dy = duy_xi * j2 + duy_eta * j1;
        const double ekk = dux_dx + duy_dy;
        q[(kStrain + 0) * n] = ekk;
        q[(kStrain + 1) * n] = dux_dx - 0.5 * ekk;
        q[(kStrain + 2) * n] = 0.5 * (dux_dy + duy_dx);

        // M(c, ix, iy, ei, unit) of [3, ngll, ngll, ne, n_units].
        double m1 = 0.0, m2 = 0.0, m3 = 0.0;
        for (int un = 0; un < n_units; ++un) {
            const real_t* m = dm + 3 * loc + per_field * un;
            m1 += m[0];
            m2 += m[1];
            m3 += m[2];
        }
        q[(kMemory + 0) * n] = m1;
        q[(kMemory + 1) * n] = m2;
        q[(kMemory + 2) * n] = m3;
        if (rk) {
            double r0 = 0.0, r1 = 0.0, r2 = 0.0;
            for (int un = 0; un < n_units; ++un) {
                const real_t* m = dm + 3 * loc + per_field * un;
                const double wk = rk[loc * n_units + un];
                const double wm = rm[loc * n_units + un];
                r0 += wk * m[0];
                r1 += wm * m[1];
                r2 += wm * m[2];
            }
            q[(kQMemory + 0) * n] = r0;
            q[(kQMemory + 1) * n] = r1;
            q[(kQMemory + 2) * n] = r2;
        }
        if (disp) {
            const int g = gmap(ix, iy, ei);
            q[(kDisp + 0) * n] = du[g];
            q[(kDisp + 1) * n] = du[g + off_y];
        }
    }
};

// The effective strains' sums at one frequency, (ekk, 2 d11, 2 d12) less the
// memory, whose weights are the strain's (Accumulate passes no offset).
struct EffectiveSums {
    static constexpr int kComponents = 3;
    double c, s, cm, sm;
    double* re;
    double* im;
    size_t block;

    SEM_KERNEL_INLINE void Add(int k, int p, const double* q, int n) const
    {
        const double x = (k == 0 ? 1.0 : 2.0) * q[(kStrain + k) * n];
        const double m = q[(kMemory + k) * n];
        re[p + k * block] += x * c - m * cm;
        im[p + k * block] += x * s - m * sm;
    }
};

struct SumsAt {
    EffectiveSums effective;
    DFTSums<3> plain;
    DFTSums<3> qmem;   // at the memory's time offset, as the memory sums are
    DFTSums<2> disp;

    SEM_KERNEL_INLINE void Add(int p, const double* q, int n) const
    {
        AddPoint(effective, p, q, n);
        AddPoint(plain, p, q, n);
        if (qmem.re) { AddPoint(qmem, p, q, n); }
        if (disp.re) { AddPoint(disp, p, q, n); }
    }
    SEM_KERNEL_INLINE void AddAll(int npts, const double* q) const
    {
        AddPoints(effective, npts, q);
        AddPoints(plain, npts, q);
        if (qmem.re) { AddPoints(qmem, npts, q); }
        if (disp.re) { AddPoints(disp, npts, q); }
    }
};

struct Sums {
    const double* ph;
    double* re; double* im;
    double* qre; double* qim;   // null without the Q memory
    double* dre; double* dim;   // null without the displacement
    int nf, npts;

    SEM_KERNEL_INLINE SumsAt At(int f) const
    {
        const double c = ph[4 * f + 0], s = ph[4 * f + 1];
        const double cm = ph[4 * f + 2], sm = ph[4 * f + 3];
        const size_t o = static_cast<size_t>(f) * npts;
        const size_t block = static_cast<size_t>(nf) * npts;
        return {{c, s, cm, sm, re + o, im + o, block},
                {c, s, re + o + 3 * block, im + o + 3 * block, block, kStrain},
                {cm, sm, qre ? qre + o : nullptr, qim ? qim + o : nullptr, block, kQMemory},
                {c, s, dre ? dre + o : nullptr, dim ? dim + o : nullptr, block, kDisp}};
    }
};

}  // namespace strain_dft

StrainDFT2D::StrainDFT2D(ParFiniteElementSpace& fes, std::vector<double> freqs,
                         int stride)
    : fes_(&fes), freqs_(std::move(freqs)), stride_(stride)
{
    MFEM_VERIFY(fes.GetVDim() == 2,
                "StrainDFT2D: needs the vdim=2 elastic space, got vdim "
                << fes.GetVDim());
    MFEM_VERIFY(stride_ >= 1, "StrainDFT2D: stride must be >= 1");
    MFEM_VERIFY(!freqs_.empty(), "StrainDFT2D: no frequencies");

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

void StrainDFT2D::EnableDisplacement()
{
    displacement_ = true;
    ZeroedOnDevice(disp_re_, static_cast<size_t>(2) * freqs_.size() * npts_);
    ZeroedOnDevice(disp_im_, disp_re_.Size());
}

void StrainDFT2D::EnableQMemory(std::vector<double> rk, std::vector<double> rm,
                                std::vector<double> dck, std::vector<double> dcm)
{
    MFEM_VERIFY(dck.size() == static_cast<size_t>(npts_) && dcm.size() == dck.size()
                && rk.size() == rm.size() && rk.size() % npts_ == 0,
        "StrainDFT2D::EnableQMemory: sizes do not match the " << npts_ << " points");
    qmemory_ = true;
    qmem_units_ = static_cast<int>(rk.size() / npts_);
    rk_.SetSize(static_cast<int>(rk.size()));
    rm_.SetSize(static_cast<int>(rm.size()));
    for (size_t i = 0; i < rk.size(); ++i) {
        rk_[static_cast<int>(i)] = rk[i];
        rm_[static_cast<int>(i)] = rm[i];
    }
    dck_ = std::move(dck);
    dcm_ = std::move(dcm);
    ZeroedOnDevice(qmem_re_, static_cast<size_t>(3) * freqs_.size() * npts_);
    ZeroedOnDevice(qmem_im_, qmem_re_.Size());
}

void StrainDFT2D::Accumulate(int step, double t, double dt, const Vector& u,
                             const Vector& att_state)
{
    if (step % stride_ != 0) return;
    const int ngll = ngll_;
    const int npts = npts_;
    const int nf = static_cast<int>(freqs_.size());

    // Memory sums, when the run has attenuation.
    const int per_field = 3 * npts;
    int n_units = 0;
    if (att_state.Size() > per_field) {
        n_units = att_state.Size() / per_field - 1;
        MFEM_VERIFY(n_units >= 1 &&
                    att_state.Size() == per_field * (n_units + 1),
                    "StrainDFT2D: attenuation state of " << att_state.Size()
                    << " does not match 3*ngll^2*ne*(n_units+1)");
    }
    MFEM_VERIFY(!qmemory_ || qmem_units_ == n_units,
        "StrainDFT2D: q_memory weights for " << qmem_units_
        << " units, the run has " << n_units);

    // The memory held at this callback is the one this step's stress read,
    // so it is transformed at t like the strain: no offset.
    DFTPhases(omega_, stride_ * dt, t, 0.0, phase_);
    auto gmap = dofs_->ViewGatherMap();
    auto invJP = geom_.ViewInvJPacked();
    auto dshape = geom_.ViewDShape();
    const strain_dft::Fields<decltype(gmap), decltype(invJP), decltype(dshape)> fields{
        u.Read(), n_units > 0 ? att_state.Read() : nullptr, gmap, invJP, dshape,
        qmemory_ ? rk_.Read() : nullptr, qmemory_ ? rm_.Read() : nullptr,
        ngll, dofs_->ComponentOffset(), per_field, n_units, displacement_};
    const strain_dft::Sums sums{
        phase_.Read(), re_.ReadWrite(), im_.ReadWrite(),
        qmemory_ ? qmem_re_.ReadWrite() : nullptr,
        qmemory_ ? qmem_im_.ReadWrite() : nullptr,
        displacement_ ? disp_re_.ReadWrite() : nullptr,
        displacement_ ? disp_im_.ReadWrite() : nullptr, nf, npts};
    AccumulateDFT<strain_dft::kNumValues>(npts, nf, fields, sums, host_q_);
    ++n_accumulated_;
}

void StrainDFT2D::Write(const std::string& path, double dt,
                        const IsotropicElasticMaterial* material) const
{
    MPI_Comm comm = fes_->GetComm();
    const int npts = npts_;
    std::vector<double> wdet, xs, ys;
    DFTPointGeometry(*fes_, geom_, ngll_, wdet, xs, ys);

    // Material, when given: the unrelaxed moduli the kernels differentiate and
    // the corrections of its chain rule (IsotropicChainRule.hpp).
    std::vector<std::pair<std::string, std::vector<double>>> mats;
    if (material) {
        auto to_vec = [&](const MaterialField* f, double fill) {
            std::vector<double> v(npts, fill);
            if (f) {
                const real_t* d = f->Data().HostRead();
                for (int i = 0; i < npts; ++i) v[i] = d[i];
            }
            return v;
        };
        mats.emplace_back("lambda_u", to_vec(&material->Lambda(), 0.0));
        mats.emplace_back("mu_u", to_vec(&material->Mu(), 0.0));
        mats.emplace_back("rho", to_vec(&material->Rho(), 0.0));
        mats.emplace_back("c_kappa",
                          to_vec(material->UnrelaxedCorrectionKappa(), 1.0));
        mats.emplace_back("c_mu", to_vec(material->UnrelaxedCorrectionMu(), 1.0));
    }
    if (qmemory_) {
        mats.emplace_back("dc_kappa_dq", dck_);
        mats.emplace_back("dc_mu_dq", dcm_);
    }

    // Back to SI from a scaled run: strains and displacement alike are linear
    // in the state, and the memory corrections in it too.
    // The one copy off the device.
    const std::vector<double> re = HostCopy(re_), im = HostCopy(im_);
    std::vector<double> dre, dim, qre, qim;
    std::vector<DFTBlock> blocks = {{"", kNumQuantities, &re, &im}};
    if (displacement_) {
        dre = HostCopy(disp_re_);
        dim = HostCopy(disp_im_);
        blocks.push_back({"disp", 2, &dre, &dim});
    }
    if (qmemory_) {
        qre = HostCopy(qmem_re_);
        qim = HostCopy(qmem_im_);
        blocks.push_back({"qmem", 3, &qre, &qim});
    }

    DFTFileInfo info;
    info.frequencies = freqs_;
    info.quantities.assign(kQuantityNames, kQuantityNames + kNumQuantities);
    info.dt = dt;
    info.stride = stride_;
    info.ngll = ngll_;
    info.n_accumulated = n_accumulated_;
    info.field_unit = field_unit_;
    WriteDFTFile(path, comm, info, wdet, xs, ys, blocks, mats);
}

}  // namespace SEM
