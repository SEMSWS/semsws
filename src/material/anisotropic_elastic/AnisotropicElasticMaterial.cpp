// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticMaterial.cpp
 * @brief General-stiffness elastic materials, 2D and 3D
 */

#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "config/ConfigError.hpp"
#include "material/MaterialUtils.hpp"
#include "material/anisotropic_elastic/KelvinForm.hpp"
#include "material/anisotropic_elastic/Parameterization.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "config/ConfigTypes.hpp"
#include "material/ADIOS2IO.hpp"
#include "geo/CartesianGrid.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeographicGrid.hpp"
#include "material/GeographicModelCoefficient.hpp"
#include <fstream>
#include <map>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace SEM {

using namespace mfem;

void NearestIsotropic(const real_t* c, int dim, real_t& lambda, real_t& mu) {
    double l, m;
    kelvin::NearestIsotropic(c, dim, l, m);
    mu = static_cast<real_t>(m);
    lambda = static_cast<real_t>(l);
}

namespace aniso_detail {

/// col += (c_kappa - 1) kappa P_vol + 2 (c_mu - 1) mu P_dev, kappa and mu the
/// nearest isotropic medium of col, given as (lam, mu).
template <typename T>
MFEM_HOST_DEVICE void ShiftBy(T* col, int dim, double lam, double mu,
                              double c_kappa, double c_mu) {
    const double kappa = lam + 2.0 * mu / dim;
    const double dk = (c_kappa - 1.0) * kappa, dm = (c_mu - 1.0) * mu;
    double vol[21], dev[21];
    kelvin::IsotropicDirections(dim, vol, dev);
    for (int p = 0; p < AnisotropicModuliCount(dim); p++) {
        col[p] += static_cast<T>(dk * vol[p] + dm * dev[p]);
    }
}

/// col += (c_kappa - 1) kappa(col) P_vol + 2 (c_mu - 1) mu(col) P_dev, in
/// the Voigt moduli of the dimension: the unrelaxed shift of a medium (or,
/// being linear, of a column of dc/dp), kappa and mu its nearest isotropic
/// medium's.
template <typename T>
void AttenuationShift(T* col, int dim, double c_kappa, double c_mu) {
    double lam, mu;
    kelvin::NearestIsotropic(col, dim, lam, mu);
    ShiftBy(col, dim, lam, mu, c_kappa, c_mu);
}

/// The moduli of every point, one pointer per Voigt modulus, as a lambda
/// captures them.
template <int N>
struct ModuliPointers { real_t* c[N]; };

/// The nearest isotropic medium (kappa, mu) and the velocity bounds (lo, hi)
/// with the smallest Kelvin eigenvalue (km) at every point: on the device as
/// a forall, on the host as a loop in which a run of identical moduli reuses
/// the point before.
///
/// With the unrelaxed corrections (ck, cm) the moduli are shifted by them in
/// place, in the same pass: kappa, mu, hi and km are then the unrelaxed
/// medium's, and lo -- which sets the wavelength -- is still the medium's at
/// f0, as km also is where it is the smaller.
template <int Dim>
void PointBounds(int total, bool device, ModuliPointers<AnisotropicModuliCount(Dim)> m,
                 const real_t* r, real_t* kap, real_t* mu, real_t* lo, real_t* hi,
                 real_t* km, const real_t* ck, const real_t* cm) {
    constexpr int nc = AnisotropicModuliCount(Dim);
    auto point = [=] MFEM_HOST_DEVICE (int i) {
        real_t ci[nc];
        for (int k = 0; k < nc; k++) { ci[k] = m.c[k][i]; }
        const double rho = fmax(double(r[i]), 1e-300);
        double lam_iso, mu_iso;
        kelvin::NearestIsotropic(ci, Dim, lam_iso, mu_iso);
        double k[36], vmin, vmax, kmin, vmin_f0 = 0.0, kmin_f0 = 0.0;
        if (ck) {
            kelvin::Matrix(ci, Dim, k);
            double vmax_f0;
            kelvin::VelocityBounds(k, Dim, lam_iso, mu_iso, rho, vmin_f0, vmax_f0,
                                   kmin_f0);
            double col[nc];
            for (int p = 0; p < nc; p++) { col[p] = ci[p]; }
            ShiftBy(col, Dim, lam_iso, mu_iso, ck[i], cm[i]);
            for (int p = 0; p < nc; p++) {
                ci[p] = static_cast<real_t>(col[p]);
                m.c[p][i] = ci[p];
            }
            kelvin::NearestIsotropic(ci, Dim, lam_iso, mu_iso);
        }
        kap[i] = static_cast<real_t>(lam_iso + 2.0 * mu_iso / Dim);
        mu[i] = static_cast<real_t>(mu_iso);
        kelvin::Matrix(ci, Dim, k);
        kelvin::VelocityBounds(k, Dim, lam_iso, mu_iso, rho, vmin, vmax, kmin);
        lo[i] = static_cast<real_t>(ck ? vmin_f0 : vmin);
        hi[i] = static_cast<real_t>(vmax);
        km[i] = static_cast<real_t>(ck ? fmin(kmin, kmin_f0) : kmin);
    };
    if (device) {
        mfem::forall(total, point);
        return;
    }
    // The previous point's moduli as they were read, since a shift rewrites
    // them in place.
    real_t prev_c[nc];
    int prev = -1;
    for (int i = 0; i < total; i++) {
        bool same = prev >= 0 && r[i] == r[prev] &&
                    (!ck || (ck[i] == ck[prev] && cm[i] == cm[prev]));
        for (int k = 0; k < nc && same; k++) { same = m.c[k][i] == prev_c[k]; }
        if (same) {
            for (int k = 0; k < nc; k++) { m.c[k][i] = m.c[k][prev]; }
            kap[i] = kap[prev]; mu[i] = mu[prev];
            lo[i] = lo[prev]; hi[i] = hi[prev]; km[i] = km[prev];
            continue;
        }
        for (int k = 0; k < nc; k++) { prev_c[k] = m.c[k][i]; }
        point(i);
        prev = i;
    }
}

}  // namespace aniso_detail

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::Initialize(bool shift)
{
    int per = 1;
    for (int d = 0; d < Dim; d++) { per *= this->ngll_; }
    const int total = this->ne_ * per;
    const auto& names = AnisotropicModuliNames(Dim);
    for (int k = 0; k < kModuli; k++) {
        SEM_CONFIG_REQUIRE(c_[k].Data().Size() == total,
            "anisotropic material: " << names[k] << " holds "
            << c_[k].Data().Size() << " points, rho " << total);
    }

    // Point by point, on the device when there is one: the nearest isotropic
    // medium, and the velocity bounds from two Jacobi eigen-decompositions,
    // with the unrelaxed shift when asked for. On the host a run of identical
    // moduli reuses the point before -- a constant medium is then one
    // decomposition, not one per point.
    Vector vmin_v(total), vmax_v(total), kmin_v(total);
    const bool device = mfem::Device::IsEnabled();
    aniso_detail::ModuliPointers<kModuli> m;
    for (int k = 0; k < kModuli; k++) {
        m.c[k] = shift ? (device ? c_[k].Data().ReadWrite() : c_[k].Data().HostReadWrite())
                       : const_cast<real_t*>(device ? c_[k].Data().Read()
                                                    : c_[k].Data().HostRead());
    }
    auto read = [device](const std::unique_ptr<Field>& f) -> const real_t* {
        return device ? f->Data().Read() : f->Data().HostRead();
    };
    aniso_detail::PointBounds<Dim>(
        total, device, m, device ? rho_.Data().Read() : rho_.Data().HostRead(),
        device ? kappa_.Write() : kappa_.HostWrite(), device ? mu_.Write() : mu_.HostWrite(),
        device ? vmin_v.Write() : vmin_v.HostWrite(), device ? vmax_v.Write() : vmax_v.HostWrite(),
        device ? kmin_v.Write() : kmin_v.HostWrite(),
        shift ? read(corr_kappa_) : nullptr, shift ? read(corr_mu_) : nullptr);
    if (device) {
        // This pass is all the device needs of the material: the integrator
        // keeps the moduli it reads in a layout of its own, and everything
        // after setup reads the material on the host. Left in place, the
        // copies held 21 + 3 values a point on the device for the whole run
        // in 3D, more than the integrator's own moduli.
        for (int k = 0; k < kModuli; k++) { c_[k].Data().DeleteDevice(); }
        if (shift) {
            corr_kappa_->Data().DeleteDevice();
            corr_mu_->Data().DeleteDevice();
        }
        rho_.Data().DeleteDevice();
        kappa_.Data().DeleteDevice();
        mu_.Data().DeleteDevice();
    }

    // The refusals and the element ranges on the host, where a message can be
    // written: the first point with no density or a stiffness that is not
    // positive definite is named.
    const real_t* rh = rho_.Data().HostRead();
    const real_t* lh = vmin_v.HostRead();
    const real_t* hh = vmax_v.HostRead();
    const real_t* kh = kmin_v.HostRead();
    elem_vmin_.assign(this->ne_, std::numeric_limits<real_t>::max());
    elem_vmax_.assign(this->ne_, 0.0);
    for (int i = 0; i < total; i++) {
        SEM_CONFIG_REQUIRE(rh[i] > 0.0,
                           "anisotropic material: rho = " << rh[i] << " at point " << i);
        if (!(kh[i] > 0.0)) {
            std::ostringstream os;
            for (int k = 0; k < kModuli; k++) {
                os << " " << names[k] << "=" << c_[k].Data().HostRead()[i];
            }
            SEM_CONFIG_REFUSE("anisotropic material: the stiffness at point " << i
                              << " is not positive definite (smallest Kelvin eigenvalue "
                              << kh[i] << ";" << os.str() << ")");
        }
        const int e = i / per;
        elem_vmin_[e] = std::min(elem_vmin_[e], lh[i]);
        elem_vmax_[e] = std::max(elem_vmax_[e], hh[i]);
    }
}

void LocalFrameRotation(const double x[3], double r[9]) {
    const Geo::LocalFrame f = Geo::FrameAt(Geo::Point3{x[0], x[1], x[2]});
    const Geo::Point3 axis[3] = {f.east, f.north, f.up};
    for (int col = 0; col < 3; col++) {
        r[col] = axis[col].x;
        r[3 + col] = axis[col].y;
        r[6 + col] = axis[col].z;
    }
}

namespace {

/// Point i's rotation, from its position.
using Frame = double[3][3];
void PointFrame(const std::vector<real_t>& positions, int i, Frame& r) {
    const real_t* p = positions.data() + 3 * static_cast<size_t>(i);
    const double x[3] = {p[0], p[1], p[2]};
    LocalFrameRotation(x, &r[0][0]);
}

/// The moduli of a parameterized medium, point by point, turned into xyz
/// when the parameters are in a local frame. @a p are the parameters but rho.
template <int Dim>
std::array<MaterialFieldT<Dim>, AnisotropicModuliCount(Dim)> ModuliOf(
    const std::string& param, double ref_deg, const std::vector<MaterialFieldT<Dim>>& p,
    const MaterialFieldT<Dim>& rho, const std::vector<real_t>& positions) {
    constexpr int nc = AnisotropicModuliCount(Dim);
    const int np = static_cast<int>(p.size()) + 1;
    std::array<MaterialFieldT<Dim>, nc> c;
    for (int k = 0; k < nc; k++) {
        c[k] = MaterialFieldT<Dim>(rho.NumElements(), rho.NumGLLx());
    }
    std::vector<const real_t*> src(np);
    for (int j = 0; j < np - 1; j++) { src[j] = p[j].Data().HostRead(); }
    src[np - 1] = rho.Data().HostRead();
    std::vector<real_t*> dst(nc);
    for (int k = 0; k < nc; k++) { dst[k] = c[k].HostWrite(); }
    const int total = rho.Data().Size();
    std::vector<double> pi(np);
    double ci[21];
    for (int i = 0; i < total; i++) {
        for (int j = 0; j < np; j++) { pi[j] = src[j][i]; }
        aniso::ToVoigt(param, Dim, pi.data(), ref_deg, ci);
        if (!positions.empty()) {
            Frame r;
            PointFrame(positions, i, r);
            aniso::detail::Rotate(r, ci);
        }
        for (int k = 0; k < nc; k++) { dst[k][i] = static_cast<real_t>(ci[k]); }
    }
    return c;
}

}  // namespace

template <int Dim>
AnisotropicElasticMaterialT<Dim>::AnisotropicElasticMaterialT(
    const std::string& param, double ref_deg, std::vector<Field> params,
    std::vector<real_t> positions, Attenuation attenuation)
    : ElasticMaterialBaseT<Dim>(params.back().NumElements(), params.back().NumGLLx()),
      rho_(std::move(params.back())),
      positions_(std::move(positions)),
      kappa_(this->ne_, this->ngll_),
      mu_(this->ne_, this->ngll_)
{
    SEM_CONFIG_REQUIRE(positions_.empty() || (Dim == 3 && positions_.size()
                                              == 3 * static_cast<size_t>(rho_.Size())),
                       "anisotropic material: a local frame is 3D and has one position per point");
    SEM_CONFIG_REQUIRE(static_cast<int>(params.size())
                           == static_cast<int>(AnisotropicParameterNames(param, Dim).size()),
                       "anisotropic material: " << param << " takes "
                       << AnisotropicParameterNames(param, Dim).size() << " parameters, got "
                       << params.size());
    params.pop_back();
    param_ = param;
    kind_ = ParseAnisoParam(param);
    np_ = AnisotropicParameterCount(param, Dim);
    ref_deg_ = ref_deg;
    // Voigt moduli are their own parameters -- unless they are local and the
    // solver's are not, or are about to become unrelaxed: what is exported
    // and inverted is the medium at f0, which `params` already holds.
    const bool attenuates = attenuation.qkappa || attenuation.qmu;
    if (param != "voigt" || !positions_.empty() || attenuates) {
        if (param == "voigt" && positions_.empty()) {
            for (int k = 0; k < kModuli; k++) { c_[k] = params[k]; }
        } else {
            c_ = ModuliOf<Dim>(param, ref_deg, params, rho_, positions_);
        }
        params_ = std::move(params);
        // Read on the host only -- the export, the chain rule, a Born run --
        // and kept for the whole run: a device copy left by how they were
        // filled would hold np values a point on the device for nothing.
        for (Field& f : params_) { f.Data().DeleteDevice(); }
    } else {
        for (int k = 0; k < kModuli; k++) { c_[k] = std::move(params[k]); }
    }
    // Montagner & Nataf is linear in its terms: one Jacobian for every point.
    if (param == "azimuthal") {
        const int np = NumParameters();
        std::vector<double> p0(np, 0.0);
        p0.back() = 1.0;
        double c0[21];
        const_jac_.assign(kModuli * np, 0.0);
        aniso::VoigtAndJacobian(param, Dim, p0.data(), ref_deg, c0, const_jac_.data());
    }
    if (!attenuates) {
        Initialize();
        return;
    }

    // An attenuating medium is finished by ApplyAttenuationCorrection, which
    // makes the one pass over the points with the unrelaxed shift in it.
    SEM_CONFIG_REQUIRE(attenuation.qkappa && attenuation.qmu
                           && attenuation.qkappa->Data().Size() == rho_.Data().Size()
                           && attenuation.qmu->Data().Size() == rho_.Data().Size(),
                       "anisotropic material: Q has to be given at every point");
    const real_t* qk = attenuation.qkappa->Data().HostRead();
    const real_t* qm = attenuation.qmu->Data().HostRead();
    for (int i = 0; i < attenuation.qkappa->Data().Size(); i++) {
        SEM_CONFIG_REQUIRE(qk[i] > 0 && qm[i] > 0, "anisotropic material: Q at point " << i
                           << " is qkappa = " << qk[i] << ", qmu = " << qm[i]
                           << "; a quality factor is positive");
    }
    if (rho_.Size() > 0) {
        first_q_[0] = qk[0];
        first_q_[1] = qm[0];
    }
    attenuates_ = true;
    qkappa_ = std::move(attenuation.qkappa);
    qmu_ = std::move(attenuation.qmu);
    // Read on the host only, as the parameters are.
    qkappa_->Data().DeleteDevice();
    qmu_->Data().DeleteDevice();
    f0_ = attenuation.f0;
    n_units_ = attenuation.n_units;
}

template <int Dim>
std::vector<std::string> AnisotropicElasticMaterialT<Dim>::ParameterNames() const {
    return AnisotropicParameterNames(param_, Dim);
}

template <int Dim>
int AnisotropicElasticMaterialT<Dim>::NumParameters() const {
    return np_;
}

template <int Dim>
const typename AnisotropicElasticMaterialT<Dim>::Field&
AnisotropicElasticMaterialT<Dim>::Parameter(int j) const {
    if (j == np_ - 1) { return Rho(); }
    if (kind_ == AnisoParam::Voigt && params_.empty()) { return C(j); }
    SEM_CONFIG_REQUIRE(!params_.empty(), "anisotropic material: the parameters were "
                       "released after setup");
    return params_[j];
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::LocalFrame(int i, double r[9]) const {
    Frame f;
    PointFrame(positions_, i, f);
    std::copy(&f[0][0], &f[0][0] + 9, r);
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::ParameterJacobian(int i, double* jac) const {
    LocalJacobian(i, jac);
    if (positions_.empty()) { return; }
    Frame r;
    PointFrame(positions_, i, r);
    // The rotation is linear in the moduli, so each parameter's column of
    // dc/dp turns as the moduli do.
    const int np = NumParameters();
    double col[21];
    for (int j = 0; j < np; j++) {
        for (int k = 0; k < kModuli; k++) { col[k] = jac[k * np + j]; }
        aniso::detail::Rotate(r, col);
        for (int k = 0; k < kModuli; k++) { jac[k * np + j] = col[k]; }
    }
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::LocalJacobian(int i, double* jac) const {
    const int np = NumParameters();
    if (kind_ == AnisoParam::Voigt) {
        for (int k = 0; k < kModuli * np; k++) { jac[k] = 0.0; }
        for (int k = 0; k < kModuli; k++) { jac[k * np + k] = 1.0; }
    } else if (!const_jac_.empty()) {
        for (int k = 0; k < kModuli * np; k++) { jac[k] = const_jac_[k]; }
    } else {
        double p[22];
        for (int j = 0; j < np; j++) { p[j] = Parameter(j).Data().HostRead()[i]; }
        double c[21];
        aniso::VoigtAndJacobian(kind_, np, Dim, p, ref_deg_, c, jac);
    }
    if (!corr_kappa_) { return; }
    // The unrelaxed shift is linear in the moduli and commutes with a
    // rotation, so each column takes it here, in either frame.
    const double ck = corr_kappa_->Data().HostRead()[i];
    const double cm = corr_mu_->Data().HostRead()[i];
    double col[21];
    for (int j = 0; j < np; j++) {
        for (int k = 0; k < kModuli; k++) { col[k] = jac[k * np + j]; }
        aniso_detail::AttenuationShift(col, Dim, ck, cm);
        for (int k = 0; k < kModuli; k++) { jac[k * np + j] = col[k]; }
    }
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::ApplyAttenuationCorrection() {
    if (!HasAttenuation() || corr_kappa_) { return; }
    const int total = Rho().Size();
    corr_kappa_ = std::make_unique<Field>(this->ne_, this->ngll_);
    corr_mu_ = std::make_unique<Field>(this->ne_, this->ngll_);
    real_t* ck = corr_kappa_->HostWrite();
    real_t* cm = corr_mu_->HostWrite();
    const real_t* qk = qkappa_->Data().HostRead();
    const real_t* qm = qmu_->Data().HostRead();
    // The isotropic solid's fit and correction, point by point
    // (IsotropicElasticMaterial::ApplyAttenuationCorrection).
    const real_t fmin = QFitBandMin(f0_), fmax = QFitBandMax(f0_);
    QFitMemo memo_kappa(n_units_, fmin, fmax, false);
    QFitMemo memo_mu(n_units_, fmin, fmax, false);
    for (int i = 0; i < total; i++) {
        ck[i] = memo_kappa.At(qk[i]).p.unrelaxed_correction;
        cm[i] = memo_mu.At(qm[i]).p.unrelaxed_correction;
    }
    // The moduli unrelaxed, and kappa, mu and the velocity bounds of the
    // unrelaxed medium, as the isotropic solid's stored moduli are -- except
    // the lower bound, which sets the wavelength and is the medium's at f0.
    Initialize(/*shift=*/true);
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::ChainToParameters(
    const std::vector<const real_t*>& kc, const real_t* krho, bool squared,
    std::vector<Vector>& out, bool local_moduli) const {
    const int np = NumParameters();
    const int total = rho_.Size();
    out.assign(np, Vector());
    std::vector<real_t*> o(np);
    for (int j = 0; j < np; j++) {
        out[j].SetSize(total);
        o[j] = out[j].HostWrite();
    }
    std::vector<double> jac(kModuli * np);
    const bool turned = HasLocalFrame() && !local_moduli;
    const bool fixed = (kind_ == AnisoParam::Voigt || !const_jac_.empty()) && !turned && !corr_kappa_;
    auto jacobian = [&](int i) {
        if (turned) { ParameterJacobian(i, jac.data()); } else { LocalJacobian(i, jac.data()); }
    };
    if (fixed) { jacobian(0); }
    for (int i = 0; i < total; i++) {
        if (!fixed) { jacobian(i); }
        for (int j = 0; j < np; j++) {
            double acc = 0.0;
            for (int k = 0; k < kModuli; k++) {
                const double d = jac[k * np + j];
                if (d != 0.0) { acc += (squared ? d * d : d) * kc[k][i]; }
            }
            // rho is a parameter of its own at fixed moduli, and every
            // parameterization has it last.
            if (j == np - 1) { acc += krho[i]; }
            o[j][i] = static_cast<real_t>(acc);
        }
    }
}

namespace {

/// Where the parameters of one element come from: every point's values in
/// AnisotropicParameterNames order. One kind per input format, so that every
/// format -- and every band of a by_attribute_mixed file -- fills the same
/// fields the same way.
class ParameterSource {
public:
    virtual ~ParameterSource() = default;
    /// Point q of element e (the MaterialField layout), at physical position x.
    virtual void At(int e, int q, const double* x, double* out) const = 0;
    /// Whether At reads x; when none does, the positions are not computed.
    virtual bool NeedsPosition() const { return false; }
    /// The same values at every point, if they are; nullptr otherwise.
    virtual const std::vector<double>* Uniform() const { return nullptr; }
};

/// The same values everywhere (format constant, a by_attribute row, a
/// constant band). Optional terms left out are zero.
class ConstantSource : public ParameterSource {
public:
    ConstantSource(const std::vector<std::string>& names, const std::string& param,
                   const std::map<std::string, real_t>& values, const std::string& where) {
        for (const std::string& n : names) {
            auto it = values.find(n);
            SEM_CONFIG_REQUIRE(it != values.end() || AnisotropicParameterOptional(param, n),
                               where << ": the " << param << " parameterization needs " << n);
            v_.push_back(it == values.end() ? 0.0 : static_cast<double>(it->second));
        }
    }
    void At(int, int, const double*, double* out) const override {
        for (size_t j = 0; j < v_.size(); j++) { out[j] = v_[j]; }
    }
    const std::vector<double>* Uniform() const override { return &v_; }
private:
    std::vector<double> v_;
};

/// A `columns x y [z] <parameters>` file on the mesh's coordinates, the
/// isotropic grid's reader and interpolation (format grid, a grid band).
class GridSource : public ParameterSource {
public:
    GridSource(const std::string& path, const std::vector<std::string>& names,
               const std::string& param, int dim, MPI_Comm comm) {
        std::vector<std::string> required;
        for (const std::string& n : names) {
            if (!AnisotropicParameterOptional(param, n)) { required.push_back(n); }
        }
        SEM_CONFIG_REQUIRE(Geo::IsColumnFile(path), path
                           << ": an anisotropic grid is a `columns x y [z] <parameters>` file");
        grid_ = std::make_shared<const Geo::CartesianGrid>(path, names, required,
                                                          ReadOncePerNode(comm));
        grid_->CheckDimension(dim);
        for (const std::string& n : names) { slot_.push_back(grid_->FieldIndex(n)); }
        dim_ = dim;
    }
    bool NeedsPosition() const override { return true; }
    void At(int, int, const double* x, double* out) const override {
        double xyz[3] = {x[0], x[1], dim_ == 3 ? x[2] : 0.0};
        double value[Geo::kCartesianFields];
        const Geo::ColumnTableMiss miss = grid_->ValueAt(xyz, value);
        if (miss.axis >= 0 && !warned_) {
            warned_ = true;
            MFEM_WARNING("Point outside material grid - clamping to boundary. File: "
                         << grid_->Path());
        }
        for (size_t j = 0; j < slot_.size(); j++) {
            out[j] = slot_[j] >= 0 ? value[slot_[j]] : 0.0;
        }
    }
private:
    std::shared_ptr<const Geo::CartesianGrid> grid_;
    std::vector<int> slot_;
    int dim_ = 2;
    mutable bool warned_ = false;
};

/// GLL fields from .bp files (format adios2, an adios2 band): parameter name
/// -> file, rho included; an optional term without a file is zero.
class FieldSource : public ParameterSource {
public:
    FieldSource(const std::map<std::string, std::string>& files,
                const std::vector<std::string>& names, const std::string& param,
                int ne, int per, FieldBPCache& bp, const std::string& where) : per_(per) {
        for (const std::string& n : names) {
            auto it = files.find(n);
            if (it == files.end() || it->second.empty()) {
                SEM_CONFIG_REQUIRE(AnisotropicParameterOptional(param, n),
                                   where << ": the " << param << " parameterization needs "
                                   << n << "_file");
                data_.emplace_back();
                continue;
            }
            // A Q is held as 1/Q, tagged so (Q_PARAMETERISATION.md); the
            // cache returns it as Q.
            const bool q = n == "qkappa" || n == "qmu";
            std::shared_ptr<MaterialField> f = bp.Get(it->second, q ? "qinv" : n);
            SEM_CONFIG_REQUIRE(f->Data().Size() == static_cast<long long>(ne) * per,
                               where << ": " << n << " holds " << f->Data().Size()
                               << " values, this mesh " << ne << " elements of " << per
                               << " points. The .bp file was written for a different mesh "
                                  "or order");
            data_.push_back(std::move(f));
        }
    }
    void At(int e, int q, const double*, double* out) const override {
        for (size_t j = 0; j < data_.size(); j++) {
            out[j] = data_[j] ? data_[j]->Data().HostRead()[e * per_ + q] : 0.0;
        }
    }
private:
    /// Shared with every band that names the same file; null for an
    /// optional parameter left out.
    std::vector<std::shared_ptr<MaterialField>> data_;
    int per_;
};

/// An isotropic medium built by the isotropic loaders -- a 1D Earth model,
/// CRUST1.0 or an isotropic geographic model, with everything those formats
/// do (the mesh's layer record, ellipticity, the crust) -- taken as the
/// isotropic tensor in the run's parameterization (IsotropicParameters).
template <int Dim>
class IsotropicSource : public ParameterSource {
public:
    IsotropicSource(const MaterialConfig& cfg, ParFiniteElementSpace& fes,
                    const IntegrationRule& ir, const std::string& param, int per)
        : param_(param), per_(per), np_(static_cast<int>(
              AnisotropicParameterNames(param, Dim).size())),
          q_(cfg.attenuation.enabled) {
        MaterialConfig iso = cfg;
        iso.material_type = "isotropic_elastic";
        mat_ = IsotropicElasticMaterialT<Dim>::FromConfig(iso, fes, ir);
    }
    void At(int e, int q, const double*, double* out) const override {
        const int i = e * per_ + q;
        // The isotropic builder hands its moduli back unrelaxed when the medium
        // attenuates; this medium takes the user's (at f0) and is shifted once,
        // by its own correction (ApplyAttenuationCorrection), so the factors
        // come off here.
        double lam = mat_->Lambda().Data().HostRead()[i];
        double mu = mat_->Mu().Data().HostRead()[i];
        if (const auto* ck = mat_->UnrelaxedCorrectionKappa()) {
            const double kappa = mat_->Kappa().Data().HostRead()[i]
                                 / ck->Data().HostRead()[i];
            mu /= mat_->UnrelaxedCorrectionMu()->Data().HostRead()[i];
            lam = kappa - 2.0 * mu / Dim;
        }
        aniso::IsotropicParameters(param_, Dim, lam, mu,
                                   mat_->Rho().Data().HostRead()[i], out);
        if (q_) {   // the medium's Q, after its parameters
            out[np_] = mat_->Qkappa().Data().HostRead()[i];
            out[np_ + 1] = mat_->Qmu().Data().HostRead()[i];
        }
    }
private:
    std::string param_;
    int per_;
    int np_;
    bool q_;
    std::unique_ptr<IsotropicElasticMaterialT<Dim>> mat_;
};

/// A geographic model whose columns are the parameters themselves (`columns
/// lon lat depth|radius <parameters>`), in the local frame of each point, read
/// with the isotropic geographic model's frame, interpolation and refusals
/// (GeographicModelCoefficient): the mesh's spheroid taken out, the file's
/// own latitude convention, a point off the map or below the model refused.
class GeographicSource : public ParameterSource {
public:
    GeographicSource(const std::string& path, const std::string& radial_model,
                     bool ellipticity, const std::vector<std::string>& layers,
                     const std::vector<std::string>& names, const std::string& param,
                     bool root, MPI_Comm comm) {
        const RadialModelBundle bundle = MakeGeographicFrame(radial_model, ellipticity,
                                                             layers);
        // The band's physics is the material's, checked at every point;
        // what the requirement still carries is the depth range.
        const Geo::GeographicBandRequirement band =
            MakeGeographicBandRequirement(bundle, 0, /*elastic=*/false,
                                          /*attenuation=*/false);
        Geo::GeographicGridOptions read;
        read.surface_radius = bundle.model->SurfaceRadius();
        read.source = ReadOncePerNode(comm);
        read.fields = names;
        for (const std::string& n : names) {
            if (!AnisotropicParameterOptional(param, n)) { read.required_fields.push_back(n); }
        }
        grid_ = std::make_shared<const Geo::GeographicGrid>(path, read);
        const Geo::WarningLog warnings = grid_->CheckBand(band);
        if (root) { Geo::WriteGeographicGridReport(mfem::out, *grid_, warnings); }
        GeographicModelOptions options;
        options.band = band;
        options.ellipticity = bundle.ellipticity;
        coef_ = std::make_unique<GeographicModelCoefficient>(grid_, RadialField::Density,
                                                             options);
        for (const std::string& n : names) { slot_.push_back(grid_->FieldIndex(n)); }
    }
    bool NeedsPosition() const override { return true; }
    void At(int, int, const double* x, double* out) const override {
        double value[32];
        coef_->ValuesAt(x, value);
        for (size_t j = 0; j < slot_.size(); j++) {
            out[j] = slot_[j] >= 0 ? value[slot_[j]] : 0.0;
        }
    }
private:
    std::shared_ptr<const Geo::GeographicGrid> grid_;
    std::unique_ptr<GeographicModelCoefficient> coef_;
    std::vector<int> slot_;
};

/// Whether a geographic model's columns name this parameterization's terms
/// (an anisotropic model) rather than vp, vs and rho (an isotropic one).
bool NamesParameters(const std::string& path, const std::vector<std::string>& names) {
    std::ifstream in(path);
    SEM_CONFIG_REQUIRE(in, "cannot read the geographic model " << path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string word;
        if (!(iss >> word) || word != "columns") { continue; }
        while (iss >> word) {
            if (word != "rho" && std::find(names.begin(), names.end(), word) != names.end()) {
                return true;
            }
        }
        return false;
    }
    return false;
}

/// The Earth modes a by_attribute_mixed band can take, which come through the
/// isotropic loaders.
bool IsEarthMode(const std::string& mode) {
    return mode == "radial_1d" || mode == "crust1" || mode == "geographic_grid";
}

/// `columns attribute <parameters>` and one row per attribute. A column that
/// is none of @a params is refused, as a grid's is: a mistyped optional one
/// would leave its term at zero. Q columns may be there in a run without it.
std::map<int, std::map<std::string, real_t>> ReadAttributeTable(
    const std::string& path, const std::vector<std::string>& params) {
    std::ifstream in(path);
    SEM_CONFIG_REQUIRE(in, "cannot read the by_attribute file " << path);
    std::vector<std::string> cols;
    std::map<int, std::map<std::string, real_t>> rows;
    std::string line;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos || line[first] == '#') { continue; }
        std::istringstream iss(line);
        if (cols.empty()) {
            std::string word;
            iss >> word;
            SEM_CONFIG_REQUIRE(word == "columns",
                               path << ": an anisotropic by_attribute file begins with "
                                       "`columns attribute <parameters>`");
            while (iss >> word) {
                SEM_CONFIG_REQUIRE(cols.empty() || word == "qkappa" || word == "qmu"
                    || std::find(params.begin(), params.end(), word) != params.end(),
                    path << ": column `" << word << "` is not a parameter of the"
                    " material's parameterization");
                cols.push_back(word);
            }
            SEM_CONFIG_REQUIRE(!cols.empty() && cols[0] == "attribute",
                               path << ": the first column is `attribute`");
            continue;
        }
        std::vector<double> v;
        double x;
        while (iss >> x) { v.push_back(x); }
        SEM_CONFIG_REQUIRE(v.size() == cols.size(),
                           path << ": a row has " << v.size() << " numbers for "
                           << cols.size() << " columns:\n  " << line);
        const int attr = static_cast<int>(v[0]);
        SEM_CONFIG_REQUIRE(!rows.count(attr), path << ": attribute " << attr << " twice");
        for (size_t c = 1; c < cols.size(); c++) {
            rows[attr][cols[c]] = static_cast<real_t>(v[c]);
        }
    }
    SEM_CONFIG_REQUIRE(!rows.empty(), path << ": no rows");
    return rows;
}

}  // namespace

template <int Dim>
std::unique_ptr<AnisotropicElasticMaterialT<Dim>> AnisotropicElasticMaterialT<Dim>::FromConfig(
    const MaterialConfig& config,
    ParFiniteElementSpace& fes,
    const IntegrationRule& ir)
{
    const int ne = fes.GetNE();
    const int ngll = TensorRuleSize(ir, Dim);
    const int per = ir.GetNPoints();

    const std::string param = config.aniso_parameterization;
    const auto params = AnisotropicParameterNames(param, Dim);
    // What every source reads: the parameters, then qkappa and qmu when the
    // solid attenuates -- in each format where the isotropic solid reads them
    // (the attenuation block's constants, a grid's or a table's columns, the
    // 1/Q files under attenuation.files, the isotropic loaders' Q).
    const bool atten = config.attenuation.enabled;
    auto names = params;
    if (atten) { names.push_back("qkappa"); names.push_back("qmu"); }
    auto with_q = [&](std::map<std::string, real_t> values) {
        if (atten && config.attenuation.qkappa > 0) { values["qkappa"] = config.attenuation.qkappa; }
        if (atten && config.attenuation.qmu > 0) { values["qmu"] = config.attenuation.qmu; }
        return values;
    };
    MPI_Comm comm = fes.GetComm();

    // One source per element: the same one everywhere, or one per attribute.
    std::vector<std::unique_ptr<ParameterSource>> owned;
    AttributeTable<ParameterSource> by_attr;
    const ParameterSource* everywhere = nullptr;
    FieldBPCache bp(comm);
    auto adios2_files = [&](const std::map<std::string, std::string>& files,
                            const std::string& rho_file, const std::string& qk_file,
                            const std::string& qm_file) {
        std::map<std::string, std::string> f = files;
        if (!rho_file.empty()) { f["rho"] = rho_file; }
        if (atten) { f["qkappa"] = qk_file; f["qmu"] = qm_file; }
        return f;
    };
    if (config.format == "constant") {
        owned.push_back(std::make_unique<ConstantSource>(names, param, with_q(config.params),
                                                         "material"));
        everywhere = owned.back().get();
    } else if (config.format == "adios2") {
        owned.push_back(std::make_unique<FieldSource>(
            adios2_files(config.adios2_moduli_files, config.adios2_rho_file,
                         config.adios2_qinv_kappa_file, config.adios2_qinv_mu_file), names, param,
            ne, per, bp, "material"));
        everywhere = owned.back().get();
    } else if (config.format == "grid") {
        owned.push_back(std::make_unique<GridSource>(config.material_file, names, param, Dim,
                                                     fes.GetComm()));
        everywhere = owned.back().get();
    } else if (config.format == "geographic_grid"
               && NamesParameters(config.material_file, params)) {
        owned.push_back(std::make_unique<GeographicSource>(
            config.material_file, config.radial_model, config.radial_ellipticity,
            config.layer_of_attribute, names, param, fes.GetParMesh()->GetMyRank() == 0,
            fes.GetComm()));
        everywhere = owned.back().get();
    } else if (config.format == "radial_1d" || config.format == "geographic_grid") {
        // An isotropic Earth: the 1D model (with CRUST1.0 when asked) or an
        // isotropic geographic model, as an isotropic tensor.
        owned.push_back(std::make_unique<IsotropicSource<Dim>>(config, fes, ir, param, per));
        everywhere = owned.back().get();
    } else if (config.format == "by_attribute") {
        for (const auto& [attr, values] : ReadAttributeTable(config.by_attribute_file,
                                                             params)) {
            owned.push_back(std::make_unique<ConstantSource>(
                names, param, values,
                config.by_attribute_file + ", attribute " + std::to_string(attr)));
            by_attr.Set(attr, owned.back().get());
        }
    } else if (config.format == "by_attribute_mixed") {
        // The Earth bands are built together by the isotropic mixed loader,
        // which keeps what it does across them (the shared 1D model, the
        // crust's layer record); every other band stands in for it there as a
        // placeholder it builds and this material does not read.
        const ParameterSource* earth = nullptr;
        bool any_earth = false;
        // A geographic band whose columns are the parameters is read here,
        // not by the isotropic loader.
        auto own_geographic = [&](const AttributeMaterialEntry& entry) {
            return entry.mode == "geographic_grid" && NamesParameters(entry.grid_file, params);
        };
        for (const AttributeMaterialEntry& entry : config.attribute_entries) {
            any_earth = any_earth || (IsEarthMode(entry.mode) && !own_geographic(entry));
        }
        if (any_earth) {
            MaterialConfig iso = config;
            for (AttributeMaterialEntry& entry : iso.attribute_entries) {
                if (IsEarthMode(entry.mode) && !own_geographic(entry)) { continue; }
                entry.mode = "constant";
                entry.params = {{"vp", 2000.0}, {"vs", 1000.0}, {"rho", 2000.0},
                                {"qkappa", 9999.0}, {"qmu", 9999.0}};
            }
            owned.push_back(std::make_unique<IsotropicSource<Dim>>(iso, fes, ir, param, per));
            earth = owned.back().get();
        }
        for (const AttributeMaterialEntry& entry : config.attribute_entries) {
            const std::string where = config.by_attribute_file + ", attribute "
                                      + std::to_string(entry.attribute);
            if (entry.mode == "constant") {
                owned.push_back(std::make_unique<ConstantSource>(names, param, entry.params,
                                                                 where));
            } else if (entry.mode == "grid") {
                owned.push_back(std::make_unique<GridSource>(entry.grid_file, names, param,
                                                             Dim, fes.GetComm()));
            } else if (entry.mode == "adios2") {
                owned.push_back(std::make_unique<FieldSource>(
                    adios2_files(entry.adios2_files, entry.adios2_rho_file,
                             entry.adios2_qinv_kappa_file, entry.adios2_qinv_mu_file), names, param,
                    ne, per, bp, where));
            } else if (own_geographic(entry)) {
                owned.push_back(std::make_unique<GeographicSource>(
                    entry.grid_file, entry.radial_model, entry.radial_ellipticity,
                    config.layer_of_attribute, names, param,
                    fes.GetParMesh()->GetMyRank() == 0, fes.GetComm()));
            } else if (IsEarthMode(entry.mode)) {
                by_attr.Set(entry.attribute, earth);
                continue;
            } else {
                SEM_CONFIG_REFUSE(where << ": mode " << entry.mode << " is not implemented for "
                                  "anisotropic_elastic");
            }
            by_attr.Set(entry.attribute, owned.back().get());
        }
    } else {
        SEM_CONFIG_REFUSE("anisotropic_elastic supports material.format constant, grid, "
                          "by_attribute, by_attribute_mixed, adios2, radial_1d or "
                          "geographic_grid, not " << config.format);
    }

    const int np = static_cast<int>(names.size());   // with qkappa, qmu last
    std::vector<Field> p;
    p.reserve(np);
    for (int j = 0; j < np; j++) { p.emplace_back(ne, ngll); }
    // The pointers only once every field is in place: a reallocating
    // push_back may copy a field rather than move it, and a pointer taken
    // before would write into the discarded copy.
    std::vector<real_t*> dst(np);
    for (int j = 0; j < np; j++) { dst[j] = p[j].HostWrite(); }
    Mesh* mesh = fes.GetMesh();
    // On a globe every parameter is in the local frame of its point -- x =
    // east, y = north, z = up, a box's axes -- and the material turns the
    // moduli into xyz: the vertical is radial, as for the receivers' ZNE.
    std::vector<real_t> points;
    if (Dim == 3 && config.aniso_local_frame) {
        points.resize(3 * static_cast<size_t>(ne) * per);
    }
    // Positions only where something reads them: the frame, or a source
    // that interpolates a grid. Constants, .bp fields and the isotropic
    // loaders' media do not, and transforming every point is most of the
    // setup of a large constant mesh.
    bool positions = !points.empty();
    for (const auto& o : owned) { positions = positions || o->NeedsPosition(); }
    std::vector<double> v(np);
    mfem::Vector x(Dim);
    x = 0.0;
    const std::vector<double>* uniform = everywhere ? everywhere->Uniform() : nullptr;
    if (uniform) {
        for (int j = 0; j < np; j++) { p[j].Data() = (*uniform)[j]; }
    }
    for (int e = 0; e < ne && (!uniform || !points.empty()); e++) {
        const ParameterSource* src = everywhere;
        if (!src) {
            src = by_attr[mesh->GetAttribute(e)];
            SEM_CONFIG_REQUIRE(src, "anisotropic material: no entry for element attribute "
                               << mesh->GetAttribute(e));
        }
        ElementTransformation* Tr = positions ? fes.GetElementTransformation(e) : nullptr;
        for (int q = 0; q < per; q++) {
            if (Tr) {
                const IntegrationPoint& ip = ir.IntPoint(q);
                Tr->SetIntPoint(&ip);
                Tr->Transform(ip, x);
            }
            double xd[3] = {x(0), x(1), Dim == 3 ? x(2) : 0.0};
            if (!uniform) {
                src->At(e, q, xd, v.data());
                for (int j = 0; j < np; j++) { dst[j][e * per + q] = static_cast<real_t>(v[j]); }
            }
            if (!points.empty()) {
                for (int d = 0; d < Dim; d++) {
                    points[3 * (static_cast<size_t>(e) * per + q) + d] = x(d);
                }
            }
        }
    }
    std::unique_ptr<Field> qk, qm;
    if (atten) {
        qm = std::make_unique<Field>(std::move(p.back()));
        p.pop_back();
        qk = std::make_unique<Field>(std::move(p.back()));
        p.pop_back();
    }
    auto material = std::make_unique<AnisotropicElasticMaterialT>(
        param, static_cast<double>(config.aniso_azimuth_reference), std::move(p),
        std::move(points),
        Attenuation{std::move(qk), std::move(qm), config.attenuation.f0,
                    config.attenuation.n_units});
    material->ApplyAttenuationCorrection();
    return material;
}

template <int Dim>
size_t AnisotropicElasticMaterialT<Dim>::MemoryUsage() const {
    size_t mem = rho_.MemoryUsage() + kappa_.MemoryUsage() + mu_.MemoryUsage();
    for (const auto& f : c_) { mem += f.MemoryUsage(); }
    for (const auto& f : params_) { mem += f.MemoryUsage(); }
    for (const auto* f : {&qkappa_, &qmu_, &corr_kappa_, &corr_mu_}) {
        if (*f) { mem += (*f)->MemoryUsage(); }
    }
    return mem + positions_.capacity() * sizeof(real_t);
}

template <int Dim>
void AnisotropicElasticMaterialT<Dim>::ReleaseAfterSetup(MaterialUse use) {
    for (Field& f : c_) { f = Field(); }
    if (use == MaterialUse::Gradient) {
        if (!attenuates_) {
            kappa_ = Field();
            mu_ = Field();
        }
        // dc/dp of a Thomsen medium depends on its parameters; the others'
        // is a constant.
        if (kind_ != AnisoParam::Thomsen) { std::vector<Field>().swap(params_); }
        return;
    }
    for (Field* f : {&rho_, &kappa_, &mu_}) { *f = Field(); }
    std::vector<Field>().swap(params_);
    std::vector<real_t>().swap(positions_);
    for (auto* f : {&qkappa_, &qmu_, &corr_kappa_, &corr_mu_}) { f->reset(); }
}

template <int Dim>
real_t AnisotropicElasticMaterialT<Dim>::GetMaxVelocity() const {
    real_t v = 0.0;
    for (real_t x : elem_vmax_) { v = std::max(v, x); }
    return v;
}

template <int Dim>
real_t AnisotropicElasticMaterialT<Dim>::GetMinVelocity() const {
    real_t v = std::numeric_limits<real_t>::max();
    for (real_t x : elem_vmin_) { v = std::min(v, x); }
    return v;
}

template <int Dim>
real_t AnisotropicElasticMaterialT<Dim>::GetElementMinVelocity(int e) const {
    return elem_vmin_[e];
}

template <int Dim>
real_t AnisotropicElasticMaterialT<Dim>::GetElementMaxVelocity(int e) const {
    return elem_vmax_[e];
}

template <int Dim>
void ExportFields(const AnisotropicElasticMaterialT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink)
{
    const auto names = material.ParameterNames();
    for (int j = 0; j < material.NumParameters(); j++) {
        sink(names[j], names[j], material.Parameter(j));
    }
    if (material.HasAttenuation()) {
        // 1/Q, tagged qinv, as the isotropic export writes it
        // (Q_PARAMETERISATION.md).
        const char* q_names[2] = {"qinv_kappa", "qinv_mu"};
        const typename AnisotropicElasticMaterialT<Dim>::Field* q[2] = {
            &material.Qkappa(), &material.Qmu()};
        for (int j = 0; j < 2; j++) {
            auto f = *q[j];
            real_t* d = f.Data().HostReadWrite();
            for (int i = 0; i < f.Data().Size(); i++) { d[i] = ReciprocalQ(d[i]); }
            sink(q_names[j], "qinv", f);
        }
    }
}

template class AnisotropicElasticMaterialT<2>;
template class AnisotropicElasticMaterialT<3>;
template void ExportFields(const AnisotropicElasticMaterialT<2>&,
                           const ExportSink<MaterialField>&);
template void ExportFields(const AnisotropicElasticMaterialT<3>&,
                           const ExportSink<MaterialField3D>&);

}  // namespace SEM
