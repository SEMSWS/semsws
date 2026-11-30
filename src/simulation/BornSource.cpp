// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BornSource.cpp
 * @brief See BornSource.hpp.
 */

#include "simulation/BornSource.hpp"

#include "integ/StiffnessIntegratorFactory.hpp"
#include "integ/SEMIsotropicAcousticIntegrator.hpp"
#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicAcousticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicElasticIntegrator.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "integ/mass/DiagonalMass.hpp"
#include "material/ADIOS2IO.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/MaterialBase.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/KelvinForm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace SEM {

using namespace mfem;

namespace {

/// A perturbation field as a flat array over this run's elements, read out of
/// the (parent) mesh it was written on. Absent: zeros.
Vector ReadPerturbation(const std::string& path, const char* name, int ne, int per,
                        const Array<int>* parent, int ne_parent, MPI_Comm comm) {
    Vector out(ne * per);
    out = 0.0;
    if (path.empty()) { return out; }
    const int ne_file = parent ? ne_parent : ne;
    // LoadFieldBP whatever the dimension, as the tools do: it takes the
    // per-rank element count and the flat buffer from the file.
    const MaterialField f = LoadFieldBP(path, "data", comm);
    const Vector& data = f.Data();
    const int file_ne = f.NumElements();
    MFEM_VERIFY(file_ne == ne_file && data.Size() == ne_file * per,
        "born." << name << ": the field has " << file_ne << " elements of "
        << (file_ne ? data.Size() / file_ne : 0) << " points on this rank, the "
        << (parent ? "parent " : "") << "mesh " << ne_file << " of " << per
        << "; write it on the run's own mesh and partition");
    const real_t* d = data.HostRead();
    real_t* o = out.HostWrite();
    for (int e = 0; e < ne; ++e) {
        const int pe = parent ? (*parent)[e] : e;
        for (int q = 0; q < per; ++q) { o[e * per + q] = d[pe * per + q]; }
    }
    return out;
}

bool AnyNonZero(const Vector& v) {
    const real_t* d = v.HostRead();
    return std::any_of(d, d + v.Size(), [](real_t x) { return x != real_t(0); });
}

/// Scale an attenuating integrator's strain coefficients by r, point by point
/// and unit by unit: `stride` coefficients per (point, unit), the strain
/// coefficients at `first`.. (elastic: kappa's then mu's, two of them; acoustic
/// one; the per-mechanism decay factors are held apart and not scaled),
/// r[k][i*n_units + l] for the k-th of them.
void ScaleStrainCoefficients(Vector& coeffs, int stride, int first, int n_points,
                             int n_units, const std::vector<std::vector<real_t>>& r) {
    real_t* c = coeffs.HostReadWrite();
    for (int l = 0; l < n_units; ++l) {
        for (int i = 0; i < n_points; ++i) {
            const size_t base = static_cast<size_t>(stride)
                                * (i + static_cast<size_t>(n_points) * l);
            for (size_t k = 0; k < r.size(); ++k) {
                c[base + first + k] *= r[k][static_cast<size_t>(i) * n_units + l];
            }
        }
    }
}

}  // namespace

template <int Dim>
BornSource<Dim>::BornSource(const MaterialBase& mat, ParFiniteElementSpace& fes,
                            const BornPerturbation& p, MPI_Comm comm,
                            real_t dt, const Array<int>* parent_elems, int ne_parent,
                            real_t stiffness_factor, real_t mass_factor) {
    const MaterialType type = mat.GetType();
    MFEM_VERIFY(type == MaterialType::IsotropicElastic
                || type == MaterialType::IsotropicAcoustic
                || type == MaterialType::AnisotropicElastic,
        "born: an isotropic elastic or acoustic medium, or an anisotropic one, "
        "is linearised, not this one");
    const bool elastic = (type == MaterialType::IsotropicElastic);
    const bool aniso = (type == MaterialType::AnisotropicElastic);
    MFEM_VERIFY(elastic || p.dvs.empty(),
        "born.dvs: an acoustic medium has no shear velocity to perturb");
    bool any_dc = false;
    for (const auto& d : p.dc) { any_dc = any_dc || !d.empty(); }
    MFEM_VERIFY(!any_dc || aniso,
        "born.d<cij> perturb an anisotropic medium's moduli; this one "
        "takes dvp, dvs, drho");
    MFEM_VERIFY(!aniso || (p.dvp.empty() && p.dvs.empty()),
        "born: an anisotropic medium is perturbed in its moduli (d<cij>) "
        "and drho, not dvp/dvs");

    const int ne = fes.GetMesh()->GetNE();
    // From the collection, not an element: a rank can hold none of a
    // coupled run's solid.
    const int ngll = fes.FEColl()->GetOrder() + 1;
    int per = ngll;
    for (int d = 1; d < Dim; ++d) { per *= ngll; }
    const Vector dvp = ReadPerturbation(p.dvp, "dvp", ne, per, parent_elems,
                                            ne_parent, comm);
    const Vector dvs = ReadPerturbation(p.dvs, "dvs", ne, per, parent_elems,
                                            ne_parent, comm);
    const Vector drho = ReadPerturbation(p.drho, "drho", ne, per, parent_elems,
                                             ne_parent, comm);
    const Vector dqk = ReadPerturbation(p.dqinv_kappa, "dqinv_kappa", ne, per,
                                        parent_elems, ne_parent, comm);
    const Vector dqm = ReadPerturbation(p.dqinv_mu, "dqinv_mu", ne, per,
                                        parent_elems, ne_parent, comm);
    const bool has_q = !p.dqinv_kappa.empty() || !p.dqinv_mu.empty();
    MFEM_VERIFY(!has_q || mat.HasAttenuation(),
        "born.dqinv_kappa / dqinv_mu: the medium has no attenuation to perturb");
    MFEM_VERIFY(elastic || aniso || p.dqinv_mu.empty(),
        "born.dqinv_mu: an acoustic medium has no shear attenuation");
    const real_t* pqk = dqk.HostRead();
    const real_t* pqm = dqm.HostRead();
    const real_t* pvp = dvp.HostRead();
    const real_t* pvs = dvs.HostRead();
    const real_t* prho = drho.HostRead();
    const int n = ne * per;
    Vector dmass(n);
    real_t* om = dmass.HostWrite();

    if (aniso) {
        // Linear in the moduli: dK is the same integrator on dC, and dM is
        // drho on each component.
        using AnisoMat = AnisotropicElasticMaterialT<Dim>;
        const auto& m = static_cast<const AnisoMat&>(mat);
        MFEM_VERIFY(m.Rho().Data().Size() == n,
            "born: the material holds " << m.Rho().Data().Size()
            << " points, the space " << n);
        // The perturbation is in the medium's own parameters; dC = (dc/dp) dp
        // point by point (rho, last, enters dC too for a parameterization
        // that holds velocities, and dM always).
        const auto names = m.ParameterNames();
        const int np = static_cast<int>(names.size());
        constexpr int nc = AnisotropicModuliCount(Dim);
        std::vector<Vector> dp(np);
        std::vector<const real_t*> pdp(np);
        for (int j = 0; j < np; j++) {
            if (names[j] == "rho") {
                dp[j] = drho;
            } else {
                const std::string label = "d" + names[j];
                dp[j] = ReadPerturbation(p.dc[j], label.c_str(), ne, per,
                                         parent_elems, ne_parent, comm);
            }
            pdp[j] = dp[j].HostRead();
        }
        std::array<Vector, nc> dc;
        std::vector<real_t*> odc(nc);
        for (int k = 0; k < nc; k++) {
            dc[k].SetSize(n);
            odc[k] = dc[k].HostWrite();
        }
        std::vector<double> jac(static_cast<size_t>(nc) * np);
        for (int i = 0; i < n; ++i) {
            m.ParameterJacobian(i, jac.data());
            for (int k = 0; k < nc; k++) {
                double acc = 0.0;
                for (int j = 0; j < np; j++) { acc += jac[k * np + j] * pdp[j][i]; }
                odc[k][i] = static_cast<real_t>(acc);
            }
        }
        if (has_q) {
            // 1/Q moves the unrelaxed shift, C_U = C + (c_kappa - 1) kappa
            // P_vol + 2 (c_mu - 1) mu P_dev with kappa, mu the user's (the
            // relaxing kappa_U, mu_U of dC_U follow from it), and the memory's
            // r_l. The memory term, -kappa_U sum m_vol I - 2 mu_U sum m_dev,
            // is the isotropic solid's: q' on its moduli, r_l on its strain
            // coefficients, and no lossless part (dq_mem_ has dC = 0).
            const int nu = m.AttenuationNumUnits();
            const real_t f0 = m.AttenuationF0();
            QFitMemo fk(nu, QFitBandMin(f0), QFitBandMax(f0)), fm(nu, QFitBandMin(f0), QFitBandMax(f0));
            const real_t* Qk = m.Qkappa().Data().HostRead();
            const real_t* Qm = m.Qmu().Data().HostRead();
            const real_t* kap = m.Kappa().Data().HostRead();
            const real_t* mu = m.Mu().Data().HostRead();
            const real_t* ck = m.UnrelaxedCorrectionKappa()->Data().HostRead();
            const real_t* cm = m.UnrelaxedCorrectionMu()->Data().HostRead();
            double vol[nc], dev[nc];
            kelvin::IsotropicDirections(Dim, vol, dev);
            std::vector<std::vector<real_t>> r(2, std::vector<real_t>(
                static_cast<size_t>(n) * nu));
            Vector qkap(n), qmu(n);
            real_t* wk = qkap.HostWrite();
            real_t* wm = qmu.HostWrite();
            for (int i = 0; i < n; ++i) {
                const QFitMemo& a = fk.At(Qk[i]);
                const QFitMemo& b = fm.At(Qm[i]);
                const double sk = kap[i] / ck[i] * a.p.d_unrelaxed_correction_d_qinv * pqk[i];
                const double sm = mu[i] / cm[i] * b.p.d_unrelaxed_correction_d_qinv * pqm[i];
                for (int k = 0; k < nc; k++) {
                    odc[k][i] = static_cast<real_t>(odc[k][i] + sk * vol[k] + sm * dev[k]);
                }
                for (int l = 0; l < nu; ++l) {
                    r[0][static_cast<size_t>(i) * nu + l] = a.dnorm[l] / a.norm[l];
                    r[1][static_cast<size_t>(i) * nu + l] = b.dnorm[l] / b.norm[l];
                }
                wk[i] = kap[i] * pqk[i];
                wm[i] = mu[i] * pqm[i];
            }
            // That term is the isotropic solid's, so the isotropic solid's
            // integrators carry it, as for an isotropic medium below: the
            // attenuating one on (kappa_U q', mu_U q') less its lossless part.
            // An anisotropic integrator on dC = 0 would hold and read 21 zero
            // moduli a point to the same end.
            const real_t shear = real_t(2) / Dim;
            Vector plam(n), pmu(n);
            real_t* xl = plam.HostWrite();
            real_t* xm = pmu.HostWrite();
            for (int i = 0; i < n; ++i) {
                wk[i] *= stiffness_factor;
                wm[i] *= stiffness_factor;
                xm[i] = -wm[i];
                xl[i] = -(wk[i] - shear * wm[i]);
            }
            auto v = std::make_unique<SEMVisco_IsotropicElasticIntegrator<Dim>>(qkap, qmu);
            v->AssemblePA(fes);
            v->GetAttenuation().EnableAttenuation(m.NumElements(), m.NumGLLx(),
                                                  m.Qkappa().Data(), m.Qmu().Data(), f0, nu, dt);
            ScaleStrainCoefficients(v->GetAttenuation().GetMemory()->coeffs_packed,
                                    2, 0, n, nu, r);
            dq_mem_ = std::move(v);
            auto plain = std::make_unique<SEMIsotropicElasticIntegrator<Dim>>(plam, pmu);
            plain->AssemblePA(fes);
            dq_plain_ = std::move(plain);
        }
        StiffnessModuli mod;
        for (int k = 0; k < nc; k++) { mod.voigt[k] = &dc[k]; }
        for (int i = 0; i < n; ++i) { om[i] = prho[i] * mass_factor; }
        if (std::any_of(dc.begin(), dc.end(), AnyNonZero)) {
            dk_ = CreateElasticStiffnessIntegrator<Dim>(m, fes, dt, stiffness_factor, &mod);
        }
    } else if (elastic) {
        const auto& m = static_cast<const IsotropicElasticMaterialT<Dim>&>(mat);
        const real_t* lm  = m.Lambda().Data().HostRead();
        const real_t* mu  = m.Mu().Data().HostRead();
        const real_t* rho = m.Rho().Data().HostRead();
        MFEM_VERIFY(m.Rho().Data().Size() == n,
            "born: the material holds " << m.Rho().Data().Size()
            << " points, the space " << n);
        Vector dlam(n), dmu(n), dkap;
        real_t* ol = dlam.HostWrite();
        real_t* ou = dmu.HostWrite();
        StiffnessModuli mod;
        mod.lambda = &dlam;
        mod.mu = &dmu;
        if (!mat.HasAttenuation()) {
            for (int i = 0; i < n; ++i) {
                const real_t vp2 = (lm[i] + 2 * mu[i]) / rho[i];
                const real_t vs2 = mu[i] / rho[i];
                const real_t d_mu = 2 * rho[i] * std::sqrt(vs2) * pvs[i] + vs2 * prho[i];
                ou[i] = d_mu;
                ol[i] = 2 * rho[i] * std::sqrt(vp2) * pvp[i] + vp2 * prho[i] - 2 * d_mu;
                om[i] = prho[i] * mass_factor;
            }
        } else {
            // The stored moduli are unrelaxed, kappa_u = c_kappa kappa and
            // mu_u = c_mu mu, the factors fixed by Q; vp and vs are the
            // user's, at f0. So the perturbation is taken on the user's
            // moduli and carried by the same factors:
            //   dkappa_u = c_kappa (dlambda + (2/Dim) dmu),  dmu_u = c_mu dmu.
            // The kernel reads kappa and mu; dlam goes along unread.
            const real_t* kap = m.Kappa().Data().HostRead();
            const real_t* ck = m.UnrelaxedCorrectionKappa()->Data().HostRead();
            const real_t* cm = m.UnrelaxedCorrectionMu()->Data().HostRead();
            const real_t shear = real_t(2) / Dim;  // kappa = lambda + (2/Dim) mu
            dkap.SetSize(n);
            real_t* ok = dkap.HostWrite();
            for (int i = 0; i < n; ++i) {
                const real_t mu_r = mu[i] / cm[i];
                const real_t kap_r = kap[i] / ck[i];
                const real_t vp2 = (kap_r + (2 - shear) * mu_r) / rho[i];
                const real_t vs2 = mu_r / rho[i];
                const real_t d_mu = 2 * rho[i] * std::sqrt(vs2) * pvs[i] + vs2 * prho[i];
                const real_t d_lam = 2 * rho[i] * std::sqrt(vp2) * pvp[i] + vp2 * prho[i]
                                     - 2 * d_mu;
                ou[i] = cm[i] * d_mu;
                ok[i] = ck[i] * (d_lam + shear * d_mu);
                ol[i] = d_lam;
                om[i] = prho[i] * mass_factor;
            }
            mod.kappa = &dkap;
            if (has_q) {
                // 1/Q: c' = (dc/dq) q' on the user's moduli into dC_u, and
                // the memory's r_l (QFitMemo, the fit the medium was built
                // with: band 0.1 f0 to 10 f0).
                const int nu = m.AttenuationNumUnits();
                const real_t f0 = m.AttenuationF0();
                QFitMemo fk(nu, QFitBandMin(f0), QFitBandMax(f0)), fm(nu, QFitBandMin(f0), QFitBandMax(f0));
                const real_t* Qk = m.Qkappa().Data().HostRead();
                const real_t* Qm = m.Qmu().Data().HostRead();
                std::vector<std::vector<real_t>> r(2, std::vector<real_t>(
                    static_cast<size_t>(n) * nu));
                Vector qkap(n), qmu(n), qlam(n), pkap(n), pmu(n), plam(n);
                real_t* wk = qkap.HostWrite();
                real_t* wm = qmu.HostWrite();
                real_t* wl = qlam.HostWrite();
                real_t* xk = pkap.HostWrite();
                real_t* xm = pmu.HostWrite();
                real_t* xl = plam.HostWrite();
                for (int i = 0; i < n; ++i) {
                    const QFitMemo& a = fk.At(Qk[i]);
                    const QFitMemo& b = fm.At(Qm[i]);
                    ok[i] += kap[i] / ck[i] * a.p.d_unrelaxed_correction_d_qinv * pqk[i];
                    ou[i] += mu[i] / cm[i] * b.p.d_unrelaxed_correction_d_qinv * pqm[i];
                    for (int l = 0; l < nu; ++l) {
                        r[0][static_cast<size_t>(i) * nu + l] = a.dnorm[l] / a.norm[l];
                        r[1][static_cast<size_t>(i) * nu + l] = b.dnorm[l] / b.norm[l];
                    }
                    wk[i] = kap[i] * pqk[i];           // C_u q'
                    wm[i] = mu[i] * pqm[i];
                    wl[i] = wk[i] - shear * wm[i];
                    xk[i] = -wk[i] * stiffness_factor;  // less its lossless part
                    xm[i] = -wm[i] * stiffness_factor;
                    xl[i] = xk[i] - shear * xm[i];
                }
                StiffnessModuli qmod;
                qmod.lambda = &qlam;
                qmod.kappa = &qkap;
                qmod.mu = &qmu;
                dq_mem_ = CreateElasticStiffnessIntegrator<Dim>(m, fes, dt, stiffness_factor, &qmod);
                auto* v = dynamic_cast<SEMVisco_IsotropicElasticIntegrator<Dim>*>(dq_mem_.get());
                MFEM_VERIFY(v, "born: the attenuating medium built no attenuating integrator");
                ScaleStrainCoefficients(v->GetAttenuation().GetMemory()->coeffs_packed,
                                        2, 0, n, nu, r);
                auto plain = std::make_unique<SEMIsotropicElasticIntegrator<Dim>>(plam, pmu);
                plain->AssemblePA(fes);
                dq_plain_ = std::move(plain);
            }
        }
        // With attenuation kappa and mu are read, without it lambda and mu.
        if (AnyNonZero(dmu) || AnyNonZero(mod.kappa ? dkap : dlam)) {
            dk_ = CreateElasticStiffnessIntegrator<Dim>(m, fes, dt, stiffness_factor, &mod);
        }
    } else {
        const auto& m = static_cast<const AcousticMaterialBaseT<Dim>&>(mat);
        const real_t* kap = m.Kappa().Data().HostRead();
        const real_t* irho = m.InvRho().Data().HostRead();
        MFEM_VERIFY(m.Kappa().Data().Size() == n,
            "born: the material holds " << m.Kappa().Data().Size()
            << " points, the space " << n);
        // With attenuation kappa is stored unrelaxed, kappa_u = c kappa, and
        // vp is the user's: the perturbation is taken on kappa and carried
        // by c. Without, c is 1 and the arithmetic is the same.
        const auto* cf = m.UnrelaxedCorrectionKappa();
        const real_t* c = cf ? cf->Data().HostRead() : nullptr;
        Vector dinv_rho(n), dkap(n);
        real_t* od = dinv_rho.HostWrite();
        real_t* ok = dkap.HostWrite();
        for (int i = 0; i < n; ++i) {
            const real_t rho = real_t(1) / irho[i];
            const real_t ci = c ? c[i] : real_t(1);
            const real_t vp = std::sqrt(kap[i] / ci / rho);
            const real_t dkap_r = 2 * rho * vp * pvp[i] + vp * vp * prho[i];
            od[i] = -prho[i] * irho[i] * irho[i];
            ok[i] = ci * dkap_r;
        }
        relaxes_fluid_ = cf && m.HasAttenuation();
        if (has_q) {
            // 1/Q moves the unrelaxed factor (kappa_u in the mass) and the
            // relaxation's coefficients, c_l' = r_l q' c_l. The memory relaxes
            // the assembled right-hand side, so the perturbed relaxation is a
            // memory of its own, driven by the background's R0 with the
            // coefficients c_l', added after the operator's relaxation
            // (AddUnrelaxed): one more nodal pass and no stiffness.
            const int nu = m.AttenuationNumUnits();
            const real_t f0 = m.AttenuationF0();
            QFitMemo fk(nu, QFitBandMin(f0), QFitBandMax(f0));
            const real_t* Qk = m.Qkappa().Data().HostRead();
            std::vector<std::vector<real_t>> r(1, std::vector<real_t>(
                static_cast<size_t>(n) * nu));
            for (int i = 0; i < n; ++i) {
                const QFitMemo& a = fk.At(Qk[i]);
                const real_t ci = c ? c[i] : real_t(1);
                ok[i] += kap[i] / ci * a.p.d_unrelaxed_correction_d_qinv * pqk[i];
                for (int l = 0; l < nu; ++l) {
                    r[0][static_cast<size_t>(i) * nu + l] =
                        a.dnorm[l] / a.norm[l] * pqk[i];
                }
            }
            StiffnessModuli qmod;
            qmod.inv_rho = &m.InvRho().Data();
            dq_relax_ = CreateAcousticStiffnessIntegrator<Dim>(m, fes, dt, stiffness_factor, &qmod);
            auto* v = dynamic_cast<SEMVisco_IsotropicAcousticIntegrator<Dim>*>(dq_relax_.get());
            MFEM_VERIFY(v, "born: the attenuating medium built no attenuating integrator");
            ScaleStrainCoefficients(v->GetAttenuation().GetMemory()->coeffs_packed,
                                    1, 0, n, nu, r);
            v->PrepareRelaxation();
        }
        for (int i = 0; i < n; ++i) {
            om[i] = -ok[i] / (kap[i] * kap[i]) * mass_factor;
        }
        StiffnessModuli mod;
        mod.inv_rho = &dinv_rho;
        if (AnyNonZero(dinv_rho)) {
            dk_ = CreateAcousticStiffnessIntegrator<Dim>(m, fes, dt, stiffness_factor, &mod);
        }
    }

    // dM is diagonal like M; it is only needed where something perturbs it.
    if (AnyNonZero(dmass)) {
        dm_.SetSize(fes.GetVSize());
        dm_.UseDevice(true);
        dm_ = 0.0;
        dmass.UseDevice(true);
        AddDiagonalMass(fes, dmass, dm_);
    }
}

template <int Dim>
void BornSource<Dim>::AddTo(const ParGridFunction& u0, const Vector& a0,
                            ParGridFunction& rhs) const {
    if (dk_) { dk_->AddMultPA(u0, rhs); }    // the integrators add -dK u0
    if (dq_mem_) { dq_mem_->AddMultPA(u0, rhs); }
    if (dq_plain_) { dq_plain_->AddMultPA(u0, rhs); }
    if (dm_.Size() == 0) { return; }
    const int N = dm_.Size();
    const real_t* dm = dm_.Read();
    const real_t* a = a0.Read();
    real_t* r = rhs.ReadWrite();
    mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) { r[i] -= dm[i] * a[i]; });
}

template <int Dim>
const Vector& BornSource<Dim>::ForceAcceleration(const Vector& bg_state, const Vector& m_inv,
                                                 const Vector& a0, Vector& out) const {
    if (!relaxes_fluid_) { return a0; }
    const int n = a0.Size();
    MFEM_VERIFY(bg_state.Size() >= 2 * n, "born: the background's fluid memory holds no R0");
    out.SetSize(n);
    out.UseDevice(true);
    const real_t* r0 = bg_state.Read() + (bg_state.Size() - n);
    const real_t* mi = m_inv.Read();
    real_t* o = out.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { o[i] = mi[i] * r0[i]; });
    return out;
}

template <int Dim>
void BornSource<Dim>::AddUnrelaxed(const Vector& bg_state, Vector& rhs) const {
    if (!dq_relax_) { return; }
    const int n = rhs.Size();
    relaxed_.SetSize(n);
    relaxed_.UseDevice(true);
    const real_t* r0 = bg_state.Read() + (bg_state.Size() - n);
    {
        real_t* y = relaxed_.Write();
        mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { y[i] = r0[i]; });
    }
    // relaxed_ = R0 - sum_l m_l', m_l' the perturbed memory on R0.
    static_cast<SEMIntegrator*>(dq_relax_.get())->RelaxAssembledRHS(relaxed_);
    const real_t* y = relaxed_.Read();
    real_t* r = rhs.ReadWrite();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { r[i] += y[i] - r0[i]; });
}

template class BornSource<2>;
template class BornSource<3>;

}  // namespace SEM
