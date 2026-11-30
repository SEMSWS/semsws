// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticMaterial.cpp
 * @brief Implementation of the isotropic elastic material with optional attenuation
 */

#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/isotropic/IsotropicInput.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "config/ConfigTypes.hpp"
#include <cmath>
#include <limits>

namespace SEM {

using namespace mfem;

template <int Dim>
IsotropicElasticMaterialT<Dim>::IsotropicElasticMaterialT(int ne, int ngll)
    : ElasticMaterialBaseT<Dim>(ne, ngll),
      kappa_(ne, ngll), lambda_(ne, ngll), mu_(ne, ngll), rho_(ne, ngll)
{
}

template <int Dim>
std::unique_ptr<IsotropicElasticMaterialT<Dim>> IsotropicElasticMaterialT<Dim>::FromConfig(
    const MaterialConfig& config,
    ParFiniteElementSpace& fes,
    const IntegrationRule& ir)
{
    return BuildIsotropicMaterial<IsotropicElasticMaterialT>(
        LoadIsotropicInput(config, /*elastic=*/true, Dim, fes.GetComm()), fes, ir);
}

template <int Dim>
void IsotropicElasticMaterialT<Dim>::AllocateAttenuationFields(real_t f0, int n_units)
{
    f0_ = f0;
    n_units_ = n_units;
    qkappa_ = std::make_unique<Field>(this->ne_, this->ngll_);
    qmu_ = std::make_unique<Field>(this->ne_, this->ngll_);
}

template <int Dim>
size_t IsotropicElasticMaterialT<Dim>::MemoryUsage() const
{
    size_t mem = kappa_.MemoryUsage() + lambda_.MemoryUsage() + mu_.MemoryUsage() + rho_.MemoryUsage();
    if (qkappa_) mem += qkappa_->MemoryUsage();
    if (qmu_) mem += qmu_->MemoryUsage();
    if (unrelaxed_correction_kappa_) mem += unrelaxed_correction_kappa_->MemoryUsage();
    if (unrelaxed_correction_mu_)    mem += unrelaxed_correction_mu_->MemoryUsage();
    return mem;
}

template <int Dim>
real_t IsotropicElasticMaterialT<Dim>::MaxVp(int begin, int end) const
{
    const real_t* lambda = lambda_.Data().HostRead();
    const real_t* mu = mu_.Data().HostRead();
    const real_t* rho = rho_.Data().HostRead();
    real_t max_vp = 0.0;
    for (int i = begin; i < end; i++) {
        real_t modulus = lambda[i] + 2.0 * mu[i];
        real_t vp = std::sqrt(modulus / rho[i]);
        if (vp > max_vp) max_vp = vp;
    }
    return max_vp;
}

template <int Dim>
real_t IsotropicElasticMaterialT<Dim>::MinVs(int begin, int end) const
{
    const real_t* mu = mu_.Data().HostRead();
    const real_t* rho = rho_.Data().HostRead();
    // The wavelength is the medium's at f0, not the unrelaxed one the solver
    // integrates with: divide out c = M_u / M where attenuation shifted it.
    const real_t* corr = unrelaxed_correction_mu_ ? unrelaxed_correction_mu_->Data().HostRead() : nullptr;
    real_t min_vs = std::numeric_limits<real_t>::max();
    for (int i = begin; i < end; i++) {
        real_t vs = std::sqrt((corr ? mu[i] / corr[i] : mu[i]) / rho[i]);
        if (vs < min_vs) min_vs = vs;
    }
    return min_vs;
}

namespace {

/// lambda = kappa - MuInKappa(mu): mu in 2D (plane strain), (2/3) mu in 3D.
template <int Dim>
auto MuInKappa(real_t mu)
{
    if constexpr (Dim == 2) { return mu; }
    else { return (2.0 / 3.0) * mu; }
}

}  // namespace

template <int Dim>
void IsotropicElasticMaterialT<Dim>::ComputeKappaFromLambdaMu()
{
    const real_t* lam = lambda_.Data().HostRead();
    const real_t* m = mu_.Data().HostRead();
    real_t* k = kappa_.Data().HostWrite();
    for (int i = 0; i < lambda_.Size(); i++) {
        k[i] = lam[i] + MuInKappa<Dim>(m[i]);
    }
}

template <int Dim>
void IsotropicElasticMaterialT<Dim>::ApplyAttenuationCorrection()
{
    // Nothing without attenuation, or when already corrected
    if (!HasAttenuation() || unrelaxed_correction_kappa_) {
        return;
    }

    int total = kappa_.Size();
    real_t* kappa_data = kappa_.Data().HostReadWrite();
    real_t* mu_data = mu_.Data().HostReadWrite();
    real_t* lambda_data = lambda_.Data().HostReadWrite();
    const real_t* qkappa_data = qkappa_->Data().HostRead();
    const real_t* qmu_data = qmu_->Data().HostRead();

    // Per-GLL correction fields, so sensitivity kernels can recover the
    // user-facing (κ_user, μ_user) via chain rule.
    unrelaxed_correction_kappa_ = std::make_unique<Field>(this->ne_, this->ngll_);
    unrelaxed_correction_mu_ = std::make_unique<Field>(this->ne_, this->ngll_);
    real_t* corr_kappa_data = unrelaxed_correction_kappa_->Data().HostWrite();
    real_t* corr_mu_data    = unrelaxed_correction_mu_->Data().HostWrite();

    real_t fQmin = QFitBandMin(f0_);
    real_t fQmax = QFitBandMax(f0_);
    // `false`: coefficients only. The one field read below is
    // unrelaxed_correction, and the Q derivatives cost four extra fits per
    // point -- which the cache hides for a constant Q and cannot hide for a Q
    // read from a grid, where every point is its own key.
    QFitMemo memo_params_kappa(n_units_, fQmin, fQmax, false);
    QFitMemo memo_params_mu(n_units_, fQmin, fQmax, false);

    // Apply unrelaxed correction to each GLL point
    // kappa_unrelaxed = kappa_relaxed * unrelaxed_correction
    // mu_unrelaxed = mu_relaxed * unrelaxed_correction
    for (int i = 0; i < total; i++) {
        const QFit& params_kappa = memo_params_kappa.At(qkappa_data[i]).p;
        const QFit& params_mu = memo_params_mu.At(qmu_data[i]).p;

        corr_kappa_data[i] = params_kappa.unrelaxed_correction;
        corr_mu_data[i]    = params_mu.unrelaxed_correction;
        kappa_data[i] *= params_kappa.unrelaxed_correction;
        mu_data[i]    *= params_mu.unrelaxed_correction;
        // kappa and mu scale by different factors, so lambda has to be
        // re-formed rather than scaled. Leaving it at its user value would
        // make the three stored moduli mutually inconsistent -- and lambda is
        // what the sensitivity kernels differentiate.
        lambda_data[i] = kappa_data[i] - MuInKappa<Dim>(mu_data[i]);
    }
}

template class IsotropicElasticMaterialT<2>;
template class IsotropicElasticMaterialT<3>;

}  // namespace SEM
