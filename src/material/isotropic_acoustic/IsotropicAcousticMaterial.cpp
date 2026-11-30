// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticMaterial.cpp
 * @brief Implementation of the isotropic acoustic material with optional attenuation
 */

#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic/IsotropicInput.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "config/ConfigTypes.hpp"
#include <cmath>
#include <limits>

namespace SEM {

using namespace mfem;

template <int Dim>
IsotropicAcousticMaterialT<Dim>::IsotropicAcousticMaterialT(int ne, int ngll)
    : AcousticMaterialBaseT<Dim>(ne, ngll), kappa_(ne, ngll), inv_rho_(ne, ngll)
{
}

template <int Dim>
std::unique_ptr<IsotropicAcousticMaterialT<Dim>> IsotropicAcousticMaterialT<Dim>::FromConfig(
    const MaterialConfig& config,
    ParFiniteElementSpace& fes,
    const IntegrationRule& ir)
{
    return BuildIsotropicMaterial<IsotropicAcousticMaterialT>(
        LoadIsotropicInput(config, /*elastic=*/false, Dim, fes.GetComm()), fes, ir);
}

template <int Dim>
void IsotropicAcousticMaterialT<Dim>::AllocateAttenuationFields(real_t f0, int n_units)
{
    f0_ = f0;
    n_units_ = n_units;
    qkappa_ = std::make_unique<Field>(this->ne_, this->ngll_);
}

template <int Dim>
size_t IsotropicAcousticMaterialT<Dim>::MemoryUsage() const
{
    size_t mem = kappa_.MemoryUsage() + inv_rho_.MemoryUsage();
    if (qkappa_) mem += qkappa_->MemoryUsage();
    if (unrelaxed_correction_) mem += unrelaxed_correction_->MemoryUsage();
    return mem;
}

template <int Dim>
real_t IsotropicAcousticMaterialT<Dim>::MaxVp(int begin, int end) const
{
    const real_t* kappa = kappa_.Data().HostRead();
    const real_t* inv_rho = inv_rho_.Data().HostRead();
    real_t max_vp = 0.0;
    for (int i = begin; i < end; i++) {
        real_t vp = std::sqrt(kappa[i] * inv_rho[i]);
        if (vp > max_vp) max_vp = vp;
    }
    return max_vp;
}

template <int Dim>
real_t IsotropicAcousticMaterialT<Dim>::MinVp(int begin, int end) const
{
    const real_t* kappa = kappa_.Data().HostRead();
    const real_t* inv_rho = inv_rho_.Data().HostRead();
    // The wavelength is the medium's at f0, not the unrelaxed one the solver
    // integrates with: divide out c = M_u / M where attenuation shifted it.
    const real_t* corr = unrelaxed_correction_ ? unrelaxed_correction_->Data().HostRead() : nullptr;
    real_t min_vp = std::numeric_limits<real_t>::max();
    for (int i = begin; i < end; i++) {
        real_t vp = std::sqrt((corr ? kappa[i] / corr[i] : kappa[i]) * inv_rho[i]);
        if (vp < min_vp) min_vp = vp;
    }
    return min_vp;
}

template <int Dim>
void IsotropicAcousticMaterialT<Dim>::ApplyAttenuationCorrection()
{
    // Nothing without attenuation, or when already corrected
    if (!HasAttenuation() || unrelaxed_correction_) {
        return;
    }

    int total = kappa_.Size();
    real_t* kappa_data = kappa_.Data().HostReadWrite();
    const real_t* qkappa_data = qkappa_->Data().HostRead();

    // Per-GLL correction storage, so sensitivity kernels can recover the
    // user-facing kappa (κ_user = κ_u / c_i) for correct K_Vp chain rule.
    unrelaxed_correction_ = std::make_unique<Field>(this->ne_, this->ngll_);
    real_t* corr_data = unrelaxed_correction_->Data().HostWrite();

    QFitMemo memo_params(n_units_, QFitBandMin(f0_), QFitBandMax(f0_), false);

    // Apply unrelaxed correction to each GLL point
    // kappa_unrelaxed = kappa_relaxed * unrelaxed_correction
    for (int i = 0; i < total; i++) {
        const QFit& params = memo_params.At(qkappa_data[i]).p;
        corr_data[i] = params.unrelaxed_correction;
        kappa_data[i] *= params.unrelaxed_correction;
    }
}

template class IsotropicAcousticMaterialT<2>;
template class IsotropicAcousticMaterialT<3>;

}  // namespace SEM
