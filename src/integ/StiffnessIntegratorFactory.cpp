// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file StiffnessIntegratorFactory.cpp
 * @brief The stiffness integrator factories of StiffnessIntegratorFactory.hpp.
 *
 * Each factory covers one physics, in either dimension. Dispatch inside the
 * factory is only on MaterialType (pure vs. visco is read from
 * HasAttenuation()). The operator layer already carries the physics and
 * dimension in its own type, so it just calls the matching factory.
 */

#include "integ/StiffnessIntegratorFactory.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/KelvinForm.hpp"
#include "integ/SEMAnisotropicElasticIntegrator.hpp"
#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicElasticIntegrator.hpp"
#include "integ/SEMIsotropicAcousticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicAcousticIntegrator.hpp"
#include "util/Profiler.hpp"
#include <climits>

namespace SEM {

using mfem::Vector;

namespace {

/// The modulus an integrator is built on: the override's when one is given (a
/// Born run's dK), else the material's own. The integrators scale and store it
/// themselves, so nothing between the material and the kernel holds a copy.
const Vector& Pick(const StiffnessModuli* moduli, const Vector* StiffnessModuli::*field,
                   const Vector& own, int total) {
    if (!moduli) { return own; }
    const Vector* v = moduli->*field;
    MFEM_VERIFY(v && v->Size() == total,
        "StiffnessModuli: a modulus this integrator needs is missing or holds "
        << (v ? v->Size() : 0) << " points, the material " << total);
    return *v;
}

/// The same for the anisotropic moduli: the override's `voigt` entries, or
/// the material's.
template <int N, class Material>
std::array<const Vector*, N> AnisotropicModuli(const Material& m,
                                               const StiffnessModuli* moduli, int total) {
    std::array<const Vector*, N> c;
    for (int k = 0; k < N; k++) {
        c[k] = moduli ? moduli->voigt[k] : &m.C(k).Data();
        MFEM_VERIFY(c[k] && c[k]->Size() == total,
            "StiffnessModuli: anisotropic modulus " << k << " is missing or holds "
            << (c[k] ? c[k]->Size() : 0) << " points, the material " << total);
    }
    return c;
}

/// 1/rho in the run's units, which the integrator takes over: it needs it
/// only until the flux metric is built.
Vector Scaled(const Vector& v, real_t scale) {
    Vector out(v.Size());
    const real_t* src = v.HostRead();
    real_t* dst = out.HostWrite();
    for (int i = 0; i < v.Size(); i++) { dst[i] = src[i] * scale; }
    return out;
}

/// The unrelaxed nearest isotropic kappa and mu an attenuating anisotropic
/// medium relaxes through, scaled as the moduli are: the material's own, or
/// with `moduli` (a Born run's dC) moduli->kappa and mu when given, else the
/// nearest isotropic medium of moduli->voigt, which the shift keeps linear.
template <int N, typename Material>
void AnisotropicRelaxing(const Material& m, const StiffnessModuli* moduli, int total,
                         real_t stiffness_scale, Vector& kappa, Vector& mu) {
    kappa.SetSize(total);
    mu.SetSize(total);
    real_t* kd = kappa.HostWrite();
    real_t* ud = mu.HostWrite();
    if (!moduli || (moduli->kappa && moduli->mu)) {
        const real_t* k = (moduli ? *moduli->kappa : m.Kappa().Data()).HostRead();
        const real_t* u = (moduli ? *moduli->mu : m.Mu().Data()).HostRead();
        for (int i = 0; i < total; i++) {
            kd[i] = k[i] * stiffness_scale;
            ud[i] = u[i] * stiffness_scale;
        }
        return;
    }
    constexpr int dim = N == 6 ? 2 : 3;
    const real_t* c[N];
    for (int k = 0; k < N; k++) { c[k] = moduli->voigt[k]->HostRead(); }
    for (int i = 0; i < total; i++) {
        double ci[N], lam, u;
        for (int k = 0; k < N; k++) { ci[k] = c[k][i]; }
        kelvin::NearestIsotropic(ci, dim, lam, u);
        kd[i] = static_cast<real_t>((lam + 2.0 * u / dim) * stiffness_scale);
        ud[i] = static_cast<real_t>(u * stiffness_scale);
    }
}

}  // namespace

/// GLL points of the material, which one vector has to index `comps` times.
template <int Dim>
int PointCount(const MaterialBaseT<Dim>& m, int comps)
{
    const int64_t total = (int64_t)m.NumElements() * PointsPerElement<Dim>(m.NumGLLx());
    MFEM_VERIFY(total * comps <= INT_MAX, "stiffness integrator: " << comps << " moduli on "
                << total << " points exceed the int32 limit of one vector; use fewer elements "
                "per rank (" << m.NumElements() << " here)");
    return static_cast<int>(total);
}

template <class Integrator>
void AssembleOn(Integrator& integ, mfem::ParFiniteElementSpace& fes)
{
    PROFILE_REGION_GPU("Setup:StiffnessAssemblePA");
    integ.AssemblePA(fes);
}

// =============================================================================
// Elastic
// =============================================================================

template <int Dim>
std::unique_ptr<SEMIntegrator>
CreateElasticStiffnessIntegrator(const ElasticMaterialBaseT<Dim>& material,
                                 mfem::ParFiniteElementSpace& fes,
                                 real_t dt,
                                 real_t stiffness_scale,
                                 const StiffnessModuli* moduli)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicElastic: {
            const auto& m = static_cast<const IsotropicElasticMaterialT<Dim>&>(material);
            const int total = PointCount<Dim>(m, 2);

            if (material.HasAttenuation()) {
                // Already unrelaxed, by ApplyAttenuationCorrection.
                auto integ = std::make_unique<SEMVisco_IsotropicElasticIntegrator<Dim>>(
                    Pick(moduli, &StiffnessModuli::kappa, m.Kappa().Data(), total),
                    Pick(moduli, &StiffnessModuli::mu, m.Mu().Data(), total),
                    stiffness_scale);
                AssembleOn(*integ, fes);
                PROFILE_REGION("Setup:EnableAttenuation");
                integ->GetAttenuation().EnableAttenuation(
                    m.NumElements(), m.NumGLLx(), m.Qkappa().Data(), m.Qmu().Data(),
                    m.AttenuationF0(), m.AttenuationNumUnits(), dt);
                return integ;
            }

            auto integ = std::make_unique<SEMIsotropicElasticIntegrator<Dim>>(
                Pick(moduli, &StiffnessModuli::lambda, m.Lambda().Data(), total),
                Pick(moduli, &StiffnessModuli::mu, m.Mu().Data(), total),
                stiffness_scale);
            AssembleOn(*integ, fes);
            return integ;
        }

        case MaterialType::AnisotropicElastic: {
            using Integrator = SEMAnisotropicElasticIntegrator<Dim>;
            constexpr int nc = Integrator::kComps;
            const auto& m = static_cast<const AnisotropicElasticMaterialT<Dim>&>(material);
            const int total = PointCount<Dim>(m, nc);
            auto integ = std::make_unique<Integrator>(AnisotropicModuli<nc>(m, moduli, total),
                                                      stiffness_scale);
            AssembleOn(*integ, fes);
            if (material.HasAttenuation()) {
                // The nearest isotropic medium relaxes.
                Vector kappa, mu;
                AnisotropicRelaxing<nc>(m, moduli, total, stiffness_scale, kappa, mu);
                integ->EnableAttenuation(m.Qkappa().Data(), m.Qmu().Data(), kappa, mu,
                                         m.AttenuationF0(), m.AttenuationNumUnits(), dt);
            }
            return integ;
        }

        // Every type is named, with no default, so that a new one is a
        // -Wswitch warning here rather than a silent abort at run time.
        case MaterialType::IsotropicAcoustic:
        case MaterialType::Coupled:
            break;
    }
    MFEM_ABORT("Unsupported MaterialType for elastic stiffness integrator");
}

// =============================================================================
// Acoustic
// =============================================================================

template <int Dim>
std::unique_ptr<SEMIntegrator>
CreateAcousticStiffnessIntegrator(const AcousticMaterialBaseT<Dim>& material,
                                  mfem::ParFiniteElementSpace& fes,
                                  real_t dt,
                                  real_t stiffness_scale,
                                  const StiffnessModuli* moduli)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicAcoustic: {
            const int total = PointCount<Dim>(material, 1);
            Vector inv_rho = Scaled(
                Pick(moduli, &StiffnessModuli::inv_rho, material.InvRho().Data(), total),
                stiffness_scale);
            if (material.HasAttenuation()) {
                auto integ = std::make_unique<SEMVisco_IsotropicAcousticIntegrator<Dim>>(
                    std::move(inv_rho));
                AssembleOn(*integ, fes);
                integ->GetAttenuation().EnableAttenuation(
                    material.NumElements(), material.NumGLLx(), integ->NumNodes(),
                    material.Qkappa().Data(), material.AttenuationF0(),
                    material.AttenuationNumUnits(), dt);
                integ->PrepareRelaxation();
                return integ;
            }

            auto integ = std::make_unique<SEMIsotropicAcousticIntegrator<Dim>>(
                std::move(inv_rho));
            AssembleOn(*integ, fes);
            return integ;
        }

        // As in the elastic factory: every type named, no default.
        case MaterialType::IsotropicElastic:
        case MaterialType::AnisotropicElastic:
        case MaterialType::Coupled:
            break;
    }
    MFEM_ABORT("Unsupported MaterialType for acoustic stiffness integrator");
}

#define INSTANTIATE(Dim)                                                              \
    template std::unique_ptr<SEMIntegrator> CreateElasticStiffnessIntegrator<Dim>(    \
        const ElasticMaterialBaseT<Dim>&, mfem::ParFiniteElementSpace&, real_t, real_t, \
        const StiffnessModuli*);                                                      \
    template std::unique_ptr<SEMIntegrator> CreateAcousticStiffnessIntegrator<Dim>(   \
        const AcousticMaterialBaseT<Dim>&, mfem::ParFiniteElementSpace&, real_t, real_t, \
        const StiffnessModuli*);

INSTANTIATE(2)
INSTANTIATE(3)

#undef INSTANTIATE

}  // namespace SEM
