// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file StiffnessIntegratorFactory.hpp
 * @brief Factory functions that construct the stiffness integrator matched
 *        to a given (domain, dimension, material) combination.
 *
 * Two entry points, one per physics, templates on the dimension. Each is
 * narrow: the caller (an Operator) already knows the physics and dimension
 * from its own type, so the factory only dispatches on the concrete material
 * class (Isotropic vs. Anisotropic, pure vs. visco, ...).
 *
 * Rationale: keeping material.hpp free of any integrator types avoids
 * pulling sem_integ headers into sem_material, and keeps the layering
 * one-way (sem_integ depends on sem_material, never the reverse). No
 * cross-library virtual dispatch is required.
 */

#ifndef SEM_STIFFNESS_INTEGRATOR_FACTORY_HPP
#define SEM_STIFFNESS_INTEGRATOR_FACTORY_HPP

#include "material/MaterialFwd.hpp"

#include <mfem.hpp>
#include <array>
#include <memory>

namespace SEM {

class SEMIntegrator;

using mfem::real_t;

/// Moduli that replace a material's own in the integrator built for it: the
/// perturbation dK of a Born run, applied by the medium's own integrator so
/// that its attenuation (and whatever a later material adds) comes with it.
/// Per GLL point, in the material's layout and units (unrelaxed where the
/// medium attenuates), before `stiffness_scale`. Everything else -- the type,
/// Q, f0, the mechanisms -- is still the material's. Each entry points at a
/// vector the caller keeps alive for the call; the ones an integrator reads
/// must be set: elastic `lambda`, `mu`, with attenuation `kappa`, `mu`;
/// acoustic `inv_rho`; anisotropic elastic
/// `voigt`, with attenuation optionally `kappa` and `mu` for the relaxing
/// nearest isotropic medium (absent: that of `voigt`).
struct StiffnessModuli {
    const mfem::Vector* lambda = nullptr;
    const mfem::Vector* kappa = nullptr;
    const mfem::Vector* mu = nullptr;
    const mfem::Vector* inv_rho = nullptr;
    /// Anisotropic elastic: the Voigt moduli in AnisotropicModuliNames(dim)
    /// order, the first 6 (2D) or all 21 (3D).
    std::array<const mfem::Vector*, 21> voigt{};
};

/// Build the elastic stiffness integrator for `material`.
/// The returned integrator has already had AssemblePA(fes) called (and, for
/// viscoelastic materials, EnableAttenuation).
///
/// @param material  Concrete elastic material (isotropic or anisotropic)
/// @param fes       Vector-valued FE space (vdim = Dim)
/// @param dt        Time step (required for viscoelastic Crank-Nicolson coefs)
/// @param stiffness_scale  Multiplies every modulus the integrator is given:
///                  1 / the stiffness unit of a scaled run (simulation.scaling),
///                  a power of two. The attenuation coefficients depend on dt
///                  over the relaxation times only, so dt stays in seconds.
/// @param moduli    nullptr: the material's own moduli; else these instead
///                  (see StiffnessModuli). The same for both factories.
template <int Dim>
std::unique_ptr<SEMIntegrator>
CreateElasticStiffnessIntegrator(const ElasticMaterialBaseT<Dim>& material,
                                 mfem::ParFiniteElementSpace& fes,
                                 real_t dt,
                                 real_t stiffness_scale = 1.0,
                                 const StiffnessModuli* moduli = nullptr);

/// Build the acoustic stiffness integrator for `material`.
///
/// Viscoacoustic included: on `material.HasAttenuation()` this returns a
/// `SEMVisco_IsotropicAcousticIntegrator` with its memory variables enabled,
/// and its `AddMultPA` runs a Crank-Nicolson update that mutates them on every
/// call -- so the operator carries state between sweeps and needs its
/// attenuation state reset before a second one.
template <int Dim>
std::unique_ptr<SEMIntegrator>
CreateAcousticStiffnessIntegrator(const AcousticMaterialBaseT<Dim>& material,
                                  mfem::ParFiniteElementSpace& fes,
                                  real_t dt,
                                  real_t stiffness_scale = 1.0,
                                  const StiffnessModuli* moduli = nullptr);

}  // namespace SEM

#endif  // SEM_STIFFNESS_INTEGRATOR_FACTORY_HPP
