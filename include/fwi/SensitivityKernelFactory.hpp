// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SensitivityKernelFactory.hpp
 * @brief The one factory for the FWI sensitivity kernel matched to a given
 *        (dimension, domain, material) combination.
 *
 * The caller (AdjointSimulation, and CoupledAdjointSimulation once per side)
 * knows the dimension from its template parameter; the domain and the
 * concrete material type are read off the material here, so the dispatch
 * lives in one place.
 *
 * Every (domain, dimension) pair has its kernels: isotropic acoustic and
 * elastic and the anisotropic solid; a material type with none is refused by MFEM_ABORT.
 */

#ifndef SEM_SENSITIVITY_KERNEL_FACTORY_HPP
#define SEM_SENSITIVITY_KERNEL_FACTORY_HPP

#include <mfem.hpp>
#include <memory>

namespace SEM {

class MaterialBase;
class SensitivityKernelBase;

/// Build the FWI sensitivity kernel for `material` on its forward space.
///
/// @param q_kernel Build the attenuation (Q) kernels as well, when the
///   material attenuates. False is how a run that is not inverting for Q
///   avoids paying for them: one
///   least-squares fit per quadrature point at setup, a term per adjoint
///   step, and the kernel_qinv_*.bp nobody opens. The moduli kernels are
///   unchanged either way -- their memory term is accumulated outside the
///   Q term. Driven by `inversion.sensitivity_q_kernel`.
template <int Dim>
std::unique_ptr<SensitivityKernelBase>
CreateSensitivityKernel(const MaterialBase& material,
                        mfem::ParFiniteElementSpace& fes,
                        bool q_kernel = true);

}  // namespace SEM

#endif  // SEM_SENSITIVITY_KERNEL_FACTORY_HPP
