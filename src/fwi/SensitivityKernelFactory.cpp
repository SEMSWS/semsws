// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SensitivityKernelFactory.cpp
 * @brief CreateSensitivityKernel: dimension and domain, then one function per
 *        (physics, dim) pair dispatching on the concrete material type.
 *
 * Combinations without a kernel abort with a descriptive message. Add new
 * cases to the (physics, dim) functions as kernels land.
 */

#include "fwi/SensitivityKernelFactory.hpp"
#include "fwi/SensitivityKernel.hpp"
#include "fwi/IsotropicAcousticSensitivity2D.hpp"
#include "fwi/IsotropicAcousticSensitivity3D.hpp"
#include "fwi/IsotropicElasticSensitivity2D.hpp"
#include "fwi/IsotropicElasticSensitivity3D.hpp"
#include "fwi/AnisotropicElasticSensitivity2D.hpp"
#include "fwi/AnisotropicElasticSensitivity3D.hpp"
#include "material/MaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "common/Types.hpp"

namespace SEM {

namespace {

// =============================================================================
// 2D Elastic
// =============================================================================

std::unique_ptr<SensitivityKernelBase>
CreateElasticSensitivityKernel2D(const ElasticMaterialBase2D& material,
                                 mfem::ParFiniteElementSpace& fes,
                                 bool q_kernel)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicElastic: {
            return std::make_unique<IsotropicElasticSensitivity2D>(
                fes, static_cast<const IsotropicElasticMaterial&>(material), q_kernel);
        }
        case MaterialType::AnisotropicElastic: {
            // The memory term of the moduli kernels is formed whenever the
            // medium attenuates; `q_kernel` decides the Q kernels alone.
            return std::make_unique<AnisotropicElasticSensitivity2D>(
                fes, static_cast<const AnisotropicElasticMaterial&>(material), q_kernel);
        }
        default:
            MFEM_ABORT("Elastic 2D FWI sensitivity kernel not implemented for material type "
                       << MaterialTypeToString(material.GetType()));
            return nullptr;  // unreachable
    }
}

// =============================================================================
// 3D Elastic
// =============================================================================

std::unique_ptr<SensitivityKernelBase>
CreateElasticSensitivityKernel3D(const ElasticMaterialBase3D& material,
                                 mfem::ParFiniteElementSpace& fes,
                                 bool q_kernel)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicElastic: {
            return std::make_unique<IsotropicElasticSensitivity3D>(
                fes, static_cast<const IsotropicElasticMaterial3D&>(material), q_kernel);
        }
        case MaterialType::AnisotropicElastic: {
            return std::make_unique<AnisotropicElasticSensitivity3D>(
                fes, static_cast<const AnisotropicElasticMaterial3D&>(material), q_kernel);
        }
        default:
            MFEM_ABORT("Elastic 3D FWI sensitivity kernel not implemented for material type "
                       << MaterialTypeToString(material.GetType()));
            return nullptr;  // unreachable
    }
}

// =============================================================================
// 2D Acoustic
// =============================================================================

std::unique_ptr<SensitivityKernelBase>
CreateAcousticSensitivityKernel2D(const AcousticMaterialBase2D& material,
                                  mfem::ParFiniteElementSpace& fes,
                                  bool q_kernel)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicAcoustic: {
            return std::make_unique<IsotropicAcousticSensitivity2D>(
                fes, static_cast<const IsotropicAcousticMaterial&>(material), q_kernel);
        }
        default:
            MFEM_ABORT("Acoustic 2D FWI sensitivity kernel not implemented for material type "
                       << MaterialTypeToString(material.GetType()));
            return nullptr;  // unreachable
    }
}

// =============================================================================
// 3D Acoustic
// =============================================================================

std::unique_ptr<SensitivityKernelBase>
CreateAcousticSensitivityKernel3D(const AcousticMaterialBase3D& material,
                                  mfem::ParFiniteElementSpace& fes,
                                  bool q_kernel)
{
    switch (material.GetType()) {
        case MaterialType::IsotropicAcoustic: {
            return std::make_unique<IsotropicAcousticSensitivity3D>(
                fes, static_cast<const IsotropicAcousticMaterial3D&>(material), q_kernel);
        }
        default:
            MFEM_ABORT("Acoustic 3D FWI sensitivity kernel not implemented for material type "
                       << MaterialTypeToString(material.GetType()));
            return nullptr;  // unreachable
    }
}

}  // namespace

template <int Dim>
std::unique_ptr<SensitivityKernelBase>
CreateSensitivityKernel(const MaterialBase& material, mfem::ParFiniteElementSpace& fes,
                        bool q_kernel)
{
    const bool fluid = material.GetDomainType() == DomainType::Fluid;
    if constexpr (Dim == 2) {
        return fluid
            ? CreateAcousticSensitivityKernel2D(
                  static_cast<const AcousticMaterialBase2D&>(material), fes, q_kernel)
            : CreateElasticSensitivityKernel2D(
                  static_cast<const ElasticMaterialBase2D&>(material), fes, q_kernel);
    } else {
        return fluid
            ? CreateAcousticSensitivityKernel3D(
                  static_cast<const AcousticMaterialBase3D&>(material), fes, q_kernel)
            : CreateElasticSensitivityKernel3D(
                  static_cast<const ElasticMaterialBase3D&>(material), fes, q_kernel);
    }
}

template std::unique_ptr<SensitivityKernelBase>
CreateSensitivityKernel<2>(const MaterialBase&, mfem::ParFiniteElementSpace&, bool);
template std::unique_ptr<SensitivityKernelBase>
CreateSensitivityKernel<3>(const MaterialBase&, mfem::ParFiniteElementSpace&, bool);

}  // namespace SEM
