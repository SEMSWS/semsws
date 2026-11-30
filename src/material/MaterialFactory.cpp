// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialFactory.cpp
 * @brief MaterialType → concrete Material class dispatch
 */

#include "material/MaterialFactory.hpp"
#include "config/ConfigError.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "config/ConfigTypes.hpp"
#include "common/Types.hpp"
#include <mfem.hpp>

namespace SEM {

using namespace mfem;
namespace material {

namespace {

template <int Dim>
std::unique_ptr<MaterialBase> Create(const MaterialConfig& cfg,
                                     mfem::ParFiniteElementSpace& fes,
                                     const mfem::IntegrationRule& ir)
{
    switch (StringToMaterialType(cfg.material_type)) {
        case MaterialType::IsotropicElastic:
            return IsotropicElasticMaterialT<Dim>::FromConfig(cfg, fes, ir);
        case MaterialType::IsotropicAcoustic:
            return IsotropicAcousticMaterialT<Dim>::FromConfig(cfg, fes, ir);
        case MaterialType::AnisotropicElastic:
            return AnisotropicElasticMaterialT<Dim>::FromConfig(cfg, fes, ir);
        case MaterialType::Coupled:
            break;  // two materials, one for each side
    }
    SEM_CONFIG_REFUSE("MaterialFactory: unsupported material " << cfg.material_type);
    return nullptr;
}

}  // namespace

std::unique_ptr<MaterialBase> CreateMaterial(
    const MaterialConfig& cfg,
    mfem::ParFiniteElementSpace& fes_scalar,
    const mfem::IntegrationRule& ir,
    int dim)
{
    SEM_CONFIG_REQUIRE(dim == 2 || dim == 3,
                       "MaterialFactory: unsupported dimension " << dim);
    return dim == 2 ? Create<2>(cfg, fes_scalar, ir)
                    : Create<3>(cfg, fes_scalar, ir);
}

}  // namespace material
}  // namespace SEM
