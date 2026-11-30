// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElasticMaterialBase.hpp
 * @brief Interface for elastic materials, 2D and 3D
 *
 * Elastic materials provide:
 * - Kappa (bulk modulus)
 * - Mu (shear modulus)
 * - Rho (density)
 * - Optional: Qkappa, Qmu (attenuation Q factors)
 *
 * Note: Lambda (Lamé's first parameter) is isotropic-specific and defined
 * in IsotropicElasticMaterialT, not in the base class.
 */

#ifndef SEM_ELASTIC_MATERIAL_BASE_HPP
#define SEM_ELASTIC_MATERIAL_BASE_HPP

#include "material/MaterialBase.hpp"

namespace SEM {

template <int Dim>
class ElasticMaterialBaseT : public MaterialBaseT<Dim> {
public:
    using Field = MaterialFieldT<Dim>;

    /// Shear modulus
    virtual const Field& Mu() const = 0;
    virtual Field& Mu() = 0;

    /// Density
    virtual const Field& Rho() const = 0;
    virtual Field& Rho() = 0;

    /// Q factor for shear modulus (requires HasAttenuation() == true)
    virtual const Field& Qmu() const = 0;
    virtual Field& Qmu() = 0;

    /// See UnrelaxedCorrectionKappa.
    virtual const Field* UnrelaxedCorrectionMu() const = 0;

protected:
    using MaterialBaseT<Dim>::MaterialBaseT;
};

}  // namespace SEM

#endif  // SEM_ELASTIC_MATERIAL_BASE_HPP
