// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AcousticMaterialBase.hpp
 * @brief Interface for acoustic materials, 2D and 3D
 *
 * Acoustic materials provide:
 * - Kappa (bulk modulus, rho * vp^2)
 * - InvRho (inverse density, 1/rho)
 * - Optional: Qkappa (attenuation Q factor for bulk modulus)
 *
 * Note: Acoustic materials have no Qmu since there are no shear waves.
 */

#ifndef SEM_ACOUSTIC_MATERIAL_BASE_HPP
#define SEM_ACOUSTIC_MATERIAL_BASE_HPP

#include "material/MaterialBase.hpp"

namespace SEM {

template <int Dim>
class AcousticMaterialBaseT : public MaterialBaseT<Dim> {
public:
    using Field = MaterialFieldT<Dim>;

    /// Inverse density (1/rho)
    virtual const Field& InvRho() const = 0;
    virtual Field& InvRho() = 0;

protected:
    using MaterialBaseT<Dim>::MaterialBaseT;
};

}  // namespace SEM

#endif  // SEM_ACOUSTIC_MATERIAL_BASE_HPP
