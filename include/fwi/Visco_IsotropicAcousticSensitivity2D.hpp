// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Visco_IsotropicAcousticSensitivity2D.hpp
 * @brief Former name of the 2D visco-acoustic sensitivity kernel
 *
 * Unused: an attenuating acoustic medium is an IsotropicAcousticMaterial with
 * attenuation on, and IsotropicAcousticSensitivity2D handles it itself -- the
 * memory path into K_ρ, and kernel_qinv_kappa when
 * inversion.sensitivity_q_kernel is set.
 *
 * Kept only as an alias of that class.
 */

#ifndef SEM_VISCO_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP
#define SEM_VISCO_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP

#include "fwi/IsotropicAcousticSensitivity2D.hpp"

namespace SEM {

using Visco_IsotropicAcousticSensitivity2D = IsotropicAcousticSensitivity2D;

}  // namespace SEM

#endif  // SEM_VISCO_ISOTROPIC_ACOUSTIC_SENSITIVITY_2D_HPP
