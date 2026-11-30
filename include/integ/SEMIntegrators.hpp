// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMIntegrators.hpp
 * @brief Umbrella header for all SEM integrators
 */

#ifndef SEM_INTEGRATORS_HPP
#define SEM_INTEGRATORS_HPP

// Core components
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "integ/core/SEMIntegratorBase.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

// Attenuation model framework
#include "integ/attenuation/AttenuationModel.hpp"
#include "integ/attenuation/GeneralizedZener.hpp"

// Stiffness integrators, templates on the dimension
#include "integ/SEMAnisotropicElasticIntegrator.hpp"
#include "integ/SEMIsotropicAcousticIntegrator.hpp"
#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicAcousticIntegrator.hpp"
#include "integ/SEMVisco_IsotropicElasticIntegrator.hpp"

// Mass
#include "integ/mass/DiagonalMass.hpp"

#endif  // SEM_INTEGRATORS_HPP
