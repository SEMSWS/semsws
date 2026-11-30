// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OperatorFactory.hpp
 * @brief Factory pattern for creating fully configured wave operators
 *
 * This file centralizes all operator creation logic:
 * - CreateElasticOperator, CreateAcousticOperator, templates on the dimension
 *
 * Supported material types:
 * - Isotropic (elastic)
 * - Acoustic
 * - Viscoelastic (elastic with material.HasAttenuation() == true)
 *
 * The operator type is automatically determined from MaterialType.
 * Viscoelasticity is enabled when the material has Q factors set.
 *
 * Example usage:
 *   OperatorConfig config;
 *   config.dt = 0.001;
 *   config.damping = DampingConfig(lengths, alphas, attrs);
 *
 *   auto op = CreateElasticOperator<2>(fes, order, material, config);
 */

#ifndef SEM_OPERATOR_FACTORY_HPP
#define SEM_OPERATOR_FACTORY_HPP

#include "Operator.hpp"
#include "material/Material.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "common/Types.hpp"
#include "operator/OceanLoad.hpp"

#include <functional>
#include <memory>

namespace SEM {

/**
 * @struct OperatorConfig
 * @brief Configuration for operator creation
 *
 * Contains all optional configuration for setting up a wave operator.
 * Default-constructed config creates a basic operator without damping.
 *
 * Note: Viscoelasticity is controlled via material.HasAttenuation()
 * and Q values are read directly from the material.
 */
struct OperatorConfig {
    real_t dt = 0.0;                    ///< Time step (required for damping and viscoelastic)
    real_t mass_unit = 1.0;             ///< Scales::SolidMass / FluidMass, or 1 (SI)
    real_t stiffness_unit = 1.0;        ///< Scales::SolidStiffness / FluidStiffness, or 1
    DampingConfig damping;              ///< Sponge ABC configuration
    Array<int> held_dofs;               ///< a fluid's boundary.dirichlet (AcousticOperator::HoldDofs)

    /**
     * @brief The water column carried on the free surface, or empty.
     *
     * Fills a vector with the mass of the water over each node (AddOceanLoad), and a
     * vector field with the free surface's unit normal there; the operator
     * applies the water to the normal component of the motion only (see
     * OceanLoad.hpp). A callback
     * rather than the ocean's own settings, so that the operator layer does
     * not need to know what bathymetry is or where it comes from.
     *
     * Applies to 3D solid operators. An ocean on a two-dimensional section is
     * not a water column, and the fluid side of a coupled run is the outer
     * core, which has no free surface.
     */
    std::function<OceanLoadReport(Vector&, Vector&)> ocean_load;

    OperatorConfig() = default;

    /// Check if damping is configured
    bool HasDamping() const {
        return !damping.IsEmpty() && dt > 0.0;
    }
};


/**
 * @brief Create and fully configure an elastic wave operator
 *
 * @param fes Finite element space (vector H1, vdim=Dim)
 * @param order Polynomial order
 * @param material Elastic material (any ElasticMaterialBaseT subclass)
 * @param config Optional configuration for damping
 * @return Fully configured elastic wave operator
 */
template <int Dim>
std::unique_ptr<WaveOperator> CreateElasticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const ElasticMaterialBaseT<Dim>& material,
    const OperatorConfig& config = OperatorConfig());

/**
 * @brief Create and fully configure an acoustic wave operator
 *
 * @param fes Finite element space (scalar H1)
 * @param order Polynomial order
 * @param material Acoustic material (any AcousticMaterialBaseT subclass)
 * @param config Optional configuration for damping
 * @return Fully configured acoustic wave operator
 */
template <int Dim>
std::unique_ptr<WaveOperator> CreateAcousticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const AcousticMaterialBaseT<Dim>& material,
    const OperatorConfig& config = OperatorConfig());

}  // namespace SEM

#endif  // SEM_OPERATOR_FACTORY_HPP
