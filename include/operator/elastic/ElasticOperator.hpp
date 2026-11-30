// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElasticOperator.hpp
 * @brief Elastic wave operator (isotropic, extensible to anisotropic)
 */

#ifndef SEM_OPERATOR_ELASTIC_OPERATOR_HPP
#define SEM_OPERATOR_ELASTIC_OPERATOR_HPP

#include "operator/WaveOperatorBase.hpp"
#include "material/ElasticMaterialBase.hpp"

namespace SEM {

/**
 * @class ElasticOperator
 * @brief Elastic wave operator
 *
 * Solves: rho * d2u/dt2 = div(sigma) + f
 *
 * Supports multiple material types via GetType() dispatch:
 * - Isotropic: sigma = lambda * tr(epsilon) * I + 2 * mu * epsilon
 * - Anisotropic: sigma_ij = C_ijkl * epsilon_kl
 *
 * Uses diagonal mass matrix (GLL quadrature) for explicit time stepping.
 */
template <int Dim>
class ElasticOperator : public WaveOperatorBase {
public:
    /**
     * @brief Construct elasticity operator
     * @param fes Finite element space (vector H1, vdim=Dim)
     * @param order Polynomial order
     * @param material Material model (any ElasticMaterialBaseT subclass)
     */
    ElasticOperator(
        ParFiniteElementSpace& fes,
        int order,
        const ElasticMaterialBaseT<Dim>& material);

    ~ElasticOperator() override = default;

    // Builder methods (return *this for chaining)
    ElasticOperator& SetupMass() override;
    ElasticOperator& SetupStiffness() override;

    void PrintInfo(std::ostream& os = mfem::out) const override;

private:
    const ElasticMaterialBaseT<Dim>& material_;
};

using ElasticOperator2D = ElasticOperator<2>;
using ElasticOperator3D = ElasticOperator<3>;

}  // namespace SEM

#endif  // SEM_OPERATOR_ELASTIC_OPERATOR_HPP
