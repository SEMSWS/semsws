// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AcousticOperator.hpp
 * @brief Acoustic wave operator
 */

#ifndef SEM_OPERATOR_ACOUSTIC_ACOUSTIC_OPERATOR_HPP
#define SEM_OPERATOR_ACOUSTIC_ACOUSTIC_OPERATOR_HPP

#include "operator/WaveOperatorBase.hpp"
#include "material/AcousticMaterialBase.hpp"

namespace SEM {

/**
 * @class AcousticOperator
 * @brief Acoustic wave operator
 *
 * Solves: (1/kappa) * d2phi/dt2 = div(1/rho * grad(phi)) + f
 * where phi is the displacement potential, kappa is bulk modulus
 *
 * Supports viscoacoustic (attenuation) via Generalized Zener (SLS) model.
 * When attenuation is enabled, uses Newmark scheme.
 *
 * Uses diagonal mass matrix (GLL quadrature) for explicit time stepping.
 */
template <int Dim>
class AcousticOperator : public WaveOperatorBase {
public:
    /**
     * @brief Construct acoustic operator
     * @param fes Finite element space (scalar H1)
     * @param order Polynomial order
     * @param material Acoustic material (kappa, 1/rho)
     */
    AcousticOperator(
        ParFiniteElementSpace& fes,
        int order,
        const AcousticMaterialBaseT<Dim>& material);

    ~AcousticOperator() override = default;

    // Builder methods
    AcousticOperator& SetupMass() override;
    AcousticOperator& SetupStiffness() override;

    /**
     * @brief Hold these DOFs at zero: boundary.dirichlet, p = 0
     *
     * Their inverse mass becomes zero, so the mass inversion gives them no
     * acceleration and u, v and a, which start at zero, stay there -- through
     * the corrector, the taper and a checkpoint, in the forward, the adjoint
     * and the Born step -- at no cost a step. Every rank's copy of a DOF has
     * to be in its rank's list (GetBoundaryVDofs). After SetupMass.
     */
    void HoldDofs(const Array<int>& dofs);

    void PrintInfo(std::ostream& os = mfem::out) const override;

private:
    const AcousticMaterialBaseT<Dim>& material_;
    int held_dofs_ = 0;   ///< true DOFs HoldDofs holds on this rank
};

using AcousticOperator2D = AcousticOperator<2>;
using AcousticOperator3D = AcousticOperator<3>;

}  // namespace SEM

#endif  // SEM_OPERATOR_ACOUSTIC_ACOUSTIC_OPERATOR_HPP
