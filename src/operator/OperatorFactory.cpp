// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OperatorFactory.cpp
 * @brief Implementation of operator factory functions
 */

#include "operator/OperatorFactory.hpp"
#include "util/Profiler.hpp"

namespace SEM {

namespace {

/// What both physics set up, in the order the pieces need each other: the
/// units before the mass, dt before the stiffness (EnableAttenuation computes
/// its Crank-Nicolson coefficients from it, and from 0 all of them are zero).
template <class Operator>
void SetupOperator(Operator& op, const OperatorConfig& config)
{
    op.SetUnits(config.mass_unit, config.stiffness_unit);
    {
        PROFILE_REGION("Setup:SetupMass");
        op.SetupMass();
    }
    if (config.HasDamping()) {
        PROFILE_REGION("Setup:SetupCerjanTaper");
        op.SetupCerjanTaper(config.damping);
    }
    op.SetTimeStep(config.dt);
    op.SetupStiffness();
}

}  // namespace

template <int Dim>
std::unique_ptr<WaveOperator> CreateElasticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const ElasticMaterialBaseT<Dim>& material,
    const OperatorConfig& config)
{
    auto op = std::make_unique<ElasticOperator<Dim>>(fes, order, material);
    // Handed over before the mass is assembled: the water goes into the
    // diagonal, and the diagonal is inverted at the end of that call.
    if (config.ocean_load) { op->SetOceanLoad(config.ocean_load); }
    SetupOperator(*op, config);
    return op;
}

template <int Dim>
std::unique_ptr<WaveOperator> CreateAcousticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const AcousticMaterialBaseT<Dim>& material,
    const OperatorConfig& config)
{
    auto op = std::make_unique<AcousticOperator<Dim>>(fes, order, material);
    SetupOperator(*op, config);
    op->HoldDofs(config.held_dofs);
    return op;
}

#define INSTANTIATE(Dim)                                                          \
    template std::unique_ptr<WaveOperator> CreateElasticOperator<Dim>(            \
        ParFiniteElementSpace&, int, const ElasticMaterialBaseT<Dim>&,            \
        const OperatorConfig&);                                                   \
    template std::unique_ptr<WaveOperator> CreateAcousticOperator<Dim>(           \
        ParFiniteElementSpace&, int, const AcousticMaterialBaseT<Dim>&,           \
        const OperatorConfig&);

INSTANTIATE(2)
INSTANTIATE(3)

#undef INSTANTIATE

}  // namespace SEM
