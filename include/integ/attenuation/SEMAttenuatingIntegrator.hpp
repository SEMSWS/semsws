// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMAttenuatingIntegrator.hpp
 * @brief The attenuation half of an integrator that relaxes
 */

#ifndef SEM_ATTENUATING_INTEGRATOR_HPP
#define SEM_ATTENUATING_INTEGRATOR_HPP

#include "integ/core/SEMIntegratorBase.hpp"
#include "integ/attenuation/GeneralizedZener.hpp"

namespace SEM {

/**
 * @class SEMAttenuatingIntegrator
 * @brief A stiffness integrator holding Generalized Zener memory variables
 *
 * What an operator asks of an attenuating integrator (SEMIntegrator), answered
 * by the memory; the derived class adds the material and the kernels that
 * advance it.
 */
template <int Dim, template <int> class Memory>
class SEMAttenuatingIntegrator : public SEMIntegratorBase<Dim> {
public:
    using Attenuation = GeneralizedZener<Memory<Dim>>;

    Attenuation& GetAttenuation() { return attenuation_; }
    const Attenuation& GetAttenuation() const { return attenuation_; }

    void ResetAttenuationState() override { attenuation_.Reset(); }
    Vector* AttenuationState() override { return attenuation_.State(); }
    void SwapAttenuationState(Vector& state) override { attenuation_.SwapState(state); }
    void StepAttenuationFrom(const Vector* old) override {
        if constexpr (Memory<Dim>::kStepsFrom) { attenuation_.StepFrom(old); }
        else { SEMIntegrator::StepAttenuationFrom(old); }
    }

protected:
    /// mutable: AddMultPA is const in MFEM and advances the memory variables,
    /// which are the action's own running state, not part of the operator.
    mutable Attenuation attenuation_;
};

}  // namespace SEM

#endif  // SEM_ATTENUATING_INTEGRATOR_HPP
