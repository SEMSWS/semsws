// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeneralizedZener.hpp
 * @brief Generalized Zener (Standard Linear Solid) attenuation model
 *
 * Implements viscoelastic attenuation using the Generalized Zener model
 * with multiple relaxation mechanisms. Each mechanism has its own
 * relaxation time and modulus defect.
 *
 * Memory variable update (Crank-Nicolson), evaluated inside the stiffness
 * kernels and not here:
 *   M_new = alpha * M_old + strain_coeff * (strain_old + strain_new)
 * where, per mechanism and per GLL point,
 *   alpha        = (1 - dt/(2*tau_sigma)) / (1 + dt/(2*tau_sigma))
 *   strain_coeff = (dt/2) / (1 + dt/(2*tau_sigma)) * norm_factor
 *
 * `alpha` is the trapezoidal decay ratio and not `exp(-dt/tau)` -- no
 * exponential is evaluated anywhere on this path. The trapezoidal rule weights
 * strain_old and strain_new equally, so there is one strain coefficient rather
 * than a separate B and gamma, one per relaxing modulus. `norm_factor`
 * normalises by sum_l(tau_eps/tau_sigma) and carries a factor 2 on the shear
 * branch. GeneralizedZener.cpp builds these;
 * Visco_Isotropic{Elastic,Acoustic}Kernels{2,3}D.cpp apply them.
 *
 * 2D: 3 memory variables per mechanism
 *   - M1: bulk (volumetric) for tr(ε)
 *   - M2: deviatoric d11 = εxx - εkk/2
 *   - M3: shear d12 = εxy
 *
 * 3D: 6 memory variables per mechanism
 *   - M1: bulk (volumetric) for tr(ε)
 *   - M2: deviatoric d11 = εxx - εkk/3
 *   - M3: deviatoric d22 = εyy - εkk/3
 *   - M4: shear εxy
 *   - M5: shear εxz
 *   - M6: shear εyz
 */

#ifndef SEM_GENERALIZED_ZENER_HPP
#define SEM_GENERALIZED_ZENER_HPP

#include "integ/attenuation/AttenuationModel.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include <initializer_list>
#include <memory>

namespace SEM {

/// A relaxing modulus: its Q at every GLL point, and the factor its strain
/// coefficients carry (the shear branch's 2).
struct RelaxingModulus {
    const Vector& Q;
    int factor;
};

/// Fill the strain coefficients and the decay factors of `memory` from the Q
/// of its moduli, one per modulus and in their order, in the band around f0.
void BuildRelaxation(RelaxationMemory& memory, std::initializer_list<RelaxingModulus> moduli,
                     real_t f0, real_t dt);

/**
 * @class GeneralizedZener
 * @brief Generalized Zener attenuation on the memory variables `Memory`
 *
 * The integrators that attenuate hold one; their kernels take the memory's
 * views and advance it in the sweep that computes the strain, so there is no
 * point-at-a-time update here.
 */
template <class Memory>
class GeneralizedZener {
public:
    /// The memory variables, or nullptr before EnableAttenuation
    Memory* GetMemory() { return memory_.get(); }
    const Memory* GetMemory() const { return memory_.get(); }

    /// Reset memory variables to zero
    void Reset() {
        if (memory_) { memory_->Reset(); }
    }

    /// The memory variables' buffer, or nullptr before EnableAttenuation
    Vector* State() { return IsInitialized() ? &memory_->State() : nullptr; }

    /// Exchange that buffer with `other` without copying; no-op without one
    void SwapState(Vector& other) {
        if (IsInitialized()) { memory_->SwapState(other); }
    }

    /// Step from `old` instead of in place (RelaxationMemory::StepFrom);
    /// no-op without memory variables
    void StepFrom(const Vector* old) {
        if (IsInitialized()) { memory_->StepFrom(old); }
    }

    /// Check if initialized
    bool IsInitialized() const { return memory_ != nullptr && memory_->IsInitialized(); }

    /**
     * @brief Enable attenuation with Q factors
     *
     * Computes relaxation parameters from target Q values and initializes
     * memory state. This is the main entry point for enabling attenuation.
     *
     * The moduli take no part: the unrelaxed correction (physical dispersion)
     * is the material's, applied once before the operator is built
     * (ApplyAttenuationCorrection).
     *
     * @param ne Number of elements
     * @param ngll Number of GLL points per direction
     * @param Qkappa Q factor for bulk modulus at each GLL point
     * @param Qmu Q factor for shear modulus at each GLL point (elastic)
     * @param f0 Reference frequency (Hz)
     * @param n_sls Number of SLS relaxation mechanisms
     * @param dt Time step for memory variable update
     */
    void EnableAttenuation(int ne, int ngll, const Vector& Qkappa, const Vector& Qmu,
                           real_t f0, int n_sls, real_t dt) {
        memory_ = std::make_unique<Memory>(ne, ngll, n_sls);
        BuildRelaxation(*memory_, {{Qkappa, 1}, {Qmu, 2}}, f0, dt);
    }
    /// A fluid's: its memory is per local DOF, `n_nodes` of them
    /// (ViscoacousticMemory).
    void EnableAttenuation(int ne, int ngll, int n_nodes, const Vector& Qkappa,
                           real_t f0, int n_sls, real_t dt) {
        memory_ = std::make_unique<Memory>(ne, ngll, n_sls, n_nodes);
        BuildRelaxation(*memory_, {{Qkappa, 1}}, f0, dt);
    }

private:
    std::unique_ptr<Memory> memory_;
};

using GeneralizedZener2D = GeneralizedZener<ViscoelasticMemory2D>;
using GeneralizedZener3D = GeneralizedZener<ViscoelasticMemory3D>;
using GeneralizedZenerAcoustic2D = GeneralizedZener<ViscoacousticMemory2D>;
using GeneralizedZenerAcoustic3D = GeneralizedZener<ViscoacousticMemory3D>;

}  // namespace SEM

#endif  // SEM_GENERALIZED_ZENER_HPP
