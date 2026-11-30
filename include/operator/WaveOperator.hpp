// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WaveOperator.hpp
 * @brief Base class and configuration structures for wave operators
 *
 * This file provides:
 * - DampingConfig: Configuration for sponge absorbing boundary conditions
 * - WaveOperator: Base class for all wave equation operators
 */

#ifndef SEM_OPERATOR_WAVE_OPERATOR_HPP
#define SEM_OPERATOR_WAVE_OPERATOR_HPP

#include <mfem.hpp>
#include <set>
#include "integ/core/SEMIntegratorBase.hpp"
#include "material/Material.hpp"
#include "operator/SharedDofSum.hpp"
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace SEM {


using namespace mfem;

// Forward declarations
class PointSourceCollection;

// =============================================================================
// Configuration Structures
// =============================================================================

/**
 * @struct DampingConfig
 * @brief Configuration for sponge absorbing boundary conditions
 *
 * Cerjan et al. 1985: multiplicative taper after each time step
 *   alpha = what the taper takes off a step at the outer edge, in per cent
 */
struct DampingConfig {
    std::vector<real_t> abc_lengths;  ///< Sponge layer lengths for each boundary
    std::vector<real_t> alpha;        ///< Damping coefficients (Cerjan's abpc percentage)
    std::vector<int> attrs;           ///< Boundary attributes for sponge layers

    /**
     * @brief Measure sponge distances in chunk coordinates, not Cartesian ones.
     *
     * The Cartesian taper measures how far a point is from the faces of the
     * mesh's axis-aligned bounding box. On a rotated spherical chunk that is
     * meaningless: the lateral faces are planes through the origin at an
     * arbitrary orientation and the inner boundary is a sphere, so none of
     * them is a box face. Set this for a chunk mesh and the distances are
     * taken to the chunk's own boundaries instead.
     *
     * Deliberately explicit rather than detected from the mesh: a sponge that
     * silently measured the wrong distance would absorb in the wrong place and
     * look like a physics problem.
     */
    bool spherical_chunk = false;

    DampingConfig() = default;

    DampingConfig(const std::vector<real_t>& lengths,
                  const std::vector<real_t>& a,
                  const std::vector<int>& at)
        : abc_lengths(lengths), alpha(a), attrs(at) {}

    bool IsEmpty() const { return abc_lengths.empty(); }
};


// =============================================================================
// WaveOperator Base Class
// =============================================================================

/**
 * @class WaveOperator
 * @brief Base class for wave equation operators
 *
 * This class provides the interface for second-order time-dependent operators
 * used in seismic wave simulation. It uses a builder pattern for setup.
 *
 * The wave equation: M * d2u/dt2 + C * du/dt + K * u = f
 * where M is mass, C is damping, K is stiffness, f is external force
 */
class WaveOperator : public SecondOrderTimeDependentOperator {
public:
    WaveOperator(ParFiniteElementSpace& fes);
    virtual ~WaveOperator() = default;

    // -------------------------------------------------------------------------
    // Setup methods (builder pattern for chaining)
    // -------------------------------------------------------------------------

    /// Setup mass matrix (diagonal, stored as inverse for explicit solve)
    virtual WaveOperator& SetupMass() = 0;

    /// Setup stiffness operator
    virtual WaveOperator& SetupStiffness() = 0;

    /// Setup external force source
    virtual WaveOperator& SetupSource(PointSourceCollection& source) = 0;

    // -------------------------------------------------------------------------
    // Time integration interface
    // -------------------------------------------------------------------------

    /// Back to the state of a fresh operator: step 0, memory variables zero.
    virtual void ResetState();

    /// Explicit time stepping: compute dudt2 = M^{-1} * (f - K*u)
    ///
    /// The adjoint step is this one. For pure acoustic/elastic operators
    /// A^T = A. The viscoelastic ones' block map is not symmetric, with the
    /// memory coupling, but running the forward kernel backwards is the exact
    /// discrete transpose: the adjoint's memory recursion and stress term swap
    /// their one-point and two-point stencils relative to the forward, and the
    /// composite operator is the same because alpha, the Crank-Nicolson weight
    /// and the modulus are all diagonal and constant in time, so they commute.
    /// Verified to machine precision by
    /// test/unit/visco_adjoint_transpose_test.cpp, which also documents the
    /// derivation.
    ///
    /// That argument depends on the coefficients commuting. A scheme with a
    /// time-varying dt, or with state-dependent coefficients, would need an
    /// adjoint solve of its own -- the test above is what would catch it.
    virtual void ExplicitSolve(const ParGridFunction& u,
                               const ParGridFunction& dudt,
                               ParGridFunction& dudt2,
                               real_t dt) = 0;

    /// Stage A of ExplicitSolve: compute rhs_ = -K*u + source (LDOF, not
    /// summed over ranks, no mass inversion). Concrete operators expose the
    /// resulting `rhs_` via `Rhs()` so external callers (e.g. the coupled
    /// facade) can scatter surface-integral contributions into it before
    /// invoking `FinalizeAndApplyMass`.
    virtual void AssemblePreCouplingRHS(const ParGridFunction& u, real_t dt) {
        (void)u; (void)dt;
        MFEM_ABORT("operator does not implement AssemblePreCouplingRHS");
    }

    /// Stage B of ExplicitSolve: the sum over shared DOFs, then M⁻¹·rhs_.
    /// Must be called after AssemblePreCouplingRHS (and any external
    /// contributions into `Rhs()`).
    virtual void FinalizeAndApplyMass(const ParGridFunction& dudt,
                                      ParGridFunction& dudt2) {
        (void)dudt; (void)dudt2;
        MFEM_ABORT("operator does not implement FinalizeAndApplyMass");
    }

    /// Let the next mass inversion take the end of the step along in its own
    /// loop: v += weight * a, then this operator's Cerjan taper (of u over the
    /// taper's list). A scheme whose step ends that way arms it before its
    /// solve; a and v are then walked once, where the inversion, a corrector
    /// and a taper of their own walk them three times. Nothing in the solve after the
    /// inversion may read u, v, or a where the taper reaches: the coupled
    /// step reads the fluid's a on Gamma_fs, which is untapered
    /// (UntaperBoundary). An operator that cannot (one that inverts its mass
    /// another way, or still changes a after the inversion) leaves all of it,
    /// and the scheme does it itself: see TakeBackStepEnd.
    void CarryStepEnd(ParGridFunction& u, ParGridFunction& v, real_t weight) {
        step_end_u_ = &u;
        step_end_v_ = &v;
        step_end_weight_ = weight;
    }

    /// Withdraw CarryStepEnd; true when no inversion has taken it, and the
    /// scheme still has the corrector and the taper to do.
    bool TakeBackStepEnd() { return std::exchange(step_end_v_, nullptr) != nullptr; }

    /// a = m_inv rhs, and the end of the step a scheme asked to be carried
    /// along when `carry` (false when a is still to change), with `taper` the
    /// factor at every DOF or null. Public for nvcc.
    void InvertMass(const ParGridFunction& rhs, const ParGridFunction& m_inv,
                    const ParGridFunction* taper, ParGridFunction& a, bool carry);

    /// Access the internal `rhs_` ParGridFunction between the two stages.
    /// Used by the coupled facade to add fluid-solid boundary-integral
    /// contributions before they are summed over ranks. Returns nullptr for
    /// operators that don't expose a raw RHS buffer.
    virtual ParGridFunction* RhsPtr() { return nullptr; }
    virtual const ParGridFunction* RhsPtr() const { return nullptr; }

    // -------------------------------------------------------------------------
    // Query methods
    // -------------------------------------------------------------------------

    /// The sponge this operator damps with, or null when it has none.
    virtual const DampingConfig* SpongeConfig() const { return nullptr; }

    /// Apply Cerjan multiplicative taper to all state vectors.
    /// Called by the time integrator after each complete Newmark step, where
    /// the mass inversion has not applied it (CarryStepEnd).
    virtual void ApplyCerjanTaper(ParGridFunction& u,
                                   ParGridFunction& dudt,
                                   ParGridFunction& dudt2) {
        // Default: no-op
    }

    /// Leave the DOFs on the boundary faces of `bdr_attrs` undamped (taper
    /// 1). A coupled run calls it with Gamma_fs: the fluid reads u there and
    /// the solid phi_tt, and the run is reciprocal (fluid rows times w^2) only
    /// while a there stays the second difference of u, which the taper,
    /// scaling u, v and a apart, breaks. Measured: 2.2% between a pressure
    /// run and a force run with the side sponges across the interface, 5e-9
    /// with this; absorption against a far-sponge reference no worse.
    virtual void UntaperBoundary(const std::set<int>& /*bdr_attrs*/) {}

    /// Move what the operator holds to the device (integrators, geometry,
    /// mass, taper). Called once a GPU backend is active.
    virtual void DeviceInit() {}

    /// Whether a stiffness integrator carries attenuation memory variables.
    bool HasViscoelasticity() const { return AttenuationMemory() != nullptr; }

    // -------------------------------------------------------------------------
    // Checkpointing: the attenuation memory variables of the stiffness
    // integrators, in the integrator's own layout ([M ; strain_old], or
    // [mem ; strain_old] for the acoustic one), opaque to the caller
    // -------------------------------------------------------------------------

    /// Get size of attenuation state vector (0 if no attenuation)
    int AttenuationStateSize() const;

    /// Copy the memory variables out
    /// @param state Output vector (must be pre-sized to AttenuationStateSize())
    void GetAttenuationState(Vector& state) const;

    /// Copy them back in
    /// @param state Input vector (size must match AttenuationStateSize())
    void SetAttenuationState(const Vector& state);

    /// The live attenuation state itself, in the layout Get/Set pack, or
    /// nullptr without attenuation. Lets a checkpoint copy from and into it
    /// without a staging vector.
    Vector* AttenuationState() { return AttenuationMemory(); }

    /// Exchange the live attenuation state with `state` (same size) without
    /// copying. No-op without attenuation.
    void SwapAttenuationState(Vector& state);

    /// Step the transposed attenuation in the steps that follow (an adjoint
    /// sweep), or the forward one again. Only a fluid's differs: its memory
    /// relaxes the assembled right-hand side, r (R), whose transpose relaxes
    /// the stiffness input, K (r^T lambda), with the adjoint source left as it
    /// is. No-op without attenuation.
    void SetTransposedAttenuation(bool on);

    /// A term added to the assembled right-hand side after a fluid's
    /// relaxation and before the mass (FinalizeAndApplyMass), in the steps
    /// that follow: what a Born run's perturbed relaxation adds, which the
    /// scattered field's memory must not relax again. Empty clears it.
    void SetUnrelaxedTerm(std::function<void(Vector&)> term) { unrelaxed_term_ = std::move(term); }

    /// Read the old attenuation state from `old` in the steps that follow,
    /// leaving it as it is, and write the new one to the live state: a step
    /// that keeps the state it stepped from. nullptr steps in place again.
    void StepAttenuationFrom(const Vector* old);

    /// Expose the pre-inverted diagonal mass (one value per scalar DOF for
    /// acoustic, per vector VDOF for elastic) as a non-owning pointer.
    /// Returns nullptr for operator types that don't use a lumped mass.
    /// Consumed by fluid-solid coupling to add boundary-integral
    /// contributions to the acceleration without rebuilding the Newmark
    /// integrator: `a[i] += M_inv[i] · iface_rhs[i]`.
    virtual const ParGridFunction* InverseMassDiagonalPtr() const { return nullptr; }

    /// Print operator information
    virtual void PrintInfo(std::ostream& os = mfem::out) const;

    /// The Cerjan taper as the DOFs it reaches (factor < 1) and their factors.
    /// The sponge is a thin frame, so applying it over this list touches a
    /// fraction of the DOFs a dense pass did; a factor of 1 is exact either
    /// way. Rebuild it whenever the taper changes (setup, UntaperBoundary).
    void SetTaperList(const Vector& taper);
    /// u, v, a times the taper, over the list. Public, not protected: nvcc
    /// refuses an extended __host__ __device__ lambda in a non-public member.
    void ApplyTaperList(ParGridFunction& u, ParGridFunction& v, ParGridFunction& a) const;
    void ApplyTaperList(ParGridFunction& u) const;

protected:
    ParFiniteElementSpace& fes_;

    /// Step index the source is assembled at. **Deliberately has no accessor**,
    /// and adding one would be a trap: it is written and read inside a single
    /// `AssemblePreCouplingRHS`, so it is a local variable in a member's
    /// clothing. Its value describes "the last RHS this operator assembled",
    /// not "where the forward state is", and the two come apart two ways —
    /// an `AdjointSimulation` drives the *same* operator for its adjoint sweep,
    /// so every adjoint step overwrites this with a reverse-time index, and
    /// `RestoreCheckpoint` moves the state back in time without touching it.
    /// Measured while writing the acoustic source term: 1769 of 7600 backward
    /// snapshots would have read the wrong index, the first at forward step
    /// 7666 where this held 13. Anything outside an RHS assembly that needs the
    /// forward step must take it from the caller's own bookkeeping —
    /// `AdjointSimulation::current_forward_step_`, which `AdvanceForward`
    /// advances and `RestoreCheckpoint` restores from the checkpoint.
    int current_step_ = 0;
    bool has_cerjan_taper_ = false;

    /// The parallel assembly of the right-hand side.
    SharedDofSum shared_sum_;

    /// The velocity and weight a CarryStepEnd armed, before an inversion
    /// takes them; null when nothing is carried.
    ParGridFunction* CarriedVelocity() const { return step_end_v_; }
    real_t CarriedWeight() const { return step_end_weight_; }

    /// The stiffness integrators, whose actions AssembleDomainRHS sums. One
    /// at most carries attenuation.
    std::vector<std::unique_ptr<SEMIntegrator>> domain_integs_;

    /// The integrator that attenuates, or nullptr.
    SEMIntegrator* Attenuating() const;

    std::function<void(Vector&)> unrelaxed_term_;   ///< SetUnrelaxedTerm

private:
    Vector* AttenuationMemory() const;

    ParGridFunction* step_end_u_ = nullptr;  ///< see CarryStepEnd
    ParGridFunction* step_end_v_ = nullptr;
    real_t step_end_weight_ = 0.0;

    Array<int> taper_idx_;
    Vector taper_val_;
};

}  // namespace SEM

#endif  // SEM_OPERATOR_WAVE_OPERATOR_HPP
