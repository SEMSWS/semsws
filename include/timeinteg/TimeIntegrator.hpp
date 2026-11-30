// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TimeIntegrator.hpp
 * @brief Modern time integrators for wave equation
 *
 * This file provides explicit time integrators using MFEM:
 * - ExplicitTimeIntegrator: Base class
 * - NewmarkCentralDifference: Newmark-beta with beta=0, gamma=0.5
 *
 * Key features:
 * - Clean interface with Init/Step pattern
 * - Works with any WaveOperator
 *
 * Example usage:
 *   SEM::NewmarkCentralDifference integrator;
 *   integrator.Init(wave_op, 0.0, dt);
 *
 *   for (int n = 0; n < nt; n++) {
 *       integrator.Step(u, dudt, dudt2, t, dt);
 *   }
 */

#ifndef SEM_TIME_INTEGRATOR_HPP
#define SEM_TIME_INTEGRATOR_HPP

#include <mfem.hpp>
#include "operator/Operator.hpp"

#include <functional>
#include <initializer_list>
#include <memory>
#include <string>

namespace SEM {


using namespace mfem;

// =============================================================================
// ExplicitTimeIntegrator Base Class
// =============================================================================

/// One field a time step advances, and the operator it belongs to.
struct SchemeField {
    WaveOperator& op;
    ParGridFunction& u;
    ParGridFunction& v;
    ParGridFunction& a;
};

/**
 * @class ExplicitTimeIntegrator
 * @brief Base class for explicit time integrators
 *
 * Provides interface for time stepping of second-order ODEs:
 * M * d2u/dt2 = F(t, u, du/dt)
 */
class ExplicitTimeIntegrator {
public:
    virtual ~ExplicitTimeIntegrator() = default;

    /**
     * @brief Initialize the integrator
     * @param op Wave operator to use
     * @param t0 Initial time
     * @param dt Time step
     */
    virtual void Init(WaveOperator& op, real_t t0, real_t dt) = 0;

    /// The time unit the state is held in (simulation.scaling); the step
    /// arithmetic runs in it, the operator's time and dt stay in seconds.
    virtual void SetTimeUnit(real_t time_unit) = 0;

    /**
     * @brief One step of fields that share a time -- the scheme itself.
     *
     * Every caller goes through here: the single-domain Step, the coupled
     * fluid-solid step and the Born step. They differ only in `solve`, which
     * sets every field's `a` from the `u` and `v` the fields hold when it is
     * called -- ExplicitSolve, the staggered fluid -> interface -> solid
     * solve, the step with the Born secondary source. A scheme may call it
     * more than once a step (a Runge-Kutta stage each), with the stage state
     * in the fields, and may leave an update of v by a multiple of a, and the
     * taper, to the operator's mass inversion (WaveOperator::CarryStepEnd). `dt_loop` is
     * the step in the state's time unit; the operator's time is the caller's
     * to set before.
     */
    virtual void Advance(std::initializer_list<SchemeField> fields, real_t dt_loop,
                         const std::function<void()>& solve) const = 0;

    /**
     * @brief Advance solution by one time step
     * @param u Displacement (in/out)
     * @param dudt Velocity (in/out)
     * @param dudt2 Acceleration (out)
     * @param t_next Time at the end of this step, which the sources are
     *        evaluated at. The caller forms it as t0 + (k + 1) dt from the step
     *        index k, never by accumulating dt: a sum of dt drifts in single
     *        precision, and a replayed segment, which starts from t0 + k dt,
     *        would then see different source times than the pass it replays.
     * @param dt Time step
     */
    virtual void Step(ParGridFunction& u,
                      ParGridFunction& dudt,
                      ParGridFunction& dudt2,
                      real_t t_next, real_t dt) = 0;

    /// Get current step number
    int CurrentStep() const { return step_; }

    /**
     * @brief Put the integrator back where it was at @a step.
     *
     * `Init` leaves a latch set so that the first `Step` after it only zeroes
     * the state: it does not set the operator's time, assemble a right-hand
     * side or advance. So "step k" means "k calls have been made", and the
     * state at step 1 is the state at step 0.
     *
     * Restoring a checkpoint restores the fields, the attenuation state, the
     * step counter and the latch, so a replay from the step-0 checkpoint runs
     * the same no-op first step as the recorded pass.
     */
    virtual void RewindTo(int step) {
        step_ = step;
        first_step_ = (step == 0);
    }

protected:
    int step_ = 0;
    bool first_step_ = true;
};


// =============================================================================
// NewmarkCentralDifference
// =============================================================================

/**
 * @class NewmarkCentralDifference
 * @brief Newmark-beta method with beta=0, gamma=0.5 (central difference)
 *
 * This is an explicit, conditionally stable integrator.
 * Stability requires: dt <= CFL * h_min / c_max
 *
 * Update equations:
 *   u^{n+1} = u^n + dt * v^n + 0.5 * dt^2 * a^n
 *   v^{n+1/2} = v^n + 0.5 * dt * a^n
 *   a^{n+1} = M^{-1} * F(t^{n+1}, u^{n+1})
 *   v^{n+1} = v^{n+1/2} + 0.5 * dt * a^{n+1}
 */
class NewmarkCentralDifference : public ExplicitTimeIntegrator {
public:
    NewmarkCentralDifference() = default;

    void Init(WaveOperator& op, real_t t0, real_t dt) override;

    /// Step in units of `time_unit` seconds (simulation.scaling). Only the
    /// update arithmetic sees dt / time_unit; `t` and the dt handed to the
    /// operator stay in seconds, since the operator turns them into a step
    /// index. A power of two, so the scaled dt is exact.
    void SetTimeUnit(real_t time_unit) override { inv_time_unit_ = real_t(1) / time_unit; }

    /// u += dt v + dt^2/2 a, v += dt/2 a; solve(); v += dt/2 a; Cerjan taper
    /// -- each on every field, in that order. The corrector and the taper ride
    /// on the operator's mass inversion, at the end of its solve
    /// (WaveOperator::CarryStepEnd).
    void Advance(std::initializer_list<SchemeField> fields, real_t dt_loop,
                 const std::function<void()>& solve) const override;

    void Step(ParGridFunction& u,
              ParGridFunction& dudt,
              ParGridFunction& dudt2,
              real_t t_next, real_t dt) override;

private:
    WaveOperator* op_ = nullptr;
    real_t inv_time_unit_ = 1.0;
};


/// The integrator `simulation.time_scheme` names (TimeSchemeNames()), with
/// the state held in `time_unit` (1 for SI). Refuses an unknown name.
std::unique_ptr<ExplicitTimeIntegrator> CreateTimeScheme(const std::string& name,
                                                         real_t time_unit = 1);

}  // namespace SEM

#endif  // SEM_TIME_INTEGRATOR_HPP
