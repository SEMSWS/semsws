// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CheckpointSweep.hpp
 * @brief The forward and adjoint sweeps over a fixed number of checkpoints
 *
 * The adjoint needs the forward states in reverse order and there is room for
 * `slots` of them, so the rest are recomputed. With s slots and no step
 * advanced more than r times, beta(s, r) = C(s + r, s) steps can be reversed,
 * and the fewest forward steps that reverse n of them are
 *
 *     t(n, s) = r n - beta(s + 1, r - 1),    beta(s, r-1) < n <= beta(s, r)
 *
 * (Griewank 1992, Optim. Methods Softw. 1, 35-54; Griewank & Walther 2000,
 * ACM TOMS 26, 19-45). The sweep attains it, with the fewest saves any
 * sweep that attains it can have.
 */

#ifndef SEM_CHECKPOINT_SWEEP_HPP
#define SEM_CHECKPOINT_SWEEP_HPP

#include <cstdint>
#include <functional>

namespace SEM {

/// What a run does at each point of the sweep. `slot` is below `slots`.
struct CheckpointSweepActions {
    /// Step the forward state from `from` to `to`. `recording` is true on the
    /// first pass over the steps, the one that records the synthetics; every
    /// later one replays from a checkpoint.
    std::function<void(int from, int to, bool recording)> advance;
    std::function<void(int slot)> save;
    std::function<void(int slot)> restore;
    /// Once, with the forward state at the last step: the residual and the
    /// adjoint sources can be built.
    std::function<void()> begin_adjoint;
    /// The adjoint of `step`, with the forward state there: every step from
    /// the last to the first, the last one straight after begin_adjoint.
    std::function<void(int step)> adjoint_step;
};

/// Sweep over `steps` time steps with `slots` checkpoints, from the forward
/// state at step 0. Throws std::invalid_argument unless both are positive.
void RunCheckpointSweep(int steps, int slots, const CheckpointSweepActions& act);

/// The forward steps that sweep advances, the first pass included.
std::int64_t CheckpointForwardSteps(int steps, int slots);

}  // namespace SEM

#endif  // SEM_CHECKPOINT_SWEEP_HPP
