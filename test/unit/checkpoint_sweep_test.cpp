// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file checkpoint_sweep_test.cpp
 * @brief The checkpoint sweep against the optimum found by dynamic programming
 *
 * A model run follows the actions: the forward state is a step number, a slot
 * holds one. Every step is reversed once, from the last to the first, with the
 * forward state there; a slot is read only for the state it holds and none
 * beyond the given count is used. The forward steps are the fewest possible,
 * and so are the saves among the sweeps that attain them: both from a
 * recursion over the first split of a segment, which knows nothing of binomials.
 *
 * Then tens of thousands of slots, which checkpoints.memory_mb asks for on a
 * long record and where products of the binomials leave 32 bits.
 */

#include "checkpoint/CheckpointSweep.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace SEM;

namespace {

int failures = 0;

void Expect(bool ok, int steps, int slots, const char* what) {
    if (ok) { return; }
    std::printf("steps %d slots %d: %s\n", steps, slots, what);
    ++failures;
}

struct Cost {
    std::int64_t forward = 0, saves = 0;
    bool operator<(const Cost& o) const {
        return std::pair(forward, saves) < std::pair(o.forward, o.saves);
    }
    bool operator==(const Cost& o) const {
        return forward == o.forward && saves == o.saves;
    }
};

/// What a sweep does, checked as it goes.
Cost Follow(int steps, int slots) {
    std::vector<int> held(slots < steps ? slots : steps, -1);
    int at = 0, to_reverse = steps, begun = 0;
    Cost c;
    CheckpointSweepActions act;
    act.advance = [&](int from, int to, bool recording) {
        Expect(from == at && to > from && to < steps, steps, slots, "advance");
        Expect(recording == (begun == 0), steps, slots, "recording");
        c.forward += to - from;
        at = to;
    };
    act.save = [&](int slot) {
        Expect(slot >= 0 && slot < static_cast<int>(held.size()), steps, slots, "slot");
        held.at(slot) = at;
        ++c.saves;
    };
    act.restore = [&](int slot) {
        const int step = held.at(slot);
        Expect(step >= 0 && step < to_reverse, steps, slots, "restore of a useful state");
        Expect(step != at, steps, slots, "restore of the state at hand");
        at = step;
    };
    act.begin_adjoint = [&] {
        Expect(begun++ == 0 && at == steps - 1, steps, slots, "begin_adjoint");
    };
    act.adjoint_step = [&](int step) {
        Expect(begun == 1 && step == at && step == to_reverse - 1, steps, slots,
               "reversal out of order");
        to_reverse = step;
    };
    RunCheckpointSweep(steps, slots, act);
    Expect(to_reverse == 0, steps, slots, "steps left to reverse");
    Expect(c.forward == CheckpointForwardSteps(steps, slots), steps, slots, "the count");
    return c;
}

/// Every (steps, slots) of a grid: best[s][n] is the cheapest sweep of n steps
/// from a state held in one of s slots. The first advance is m steps; the rest
/// are reversed with a slot less -- none, if it is one step -- and the m from
/// the state again.
void Grid(int max_steps, int max_slots) {
    std::vector<std::vector<Cost>> best(max_slots + 1, std::vector<Cost>(max_steps + 1));
    for (int s = 1; s <= max_slots; ++s) {
        for (int n = 2; n <= max_steps; ++n) {
            Cost b{INT64_MAX, 0};
            for (int m = s == 1 ? n - 1 : 1; m < n; ++m) {
                Cost c{m + best[s][m].forward, best[s][m].saves};
                if (n - m > 1) {
                    c.forward += best[s - 1][n - m].forward;
                    c.saves += 1 + best[s - 1][n - m].saves;
                }
                if (c < b) { b = c; }
            }
            best[s][n] = b;
        }
        for (int n = 1; n <= max_steps; ++n) {
            Cost want = best[s][n];
            if (n > 1) { ++want.saves; }   // the initial state
            Expect(Follow(n, s) == want, n, s, "not the cheapest sweep");
        }
    }
}

/// The minimum in long double.
std::int64_t Reference(std::int64_t steps, std::int64_t slots) {
    std::int64_t reps = 0;
    long double range = 1;
    while (range < steps) {
        ++reps;
        range = range * (reps + slots) / reps;
    }
    return reps * steps - static_cast<std::int64_t>(range * reps / (slots + 1));
}

void Large(int steps, int slots) {
    Expect(Follow(steps, slots).forward == Reference(steps, slots), steps, slots,
           "not the fewest forward steps");
}

void Refused(int steps, int slots) {
    try {
        RunCheckpointSweep(steps, slots, {});
    } catch (const std::invalid_argument&) {
        return;
    }
    Expect(false, steps, slots, "accepted");
}

}  // namespace

int main() {
    Grid(160, 24);
    Large(100000, 60000);   // beta(s, 2) ~ 1.8e9, its products beyond 32 bits
    Large(200000, 50000);
    Large(1000000, 47000);
    Large(1000000, 2000000000);
    Large(3600, 40);        // the ordinary case
    Large(5000, 1);
    Large(100000, 2);
    Refused(0, 1);
    Refused(1, 0);
    // The count alone, where the run would be long: n (n - 1) / 2 with one slot.
    Expect(CheckpointForwardSteps(50000000, 1) == 1249999975000000LL, 50000000, 1,
           "the count");
    if (failures == 0) { std::printf("checkpoint_sweep_test: all checks passed\n"); }
    return failures == 0 ? 0 : 1;
}
