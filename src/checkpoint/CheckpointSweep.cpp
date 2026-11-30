// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CheckpointSweep.cpp
 * @brief The optimal sweep, as a stack of open segments
 */

#include "checkpoint/CheckpointSweep.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace SEM {

namespace {

/// beta(s, r) = C(s + r, s), zero if either is negative. Exact in 64 bits for
/// every value met here: beta(s, r-1) is below an int count of steps.
std::int64_t Beta(std::int64_t s, std::int64_t r) {
    if (s < 0 || r < 0) { return 0; }
    const std::int64_t k = std::min(s, r), m = std::max(s, r);
    std::int64_t c = 1;
    for (std::int64_t i = 1; i <= k; ++i) { c = c * (m + i) / i; }
    return c;
}

/// The r with beta(s, r-1) < n <= beta(s, r): how often a step of n is
/// advanced at most, with s slots.
std::int64_t Repetitions(std::int64_t n, std::int64_t s) {
    std::int64_t r = 0;
    for (std::int64_t b = 1; b < n; b = b * (s + r) / r) { ++r; }
    return r;
}

/// How far to advance from the start of a segment of n >= 2 steps, held in a
/// slot, before the next checkpoint goes into one of the s - 1 other slots.
///
/// The m steps advanced over are reversed later, after one repetition, so any
/// m with
///     beta(s,   r-2) <= m     <= beta(s,   r-1)
///     beta(s-1, r-1) <= n - m <= beta(s-1, r)
/// is optimal in forward steps. Both lower bounds together leave
/// `extra` = n - beta(s, r-1) steps to share out, those that r repetitions
/// rather than r - 1 are spent on. A segment is saved max(beta(s-1, r-1),
/// extra) times, so the sum over the two parts is least when neither part's
/// share exceeds its beta while the other's is short of its own: the first
/// takes its beta(s-1, r-2), and more only when the second, at most
/// beta(s-2, r), is full.
///
/// The r iterations above stay below the steps advanced, m >= beta(s, r-2).
std::int64_t Split(std::int64_t n, std::int64_t s) {
    const std::int64_t r = Repetitions(n, s);
    const std::int64_t extra = n - Beta(s, r - 1);
    const std::int64_t share =
        std::min(extra, std::max(Beta(s - 1, r - 2), extra - Beta(s - 2, r)));
    return std::max<std::int64_t>(1, Beta(s, r - 2) + share);
}

void Check(int steps, int slots) {
    if (steps < 1 || slots < 1) {
        throw std::invalid_argument("checkpoint sweep: " + std::to_string(steps)
            + " steps with " + std::to_string(slots) + " checkpoints");
    }
}

}  // namespace

void RunCheckpointSweep(int steps, int slots, const CheckpointSweepActions& act) {
    Check(steps, slots);
    // Steps [begin, end) still to reverse, the state at `begin` in the slot
    // of the segment's own index. They abut, the last one on top.
    struct Segment { int begin, end; };
    std::vector<Segment> open{{0, steps}};
    int at = 0;              // the step the forward state is at
    bool recording = true;   // until the first adjoint step

    if (steps > 1) { act.save(0); }
    while (!open.empty()) {
        const int slot = static_cast<int>(open.size()) - 1;
        Segment& seg = open.back();
        if (at != seg.begin) {
            act.restore(slot);
            at = seg.begin;
        }
        const int length = seg.end - seg.begin;
        if (length > 1) {
            const int next = at + static_cast<int>(Split(length, slots - slot));
            act.advance(at, next, recording);
            at = next;
            const Segment rest{next, seg.end};
            seg.end = next;
            if (rest.end - rest.begin > 1) {
                act.save(slot + 1);
                open.push_back(rest);
                continue;
            }
        } else {
            open.pop_back();
        }
        if (recording) {
            recording = false;
            act.begin_adjoint();
        }
        act.adjoint_step(at);
    }
}

std::int64_t CheckpointForwardSteps(int steps, int slots) {
    Check(steps, slots);
    const std::int64_t r = Repetitions(steps, slots);
    return r * steps - Beta(std::int64_t(slots) + 1, r - 1);
}

}  // namespace SEM
