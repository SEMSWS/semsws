// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TraceBundle.cpp
 * @brief Packed all-ranks trace store (see TraceBundle.hpp).
 */

#include "srcrecv/TraceBundle.hpp"

#include <algorithm>
#include <numeric>

namespace SEM {

TraceBundle::TraceBundle(ReceiverType type, int nt, int ncomp,
                         std::vector<int> ids, std::vector<real_t> data)
    : type_(type), nt_(nt), ncomp_(ncomp) {
    MFEM_VERIFY(nt_ >= 0 && ncomp_ >= 0,
        "TraceBundle: negative nt (" << nt_ << ") or ncomp (" << ncomp_ << ")");

    const size_t block = static_cast<size_t>(ncomp_) * nt_;
    MFEM_VERIFY(data.size() == ids.size() * block,
        "TraceBundle: data holds " << data.size() << " reals but "
        << ids.size() << " ids x " << ncomp_ << " components x " << nt_
        << " samples needs " << ids.size() * block);

    // Sort blocks by receiver id so every rank iterates in the same order.
    // The incoming order is whatever the exchange's rank-major concatenation
    // produced, which carries no meaning. The blocks are permuted in place,
    // one cycle at a time through a single block of scratch: the bundle can be
    // every trace of a run (output gathering asks for all of them on rank 0),
    // and a sorted copy beside the incoming one would hold them twice.
    std::vector<int> order(ids.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&ids](int l, int r) { return ids[l] < ids[r]; });

    ids_.resize(ids.size());
    for (size_t slot = 0; slot < order.size(); ++slot) {
        ids_[slot] = ids[static_cast<size_t>(order[slot])];
    }

    // Slot s takes the block that arrived at order[s].
    data_ = std::move(data);
    std::vector<char> placed(order.size(), 0);
    std::vector<real_t> held(block);
    auto at = [&](size_t slot) { return data_.begin() + slot * block; };
    for (size_t start = 0; block > 0 && start < order.size(); ++start) {
        if (placed[start] || order[start] == static_cast<int>(start)) continue;
        std::copy(at(start), at(start) + block, held.begin());
        size_t slot = start;
        for (;;) {
            placed[slot] = 1;
            const size_t from = static_cast<size_t>(order[slot]);
            if (from == start) {
                std::copy(held.begin(), held.end(), at(slot));
                break;
            }
            std::copy(at(from), at(from) + block, at(slot));
            slot = from;
        }
    }

    for (size_t slot = 0; slot < ids_.size(); ++slot) {
        // A duplicate id means two ranks both claimed the same receiver as
        // local. Left alone that silently doubles the trace in any sum built
        // from the bundle, so reject it here rather than debug it downstream.
        const auto inserted =
            id_to_slot_.emplace(ids_[slot], static_cast<int>(slot));
        MFEM_VERIFY(inserted.second,
            "TraceBundle: receiver id " << ids_[slot] << " appears twice; "
            "more than one rank reported it as local");
    }
}

const real_t* TraceBundle::Trace(int receiver_id, int component) const {
    MFEM_VERIFY(component >= 0 && component < ncomp_,
        "TraceBundle::Trace: component " << component
        << " outside [0, " << ncomp_ << ")");

    const auto it = id_to_slot_.find(receiver_id);
    if (it == id_to_slot_.end()) return nullptr;

    const size_t offset =
        (static_cast<size_t>(it->second) * ncomp_ + component) * nt_;
    return data_.data() + offset;
}

real_t TraceBundle::At(int receiver_id, int step, int component) const {
    MFEM_VERIFY(step >= 0 && step < nt_,
        "TraceBundle::At: step " << step << " outside [0, " << nt_ << ")");
    const real_t* trace = Trace(receiver_id, component);
    MFEM_VERIFY(trace != nullptr,
        "TraceBundle::At: receiver id " << receiver_id
        << " is not present in the bundle");
    return trace[step];
}

}  // namespace SEM
