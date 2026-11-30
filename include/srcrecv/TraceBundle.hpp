// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TraceBundle.hpp
 * @brief The receiver traces of one measurement type that a rank asked for.
 *
 * A cross-correlation measurement pairs two receivers that need not live on the
 * same MPI rank, so the CC misfit cannot work from `ReceiverArray` alone: there
 * each rank holds only the receivers it owns (`ReceiverData::IsLocal()`), and
 * the non-local ones carry no storage at all.
 *
 * `ReceiverArray::ExchangeTraces()` therefore copies the traces a rank asks
 * for into a bundle, from the ranks that own them. It is a **separate** buffer on purpose; filling the non-local
 * `ReceiverData` objects is the obvious shortcut and is wrong for two reasons.
 *
 * Recording is guarded by `IsLocal()` but `ResetData()` keys on
 * `HasDataStorage()`, so a non-local receiver's storage would be reset and
 * never recorded. And it would make the copies permanent. A bundle is a local
 * value holding
 * only what its rank asked for, and it dies when the computation that asked
 * finishes; `ReceiverData` storage lives as long as the `ReceiverArray`, i.e.
 * across every forward replay and the whole backward sweep.
 * Output is no exception: `GatherTraces()` hands rank 0 one bundle per type,
 * and the HDF5 and SU writers read those directly, so storage in a
 * `ReceiverData` means the receiver was recorded on that rank, on every rank.
 *
 * Layout. One contiguous block per receiver, component-major:
 *
 *     offset(slot, c) = (slot * ncomp + c) * nt
 *
 * so a single component's time series is `nt` contiguous samples — the shape
 * `CrossCorrelation::AddSignal()` takes, and the same column-major order MFEM's
 * `DenseMatrix` already uses, which makes packing a memcpy rather than a
 * transpose.
 *
 * Keyed by receiver id, never by index: ranks own disjoint subsets, so the
 * concatenation order of the underlying Alltoallv is an artefact of rank order
 * and carries no meaning. Ids are stored ascending so iteration is
 * deterministic and identical on every rank.
 *
 * A receiver that no rank owns — outside the mesh, or filtered by domain type —
 * is simply absent. Callers must check `Contains()` rather than assume every
 * configured receiver is present.
 *
 * Duplicate ids are rejected: `PointFinder` returns one owner rank per
 * receiver, so a duplicate means a locator bug, and it would double that
 * trace in every sum built from the bundle.
 */

#ifndef SEM_TRACE_BUNDLE_HPP
#define SEM_TRACE_BUNDLE_HPP

#include <mfem.hpp>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common/Types.hpp"

namespace SEM {

using mfem::real_t;

class TraceBundle {
public:
    TraceBundle() = default;

    /**
     * @brief Take ownership of a packed trace set.
     *
     * @param type  measurement type these traces were recorded for
     * @param nt    samples per trace
     * @param ncomp components per receiver (1 for PS, space_dim otherwise)
     * @param ids   receiver ids, one per trace block; need not be sorted
     * @param data  ids.size() * ncomp * nt reals, blocks ordered to match `ids`
     *
     * Blocks are reordered to ascending id, so `data` is consumed rather than
     * referenced.
     */
    TraceBundle(ReceiverType type, int nt, int ncomp,
                std::vector<int> ids, std::vector<real_t> data);

    ReceiverType Type() const { return type_; }
    int NumSamples() const { return nt_; }
    int NumComponents() const { return ncomp_; }
    int NumTraces() const { return static_cast<int>(ids_.size()); }
    bool Empty() const { return ids_.empty(); }

    /// Receiver ids present, ascending.
    const std::vector<int>& Ids() const { return ids_; }

    bool Contains(int receiver_id) const {
        return id_to_slot_.find(receiver_id) != id_to_slot_.end();
    }

    /**
     * @brief `nt` contiguous samples for one (receiver, component).
     * @return nullptr when the receiver is absent from the bundle.
     *
     * Aborts on an out-of-range component: that is a caller bug, whereas an
     * absent receiver is a legitimate runtime state.
     */
    const real_t* Trace(int receiver_id, int component) const;

    /// Single sample, for tests and diagnostics. Prefer Trace() in hot paths.
    real_t At(int receiver_id, int step, int component) const;

    /// Bytes held, for memory reporting.
    size_t SizeInBytes() const { return data_.size() * sizeof(real_t); }

private:
    ReceiverType type_ = ReceiverType::Pressure;
    int nt_ = 0;
    int ncomp_ = 0;
    std::vector<int> ids_;              // ascending
    std::vector<real_t> data_;          // [n_traces][ncomp][nt]
    std::map<int, int> id_to_slot_;     // receiver id -> block index
};

}  // namespace SEM

#endif  // SEM_TRACE_BUNDLE_HPP
