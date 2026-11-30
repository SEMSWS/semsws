// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OwnedGather.hpp
 * @brief Collect on rank 0 one value per point from the rank that owns it.
 *
 * The snapshot writers sample a field at a fixed set of points, each
 * evaluated by one rank. Ownership does not change during a run, so it is set
 * up once here, and each snapshot sends only the values a rank owns.
 */
#pragma once

#include <mpi.h>

#include <cstddef>
#include <type_traits>
#include <vector>

namespace SEM {

class OwnedGather {
public:
    /// `owner[p]` is the rank that evaluates point p, or negative for a point
    /// no rank holds. The same array on every rank.
    void Setup(const std::vector<int>& owner, MPI_Comm comm) {
        comm_ = comm;
        MPI_Comm_rank(comm, &rank_);
        int nranks = 1;
        MPI_Comm_size(comm, &nranks);
        npts_ = owner.size();
        mine_.clear();
        points_of_.assign(rank_ == 0 ? nranks : 0, {});
        for (std::size_t p = 0; p < owner.size(); ++p) {
            if (owner[p] < 0 || owner[p] >= nranks) { continue; }
            if (owner[p] == rank_) { mine_.push_back(static_cast<int>(p)); }
            if (rank_ == 0) { points_of_[owner[p]].push_back(static_cast<int>(p)); }
        }
        ready_ = true;
    }

    bool Ready() const { return ready_; }

    /// The points this rank owns, ascending: the order Gather expects.
    const std::vector<int>& Mine() const { return mine_; }

    /// `packed` holds `ncomp` blocks of Mine().size() values. On rank 0 `out`
    /// becomes `ncomp` blocks of one value per point, in point order, zero at
    /// a point no rank owns; elsewhere it is left empty.
    template <class T>
    void Gather(const std::vector<T>& packed, int ncomp, std::vector<T>& out) const {
        static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>,
                      "OwnedGather: double or float");
        const MPI_Datatype type = std::is_same_v<T, double> ? MPI_DOUBLE : MPI_FLOAT;
        std::vector<int> counts, displs;
        std::vector<T> recv;
        if (rank_ == 0) {
            counts.resize(points_of_.size());
            displs.resize(points_of_.size());
            int total = 0;
            for (std::size_t r = 0; r < points_of_.size(); ++r) {
                counts[r] = ncomp * static_cast<int>(points_of_[r].size());
                displs[r] = total;
                total += counts[r];
            }
            recv.resize(static_cast<std::size_t>(total));
        }
        MPI_Gatherv(packed.data(), static_cast<int>(packed.size()), type,
                    recv.data(), counts.data(), displs.data(), type, 0, comm_);
        out.clear();
        if (rank_ != 0) { return; }
        out.assign(static_cast<std::size_t>(ncomp) * npts_, T(0));
        for (std::size_t r = 0; r < points_of_.size(); ++r) {
            const std::vector<int>& pts = points_of_[r];
            const T* block = recv.data() + displs[r];
            for (int k = 0; k < ncomp; ++k) {
                for (std::size_t i = 0; i < pts.size(); ++i) {
                    out[static_cast<std::size_t>(k) * npts_ + pts[i]] =
                        block[static_cast<std::size_t>(k) * pts.size() + i];
                }
            }
        }
    }

private:
    MPI_Comm comm_ = MPI_COMM_NULL;
    int rank_ = 0;
    std::size_t npts_ = 0;
    bool ready_ = false;
    std::vector<int> mine_;
    std::vector<std::vector<int>> points_of_;   ///< rank 0 only
};

}  // namespace SEM
