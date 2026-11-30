// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FieldPercentile.hpp
 * @brief The P-th percentile of |x| over a field spread across ranks.
 *
 * Shared by the tools that take a threshold from a distribution rather than
 * from its maximum: clip_field (the clip level), precondition_gradient (the
 * water level, when it is not measured from max|H|) and smooth_kernel (the
 * clip before smoothing). One definition of "the 95th percentile": entry
 * round(P/100 * (n-1)) of the sorted values. What the values are is the
 * caller's: the first two pass the unfrozen element-local values, so a node
 * counts once per element that has it, and smooth_kernel the unfrozen true
 * DOFs, so it counts once.
 */

#ifndef SEM_COMMON_FIELD_PERCENTILE_HPP
#define SEM_COMMON_FIELD_PERCENTILE_HPP

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace SEM {

/// Collective on `comm`. `data` holds this rank's `n_local` values; the
/// result is the same on every rank, and 0 when no rank holds any value.
///
/// The entry is found without gathering the field: a non-negative IEEE value
/// orders as its bit pattern does, so a bisection on the pattern, counting at
/// each step how many values lie at or below it, lands on exactly the value
/// the sort would put at position k. One reduction of a count per bit, where
/// gathering put every value on rank 0 and overflowed int displacements past
/// 2^31 values.
inline mfem::real_t PercentileOfAbs(const mfem::real_t* data, int n_local,
                                    mfem::real_t percentile, MPI_Comm comm) {
    using Bits = std::conditional_t<sizeof(mfem::real_t) == 8, std::uint64_t, std::uint32_t>;
    std::vector<Bits> bits(static_cast<std::size_t>(std::max(n_local, 0)));
    Bits local_max = 0;
    for (int i = 0; i < n_local; i++) {
        const mfem::real_t a = std::abs(data[i]);
        std::memcpy(&bits[i], &a, sizeof(a));
        local_max = std::max(local_max, bits[i]);
    }
    long long n = n_local, total = 0;
    MPI_Allreduce(&n, &total, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (total == 0) { return 0.0; }
    long long k = std::llround((percentile / 100.0) * static_cast<double>(total - 1));
    k = std::max(0LL, std::min(k, total - 1));

    unsigned long long hi_l = local_max, hi = 0;
    MPI_Allreduce(&hi_l, &hi, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    // The smallest pattern with more than k values at or below it. Each step
    // keeps the side of the split the answer is on, so a value ruled out is
    // not looked at again; `below` counts the ones ruled out beneath it.
    unsigned long long lo = 0;
    auto first = bits.begin(), last = bits.end();
    long long below = 0;
    while (lo < hi) {
        const unsigned long long mid = lo + (hi - lo) / 2;
        const auto split = std::partition(first, last,
                                          [mid](Bits b) { return b <= mid; });
        long long at_or_below = below + (split - first), all = 0;
        MPI_Allreduce(&at_or_below, &all, 1, MPI_LONG_LONG, MPI_SUM, comm);
        if (all > k) {
            hi = mid;
            last = split;
        } else {
            lo = mid + 1;
            first = split;
            below = at_or_below;
        }
    }
    const Bits found = static_cast<Bits>(lo);
    mfem::real_t threshold;
    std::memcpy(&threshold, &found, sizeof(threshold));
    return threshold;
}

}  // namespace SEM

#endif  // SEM_COMMON_FIELD_PERCENTILE_HPP
