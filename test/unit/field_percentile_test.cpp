// SPDX-License-Identifier: GPL-3.0-or-later
// field_percentile_test -- PercentileOfAbs against a gather and a sort.
//
// The percentile is a bisection on the values' bit patterns, which must land
// on exactly the entry a gather and sort picks: same value, not one near it.
// Checked
// at several percentiles, with repeated values, negative values, zeros, an
// empty rank and a field held by one rank alone, on whatever rank count the
// test is launched with.

#include "common/FieldPercentile.hpp"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using mfem::real_t;

namespace {

/// The old definition: every value on every rank, sorted, entry
/// round(P/100 * (n-1)).
real_t BySort(const std::vector<real_t>& local, real_t percentile, MPI_Comm comm) {
    int nprocs = 1;
    MPI_Comm_size(comm, &nprocs);
    int n = static_cast<int>(local.size());
    std::vector<int> counts(nprocs), displs(nprocs);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    int total = 0;
    for (int p = 0; p < nprocs; p++) { displs[p] = total; total += counts[p]; }
    std::vector<real_t> all(total);
    MPI_Allgatherv(local.data(), n, MFEM_MPI_REAL_T, all.data(), counts.data(),
                   displs.data(), MFEM_MPI_REAL_T, comm);
    if (total == 0) { return 0.0; }
    for (real_t& v : all) { v = std::abs(v); }
    std::sort(all.begin(), all.end());
    long k = std::lround((percentile / 100.0) * (total - 1));
    k = std::max(0L, std::min<long>(k, total - 1));
    return all[k];
}

void Check(const std::vector<real_t>& local, MPI_Comm comm, const char* what) {
    for (real_t p : {0.0, 1.0, 37.5, 50.0, 95.0, 99.0, 100.0}) {
        const real_t got = PercentileOfAbs(local.data(), static_cast<int>(local.size()),
                                           p, comm);
        const real_t want = BySort(local, p, comm);
        if (got != want) {
            std::printf("%s, P = %g: %.17g, the sort gives %.17g\n", what,
                        static_cast<double>(p), static_cast<double>(got),
                        static_cast<double>(want));
        }
        REQUIRE(got == want);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    std::mt19937 gen(1234u + static_cast<unsigned>(rank));
    std::normal_distribution<double> normal(0.0, 3.0);

    // Spread values of both signs, a different count on each rank.
    std::vector<real_t> spread(200 + 37 * rank);
    for (real_t& v : spread) { v = static_cast<real_t>(normal(gen)); }
    Check(spread, comm, "spread");

    // Few distinct values, many repeats, zeros among them.
    std::vector<real_t> ties(150);
    for (size_t i = 0; i < ties.size(); i++) {
        ties[i] = static_cast<real_t>(static_cast<int>((i + rank) % 5) - 2);
    }
    Check(ties, comm, "ties");

    // Everything on rank 0, nothing elsewhere.
    std::vector<real_t> one_rank;
    if (rank == 0) { one_rank = {5.0, -1.0, 3.0, 0.5}; }
    Check(one_rank, comm, "one rank");

    // No values anywhere.
    Check({}, comm, "empty");

    if (rank == 0) { std::printf("field_percentile_test: ok\n"); }
    MPI_Finalize();
    return 0;
}
