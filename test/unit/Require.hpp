// SPDX-License-Identifier: GPL-3.0-or-later
// Require.hpp — the assertion the unit tests are written against.
//
// Each unit test is a standalone executable that returns non-zero on failure,
// so it needs an assertion of its own; twenty-four of them defined the same
// one. Two spellings had grown: a serial form calling std::exit(1) and an MPI
// form that printed the rank and called MPI_Abort. Both are needed, and which
// one is needed is a property of the run rather than of the file, so this
// header decides at the point of failure instead of at the top of the file.
//
// Aborting the job matters under MPI: a rank that exits alone leaves the
// others waiting in the next collective, and the test hangs rather than
// failing.

#ifndef SEM_TEST_REQUIRE_HPP
#define SEM_TEST_REQUIRE_HPP

// Not every unit test links MPI -- the mesh tools are serial -- so the rank
// prefix and the abort are there only when it does.
#if defined(__has_include)
#  if __has_include(<mpi.h>)
#    include <mpi.h>
#    define SEM_TEST_HAVE_MPI 1
#  endif
// Same reasoning for mfem: SemTestTol below needs to know how wide real_t is,
// and the mesher's tests are built without it.
#  if __has_include(<mfem.hpp>)
#    include <mfem.hpp>
#    define SEM_TEST_HAVE_MFEM 1
#  endif
#endif

#include <cmath>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace sem_test {

/// Report and end the run. Never returns.
inline void Fail(const char* file, int line, const char* message) {
    bool in_mpi = false;
#ifdef SEM_TEST_HAVE_MPI
    // Both are legal before MPI_Init, which is why a serial test that happens
    // to link MPI can share this.
    int mpi_ready = 0, mpi_done = 0;
    MPI_Initialized(&mpi_ready);
    MPI_Finalized(&mpi_done);
    in_mpi = mpi_ready && !mpi_done;
#endif

    if (in_mpi) {
#ifdef SEM_TEST_HAVE_MPI
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        std::fprintf(stderr, "[rank %d] FAIL %s:%d: %s\n", rank, file, line,
                     message);
#endif
    } else {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, message);
    }
    std::fflush(stderr);

#ifdef SEM_TEST_HAVE_MPI
    if (in_mpi) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif
    std::exit(1);
}

/// Report a numeric miss with both values, then end the run.
inline void FailNear(const char* file, int line, const char* expr,
                     double got, double want, double diff, double tol) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%s = %.17g, expected %.17g (|diff| = %.3e > %.3e)",
                  expr, got, want, diff, tol);
    Fail(file, line, buf);
}

}  // namespace sem_test

#define REQUIRE(expr) do { \
    if (!(expr)) { ::sem_test::Fail(__FILE__, __LINE__, #expr); } \
} while (0)

/// Absolute tolerance.
#define REQUIRE_NEAR(a, b, tol) do { \
    const double va_ = static_cast<double>(a); \
    const double vb_ = static_cast<double>(b); \
    const double d_  = std::fabs(va_ - vb_); \
    if (!(d_ <= static_cast<double>(tol))) { \
        ::sem_test::FailNear(__FILE__, __LINE__, #a, va_, vb_, d_, \
                             static_cast<double>(tol)); \
    } \
} while (0)

/// Relative tolerance with an absolute floor, for quantities that pass
/// through zero.
#define REQUIRE_NEAR_MIX(a, b, rel_tol, abs_tol) do { \
    const double va_ = static_cast<double>(a); \
    const double vb_ = static_cast<double>(b); \
    const double d_  = std::fabs(va_ - vb_); \
    const double den_ = std::fmax(std::fabs(va_), std::fabs(vb_)); \
    if (d_ > static_cast<double>(abs_tol) \
        && d_ > static_cast<double>(rel_tol) * den_) { \
        ::sem_test::FailNear(__FILE__, __LINE__, #a, va_, vb_, d_, \
                             static_cast<double>(rel_tol) * den_); \
    } \
} while (0)

#define REQUIRE_NEAR_REL(a, b, tol) REQUIRE_NEAR_MIX(a, b, tol, 1e-6)


/// Inclusive range.
#define REQUIRE_BETWEEN(v, lo, hi) do { \
    const double v_ = static_cast<double>(v); \
    if (!(v_ >= static_cast<double>(lo) && v_ <= static_cast<double>(hi))) { \
        char buf_[256]; \
        std::snprintf(buf_, sizeof(buf_), "%s = %.6g not in [%.6g, %.6g]", \
                      #v, v_, static_cast<double>(lo), \
                      static_cast<double>(hi)); \
        ::sem_test::Fail(__FILE__, __LINE__, buf_); \
    } \
} while (0)

/// Agreement to a percentage of the second value.
#define REQUIRE_WITHIN(a, b, percent) do { \
    const double va_ = static_cast<double>(a); \
    const double vb_ = static_cast<double>(b); \
    const double rel_ = std::fabs(va_ - vb_) / std::fabs(vb_) * 100.0; \
    if (!(rel_ <= static_cast<double>(percent))) { \
        char buf_[320]; \
        std::snprintf(buf_, sizeof(buf_), \
                      "%s = %.6g is %.2f%% from %s = %.6g, allowed %.2f%%", \
                      #a, va_, rel_, #b, vb_, static_cast<double>(percent)); \
        ::sem_test::Fail(__FILE__, __LINE__, buf_); \
    } \
} while (0)

/// A statement that has to refuse, with the exception named.
///
/// Two versions of this had grown, one catching std::invalid_argument and one
/// catching std::exception, and they are not the same assertion: the narrow
/// one fails if the code refuses for the wrong reason, the wide one does not.
/// Naming the type keeps that choice at the call site.
#define REQUIRE_THROWS_AS(stmt, ExceptionT) do { \
    bool threw_ = false; \
    try { stmt; } catch (const ExceptionT&) { threw_ = true; } \
    if (!threw_) { \
        char buf_[320]; \
        std::snprintf(buf_, sizeof(buf_), "expected %s from %s", \
                      #ExceptionT, #stmt); \
        ::sem_test::Fail(__FILE__, __LINE__, buf_); \
    } \
} while (0)

/// Any std::exception will do.
#define REQUIRE_THROWS(stmt) REQUIRE_THROWS_AS(stmt, std::exception)


/// Integer equality, with both values in the message.
#define REQUIRE_EQ(a, b) do { \
    const long long va_ = static_cast<long long>(a); \
    const long long vb_ = static_cast<long long>(b); \
    if (va_ != vb_) { \
        char buf_[256]; \
        std::snprintf(buf_, sizeof(buf_), "%s = %lld, expected %s = %lld", \
                      #a, va_, #b, vb_); \
        ::sem_test::Fail(__FILE__, __LINE__, buf_); \
    } \
} while (0)

/// Relative agreement as a fraction of the second value.
#define REQUIRE_REL(a, b, tol) do { \
    const double va_ = static_cast<double>(a); \
    const double vb_ = static_cast<double>(b); \
    const double rel_ = std::fabs(va_ - vb_) / std::fabs(vb_); \
    if (!(rel_ <= static_cast<double>(tol))) { \
        char buf_[320]; \
        std::snprintf(buf_, sizeof(buf_), \
                      "%s = %.12g is %.3g from %.12g, allowed %.3g", \
                      #a, va_, rel_, vb_, static_cast<double>(tol)); \
        ::sem_test::Fail(__FILE__, __LINE__, buf_); \
    } \
} while (0)

/// The floor a tolerance can be asked for in this build, relative.
///
/// mfem's real_t is float when MFEM_USE_SINGLE is on, and then a unit in the
/// last place is 1.2e-7 rather than 2.2e-16. Checks written against a double
/// build reach for 1e-9, 1e-15, and in three places exact equality, and none
/// of those is a thing single precision can be asked for: they are not tight
/// checks there, they are checks that cannot pass. Twelve of the fifty-two
/// tests failed that way and none of them had a defect behind it.
///
/// Sixteen units of the last place, so a handful of operations' worth of
/// rounding is allowed and nothing else is. Combine it with the check's own
/// number rather than replacing that number: `SemTestTol(1e-9)` keeps 1e-9 in
/// double and lifts it to 1.9e-6 in single.
inline double SemTestTol(double written) {
#ifdef SEM_TEST_HAVE_MFEM
    using Real = mfem::real_t;
#else
    using Real = double;
#endif
    const double floor_ =
        16.0 * static_cast<double>(std::numeric_limits<Real>::epsilon());
    return written > floor_ ? written : floor_;
}

/// A config that has to validate, reported with the reason it did not.
#define REQUIRE_VALID(config) do { \
    if (!(config).IsValid()) { \
        ::sem_test::Fail(__FILE__, __LINE__, \
                         (config).GetValidationError().c_str()); \
    } \
} while (0)

#endif  // SEM_TEST_REQUIRE_HPP
