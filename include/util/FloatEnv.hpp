// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FloatEnv.hpp
 * @brief Flush-to-zero for the calling thread's floating-point unit.
 *
 * An explicit wave solver makes subnormal numbers in bulk. Ahead of the
 * physical front the field leaks one element per step, falling by orders of
 * magnitude per element, so a large mesh spends most of a long run with much
 * of its field in the subnormal band -- below 1.2e-38 in single precision. An
 * x86 core takes tens of times longer over each such operand. Flushing them to
 * zero changes no seismogram and removes the cost.
 *
 * Measured on a single-precision whole Earth whose coupled facade did not set
 * it: 19.8 steps/s before the source started, 2.8 steps/s after.
 *
 * Every facade calls EnableFlushToZero() in its constructor, and main() calls
 * it once more, so a run has it whichever path it takes.
 */

#ifndef SEM_UTIL_FLOAT_ENV_HPP
#define SEM_UTIL_FLOAT_ENV_HPP

#if defined(__x86_64__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

#include <cstdint>

namespace SEM {

/// Set flush-to-zero and denormals-are-zero on the calling thread.
inline void EnableFlushToZero() {
#if defined(__x86_64__)
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#elif defined(__aarch64__)
    // FPCR.FZ (bit 24) covers both the inputs and the results.
    std::uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= (std::uint64_t{1} << 24);
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr));
#endif
}

/// Whether the calling thread flushes subnormals, for the run summary.
inline bool FlushToZeroEnabled() {
#if defined(__x86_64__)
    return _MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_ON &&
           _MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_ON;
#elif defined(__aarch64__)
    std::uint64_t fpcr;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr >> 24) & 1u;
#else
    return false;
#endif
}

}  // namespace SEM

#endif  // SEM_UTIL_FLOAT_ENV_HPP
