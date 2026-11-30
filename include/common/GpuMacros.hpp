// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GpuMacros.hpp
 * @brief GPU-specific macros for SEMSWS kernels
 *
 * This file provides macros for GPU optimization that differ from MFEM's approach.
 * MFEM's MFEM_UNROLL promotes loop unrolling on GPU for performance.
 * SEMSWS suppresses it where it was measured to cost (SEM_NOUNROLL).
 */

#ifndef SEM_COMMON_GPU_MACROS_HPP
#define SEM_COMMON_GPU_MACROS_HPP

// =============================================================================
// SEM_NOUNROLL: Suppress loop unrolling on GPU
// =============================================================================
//
// Purpose: keep the stiffness kernels' registers low. Full unrolling of the
// NGLL-long loops runs 3D order 8 out of registers (NGLL^3 = 729 threads)
// and is no faster in 2D or at 3D order 4.
//
// Strategy:
//   - GPU (CUDA/HIP): Use #pragma unroll 1 to prevent loop unrolling
//   - CPU: No pragma, let compiler optimize
//
// Usage:
//   SEM_NOUNROLL
//   for (int k = 0; k < NGLL; k++) { ... }
//

#if defined(MFEM_USE_CUDA) && defined(__CUDA_ARCH__)
    #define SEM_NOUNROLL _Pragma("unroll 1")
#elif defined(MFEM_USE_HIP) && defined(__HIP_DEVICE_COMPILE__)
    #define SEM_NOUNROLL _Pragma("unroll 1")
#else
    #define SEM_NOUNROLL
#endif

/// The host loop that follows writes no location another iteration touches,
/// which gcc cannot see for a dozen output arrays. Nothing to nvcc.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
    #define SEM_IVDEP _Pragma("GCC ivdep")
#else
    #define SEM_IVDEP
#endif

// =============================================================================
// SEM_KERNEL_INLINE: A device function that must be inlined into its kernel
// =============================================================================
//
// For the constitutive hooks the element skeletons call (SEMElementKernel.hpp).
// Left to the inliner, a large hook called from two kernels (the 21-modulus
// Voigt stress is) is emitted once and called: the per-point values go
// through memory instead of registers, and the multiply-adds on either side
// of the call can no longer be contracted the way they were when the law was
// written inline, which changes the result in the last bits.
// __attribute__((always_inline)) is what __forceinline__ expands to under
// nvcc and is honoured by g++, clang and hipcc alike.
//

#if defined(__GNUC__) || defined(__clang__)
    #define SEM_KERNEL_INLINE MFEM_HOST_DEVICE inline __attribute__((always_inline))
#else
    #define SEM_KERNEL_INLINE MFEM_HOST_DEVICE inline
#endif

// =============================================================================
// GPU Shared Memory Limits
// =============================================================================
//
// CUDA/HIP GPU shared memory is limited to 48KB per thread block.
// Limits differ for single precision (4 bytes) vs double precision (8 bytes).
//
// 3D Elastic Kernel: (12 × NGLL³ + 2 × NGLL²) × sizeof(real_t)
//   Single precision (MFEM_USE_SINGLE):
//     - NGLL=9:  35.6 KB (OK)
//     - NGLL=10: 48.5 KB (exceeds limit)
//   Double precision (default):
//     - NGLL=7:  33.7 KB (OK)
//     - NGLL=8:  50.2 KB (exceeds limit)
//
// 2D Elastic Kernel: (6 × BZ + 2) × NGLL² × sizeof(real_t), BZ elements per
// block (SEMElementBatch2D). BZ > 1 only while BZ × NGLL² <= 128, so the
// batch adds at most a few KB and the limits below, at BZ = 1, still hold.
//   Single precision (MFEM_USE_SINGLE):
//     - NGLL=38: 46.2 KB (OK)
//     - NGLL=39: 48.7 KB (exceeds limit)
//   Double precision (default):
//     - NGLL=27: 46.7 KB (OK)
//     - NGLL=28: 50.2 KB (exceeds limit)
//
// See SEMKernelDispatch.hpp for conditional instantiation based on these limits.
//

#endif  // SEM_COMMON_GPU_MACROS_HPP
