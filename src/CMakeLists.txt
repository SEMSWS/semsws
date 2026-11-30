# SPDX-License-Identifier: GPL-3.0-or-later
# Minimum required CMake version
cmake_minimum_required(VERSION 3.20)


# Optimisation defaults, PREPENDED rather than assigned. These three lines used
# to `set(CMAKE_CXX_FLAGS ...)`, which discards whatever the caller passed --
# so `-DCMAKE_CXX_FLAGS=--coverage`, a sanitizer, or any extra debug flag was
# silently dropped for every translation unit under src/, while test/ and
# mesher/ (which do not do this) kept theirs. A coverage build came out with
# instrumentation on the tests and none on the solver they test, and nothing
# said so. Appending the caller's flags after ours also lets them win, which is
# what a caller passing -O0 expects.
#
# The CPU architecture flags are their own setting, SEM_ARCH_FLAGS:
#   native (default)  the build machine's (-march=native, -tp=native for
#                     NVHPC), tried first and dropped with a warning if the
#                     toolchain cannot build with it;
#   none              no architecture flag at all;
#   anything else     taken as the flags themselves, e.g.
#                     "-march=armv8.6-a+sve2 -mtune=neoverse-v2", and an error
#                     if they do not build.
# The try is a real compile to an object, not a compiler-option check: on
# Miyabi-G, gcc 12 accepts -march=native and expands it to an armv9-a string
# its own assembler then rejects, so only assembling something finds out.
set(SEM_ARCH_FLAGS "native" CACHE STRING
    "CPU architecture flags: native, none, or the flags themselves")
if(SEM_ARCH_FLAGS STREQUAL "native")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
        set(_sem_arch "-march=native")
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "NVHPC" OR CMAKE_CXX_COMPILER_ID STREQUAL "PGI")
        set(_sem_arch "-tp=native")
    else()
        set(_sem_arch "")
    endif()
elseif(SEM_ARCH_FLAGS STREQUAL "none")
    set(_sem_arch "")
else()
    set(_sem_arch "${SEM_ARCH_FLAGS}")
endif()
if(_sem_arch)
    include(CheckCXXSourceCompiles)
    # The result is cached; forget it so a changed SEM_ARCH_FLAGS is tried anew.
    unset(SEM_ARCH_FLAGS_BUILD CACHE)
    set(CMAKE_REQUIRED_FLAGS "${_sem_arch}")
    check_cxx_source_compiles(
        "double f(const double* a, int n) { double s = 0; for (int i = 0; i < n; ++i) s += a[i] * a[i]; return s; }
         int main() { double a[8] = {1}; return f(a, 8) > 0 ? 0 : 1; }"
        SEM_ARCH_FLAGS_BUILD)
    unset(CMAKE_REQUIRED_FLAGS)
    if(NOT SEM_ARCH_FLAGS_BUILD)
        if(SEM_ARCH_FLAGS STREQUAL "native")
            message(WARNING "${_sem_arch} does not build with this toolchain; "
                "building without an architecture flag. Set SEM_ARCH_FLAGS to "
                "flags it accepts (for Grace: -march=armv8.6-a+sve2 "
                "-mtune=neoverse-v2) to vectorise for this CPU.")
            set(_sem_arch "")
        else()
            message(FATAL_ERROR "SEM_ARCH_FLAGS='${SEM_ARCH_FLAGS}' does not build "
                "with this toolchain (see CMakeConfigureLog.yaml).")
        endif()
    endif()
endif()
message(STATUS "CPU architecture flags: ${_sem_arch}")
set(CMAKE_CXX_FLAGS "-O2 ${_sem_arch} ${CMAKE_CXX_FLAGS}")
# mesher/ and test/unit/ are siblings of this directory and compile the same
# headers, so they take the same flags.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}" PARENT_SCOPE)



# yaml-cpp for YAML configuration file parsing.
#
# yaml-cpp 0.9.0 or newer is required. 0.9.0 ships the `#include <cstdint>`
# fix (jbeder/yaml-cpp@7b469b4) that older 0.7/0.8 are missing — without

find_package(yaml-cpp 0.9.0 REQUIRED)
message(STATUS "yaml-cpp via find_package: ${yaml-cpp_DIR}")

# =============================================================================
# Find MFEM. CMake-built (MFEMConfig.cmake) or Make-built (share/mfem/config.mk).
# =============================================================================
# CMake overwrites MFEM_DIR with *-NOTFOUND when CONFIG search fails, and the
# overwrite lands in the cache -- so the hint given on the first configure was
# gone by the second, and any reconfigure `make` triggers of its own accord
# died with "MFEM_DIR is not set". Kept under a name CMake does not touch.
if(MFEM_DIR AND NOT MFEM_DIR STREQUAL "MFEM_DIR-NOTFOUND")
    set(SEM_MFEM_DIR "${MFEM_DIR}" CACHE PATH
        "Where MFEM was found: MFEMConfig.cmake or share/mfem/config.mk" FORCE)
endif()
set(_SEM_MFEM_DIR_HINT "${SEM_MFEM_DIR}")
find_package(MFEM CONFIG QUIET PATHS ${_SEM_MFEM_DIR_HINT})
if(NOT MFEM_FOUND)
    set(MFEM_DIR "${_SEM_MFEM_DIR_HINT}")
    include(${PROJECT_SOURCE_DIR}/cmake/FindMFEMFromMakeConfig.cmake)
endif()
if(NOT MFEM_FOUND)
    message(FATAL_ERROR
        "MFEM not found via MFEMConfig.cmake or config.mk under ${_SEM_MFEM_DIR_HINT}")
endif()
# An imported target belongs to the directory that created it, and MFEM is found
# here while `mesher/` links it too -- there, the name would fall through to a
# plain `-lmfem` with none of MFEM's or hypre's include directories, and the
# mesher fails on <mfem.hpp>. The config.mk fallback creates its target GLOBAL
# for this reason; MFEMConfig.cmake's has to be promoted, and only the creating
# directory may do it.
if(TARGET mfem)
    set_target_properties(mfem PROPERTIES IMPORTED_GLOBAL TRUE)
endif()
# SEMSWS uses <mfem.hpp> exclusively; the umbrella only pulls in forall.hpp
# starting in MFEM 4.9.
#
# Stated as "not >= " rather than "< ": an MFEM whose version we could not read
# is not a version that passed, and letting it through is how a 4.9.0 got as far
# as a missing BBoxTensorGridMap in a header.
if(NOT MFEM_VERSION)
    message(FATAL_ERROR
        "Could not determine the MFEM version under ${_SEM_MFEM_DIR_HINT}; "
        "SEMSWS requires MFEM >= 4.9.1.")
endif()
if(MFEM_VERSION VERSION_LESS 4.9.1)
    message(FATAL_ERROR
        "SEMSWS requires MFEM >= 4.9.1 (BBoxTensorGridMap, used to index a boundary). Found MFEM ${MFEM_VERSION}.")
endif()

if(MFEM_USE_UMPIRE)
    find_package(umpire CONFIG REQUIRED)
    message(STATUS "umpire via find_package: ${umpire_DIR}")
endif()

# =============================================================================
# Detect MFEM precision (single or double)
# MFEM exports MFEM_USE_SINGLE and MFEM_USE_DOUBLE from MFEMConfig.cmake
# =============================================================================
if(MFEM_USE_SINGLE)
    set(SEM_PRECISION "single")
    message(STATUS "MFEM precision: SINGLE (real_t = float)")
    message(STATUS "  -> SEMSWS will use single precision for all computations")
elseif(MFEM_USE_DOUBLE)
    set(SEM_PRECISION "double")
    message(STATUS "MFEM precision: DOUBLE (real_t = double)")
    message(STATUS "  -> SEMSWS will use double precision for all computations")
else()
    # Fallback: assume double precision
    set(SEM_PRECISION "double")
    message(WARNING "Could not detect MFEM precision, assuming DOUBLE")
endif()
# Written down for whoever has to know it without reading MFEM's headers: the
# cache (a build tree) and precision.txt, next to the build and installed with
# the programs (a prefix). The test suite sizes its tolerances by it, and used
# to guess it from MFEM's installed config header -- which a build linked
# against an MFEM build tree does not have, so it guessed double and ran every
# single-precision check at double-precision tolerances.
set(SEM_PRECISION "${SEM_PRECISION}" CACHE INTERNAL "real_t of the linked MFEM")
file(WRITE "${CMAKE_BINARY_DIR}/precision.txt" "${SEM_PRECISION}\n")
install(FILES "${CMAKE_BINARY_DIR}/precision.txt"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/semsws)
# The licence travels with every installed copy.
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/semsws)

#find MPI package
find_package(MPI REQUIRED)

# MFEM and MPI are found here, but `mesher/` needs them too and links neither
# sem_* nor anything else from this directory. Hand the results up rather than
# repeating the two-path MFEM search: the mesher is independent of this library
# set, not of the dependencies underneath it.
set(MFEM_INCLUDE_DIRS "${MFEM_INCLUDE_DIRS}" PARENT_SCOPE)
set(MFEM_LIBRARIES    "${MFEM_LIBRARIES}"    PARENT_SCOPE)
set(MPI_INCLUDE_PATH  "${MPI_INCLUDE_PATH}"  PARENT_SCOPE)
set(MPI_LIBRARIES     "${MPI_LIBRARIES}"     PARENT_SCOPE)
# yaml-cpp likewise: box_mesh reads its own description, and does it with the
# same parser the rest of the project uses rather than a second one.
set(yaml-cpp_DIR      "${yaml-cpp_DIR}"      PARENT_SCOPE)

# =============================================================================
# ADIOS2 (required for FWI kernel/model I/O)
# =============================================================================
find_package(adios2 REQUIRED)
message(STATUS "ADIOS2: Found (FWI kernel/model I/O via BP5)")

# HDF5 (C API only — no C++ bindings required; keeps dependencies portable
find_package(HDF5 REQUIRED COMPONENTS C)
# FOR LUMI
if(NOT HDF5_INCLUDE_DIRS AND HDF5_C_LIBRARY_hdf5)
    get_filename_component(_sem_hdf5_libdir "${HDF5_C_LIBRARY_hdf5}" DIRECTORY)
    get_filename_component(_sem_hdf5_root  "${_sem_hdf5_libdir}"     DIRECTORY)
    if(EXISTS "${_sem_hdf5_root}/include/hdf5.h")
        set(HDF5_INCLUDE_DIRS "${_sem_hdf5_root}/include")
        message(STATUS "HDF5 include dir not reported by FindHDF5; "
                       "recovered from library path: ${HDF5_INCLUDE_DIRS}")
    endif()
endif()
if(NOT HDF5_INCLUDE_DIRS)
    message(FATAL_ERROR
        "find_package(HDF5) succeeded but HDF5_INCLUDE_DIRS is empty. "
        "Re-run cmake with -DHDF5_ROOT=<prefix containing include/hdf5.h>.")
endif()
message(STATUS "HDF5 include dir: ${HDF5_INCLUDE_DIRS}")
message(STATUS "HDF5 libraries:   ${HDF5_LIBRARIES}")

set(GSLIB_DIR ${GSLIB_DIR})
message("gslib dir is ${GSLIB_DIR}")

message(STATUS "MFEM_DIR: ${MFEM_DIR}")
get_target_property(_sem_mfem_inc mfem INTERFACE_INCLUDE_DIRECTORIES)
message(STATUS "mfem includes: ${_sem_mfem_inc}")

message(STATUS "MPI include directories: ${MPI_INCLUDE_PATH}")
message(STATUS "MPI libraries: ${MPI_LIBRARIES}")

# =============================================================================
# GPU configuration (CUDA or HIP, following MFEM's approach)
# SEM_USE_CUDA / SEM_USE_HIP are decided here, but `mesher/` and `test/unit/`
# are sibling directories and a plain set() dies with this scope. The mesher
# then compiled as plain C++ while linking a CUDA libmfem.a, which surfaces
# far away as nvcc-only link flags g++ rejects and, past those, undefined
# cudart symbols. Push them up so every subdirectory reads the same answer.
macro(_sem_export_gpu_flags)
    # CACHE INTERNAL, not PARENT_SCOPE: the answer has to reach mesher/ and
    # test/unit/, which are siblings, and PARENT_SCOPE climbs exactly one
    # level -- easy to write, hard to see when it lands somewhere else than
    # intended. A cache entry is visible everywhere and there is one of it.
    set(SEM_USE_CUDA "${SEM_USE_CUDA}" CACHE INTERNAL "MFEM is a CUDA build")
    set(SEM_USE_HIP  "${SEM_USE_HIP}"  CACHE INTERNAL "MFEM is a HIP build")
    set(SEM_USE_CUDA "${SEM_USE_CUDA}" PARENT_SCOPE)
    set(SEM_USE_HIP  "${SEM_USE_HIP}"  PARENT_SCOPE)
    # The settings go up with the flags. enable_language(CUDA) below reaches
    # this directory and no further -- it is not inherited by a sibling -- so
    # the top level enables CUDA again before adding mesher/, and it needs the
    # standard, the flags and the host compiler decided here rather than
    # guessing them a second time. CMAKE_CUDA_ARCHITECTURES is already a cache
    # entry and needs no help.
    set(CMAKE_CUDA_STANDARD          "${CMAKE_CUDA_STANDARD}"          PARENT_SCOPE)
    set(CMAKE_CUDA_STANDARD_REQUIRED "${CMAKE_CUDA_STANDARD_REQUIRED}" PARENT_SCOPE)
    set(CMAKE_CUDA_FLAGS             "${CMAKE_CUDA_FLAGS}"             PARENT_SCOPE)
    set(CMAKE_CUDA_HOST_COMPILER     "${CMAKE_CUDA_HOST_COMPILER}"     PARENT_SCOPE)
endmacro()

# When MFEM is built with CUDA/HIP, we compile ALL sources with nvcc/hipcc
# =============================================================================

# Option to force CPU-only build even when MFEM has GPU support
# This is useful because nvcc generates slower host code than g++
# Use: cmake .. -DSEM_FORCE_CPU=ON
option(SEM_FORCE_CPU "Force CPU-only build even if MFEM has CUDA/HIP" OFF)

# =============================================================================
# Profiling support
# Enable with: cmake .. -DSEM_ENABLE_PROFILING=ON
# =============================================================================
option(SEM_ENABLE_PROFILING "Enable per-step timing profiler (adds MFEM_DEVICE_SYNC overhead)" OFF)
option(SEM_BUILD_COUPLING_PROBES "Build fluid-solid coupling probe executables (dev-only)" OFF)

# GPU-aware MPI assertion. Default OFF: SetGPUAwareMPI is not called, so the
# fluid-solid coupling stages buffers through host (correct on any MPI).
# Enable only when the linked MPI is verified GPU-aware (CUDA-aware OpenMPI,
# Cray MPICH with MPICH_GPU_SUPPORT_ENABLED=1, etc.).
option(SEM_USE_GPU_AWARE_MPI "Assert that the linked MPI is GPU-aware (CUDA/ROCm)." OFF)

if(SEM_ENABLE_PROFILING)
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "SEM profiling: ENABLED")
    message(STATUS "  -> Per-region timing with GPU sync")
    message(STATUS "  -> Output at simulation end")
    message(STATUS "  -> Disable for production runs")
    message(STATUS "========================================")
    message(STATUS "")
    add_compile_definitions(SEM_ENABLE_PROFILING)
else()
    message(STATUS "SEM profiling: DISABLED (zero overhead)")
endif()

if(SEM_FORCE_CPU AND (MFEM_USE_CUDA OR MFEM_USE_HIP))
    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "SEM_FORCE_CPU=ON: Building CPU-optimized version")
    message(STATUS "  -> GPU kernels will NOT be available")
    message(STATUS "  -> Use 'device: cpu' in YAML config")
    message(STATUS "========================================")
    message(STATUS "")
    set(SEM_USE_CUDA OFF)
    set(SEM_USE_HIP OFF)
    _sem_export_gpu_flags()
elseif(MFEM_USE_HIP)
    # =========================================================================
    # HIP configuration (AMD GPU via hipcc)
    # hipcc compiles .cpp files with HIP device support automatically.
    # No need to change source language (unlike CUDA/nvcc).
    # mfem::forall lambdas generate HIP kernels when compiled with hipcc.
    # =========================================================================

    # Set HIP architectures if not specified
    if(NOT DEFINED AMDGPU_TARGETS)
        set(AMDGPU_TARGETS "gfx90a" CACHE STRING "AMD GPU architectures")
    endif()

    message(STATUS "")
    message(STATUS "========================================")
    message(STATUS "MFEM HIP support: ENABLED")
    message(STATUS "  -> All sources compiled with hipcc")
    message(STATUS "  -> AMD GPU target: ${AMDGPU_TARGETS}")
    message(STATUS "========================================")
    message(STATUS "")

    set(SEM_USE_HIP ON)
    set(SEM_USE_CUDA OFF)
    _sem_export_gpu_flags()
    # ROCm 6.4+ hip headers require __HIP_PLATFORM_AMD__ to be defined when
    # invoked from a non-hipcc compiler (e.g. crayCC under a Spack build).
    # hipcc would set this automatically; here we declare it explicitly so
    # consumers like mfem.hpp -> hip_runtime.h compile correctly under any
    # CXX compiler that links against HIP runtime.
    add_compile_definitions(__HIP_PLATFORM_AMD__=1)
    # When CMAKE_CXX_COMPILER is hipcc, the HIP runtime (libamdhip64.so) is
    # added automatically; under crayCC / clang-direct compiles we need to
    # link it explicitly so MFEM's hipMalloc / __hipPushCallConfiguration
    # references resolve at executable link time.
    find_package(hip REQUIRED CONFIG)
    link_libraries(hip::host)
elseif(MFEM_USE_CUDA)
    # Enable CUDA language
    enable_language(CUDA)

    # Locate the CUDAToolkit::* imported targets (CUDA::cudart, CUDA::cusparse,
    # etc.). MFEM-static builds reference cudaStreamSynchronize / cudaMalloc
    # from libmfem.a, but the static archive carries no DT_NEEDED metadata so
    # the consumer link line must add libcudart explicitly. enable_language
    # alone doesn't expose CUDA::cudart — that requires this find_package.
    find_package(CUDAToolkit REQUIRED)

    # Set CUDA host compiler to match CXX compiler
    if (NOT CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
    endif()

    # Set CUDA standard to match C++ standard.
    # Note: CMAKE_CUDA_STANDARD alone is NOT always sufficient — on some
    # NVHPC toolchains nvcc ignores it for the host pass. Append the flag
    # explicitly as well so nvcc forwards `-std=c++17` to the host
    # compiler and MFEM's dfem headers (which use CTAD +
    # std::string_view / std::variant) parse correctly.
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -std=c++17")

    # Set CUDA architectures if not specified (default to sm_70, sm_80)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "70;80" CACHE STRING "CUDA architectures")
    endif()

    # =========================================================================
    # CUDA Architecture Validation
    # With MFEM_USE_SINGLE (float precision), CUDA architectures < 60 cause
    # atomicAdd conflict: CUDA already provides atomicAdd(float*, float) but
    # MFEM's backends.hpp tries to redefine it for __CUDA_ARCH__ < 600.
    # Require sm_60+ (Pascal or later) to avoid this issue.
    # =========================================================================
    set(MIN_CUDA_ARCH 60)
    foreach(arch ${CMAKE_CUDA_ARCHITECTURES})
        # Extract numeric part (handle formats like "60", "70-real", "80-virtual")
        string(REGEX MATCH "^[0-9]+" arch_num "${arch}")
        if(arch_num)
            if(arch_num LESS ${MIN_CUDA_ARCH})
                message(FATAL_ERROR
                    "CUDA architecture ${arch} (sm_${arch_num}) is not supported!\n"
                    "Minimum required: sm_${MIN_CUDA_ARCH} (Pascal or later)\n"
                    "Reason: MFEM with single precision (MFEM_USE_SINGLE) has atomicAdd "
                    "conflict on architectures < sm_60.\n"
                    "Fix: Use -DCMAKE_CUDA_ARCHITECTURES=60 or higher (e.g., 70, 80, 90)")
            endif()
        endif()
    endforeach()
    message(STATUS "CUDA architecture validation: PASSED (all >= sm_${MIN_CUDA_ARCH})")

    # CUDA flags for extended lambda and relaxed constexpr (required by MFEM)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-extended-lambda --expt-relaxed-constexpr")

        # Every source is a CUDA source here, so CMAKE_CXX_FLAGS reach none of
        # them: the architecture flags go to nvcc's host compiler. Tried first,
        # as above and for a further reason: they switch on MFEM's SIMD headers,
        # and nvcc's own front end has to read the intrinsics those include.
        if(_sem_arch)
            separate_arguments(_sem_arch_words UNIX_COMMAND "${_sem_arch}")
            set(_sem_cuda_arch "")
            foreach(_word IN LISTS _sem_arch_words)
                # nvcc splits the value at commas, unless escaped.
                string(REPLACE "," "\\\\," _word "${_word}")
                string(APPEND _sem_cuda_arch " -Xcompiler=${_word}")
            endforeach()
            include(CheckSourceCompiles)
            unset(SEM_ARCH_FLAGS_CUDA_BUILD CACHE)
            set(CMAKE_REQUIRED_FLAGS "${_sem_cuda_arch}")
            check_source_compiles(CUDA
                "#include <cmath>
                 #include <vector>
                 #if defined(__ARM_FEATURE_SVE)
                 #include <arm_sve.h>
                 #elif defined(__AVX__)
                 #include <immintrin.h>
                 #endif
                 __global__ void k(double* a) { a[0] = 1.0; }
                 double f(const std::vector<double>& a) { double s = 0; for (double x : a) s += std::sqrt(x); return s; }
                 int main() { return f({1.0, 4.0}) > 0 ? 0 : 1; }"
                SEM_ARCH_FLAGS_CUDA_BUILD)
            unset(CMAKE_REQUIRED_FLAGS)
            if(SEM_ARCH_FLAGS_CUDA_BUILD)
                string(APPEND CMAKE_CUDA_FLAGS "${_sem_cuda_arch}")
            else()
                message(WARNING "nvcc does not build with${_sem_cuda_arch} (see "
                    "CMakeConfigureLog.yaml); compiling the CUDA sources "
                    "without an architecture flag.")
            endif()
            message(STATUS "CUDA compiler flags: ${CMAKE_CUDA_FLAGS}")
        endif()
    endif()

    message(STATUS "MFEM CUDA support: ENABLED")
    message(STATUS "  -> All sources will be compiled with nvcc")
    message(STATUS "  -> CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "  -> CUDA host compiler: ${CMAKE_CUDA_HOST_COMPILER}")

    set(SEM_USE_CUDA ON)
    set(SEM_USE_HIP OFF)
    _sem_export_gpu_flags()
else()
    message(STATUS "MFEM GPU support: DISABLED (CPU-only build)")
    set(SEM_USE_CUDA OFF)
    set(SEM_USE_HIP OFF)
    _sem_export_gpu_flags()
endif()


# =============================================================================
# Modular SEM Libraries
# =============================================================================
# Architecture: Layered dependency structure
#
#   sem_config ──────┬──────────────────────────────────────┐
#       │            │                                      │
#       ▼            ▼                                      ▼
#   sem_material  sem_srcrecv                          sem_util
#       │            │                                      │
#       └────────────┼──────────────────────────────────────┘
#                    ▼
#               sem_integ
#                    │
#                    ▼
#              sem_operator
#                    │
#                    ▼
#             sem_simulation
#
# =============================================================================

# Common include directories for all libraries
# The source-tree directories only while building; an installed semsws is
# included from <prefix>/include/semsws (find_package(semsws)).
set(SEM_INCLUDE_DIRS
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/semsws>
)
# The dependencies' include directories go to the installed targets too, unless
# a dependency was built inside this source or build tree (as CI builds MFEM
# and hypre under deps/): install(EXPORT) refuses such a path, and a consumer
# reaches those headers through find_dependency anyway.
foreach(dir IN LISTS MFEM_INCLUDE_DIRS MPI_INCLUDE_PATH HDF5_INCLUDE_DIRS)
    string(FIND "${dir}/" "${PROJECT_SOURCE_DIR}/" in_source)
    string(FIND "${dir}/" "${PROJECT_BINARY_DIR}/" in_build)
    if(in_source EQUAL 0 OR in_build EQUAL 0)
        list(APPEND SEM_INCLUDE_DIRS "$<BUILD_INTERFACE:${dir}>")
    else()
        list(APPEND SEM_INCLUDE_DIRS "${dir}")
    endif()
endforeach()

# Common link libraries for all libraries.
# Append CUDA::cudart on CUDA builds so every sem_* target picks up the
# CUDA runtime 
set(SEM_LINK_LIBS ${MFEM_LIBRARIES} ${MPI_LIBRARIES})
if(SEM_USE_CUDA)
    list(APPEND SEM_LINK_LIBS CUDA::cudart)
endif()
# An MFEM built with OpenMP threads its forall through a `#pragma omp` in
# its headers, which expands in our translation units: compiled without
# OpenMP, the pragma is ignored and device omp runs one thread a rank.
if(MFEM_USE_OPENMP)
    if(SEM_USE_CUDA)
        message(FATAL_ERROR "MFEM has both CUDA and OpenMP; SEMSWS builds one of them")
    endif()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    list(APPEND SEM_LINK_LIBS OpenMP::OpenMP_CXX)
    message(STATUS "MFEM has OpenMP: sem_* compile and link with ${OpenMP_CXX_FLAGS}")
endif()

# =============================================================================
# FFTW (optional — cross-correlation FWI misfit only)
# =============================================================================
# OFF by default: FFTW is GPL and SEMSWS is BSD-3, so the stock build stays
# BSD-clean and transforms with pocketfft (BSD-3, header-only, vendored in
# third_party/pocketfft from github.com/mreineck/pocketfft branch cpp, commit
# 4d865cba). Both are O(n log n); FFTW is the faster of the two. Note the link is not confined to the CC code path — `sem` is an
# INTERFACE target that every executable links, so ON puts libfftw3 into every
# installed binary, mesh tools included.
#
# FFTW ships FFTW3Config.cmake but it exports no imported target (it only sets
# FFTW3_INCLUDE_DIRS and a bare library name, and its FFTW3LibraryDepends.cmake
# is optional and often absent). So the config is used for hints only and the
# real library is located explicitly, as for METIS below. Never satisfy this
# with a vendored header: the header must come from the same install as the
# library we link.
option(SEM_USE_FFTW
       "Build the cross-correlation FWI misfit against FFTW3 (GPL)" OFF)
if(SEM_USE_FFTW)
    # real_t is fixed by how MFEM was built, and FFTW splits its two precisions
    # into two libraries: fftw_* in libfftw3, fftwf_* in libfftw3f.
    if(SEM_PRECISION STREQUAL "single")
        set(_sem_fftw_name fftw3f)
    else()
        set(_sem_fftw_name fftw3)
    endif()

    find_package(FFTW3 CONFIG QUIET)

    find_path(SEM_FFTW_INCLUDE_DIR
        NAMES fftw3.h
        HINTS ${FFTW3_INCLUDE_DIRS}
              ${FFTW_ROOT}/include
              ${FFTW3_ROOT}/include)
    find_library(SEM_FFTW_LIB
        NAMES ${_sem_fftw_name}
        HINTS ${FFTW3_LIBRARY_DIRS}
              ${FFTW_ROOT}/lib
              ${FFTW3_ROOT}/lib)

    if(NOT SEM_FFTW_INCLUDE_DIR OR NOT SEM_FFTW_LIB)
        message(FATAL_ERROR
            "SEM_USE_FFTW=ON but FFTW3 was not found.\n"
            "  header (fftw3.h): ${SEM_FFTW_INCLUDE_DIR}\n"
            "  library (${_sem_fftw_name}): ${SEM_FFTW_LIB}\n"
            "MFEM was built with ${SEM_PRECISION} precision, so SEMSWS needs "
            "the matching FFTW precision library.\n"
            "Pass -DFFTW_ROOT=<prefix>, or add the prefix to CMAKE_PREFIX_PATH.")
    endif()
    message(STATUS "FFTW3 (${SEM_PRECISION} precision): ${SEM_FFTW_LIB}")
    message(STATUS "FFTW3 include dir: ${SEM_FFTW_INCLUDE_DIR}")
endif()

find_library(SEM_METIS_LIB
    NAMES metis
    HINTS ${MFEM_DIR}/lib
          ${MFEM_DIR}/../metis/lib
          /usr/lib/x86_64-linux-gnu)
if(SEM_METIS_LIB)
    message(STATUS "SEMSWS: appending METIS to SEM_LINK_LIBS: ${SEM_METIS_LIB}")
    list(APPEND SEM_LINK_LIBS ${SEM_METIS_LIB})
else()
    message(WARNING
        "libmetis was not found via find_library. Static MFEM builds will\n"
        "  fail to link with undefined references to METIS_PartGraphKway /\n"
        "  METIS_PartGraphVKway. Pass -DSEM_METIS_LIB=<full path to\n"
        "  libmetis.so|.a> or add the install prefix to CMAKE_PREFIX_PATH.")
endif()

# Helper function to create a SEM library
function(add_sem_library name)
    cmake_parse_arguments(ARG "" "" "SOURCES;DEPS;EXTRA_LIBS" ${ARGN})

    # CUDA compilation if enabled (HIP uses hipcc as CXX compiler, no language change needed)
    if(SEM_USE_CUDA)
        set_source_files_properties(${ARG_SOURCES} PROPERTIES LANGUAGE CUDA)
    endif()

    add_library(${name} STATIC ${ARG_SOURCES})
    target_include_directories(${name} PUBLIC ${SEM_INCLUDE_DIRS})
    target_link_libraries(${name} PUBLIC ${SEM_LINK_LIBS} ${ARG_DEPS} ${ARG_EXTRA_LIBS})
    target_compile_features(${name} PUBLIC cxx_std_17)

    if(SEM_USE_CUDA)
        set_target_properties(${name} PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            CUDA_EXTENSIONS OFF)
    endif()

    if(SEM_USE_CUDA)
        target_compile_definitions(${name} PUBLIC SEM_USE_CUDA)
    elseif(SEM_USE_HIP)
        target_compile_definitions(${name} PUBLIC SEM_USE_HIP)
    endif()

    if(SEM_USE_GPU_AWARE_MPI)
        target_compile_definitions(${name} PUBLIC SEM_USE_GPU_AWARE_MPI)
    endif()
endfunction()

# =============================================================================
# Layer 0: the checkpoint sweep of the adjoint (no MFEM dependency)
# =============================================================================
set(SEM_CHECKPOINT_SOURCES
    checkpoint/CheckpointSweep.cpp
)
add_sem_library(sem_checkpoint
    SOURCES ${SEM_CHECKPOINT_SOURCES}
)

# =============================================================================
# Layer 0: Geodesy (coordinates, 1D reference models, ellipticity)
# =============================================================================
# Pure math for the global/regional geometry. Deliberately depends on nothing
# but the standard library — no MFEM types, no MPI — so that it is testable
# without a device context and reusable from the Python side later.
set(SEM_GEO_SOURCES
    geo/DataPath.cpp
    geo/MeshProvenance.cpp
    geo/GeoCoords.cpp
    geo/ChunkMap.cpp
    geo/NormalModes.cpp
    geo/RadialModel1D.cpp
    geo/Crust1Model.cpp
    geo/Crust1Surface.cpp
    geo/EllipticityModel.cpp
    geo/GeoTransform.cpp
    geo/LayeredModel.cpp
    geo/ColumnTable.cpp
    geo/CartesianGrid.cpp
    geo/GeographicGrid.cpp
)
add_sem_library(sem_geo
    SOURCES ${SEM_GEO_SOURCES}
    # A model can be written by the user, and the file it is written in is the
    # same YAML the rest of a run is configured in.
    EXTRA_LIBS yaml-cpp::yaml-cpp
)

# =============================================================================
# Layer 1: Spherical mesh generation (mesher/sphere)
# =============================================================================
# Turns a 1D Earth model and a chunk description into an MFEM mesh. Depends on
# sem_geo for the geometry and on MFEM for the mesh itself, but on nothing
# above it -- the mesher must stay usable from a standalone tool.
#
# The sources live beside the box mesher under mesher/, so the two meshers sit
# in one place, but the library is defined here: it is a solver layer (the
# ocean load and the material setup read GriddedSurface) and has to be built
# with add_sem_library, which only this directory defines with its settings.
set(SEM_SPHERE_MESHER_DIR ${PROJECT_SOURCE_DIR}/mesher/sphere)
set(SEM_SPHERE_MESHER_SOURCES
    ${SEM_SPHERE_MESHER_DIR}/src/RadialLayering.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/ChunkMesh.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/GlobalMesh.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/DoublingPlanner.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/GmtGrid.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/GriddedSurface.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/InterfaceMarking.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/InterfaceSmoothing.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/ReferenceBlock.cpp
    ${SEM_SPHERE_MESHER_DIR}/src/RadialSurfaceFit.cpp
)
add_sem_library(sem_sphere_mesher
    SOURCES ${SEM_SPHERE_MESHER_SOURCES}
    DEPS sem_geo
)
target_include_directories(sem_sphere_mesher PUBLIC $<BUILD_INTERFACE:${SEM_SPHERE_MESHER_DIR}/include>)
# What it shares with the box mesher; defined in mesher/common, which is
# configured after this directory -- a target name resolves when the build is
# generated, not where it is written.
target_link_libraries(sem_sphere_mesher PUBLIC sem_mesher_common)

# =============================================================================
# Layer 2: Utilities (PointFinder etc.)
# =============================================================================
set(SEM_UTIL_SOURCES
    util/PointFinder.cpp
    util/MemoryReport.cpp
    # Below sem_config, not beside the mesher: LoadParMesh writes partitions
    # and lives in sem_config, which must not depend on sem_sphere_mesher.
    util/MeshPartWriter.cpp
    util/CoupledPartition.cpp
    util/SurfaceProjector.cpp
)
add_sem_library(sem_util
    SOURCES ${SEM_UTIL_SOURCES}
)

# =============================================================================
# Layer 1: Configuration (YAML parsing only)
# =============================================================================
set(SEM_CONFIG_SOURCES
    config/YamlConfig.cpp
    config/ConfigSchema.cpp
    config/SchemaEngine.cpp
    config/ConfigLoaders.cpp
    config/HDF5SourceReceiverReader.cpp
)
add_sem_library(sem_config
    SOURCES ${SEM_CONFIG_SOURCES}
    DEPS sem_geo sem_util
    EXTRA_LIBS yaml-cpp::yaml-cpp ${HDF5_LIBRARIES}
)
# One header of it, on the standard library alone: what a box's description may
# not say, which the box mesher holds it to as well.
target_include_directories(sem_config PRIVATE ${PROJECT_SOURCE_DIR}/mesher/common/include)

# =============================================================================
# Layer 2: Material System
# =============================================================================
set(SEM_MATERIAL_SOURCES
    material/MaterialField.cpp
    material/CartesianModelCoefficient.cpp
    material/MaterialFactory.cpp
    material/Crust1Coefficient.cpp
    material/GeographicModelCoefficient.cpp
    material/RadialModelCoefficient.cpp
    # Isotropic module, acoustic and elastic
    material/isotropic/IsotropicIO.cpp
    material/isotropic/IsotropicLoader.cpp
    material/isotropic/IsotropicBuilder.cpp
    # Isotropic Elastic module
    material/isotropic_elastic/IsotropicElasticMaterial.cpp
    # Anisotropic Elastic module (2D Voigt moduli)
    material/anisotropic_elastic/AnisotropicElasticMaterial.cpp
    # Isotropic Acoustic module
    material/isotropic_acoustic/IsotropicAcousticMaterial.cpp
    # The constant-Q fit (used by ApplyAttenuationCorrection in material)
    material/attenuation/ConstantQFit.cpp
    material/ADIOS2IO.cpp
)
add_sem_library(sem_material
    SOURCES ${SEM_MATERIAL_SOURCES}
    DEPS sem_config sem_geo
    EXTRA_LIBS adios2::cxx11_mpi
)

# =============================================================================
# Layer 2: Source/Receiver System
# =============================================================================
set(SEM_SRCRECV_SOURCES
    srcrecv/source/SourceTimeFunction.cpp
    srcrecv/source/SourceLocation.cpp
    srcrecv/source/SourceCollection.cpp
    srcrecv/source/SourceFactory.cpp
    srcrecv/receiver/DasFibre.cpp
    srcrecv/receiver/FibreLayout.cpp
    srcrecv/receiver/ReceiverData.cpp
    srcrecv/receiver/ReceiverLocation.cpp
    srcrecv/receiver/ReceiverRecord.cpp
    srcrecv/receiver/ReceiverIO.cpp
    srcrecv/receiver/ReceiverFactory.cpp
    srcrecv/receiver/TraceBundle.cpp
    srcrecv/inversion/ObservedData.cpp
    srcrecv/inversion/HDF5ObservedReader.cpp
    srcrecv/inversion/HDF5SourceReceiverWriter.cpp
    srcrecv/inversion/ObservedResampler.cpp
    srcrecv/inversion/AdjointSource.cpp
    srcrecv/inversion/Misfit.cpp
    srcrecv/inversion/TraceMisfit.cpp
    srcrecv/inversion/L2WaveformMisfit.cpp
    srcrecv/inversion/NormalizedCorrelationMisfit.cpp
    srcrecv/inversion/VanRossumTraceMisfit.cpp
    srcrecv/inversion/EnvelopeMisfit.cpp
    srcrecv/inversion/CCPairMisfit.cpp
    srcrecv/inversion/CrossCorrelation.cpp
    srcrecv/inversion/CCObservedData.cpp
    srcrecv/inversion/CCNoiseModel.cpp
    srcrecv/inversion/CCUnitCorrelation.cpp
    srcrecv/inversion/RealFft.cpp
    srcrecv/inversion/VanRossumMisfit.cpp
    srcrecv/SrcRecvLoaders.cpp
    srcrecv/DatumPlacement.cpp
)
add_sem_library(sem_srcrecv
    SOURCES ${SEM_SRCRECV_SOURCES}
    DEPS sem_geo sem_config sem_material sem_util
    EXTRA_LIBS ${HDF5_LIBRARIES}
)

# The FFT backend is private to srcrecv/inversion/RealFft.cpp: no header
# includes fftw3.h or pocketfft_hdronly.h, so only this library needs the
# include directory. The FFTW link, however, has to be PUBLIC for a static
# library, which is why +fftw reaches every executable (see the option's
# documentation above).
if(SEM_USE_FFTW)
    target_compile_definitions(sem_srcrecv PRIVATE SEM_USE_FFTW)
    target_include_directories(sem_srcrecv PRIVATE ${SEM_FFTW_INCLUDE_DIR})
    target_link_libraries(sem_srcrecv PUBLIC ${SEM_FFTW_LIB})
else()
    target_include_directories(sem_srcrecv PRIVATE
        ${PROJECT_SOURCE_DIR}/third_party/pocketfft)
endif()

# =============================================================================
# Layer 3: Integrators (Geometry, DOF ordering, kernels)
# =============================================================================
set(SEM_INTEG_SOURCES
    # Core framework
    integ/core/SEMGeometry.cpp
    integ/core/SEMDofOrdering.cpp
    # Stiffness integrator factory (free functions, one per physics/dim)
    integ/StiffnessIntegratorFactory.cpp
    # Mass integrators
    integ/mass/DiagonalMass.cpp
    # Attenuation models
    integ/attenuation/AttenuationModel.cpp
    integ/attenuation/GeneralizedZener.cpp
    # Stiffness kernels (template specializations - heavy compilation)
    integ/kernels/IsotropicElasticKernels2D.cpp
    integ/kernels/AnisotropicElasticKernels2D.cpp
    integ/kernels/AnisotropicElasticKernels3D.cpp
    integ/kernels/IsotropicElasticKernels3D.cpp
    integ/kernels/IsotropicAcousticKernels2D.cpp
    integ/kernels/IsotropicAcousticKernels3D.cpp
    integ/kernels/Visco_IsotropicElasticKernels2D.cpp
    integ/kernels/Visco_IsotropicElasticKernels3D.cpp
    integ/kernels/Visco_IsotropicAcousticKernels2D.cpp
    integ/kernels/Visco_IsotropicAcousticKernels3D.cpp
)
add_sem_library(sem_integ
    SOURCES ${SEM_INTEG_SOURCES}
    DEPS sem_material
)

# Apply -maxrregcount to 3D elastic kernel for register optimization
# This limits registers to 40, potentially improving occupancy at the cost of spills
# if(SEM_USE_CUDA)
#     set_source_files_properties(
#         integ/kernels/Visco_IsotropicElasticKernels3D.cpp
#         PROPERTIES COMPILE_FLAGS "--maxrregcount=40"
#     )
# endif()

# =============================================================================
# Layer 3.5: FWI (Sensitivity kernels)
# =============================================================================
set(SEM_FWI_SOURCES
    fwi/AcousticMemorySensitivity.cpp
    fwi/IsotropicAcousticSensitivity2D.cpp
    fwi/IsotropicAcousticSensitivity3D.cpp
    fwi/IsotropicElasticSensitivity2D.cpp
    fwi/AnisotropicElasticSensitivity2D.cpp
    fwi/AnisotropicElasticSensitivity3D.cpp
    fwi/IsotropicElasticSensitivity3D.cpp
    fwi/CheckpointStorage.cpp
    fwi/HelmholtzSmoothing.cpp
    fwi/SensitivityKernelFactory.cpp
    fwi/StrainDFT2D.cpp
    fwi/DFTFile.cpp
    fwi/PotentialDFT2D.cpp
)
add_sem_library(sem_fwi
    SOURCES ${SEM_FWI_SOURCES}
    DEPS sem_integ sem_material
    EXTRA_LIBS ${HDF5_LIBRARIES}
)

# =============================================================================
# Layer 4: Operators (Wave equation discretization)
# =============================================================================
set(SEM_OPERATOR_SOURCES
    operator/WaveOperator.cpp
    operator/WaveOperatorBase.cpp
    operator/damping/CerjanABC.cpp
    operator/OceanLoad.cpp
    operator/SharedDofSum.cpp
    operator/elastic/ElasticOperator.cpp
    operator/acoustic/AcousticOperator.cpp
    operator/OperatorFactory.cpp
)
add_sem_library(sem_operator
    SOURCES ${SEM_OPERATOR_SOURCES}
    DEPS sem_geo sem_integ sem_material sem_srcrecv
)

# =============================================================================
# Layer 5: IO (Wavefield output strategies)
# =============================================================================
set(SEM_IO_SOURCES
    io/WavefieldWriter.cpp
    io/ParaViewWavefieldWriter.cpp
    io/GMTWavefieldWriter.cpp
    io/GeoWavefieldWriter.cpp
    io/DivCurl.cpp
    io/WavefieldWriterFactory.cpp
    io/MaterialWriter.cpp
    io/FieldVizWriter.cpp
)
add_sem_library(sem_io
    SOURCES ${SEM_IO_SOURCES}
    DEPS sem_geo sem_material sem_util
)

# =============================================================================
# Layer 6: Simulation (High-level interface, time integration)
# =============================================================================
set(SEM_SIMULATION_SOURCES
    # New decomposed components
    simulation/SimulationComponents.cpp
    simulation/SimulationRunner.cpp
    simulation/SimulationIONew.cpp
    simulation/SimulationFacade.cpp
    simulation/Scales.cpp
    simulation/SimulationFacadeSetup.cpp
    simulation/OceanLoadSetup.cpp
    simulation/MeshRecordCheck.cpp
    simulation/SpongeCheck.cpp
    simulation/ForwardSide.cpp
    simulation/FieldDft.cpp
    # ForwardSimulation extends SimulationFacade
    simulation/ForwardSimulation.cpp
    # AdjointSimulation for FWI
    simulation/AdjointSide.cpp
    simulation/AdjointSimulation.cpp
    simulation/LinearizedResidualIO.cpp
    simulation/BornSource.cpp
    simulation/BornRun.cpp
    # Time integrator
    timeinteg/TimeIntegrator.cpp
)
add_sem_library(sem_simulation
    SOURCES ${SEM_SIMULATION_SOURCES}
    DEPS sem_operator sem_srcrecv sem_util sem_io sem_fwi sem_checkpoint
         sem_sphere_mesher
    EXTRA_LIBS ${HDF5_LIBRARIES}
)

# =============================================================================
# Layer 7: Coupling (fluid-solid)
# =============================================================================
set(SEM_COUPLING_SOURCES
    coupling/CoupledSimulationFacade.cpp
    coupling/CoupledAdjointSimulation.cpp
    coupling/FluidSolidInterface.cpp
)
add_sem_library(sem_coupling
    SOURCES ${SEM_COUPLING_SOURCES}
    DEPS sem_simulation sem_operator sem_material sem_config
)

# =============================================================================
# Convenience target: links all SEM libraries
# =============================================================================
add_library(sem INTERFACE)
target_link_libraries(sem INTERFACE
    sem_simulation
    sem_coupling
    sem_operator
    sem_integ
    sem_fwi
    sem_srcrecv
    sem_material
    sem_config
    sem_util
    sem_io
    sem_checkpoint
    sem_geo
    sem_sphere_mesher
)

# =============================================================================
# Main executables
# =============================================================================

# ForwardSimulation test with custom progress callback
add_executable(semsws semsws.cpp)
if(SEM_USE_CUDA)
    set_source_files_properties(semsws.cpp PROPERTIES LANGUAGE CUDA)
endif()
if(SEM_USE_HIP)
    target_compile_definitions(semsws PRIVATE SEM_USE_HIP)
endif()
if(SEM_USE_GPU_AWARE_MPI)
    target_compile_definitions(semsws PRIVATE SEM_USE_GPU_AWARE_MPI)
endif()
target_link_libraries(semsws PRIVATE sem)

# =============================================================================
# CLI tools
# =============================================================================
# add_sem_tool(<name> <source> [LIBS <extra libs>])
#
# One call is the whole of a tool: the executable, the link against `sem`, the
# CUDA language on its source when MFEM has CUDA (every source compiles as
# CUDA then, tools included: a forall in a .cpp that g++ compiles does not
# build for the device), and its entry in SEMSWS_BIN_TARGETS so it is
# installed. Adding a tool used to take three edits in three places, and the
# CUDA list had already fallen behind them.
set(SEMSWS_BIN_TARGETS semsws)
function(add_sem_tool name source)
    cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
    if(SEM_USE_CUDA)
        set_source_files_properties(${source} PROPERTIES LANGUAGE CUDA)
    endif()
    # HIP: no language change needed, hipcc handles .cpp files directly
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE sem ${ARG_LIBS})
    set(SEMSWS_BIN_TARGETS ${SEMSWS_BIN_TARGETS} ${name} PARENT_SCOPE)
endfunction()

# Serial tool to pre-partition meshes for memory-efficient loading
# Does not require MPI at runtime, but links against MFEM
add_sem_tool(partition_mesh tools/partition_mesh.cpp)

# Places an observation file's description on a mesh, before any run.
add_sem_tool(make_observation tools/make_observation.cpp)

# Spherical chunk mesher. Serial on purpose: the mesh is built once and then
# fed to partition_mesh, the same way the Cartesian workflow already goes.
add_sem_tool(sphere_mesh tools/sphere_mesh.cpp)

# Free oscillation periods: the reference a whole-Earth mesh is checked against.
add_sem_tool(normal_modes tools/normal_modes.cpp)

# A built-in model sampled onto a lon/lat/depth lattice, in the same column
# format the solver reads back as material.format=geographic_grid. Serial: it
# touches sem_geo and one output file, and nothing else.
add_sem_tool(model_grid tools/model_grid.cpp)

# Serial tool to name the seam between two attribute groups as a boundary.
# The mesher marks its own interfaces; this is how a mesh from elsewhere gets
# one, since only MFEM's v1.3 format carries named attribute sets.
add_sem_tool(tag_interface tools/tag_interface.cpp)

# Mesh refinement tool (MPI-parallel, config-based, all material formats)
add_sem_tool(refine_mesh tools/refine_mesh.cpp)

# Mesh quality evaluation tool (MPI-parallel, config-based)
add_sem_tool(evaluate_mesh tools/evaluate_mesh.cpp)

# Standalone material->BP export tool (MPI-parallel).
# Materializes a YAML-described material on its mesh's GLL points and writes
# vp/vs/rho [/qkappa/qmu] .bp files into a target directory. Used by the
# Python driver as a one-shot pre-pass so multi-shot runs can read the same
# BPs concurrently via material.format=adios2.
add_sem_tool(semsws_export_model tools/export_model.cpp)

# Helmholtz smoothing tool for kernels. The elevation grid it orients the
# widths by comes with sem (mesher/common, through sem_sphere_mesher).
add_sem_tool(smooth_kernel tools/smooth_kernel.cpp)

# MPI tool to combine partitioned mesh files for GLVis visualization
# Requires MPI at runtime (mpirun -np N)
add_sem_tool(combine_mesh tools/combine_mesh.cpp)

# sem_viz — offline .bp → paraview/glvis/gmt converter
add_sem_tool(sem_viz tools/sem_viz.cpp)

# -----------------------------------------------------------------------------
# FWI gradient / optimizer post-processing tools
# -----------------------------------------------------------------------------
# Per-shot kernel reduction
add_sem_tool(sum_kernels tools/sum_kernels.cpp)

# Boundary / attribute masking of MaterialFields
add_sem_tool(mask tools/mask.cpp)

# Pseudo-Hessian preconditioning
add_sem_tool(precondition_gradient tools/precondition_gradient.cpp)

# Outlier clipping (percentile / absolute / of_max)
add_sem_tool(clip_field tools/clip_field.cpp)

# Scalar scale of a MaterialField
add_sem_tool(scale_field tools/scale_field.cpp)

# L-BFGS direction (with secant-pair history on disk)
add_sem_tool(lbfgs_direction tools/lbfgs_direction.cpp)

# Steepest descent / accepted-step model update with bounds
add_sem_tool(update_model tools/update_model.cpp)

# Max |field| reduction (writes scalar to stdout / file)
add_sem_tool(max_abs tools/max_abs.cpp)

# Inner product of two MaterialFields, plain and quadrature-weighted
add_sem_tool(field_dot tools/field_dot.cpp)

# A MaterialField <-> flat binary, plus the quadrature measure and the GLL
# positions. The bridge for a driver written in Python: the .bp files are
# locked to the rank count that wrote them and there are no ADIOS2 Python
# bindings in this deployment.
add_sem_tool(field_raw tools/field_raw.cpp)

# Fluid-solid coupling probe executables — dev-only tools consumed by
# the setup-phase pytest modules (test_facade_setup, test_interface_dof,
# test_gmsh_ingestion, etc.). End users running the quantitative
# coupling regression suite don't need them, so gate behind
# -DSEM_BUILD_COUPLING_PROBES=ON to avoid adding ~3 extra binaries to
# the default build.
if(SEM_BUILD_COUPLING_PROBES)
    # GMSH attribute probe: verify GMSH Physical Volume attribute
    # inheritance and ParSubMesh::CreateFromDomain.
    add_sem_tool(coupling_probe_gmsh tools/coupling_probe_gmsh.cpp)

    # Facade setup probe:
    add_sem_tool(coupling_probe_facade tools/coupling_probe_facade.cpp)

    # Interface probe: exercises FluidSolidInterface::Setup and the
    # Extract* gather paths against an analytical field.
    add_sem_tool(coupling_probe_interface tools/coupling_probe_interface.cpp)
endif()

# =============================================================================
# Install rules (Spack / cmake --install)
#
# The programs, the public headers and the static layer libraries. The
# libraries and the `sem` target that links them all are exported as
# semsws::<name> (the semswsTargets set, written by the top-level
# CMakeLists.txt), so another project builds on an installed semsws with
#   find_package(semsws REQUIRED)
#   target_link_libraries(app PRIVATE semsws::sem)
# =============================================================================

set(SEMSWS_LIB_TARGETS
    sem_checkpoint sem_config sem_material sem_srcrecv sem_util sem_integ
    sem_fwi sem_operator sem_io sem_simulation sem_coupling
    sem_geo sem_sphere_mesher
)

install(TARGETS ${SEMSWS_LIB_TARGETS} sem
    EXPORT semswsTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(TARGETS ${SEMSWS_BIN_TARGETS}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/semsws
    FILES_MATCHING PATTERN "*.hpp"
)
install(DIRECTORY ${PROJECT_SOURCE_DIR}/mesher/sphere/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/semsws
    FILES_MATCHING PATTERN "*.hpp"
)

# The package configuration find_package(semsws) reads: the dependencies as
# this build found them, then the exported targets (installed by the top-level
# CMakeLists.txt, once mesher/common has added sem_mesher_common to the set).
include(CMakePackageConfigHelpers)
set(SEM_PRECISION_WORD "${SEM_PRECISION}")
foreach(_flag SEM_USE_CUDA MFEM_USE_UMPIRE MFEM_USE_OPENMP)
    if(${_flag})
        set(${_flag}_BOOL TRUE)
    else()
        set(${_flag}_BOOL FALSE)
    endif()
endforeach()
configure_package_config_file(
    ${PROJECT_SOURCE_DIR}/cmake/semswsConfig.cmake.in
    ${PROJECT_BINARY_DIR}/semswsConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/semsws)
write_basic_package_version_file(
    ${PROJECT_BINARY_DIR}/semswsConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(FILES
    ${PROJECT_BINARY_DIR}/semswsConfig.cmake
    ${PROJECT_BINARY_DIR}/semswsConfigVersion.cmake
    ${PROJECT_SOURCE_DIR}/cmake/FindMFEMFromMakeConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/semsws)
