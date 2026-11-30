// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file profiler_regions_test.cpp
 * @brief Two profiled regions in one scope, with profiling on
 *
 * PROFILE_REGION pasted __LINE__ without expanding it, so every region was
 * named _sem_prof___LINE__ and a second one in the same scope was a
 * redeclaration: a build with SEM_ENABLE_PROFILING stopped at the first
 * scope that timed two things. This file is that scope; it compiling is the
 * test, and both regions are then seen by the profiler.
 */

#ifndef SEM_ENABLE_PROFILING
#define SEM_ENABLE_PROFILING
#endif
#include "util/Profiler.hpp"

#include <cstdio>

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    {
        PROFILE_REGION("first");
        PROFILE_REGION("second");
    }
    std::printf("profiler_regions_test: two regions in one scope compiled and ran\n");
    return 0;
}
