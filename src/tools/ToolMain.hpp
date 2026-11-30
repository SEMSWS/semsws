// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ToolMain.hpp
 * @brief The one place a tool's errors end: printed, then MPI_Abort
 *
 * The config layer, the readers and the models refuse by throwing, and
 * semsws's main catches what they throw, prints it with the rank that raised
 * it, and calls MPI_Abort. A tool that did not catch ended in std::terminate
 * instead: a core file from every rank that threw (hundreds of gigabytes on a
 * large node) and the other ranks left waiting in a collective until the
 * launcher noticed. Every tool's main goes through RunToolMain, so a refusal
 * ends a tool exactly as it ends a run.
 */
#ifndef SEM_TOOLS_TOOLMAIN_HPP
#define SEM_TOOLS_TOOLMAIN_HPP

#include <mpi.h>

#include <exception>
#include <iostream>

namespace SEM {

/// Run @a body(argc, argv) and return what it returns; an exception it lets
/// out is printed as semsws prints one -- "Error on rank N: ..." -- and ends
/// the job with MPI_Abort, or with exit status 1 when MPI is not running.
inline int RunToolMain(int argc, char* argv[], int (*body)(int, char*[])) {
    try {
        return body(argc, argv);
    } catch (const std::exception& e) {
        int initialized = 0;
        int finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        const bool mpi = initialized && !finalized;
        int rank = 0;
        if (mpi) { MPI_Comm_rank(MPI_COMM_WORLD, &rank); }
        std::cerr << "Error on rank " << rank << ": " << e.what() << std::endl;
        if (mpi) { MPI_Abort(MPI_COMM_WORLD, 1); }
    }
    return 1;
}

}  // namespace SEM

#endif  // SEM_TOOLS_TOOLMAIN_HPP
