// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Directories.hpp
 * @brief mkdir -p that stops the run when it cannot.
 */
#pragma once

#include <mfem.hpp>

#include <filesystem>
#include <string>
#include <system_error>

namespace SEM {

/// Create `path` and every parent it needs. A writer's directory can sit
/// under parents nobody else makes -- a coupled run writes to
/// <out>/vis/<side>/ -- and a one-level mkdir there failed, was ignored, and
/// left every later open quietly writing nothing; so this aborts instead.
inline void MakeDirectories(const std::string& path) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    MFEM_VERIFY(!ec, "cannot create directory '" << path << "': " << ec.message());
}

/// MakeDirectories on rank 0, then a barrier, so every rank may write there.
inline void MakeDirectoriesOnRoot(const std::string& path, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) { MakeDirectories(path); }
    MPI_Barrier(comm);
}

}  // namespace SEM
