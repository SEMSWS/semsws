// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FieldRaw.hpp
 * @brief The flat binary a field crosses to Python in, written and read
 *
 * The format is field_raw.cpp's (described there): a header, the per-rank
 * counts, then each component's values rank after rank, in element order.
 * field_raw moves fields between it and .bp; smooth_kernel reads and writes
 * it directly, so a field the driver holds in numpy is smoothed without a
 * field_raw launch on either side.
 */
#ifndef SEM_TOOLS_FIELDRAW_HPP
#define SEM_TOOLS_FIELDRAW_HPP

#include <mfem.hpp>
#include <mpi.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace SEM {

constexpr char kRawMagic[8] = {'S', 'E', 'M', 'R', 'A', 'W', '1', '\0'};

/// A path in this format, by its name.
inline bool IsRawPath(const std::string& path) {
    const std::string ext = ".raw";
    return path.size() > ext.size()
        && path.compare(path.size() - ext.size(), ext.size(), ext) == 0;
}

/// Write `local` (ncomp blocks, each `n_local` long) on rank 0, a block and a
/// rank at a time: only one rank's block is held besides its own, and no count
/// but one rank's has to fit an int. Every rank returns the same answer: a
/// rank that went on while rank 0 stopped would wait in the next job's
/// collective for ever.
inline bool WriteRaw(const std::string& path, const std::vector<double>& local,
                     int n_local, int ncomp, int dim, MPI_Comm comm,
                     const char* tool = "field_raw")
{
    int nprocs = 0, rank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &rank);

    std::vector<int> counts(nprocs, 0);
    MPI_Gather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);

    long long total = 0;
    std::ofstream ofs;
    int ok = 1;
    if (rank == 0) {
        for (int c : counts) { total += c; }
        ofs.open(path, std::ios::binary);
        if (!ofs.good()) {
            std::cerr << tool << ": cannot write " << path << std::endl;
            ok = 0;
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) return false;

    if (rank != 0) {
        for (int c = 0; c < ncomp; ++c) {
            MPI_Send(local.data() + static_cast<size_t>(c) * n_local, n_local,
                     MPI_DOUBLE, 0, c, comm);
        }
        MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
        return ok != 0;
    }

    const int64_t hdr[4] = {nprocs, ncomp, total, dim};
    ofs.write(kRawMagic, 8);
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (int r = 0; r < nprocs; ++r) {
        const int64_t c = counts[r];
        ofs.write(reinterpret_cast<const char*>(&c), sizeof(c));
    }
    std::vector<double> block;
    for (int c = 0; c < ncomp; ++c) {
        for (int r = 0; r < nprocs; ++r) {
            const double* src = local.data() + static_cast<size_t>(c) * n_local;
            if (r > 0) {
                block.resize(counts[r]);
                MPI_Recv(block.data(), counts[r], MPI_DOUBLE, r, c, comm,
                         MPI_STATUS_IGNORE);
                src = block.data();
            }
            ofs.write(reinterpret_cast<const char*>(src),
                      static_cast<std::streamsize>(counts[r]) * sizeof(double));
        }
    }
    ofs.close();
    ok = ofs.good() ? 1 : 0;
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) {
        std::cerr << tool << ": short write to " << path << std::endl;
        return false;
    }
    std::cout << "[" << tool << "] wrote " << path << "  ncomp=" << ncomp
              << " ndof=" << total << " nprocs=" << nprocs << std::endl;
    return true;
}

/// Read a one-component raw file on rank 0 and hand each rank its values, in
/// rank order and a rank at a time.
inline bool ReadRawScatter(const std::string& path, int n_local,
                           std::vector<double>& out, MPI_Comm comm,
                           const char* tool = "field_raw")
{
    int nprocs = 0, rank = 0;
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &rank);

    std::vector<int> counts(nprocs, 0);
    MPI_Gather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);

    std::ifstream ifs;
    int ok = 1;
    if (rank == 0) {
        ifs.open(path, std::ios::binary);
        char magic[8] = {0};
        int64_t hdr[4] = {0, 0, 0, 0};
        if (!ifs.good() || !ifs.read(magic, 8) ||
            !ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            std::cerr << tool << ": cannot read header of " << path
                      << std::endl;
            ok = 0;
        } else if (std::memcmp(magic, kRawMagic, 8) != 0) {
            std::cerr << tool << ": " << path << " is not a SEMRAW1 file"
                      << std::endl;
            ok = 0;
        } else if (hdr[0] != nprocs) {
            std::cerr << tool << ": " << path << " was written with " << hdr[0]
                      << " ranks, loading with " << nprocs << std::endl;
            ok = 0;
        } else if (hdr[1] != 1) {
            std::cerr << tool << ": " << path << " holds " << hdr[1]
                      << " components; a field read back has one"
                      << std::endl;
            ok = 0;
        }
        long long total = 0;
        if (ok) {
            for (int r = 0; r < nprocs; ++r) {
                int64_t c = 0;
                ifs.read(reinterpret_cast<char*>(&c), sizeof(c));
                total += c;
                if (c != counts[r]) {
                    std::cerr << tool << ": " << path << " has " << c
                              << " values for rank " << r << " but that rank "
                              << "holds " << counts[r] << std::endl;
                    ok = 0;
                }
            }
        }
        if (ok && total != hdr[2]) {
            std::cerr << tool << ": per-rank counts sum to " << total
                      << ", header says " << hdr[2] << std::endl;
            ok = 0;
        }
        if (ok) {
            // The whole file has to be there before any rank is sent a part.
            const std::streampos data = ifs.tellg();
            ifs.seekg(0, std::ios::end);
            const long long held = ifs.tellg() - data;
            ifs.seekg(data);
            if (!ifs || held < total * static_cast<long long>(sizeof(double))) {
                std::cerr << tool << ": short read from " << path << std::endl;
                ok = 0;
            }
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    if (!ok) return false;

    out.assign(static_cast<size_t>(n_local), 0.0);
    if (rank != 0) {
        MPI_Recv(out.data(), n_local, MPI_DOUBLE, 0, 0, comm, MPI_STATUS_IGNORE);
        return true;
    }
    std::vector<double> block;
    for (int r = 0; r < nprocs; ++r) {
        block.resize(counts[r]);
        ifs.read(reinterpret_cast<char*>(block.data()),
                 static_cast<std::streamsize>(counts[r]) * sizeof(double));
        MFEM_VERIFY(ifs, tool << ": short read from " << path);
        if (r == 0) { out = block; }
        else { MPI_Send(block.data(), counts[r], MPI_DOUBLE, r, 0, comm); }
    }
    return true;
}

}  // namespace SEM

#endif  // SEM_TOOLS_FIELDRAW_HPP
