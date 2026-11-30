// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file max_abs.cpp
 * @brief Compute the global max absolute value of an ADIOS2 .bp MaterialField
 *
 * Reads a field from a .bp file, 2D or 3D, and computes max(|data|) across all
 * MPI ranks. Result is written to an output file.
 *
 * A field holding a NaN or an infinity is refused, naming the file (a
 * comparison with a NaN is false, so it would otherwise be skipped).
 *
 * Usage:
 *   mpirun -np N max_abs --field A.bp --output result.txt
 *
 * Output file contains a single line:
 *   MAX_ABS=<value>
 */

#include "material/ADIOS2IO.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>
#include <algorithm>
#include <cmath>

using namespace SEM;
using namespace mfem;

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string field_file, output;
    std::string device_str = "cpu";

    ToolArgs args("max_abs", argc, argv);
    args.Usage("Usage: max_abs --field A.bp --output result.txt "
               "[--device D (ignored: host only)]\n");
    args.Add({"--field"}, field_file);
    args.Add({"--output"}, output);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    if (!args.Parse()) { return args.ExitCode(); }

    if (field_file.empty() || output.empty()) {
        return args.Fail("--field and --output are required");
    }


    MPI_Comm comm = MPI_COMM_WORLD;

    int ne = 0, per_elem = 0;
    const Vector data = LoadFieldFlatBP(field_file, "data", comm, ne, per_elem);
    const int n = data.Size();

    // The largest magnitude and whether anything was not finite, in one
    // reduction: both are maxima, and exact.
    const real_t* d = data.HostRead();
    double local[2] = {0.0, 0.0};
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(d[i])) { local[1] = 1.0; continue; }
        local[0] = std::max(local[0], static_cast<double>(std::abs(d[i])));
    }
    double global[2] = {0.0, 0.0};
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_MAX, comm);
    if (global[1] != 0.0) {
        if (Mpi::Root()) {
            std::cerr << "max_abs: " << field_file
                      << " holds a value that is not finite\n";
        }
        return 1;
    }

    if (!WriteScalars(output, {{"MAX_ABS", global[0]}})) {
        std::cerr << "max_abs: cannot write " << output << "\n";
        return 1;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
