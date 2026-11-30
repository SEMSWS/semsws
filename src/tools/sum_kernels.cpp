// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file sum_kernels.cpp
 * @brief Sum multiple per-source kernels into a total kernel
 *
 * Reads kernels from ADIOS2 .bp files and sums them element-wise, in double
 * whatever `real_t` is: a sum over shots is a sum of terms of either sign.
 * The config's mesh and order give the size every input has to have on each
 * rank, so a kernel off another space is refused rather than added past the
 * end of the shorter one.
 *
 * Usage:
 *   mpirun -np N sum_kernels \
 *       --config sim.yaml \
 *       --inputs kernel_src000.bp,kernel_src001.bp,kernel_src002.bp \
 *       --output kernel_total.bp
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <sstream>

using namespace SEM;
using namespace mfem;

static std::vector<std::string> SplitComma(const std::string& s) {
    std::vector<std::string> result;
    std::istringstream iss(s);
    std::string token;
    while (std::getline(iss, token, ',')) {
        if (!token.empty()) {
            result.push_back(token);
        }
    }
    return result;
}

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string config_file, inputs_str, output_file;
    std::string device_str = "cpu";

    ToolArgs args("sum_kernels", argc, argv);
    args.Usage("Usage: sum_kernels --config C.yaml "
               "--inputs a.bp,b.bp,... --output total.bp "
               "[--device D (ignored: host only)]\n");
    args.Add({"--config"}, config_file);
    args.Add({"--inputs"}, inputs_str);
    args.Add({"--output"}, output_file);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    if (!args.Parse()) { return args.ExitCode(); }

    if (config_file.empty() || inputs_str.empty() || output_file.empty()) {
        return args.Fail("--config, --inputs and --output are required");
    }


    std::vector<std::string> input_files = SplitComma(inputs_str);
    if (input_files.empty()) {
        if (Mpi::Root()) {
            std::cerr << "Error: No input files specified\n";
        }
        return 1;
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    SemSpace space = LoadToolSpace(config_file, comm);
    const int n = ElementLocalSize(*space.fes);

    // The first kernel carries the metadata the output is written with; the
    // sum itself is held in double until it is written.
    MaterialField total;
    std::vector<double> sum(static_cast<std::size_t>(n), 0.0);
    for (size_t i = 0; i < input_files.size(); i++) {
        if (Mpi::Root()) {
            std::cout << "Loading kernel [" << i << "]: " << input_files[i] << std::endl;
        }
        MaterialField k = LoadFieldBP(input_files[i], "data", comm);
        RequireSameSize(k.Data().Size(), n, input_files[i],
                        "the space of " + config_file);
        const real_t* kd = k.Data().HostRead();
        for (int j = 0; j < n; j++) { sum[j] += static_cast<double>(kd[j]); }
        if (i == 0) { total = std::move(k); }
    }
    real_t* td = total.Data().HostWrite();
    for (int j = 0; j < n; j++) { td[j] = static_cast<real_t>(sum[j]); }

    // Save total kernel
    if (Mpi::Root()) {
        std::cout << "Saving total kernel (" << input_files.size()
                  << " sources): " << output_file << std::endl;
    }
    // A sum is the same quantity as what it sums, as every other tool keeps it.
    SaveFieldLikeBP(output_file, "data", total, input_files[0], comm,
                    ReadFieldQuantityBP(input_files[0], comm));

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
