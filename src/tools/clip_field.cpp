// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file clip_field.cpp
 * @brief Clip a scalar BP field's values into a symmetric range to suppress
 *        outliers before downstream processing (e.g. gradient smoothing).
 *
 * Modes:
 *   --mode percentile --percentile P      (0 <= P <= 100)
 *       Threshold = P-th percentile of |x| over all values
 *       (PercentileOfAbs: a bisection, nothing gathered).
 *       Each x is clipped to ±threshold.
 *   --mode absolute --value V
 *       Clip x to [−V, +V].
 *   --mode of_max --fraction F            (0 < F <= 1)
 *       Threshold = F · max(|x|) over all values (MPI-Allreduce).
 *       Each x is clipped to ±threshold.
 *
 * Usage:
 *   mpirun -np N clip_field --input g.bp --output g_clipped.bp \
 *       --mode percentile --percentile 99.0
 *
 * With --config C.yaml --freeze-attr IDs, the elements of those attributes
 * are left out of the threshold, set to zero in the output, and not clipped.
 *
 * Notes: when input == output, the file is overwritten in place.
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigLoaders.hpp"
#include "material/AttributeMask.hpp"
#include "common/FieldPercentile.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

using namespace SEM;
using namespace mfem;

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string input_file, output_file, mode = "percentile";
    std::string config_file;
    Freeze freeze;
    real_t percentile = 99.0;
    real_t abs_value = 0.0;
    bool have_abs_value = false;
    real_t fraction = 0.95;
    std::string device_str = "cpu";

    ToolArgs args("clip_field", argc, argv);
    args.Usage("Usage: clip_field --input X.bp --output Y.bp "
               "--mode percentile|absolute|of_max "
               "[--percentile P | --value V | --fraction F]\n"
               "  [--config C.yaml --freeze-attr IDs]  (elements of these "
               "attributes: zero in the output, out of the threshold)\n"
               "  [--device D]  (ignored: host only)\n");
    args.Add({"--input"}, input_file);
    args.Add({"--output"}, output_file);
    args.Add({"--mode"}, mode);
    args.Add({"--percentile"}, percentile);
    args.Add({"--value"}, abs_value);
    args.Add({"--fraction"}, fraction);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    args.Add({"--config"}, config_file);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    if (!args.Parse()) { return args.ExitCode(); }
    have_abs_value = args.Given("--value");

    if (input_file.empty() || output_file.empty()) {
        return args.Fail("--input and --output are required");
    }
    if (freeze.Any() && config_file.empty()) {
        return args.Fail("--freeze-attr requires --config");
    }
    if (mode != "percentile" && mode != "absolute" && mode != "of_max") {
        return args.Fail("unknown --mode '" + mode + "'");
    }
    // Out of range is refused.
    if (mode == "percentile" && !(percentile >= 0.0 && percentile <= 100.0)) {
        return args.Fail("--percentile must be in [0, 100], got "
                         + std::to_string(percentile));
    }
    if (mode == "of_max" && !(fraction > 0.0 && fraction <= 1.0)) {
        return args.Fail("--fraction must be in (0, 1], got "
                         + std::to_string(fraction));
    }
    // A magnitude in the units of whatever field this is; there is no
    // default that means anything, and zero is refused.
    if (mode == "absolute" && (!have_abs_value || !(std::abs(abs_value) > 0.0))) {
        return args.Fail("--mode absolute needs a non-zero --value; it is the "
                         "magnitude to clip at, and there is no default for one");
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    MaterialField field = LoadFieldBP(input_file, "data", comm);
    const std::string quantity = ReadFieldQuantityBP(input_file, comm);
    const int n = field.Size();
    real_t* h = field.Data().HostReadWrite();

    // Frozen elements, per value: out of the threshold sample, not clipped,
    // and zero in the output. Element by element -- a node on the frozen
    // boundary carries one value in each element, and only the frozen one's
    // is frozen.
    std::vector<unsigned char> active_local(n, 1);  // 1 = active (default)
    if (freeze.Any()) {
        SemSpace space = LoadToolSpace(config_file, comm);
        if (!freeze.Setup(*space.fes, "clip_field")) { return 1; }
        freeze.Zero(field.Data());
        h = field.Data().HostReadWrite();
        for (int i = 0; i < n; i++) { active_local[i] = freeze.Frozen(i) ? 0 : 1; }
    }

    // Build a contiguous host buffer of active values for threshold computation.
    std::vector<real_t> active_buf;
    active_buf.reserve(n);
    for (int i = 0; i < n; i++) if (active_local[i]) active_buf.push_back(h[i]);
    const int n_active = static_cast<int>(active_buf.size());
    const real_t* active_data = active_buf.data();

    real_t threshold = 0;
    if (mode == "percentile") {
        threshold = PercentileOfAbs(active_data, n_active, percentile, comm);
    } else if (mode == "absolute") {
        threshold = std::abs(abs_value);
    } else {
        threshold = fraction * GlobalMaxAbs(active_data, n_active, comm,
                                            input_file);
    }

    long long counts[2] = {0, n};
    if (threshold > 0) {
        for (int i = 0; i < n; i++) {
            if (!active_local[i]) continue;
            if (h[i] >  threshold) { h[i] =  threshold; counts[0]++; }
            else if (h[i] < -threshold) { h[i] = -threshold; counts[0]++; }
        }
    }

    long long totals[2] = {0, 0};
    MPI_Reduce(counts, totals, 2, MPI_LONG_LONG, MPI_SUM, 0, comm);

    if (Mpi::Root()) {
        std::cout << "clip_field: mode=" << mode
                  << " threshold=" << std::scientific << std::setprecision(3) << threshold
                  << " clipped " << totals[0] << "/" << totals[1] << " DOFs\n";
    }

    SaveFieldLikeBP(output_file, "data", field, input_file, comm, quantity);
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
