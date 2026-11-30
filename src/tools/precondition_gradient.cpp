// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file precondition_gradient.cpp
 * @brief Precondition gradient with pseudo-Hessian diagonal approximation
 *
 * Water-level preconditioning with normalized Hessian:
 *   H_norm = H / max(|H|)
 *   g_prec = g / (|H_norm| + delta)
 *
 * This normalizes the Hessian to [0, 1] before division, so the output
 * retains the gradient's scale modulated by the relative Hessian pattern.
 * delta is a water-level fraction (default 1e-2) preventing division by zero.
 *
 * The water level is delta times a reference, max|H| by default. With
 * `--reference percentile --percentile P` the reference is the P-th
 * percentile of |H| over the unfrozen values instead:
 *   g_prec = g / (|H| / H_P + delta)
 * max|H| sits at the sources and receivers, where the pseudo-Hessian is
 * singular, and can be nine orders above |H| a few kilometres down. A water
 * level measured from it is then larger than H everywhere but next to the
 * acquisition, and the division is by a constant: the depth decay of the
 * gradient goes through untouched. Measured from the bulk of the
 * distribution, the level sits where H is, and the deep part is scaled up
 * by up to 1/delta. The output's overall scale changes with the reference;
 * the driver's step length is set from the direction's own size.
 *
 * Usage:
 *   mpirun -np N precondition_gradient \
 *       --config sim.yaml \
 *       --gradient kernel_vp_smooth.bp \
 *       --hessian hessian_vp_smooth.bp \
 *       --output precond_vp.bp \
 *       --delta 1e-2 \
 *       --reference percentile --percentile 50 \
 *       --freeze-attr 1 \
 *       --device cuda
 */

#include "material/AttributeMask.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include "common/FieldPercentile.hpp"
#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigLoaders.hpp"
#include <mfem.hpp>
#include <iostream>
#include <string>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <set>
#include <vector>

using namespace SEM;
using namespace mfem;

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string config_file, gradient_file, hessian_file, output_file;
    std::string device_str = "cpu";
    real_t delta = 1e-2;
    std::string reference = "max";
    real_t percentile = 50.0;
    Freeze freeze;

    ToolArgs args("precondition_gradient", argc, argv);
    args.Usage(
        "Usage: precondition_gradient \\\n"
        "  --gradient G.bp --hessian H.bp --output O.bp\n"
        "  [--config sim.yaml]  (required for --freeze-attr)\n"
        "  [--delta DELTA]      (water-level fraction, > 0, default 1e-2)\n"
        "  [--reference max|percentile]  (what DELTA is a fraction of:\n"
        "                        max|H|, the default, or a percentile of |H|)\n"
        "  [--percentile P]     (with --reference percentile; 0 < P <= 100,\n"
        "                        default 50)\n"
        "  [--freeze-attr 1,2]  (elements of these attributes: zero in the\n"
        "                        output and left out of max|H|)\n"
        "  [--device cpu|cuda]  (default: cpu)\n");
    args.Add({"--config"}, config_file);
    args.Add({"--gradient"}, gradient_file);
    args.Add({"--hessian"}, hessian_file);
    args.Add({"--output"}, output_file);
    args.Add({"--delta"}, delta);
    args.Add({"--device"}, device_str);
    args.Add({"--reference"}, reference);
    args.Add({"--percentile"}, percentile);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    if (!args.Parse()) { return args.ExitCode(); }

    if (gradient_file.empty() || hessian_file.empty() || output_file.empty()) {
        return args.Fail("--gradient, --hessian and --output are required");
    }
    if (freeze.Any() && config_file.empty()) {
        return args.Fail("--freeze-attr requires --config");
    }

    if (reference != "max" && reference != "percentile") {
        return args.Fail("unknown --reference '" + reference
                         + "' (max | percentile)");
    }
    // Nought divides by zero wherever H is zero -- every frozen element --
    // and a negative level flips the sign of the gradient where |H| is below
    // it.
    if (!(delta > 0.0)) {
        return args.Fail("--delta is a water level and has to be positive");
    }
    if (reference == "max" && args.Given("--percentile")) {
        return args.Fail("--percentile is the reference of --reference "
                         "percentile; with --reference max it would be "
                         "ignored");
    }
    if (reference == "percentile" && !(percentile > 0.0 && percentile <= 100.0)) {
        return args.Fail("--percentile must be in (0, 100], got "
                         + std::to_string(percentile));
    }

    Device device(device_str);

    MPI_Comm comm = MPI_COMM_WORLD;

    if (Mpi::Root()) {
        std::cout << "Loading gradient: " << gradient_file << std::endl;
    }
    MaterialField gradient = LoadFieldBP(gradient_file, "data", comm);

    if (Mpi::Root()) {
        std::cout << "Loading Hessian: " << hessian_file << std::endl;
    }
    MaterialField hessian = LoadFieldBP(hessian_file, "data", comm);

    RequireSameSize(hessian.Data().Size(), gradient.Data().Size(),
                    "Hessian " + hessian_file, "gradient " + gradient_file);

    // Frozen elements: zero in the gradient and in the Hessian, element by
    // element, before max|H| is taken -- so they neither appear in the output
    // nor set the water level for the rest.
    if (freeze.Any()) {
        SemSpace space = LoadToolSpace(config_file, comm);
        if (!freeze.Setup(*space.fes, "precondition_gradient")) { return 1; }
        freeze.Zero(gradient.Data());
        freeze.Zero(hessian.Data());
    }

    const int total_size = gradient.Data().Size();

    // max(|H|) across all MPI ranks (after masking)
    const real_t* h_host = hessian.Data().HostRead();
    const real_t global_max = GlobalMaxAbs(h_host, total_size, comm,
                                           "Hessian " + hessian_file);

    if (Mpi::Root()) {
        std::cout << "  max(|H|) = " << global_max
                  << ", delta (threshold) = " << delta << std::endl;
    }

    // Said after the mask, so it has to name the mask: zeroing every attribute
    // the field has leaves nothing behind, and blaming the adjoint run for
    // that sends the reader to the wrong place.
    SEM_CONFIG_REQUIRE(global_max > 0.0,
        "Hessian is zero everywhere — cannot precondition. The adjoint "
        "simulation wrote no Hessian, or --freeze-attr covered every attribute "
        "the field has, or -- in a single-precision build -- it was computed "
        "and then underflowed: the pseudo-Hessian is a sum of squares of the "
        "forward field, so a field around 1e-25 squares to 1e-50 and a float "
        "holds nothing below 1e-45. A test problem with a weak source reaches "
        "that; a survey with real amplitudes does not.");

    // The reference the water level is a fraction of: max|H|, or a
    // percentile of |H| over the unfrozen values (frozen ones are zero by now
    // and would pull it down).
    real_t href = global_max;
    if (reference == "percentile") {
        std::vector<real_t> active;
        active.reserve(total_size);
        for (int i = 0; i < total_size; i++) {
            if (!freeze.Any() || !freeze.Frozen(i)) { active.push_back(h_host[i]); }
        }
        href = PercentileOfAbs(active.data(), static_cast<int>(active.size()),
                               percentile, comm);
        SEM_CONFIG_REQUIRE(href > 0.0,
            "the " << percentile << "th percentile of "
            "|H| over the unfrozen values is 0 -- more than that share of the "
            "Hessian is zero. Take a higher percentile.");
        if (Mpi::Root()) {
            std::cout << "  reference: " << percentile << "th percentile of |H| = "
                      << href << " (max|H| / reference = " << global_max / href
                      << ")" << std::endl;
        }
    }

    // Water-level preconditioning with normalized Hessian:
    //   g_prec = g / (|H| / href + delta)
    // With href = max|H| this keeps the output on the same scale as g,
    // modulated by the relative Hessian pattern.
    {
        const real_t inv_hmax = 1.0 / href;
        const real_t d = delta;
        real_t* g_data = gradient.Data().ReadWrite();
        const real_t* h_data = hessian.Data().Read();
        mfem::forall(total_size, [=] MFEM_HOST_DEVICE (int i) {
            g_data[i] = g_data[i] / (fabs(h_data[i]) * inv_hmax + d);
        });
    }

    if (Mpi::Root()) {
        std::cout << "  Hessian normalized by "
                  << (reference == "max" ? "max(|H|)" : "the percentile") << " = "
                  << href << std::endl;
        std::cout << "  Water-level delta = " << delta << std::endl;
        std::cout << "  Max amplification at H=0: 1/delta = "
                  << 1.0 / delta << std::endl;
    }

    if (Mpi::Root()) {
        std::cout << "Saving: " << output_file << std::endl;
    }
    SaveFieldLikeBP(output_file, "data", gradient, gradient_file,
                    comm, ReadFieldQuantityBP(gradient_file, comm));

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
