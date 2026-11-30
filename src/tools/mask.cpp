// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file mask.cpp
 * @brief Zero out field values in sponge absorbing boundary regions
 *
 * Reads a BP field, identifies DOFs within the sponge layer using the same
 * distance-based criteria as CerjanABC, zeros them out, and saves the result.
 *
 * Usage:
 *   mpirun -np N mask \
 *       --config sim.yaml \
 *       --input kernel.bp \
 *       --output masked.bp
 *
 *   mpirun -np N mask \
 *       --config sim.yaml \
 *       --input kernel.bp \
 *       --overwrite
 */

#include "operator/damping/CerjanABC.hpp"
#include "operator/Operator.hpp"
#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigLoaders.hpp"
#include "material/AttributeMask.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "common/BoundaryUtils.hpp"
#include <mfem.hpp>
#include <iostream>
#include <string>
#include <cmath>
#include <vector>

using namespace SEM;
using namespace mfem;

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    // Parse arguments
    std::string config_file, input_file, output_file;
    std::string device_str = "cpu";
    bool overwrite = false;
    bool taper = false;
    bool no_sponge = false;
    Freeze freeze;

    ToolArgs args("mask", argc, argv);
    args.Usage(
        "Usage: mask --config C.yaml --input X.bp "
        "[--output Y.bp | --overwrite] [--taper|--no-sponge] "
        "[--freeze-attr ID1,ID2,...] [--device D (ignored: host only)]\n"
        "  --taper:       apply cosine taper instead of zeroing in sponge\n"
        "  --no-sponge:   skip sponge masking entirely (--freeze-attr still applied)\n"
        "  --freeze-attr: elements of these attributes are zero in the output; "
        "every other element keeps its own values (combines with the sponge "
        "mask)\n"
        "  Each value is masked by where its own GLL point lies, element by "
        "element, so a value outside the sponge is never changed.\n");
    args.Add({"--config"}, config_file);
    args.Add({"--input"}, input_file);
    args.Add({"--output"}, output_file);
    args.Flag({"--overwrite"}, overwrite);
    args.Flag({"--taper"}, taper);
    args.Flag({"--no-sponge"}, no_sponge);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    if (!args.Parse()) { return args.ExitCode(); }

    if (config_file.empty() || input_file.empty()) {
        return args.Fail("--config and --input are required");
    }

    if (taper && no_sponge) {
        return args.Fail("--taper and --no-sponge contradict each other: one "
                         "tapers the sponge, the other leaves it alone");
    }

    if (output_file.empty() && !overwrite) {
        return args.Fail("must specify --output or --overwrite");
    }

    if (overwrite) {
        output_file = input_file;
    }


    MPI_Comm comm = MPI_COMM_WORLD;

    const std::unique_ptr<YamlConfig> config = LoadToolConfig(config_file);

    // Read absorbing boundary config
    ABCConfig abc = config->GetABCConfig();
    const bool sponge_active = !no_sponge && !abc.sides.empty() && abc.thickness > 0.0;
    if (!sponge_active && !freeze.Any()) {
        if (Mpi::Root()) {
            std::cout << "Nothing to mask (no sponge, no --freeze-attr)." << std::endl;
        }
        // Just copy input to output if different
        if (input_file != output_file) {
            MaterialField field = LoadFieldBP(input_file, "data", comm);
            SaveFieldLikeBP(output_file, "data", field, input_file, comm,
                            ReadFieldQuantityBP(input_file, comm));
        }
        return 0;
    }

    SemSpace space = LoadSemSpace(*config, comm);
    const int dim = space.dim;

    ParMesh* pmesh = space.mesh.get();
    ParFiniteElementSpace& fes = *space.fes;

    if (!freeze.Setup(fes, "mask")) { return 1; }

    // Load field
    if (Mpi::Root()) {
        std::cout << "Loading field: " << input_file << std::endl;
    }
    MaterialField mat_field = LoadFieldBP(input_file, "data", comm);
    // Masking zeroes parts of a field; it stays the same quantity.
    const std::string quantity = ReadFieldQuantityBP(input_file, comm);

    Vector& values = mat_field.Data();
    RequireSameSize(values.Size(), ElementLocalSize(fes), input_file,
                    "the space of " + config_file);

    // The run's own sponge: the same sides, thickness and geometry the
    // operator applies, located by the same distances -- a box's faces, a
    // spherical chunk's bounding surfaces.
    const real_t thickness = sponge_active ? abc.thickness : real_t(0.0);
    std::unique_ptr<damping::SpongeRegion> region;
    if (sponge_active) {
        const Array<int> attrs = GetABCBoundaryAttributes(abc, dim, *pmesh);
        region = std::make_unique<damping::SpongeRegion>(
            *pmesh, damping::SpongeConfigFor(
                        abc, std::vector<int>(attrs.begin(), attrs.end()), dim));
    }

    // Element by element, on the field's own values: each value sits at a GLL
    // point of its element (lexicographic, the MaterialField layout), and is
    // zeroed or tapered by how deep that point lies in the sponge. A value
    // outside the sponge is not touched (a continuous grid function would
    // merge the values of a field that jumps between elements).
    long long local_masked = 0;
    if (region) {
        const IntegrationRule& ir = GllTensorRule(dim, space.order);
        const int nq = ir.GetNPoints();
        real_t* v = values.HostReadWrite();
        Vector pt(dim);
        for (int e = 0; e < fes.GetNE(); e++) {
            ElementTransformation* Tr = fes.GetElementTransformation(e);
            for (int q = 0; q < nq; q++) {
                Tr->Transform(ir.IntPoint(q), pt);
                // 0 outside the sponge or on its inner edge, 1 on the boundary.
                const real_t depth = region->Depth(pt);
                if (depth <= 0.0) { continue; }
                real_t& x = v[static_cast<std::size_t>(e) * nq + q];
                // Cosine taper: 0 at the boundary, 1 at the inner edge.
                x = taper ? x * real_t(0.5) * (1 - std::cos(M_PI * (1 - depth)))
                          : real_t(0.0);
                local_masked++;
            }
        }
    }

    // Report sponge statistics
    if (sponge_active) {
        long long total_masked = 0;
        MPI_Reduce(&local_masked, &total_masked, 1, MPI_LONG_LONG, MPI_SUM, 0, comm);
        if (Mpi::Root()) {
            std::cout << "Sponge " << (taper ? "taper" : "mask")
                      << ": " << (taper ? "tapered " : "zeroed ")
                      << total_masked << " values"
                      << " (thickness=" << thickness << " m, sides:";
            for (const auto& s : abc.sides) std::cout << " " << s;
            std::cout << ")" << std::endl;
        }
    }

    // Frozen elements: zero, whole.
    freeze.Zero(values);

    if (Mpi::Root()) {
        std::cout << "Saving: " << output_file << std::endl;
    }
    // `SaveFieldLikeBP`, not `SaveFieldBP`: a 3D field read by
    // `LoadFieldBP` declares (ne, ngllx, nglly) over a buffer ngllz times
    // longer, and the plain overload takes its count from the declared
    // shape. The pass-through branch above already writes this way; this
    // path did not, so `mask --taper` aborted on every 3D field and step
    // (b) of the FWI gradient pipeline could not run in 3D at all.
    SaveFieldLikeBP(output_file, "data", mat_field, input_file, comm, quantity);

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
