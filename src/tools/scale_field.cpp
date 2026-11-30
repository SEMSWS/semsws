// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file scale_field.cpp
 * @brief Scale an ADIOS2 .bp MaterialField by a scalar and/or another field
 *
 * Reads a field from a .bp file, multiplies all values by the given scalar
 * and, with `--by-field`, by a second field point by point, then writes the
 * result to an output .bp file.
 *
 * The pointwise product is what carries a gradient between parameterisations.
 * An attenuation field is stored as 1/Q and stepped in Q, so it needs
 * dJ/d(1/m) = -m^2 * dJ/dm, and the solver hands back dJ/dm; multiplying by
 * the model twice and flipping the sign is the whole of the change of
 * variables. The preconditioner carries the square of that Jacobian, so it
 * takes the same product four times.
 *
 * Usage:
 *   mpirun -np N scale_field --input A.bp --output B.bp [--scale 1.5e-4] \
 *       [--device cuda] [--as vp] [--by-field M.bp]
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/ConfigError.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <string>
#include <cstdlib>

using namespace SEM;
using namespace mfem;

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string input_file, output_file, by_field_file;
    std::string device_str = "cpu";
    std::string as_quantity;
    bool have_as = false;
    real_t scale = 1.0;

    ToolArgs args("scale_field", argc, argv);
    args.Usage("Usage: scale_field --input A.bp --output B.bp "
               "[--scale <value>] [--device cpu|cuda] "
               "[--as <quantity>] [--by-field M.bp]\n"
               "  --scale S        (multiply by S; default 1)\n"
               "  --by-field M.bp  (multiply point by point by M)\n");
    args.Add({"--input"}, input_file);
    args.Add({"--output"}, output_file);
    args.Add({"--scale"}, scale);
    args.Add({"--by-field"}, by_field_file);
    args.Add({"--device"}, device_str);
    args.Add({"--as"}, as_quantity);
    if (!args.Parse()) { return args.ExitCode(); }
    have_as = args.Given("--as");

    if (input_file.empty() || output_file.empty()) {
        return args.Fail("--input and --output are required");
    }

    if (have_as && as_quantity.empty()) {
        if (Mpi::Root()) {
            std::cerr << "Error: --as needs the quantity the output holds, "
                         "such as vp; an empty name would strip the output of "
                         "what it is instead of renaming it\n";
        }
        return 1;
    }

    Device device(device_str);

    MPI_Comm comm = MPI_COMM_WORLD;

    MaterialField field = LoadFieldBP(input_file, "data", comm);
    // Scaling normally leaves what the field is alone, so the output keeps
    // the input's own quantity and the readers that check it still accept the
    // file. `--as` is for the scalings that genuinely do change it -- Vp from
    // Vs at a fixed Poisson's ratio, say -- where carrying the input's name
    // over would misdescribe the result.
    const std::string quantity =
        have_as ? as_quantity : ReadFieldQuantityBP(input_file, comm);
    field.Data() *= scale;

    if (!by_field_file.empty()) {
        MaterialField by = LoadFieldBP(by_field_file, "data", comm);
        const int n = field.Data().Size();
        SEM_CONFIG_REQUIRE(n == by.Data().Size(),
            "Field size (" << n << ") != --by-field size ("
            << by.Data().Size() << "); the two files have to come off the "
            "same mesh and order for a pointwise product to mean anything");
        real_t* a = field.Data().ReadWrite();
        const real_t* b = by.Data().Read();
        mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) { a[i] *= b[i]; });
    }

    SaveFieldLikeBP(output_file, "data", field, input_file, comm, quantity);

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
