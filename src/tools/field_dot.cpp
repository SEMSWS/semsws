// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file field_dot.cpp
 * @brief Inner product of two ADIOS2 .bp MaterialFields, on the SEM GLL grid
 *
 * Contracts two fields stored in the SEM `MaterialField` layout — typically a
 * sensitivity kernel against a model perturbation — and reports both forms of
 * the sum:
 *
 *   DOT          = Σ_q  a_q · b_q                  (plain, no measure)
 *   DOT_WEIGHTED = Σ_q  w_q · detJ_q · a_q · b_q   (the quadrature measure)
 *
 * The second is the physically meaningful one for a kernel. The sensitivity
 * kernels accumulate a *density* — `K_λ += -(∇·u)(∇·λ*)·dt` carries no
 * quadrature weight — while the material enters the partial-assembly stiffness
 * kernel as a raw nodal value with `w·detJ` applied separately
 * (`SEMVectorKernel2D`, `integ/core/SEMElementKernel.hpp`). So the discrete
 * derivative with respect to a nodal model value is `∂J/∂m_q = w_q·detJ_q·K_q`,
 * and a directional derivative along a model perturbation δm is DOT_WEIGHTED,
 * not DOT. Both are printed so the convention can be checked rather than
 * assumed.
 *
 * Ordering: `MaterialField` is lexicographic within an element, matching the
 * kernels' own `loc = ix + iy·ngll (+ iz·ngll²) + e·ngll^dim`, which is the
 * same (ix, iy, iz, e) indexing `SEMGeometry` uses for detJ.
 *
 * Both operands are read with `LoadFieldFlatBP`, 2D or 3D; the element count
 * and the count per element are checked against the mesh below, so a genuinely
 * mismatched pair fails loudly.
 *
 * Usage:
 *   mpirun -np N field_dot \
 *       --config sim.yaml \
 *       --a kernel_vp_src000.bp \
 *       --b dvp.bp \
 *       --output dot.txt
 *
 * MPI: must be invoked with the same `-np N` used when writing the .bp files.
 */

#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "material/ADIOS2IO.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

using namespace SEM;
using namespace mfem;

namespace {

/// Accumulate both sums over one element's GLL points. `weight` is the
/// quadrature measure at that point; the caller supplies it per dimension.
/// **Double whatever `real_t` is.** Both sums cancel -- `a` and `b` are a
/// kernel and a model difference, so the terms carry mixed signs -- and a
/// cancelling series summed at working precision loses digits in proportion
/// to sum|term| / |sum term|. A reduction accumulator is meant to be wider
/// than the data it sums; the fields stay `real_t`.
struct DotSums {
    double plain = 0.0;
    double weighted = 0.0;
};

/// Both sums over this rank's GLL points, the weighted one with the measure
/// the kernels integrate with (GllMeasure).
DotSums Contract(const Vector& a, const Vector& b, const std::vector<double>& measure)
{
    const real_t* da = a.HostRead();
    const real_t* db = b.HostRead();
    DotSums s;
    for (size_t loc = 0; loc < measure.size(); ++loc) {
        const double ab = static_cast<double>(da[loc]) * static_cast<double>(db[loc]);
        s.plain += ab;
        s.weighted += measure[loc] * ab;
    }
    return s;
}

}  // namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string config_file, a_file, b_file, output;
    std::string device_str = "cpu";

    ToolArgs args("field_dot", argc, argv);
    args.Usage("Usage: field_dot --config C.yaml --a A.bp --b B.bp "
               "--output dot.txt [--device D (ignored: host only)]\n");
    args.Add({"--config"}, config_file);
    args.Add({"--a"}, a_file);
    args.Add({"--b"}, b_file);
    args.Add({"--output"}, output);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    if (!args.Parse()) { return args.ExitCode(); }

    if (config_file.empty() || a_file.empty() || b_file.empty() ||
        output.empty()) {
        return args.Fail("--config, --a, --b and --output are required");
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    YamlConfig config(config_file);
    if (!config.IsValid()) {
        if (Mpi::Root()) {
            std::cerr << "Config error: " << config.GetValidationError()
                      << std::endl;
        }
        return 1;
    }

    SemSpace space = LoadSemSpace(config, comm);
    const int order = space.order;
    const int dim = space.dim;

    ParFiniteElementSpace& fes = *space.fes;

    const int per_elem_expected = PointsPerElement(dim, order + 1);

    // Both operands must live on the mesh this config describes, or the
    // contraction below would pair values with the wrong detJ.
    auto verify_shape = [&](const std::string& file, int ne, int per_elem) {
        MFEM_VERIFY(ne == fes.GetNE(),
                    "field_dot: " << file << " holds " << ne
                    << " elements on this rank but the mesh has "
                    << fes.GetNE());
        MFEM_VERIFY(per_elem == per_elem_expected,
                    "field_dot: " << file << " holds " << per_elem
                    << " values per element but order " << order << " in "
                    << dim << "D needs " << per_elem_expected);
    };

    int ne_a = 0, ne_b = 0, pe_a = 0, pe_b = 0;
    Vector a = LoadFieldFlatBP(a_file, "data", comm, ne_a, pe_a);
    Vector b = LoadFieldFlatBP(b_file, "data", comm, ne_b, pe_b);
    verify_shape(a_file, ne_a, pe_a);
    verify_shape(b_file, ne_b, pe_b);

    const DotSums local = Contract(a, b, GllMeasure(fes));

    double sums[2] = {local.plain, local.weighted};
    double global[2] = {0.0, 0.0};
    MPI_Allreduce(sums, global, 2, MPI_DOUBLE, MPI_SUM, comm);

    if (!WriteScalars(output, {{"DOT", global[0]}, {"DOT_WEIGHTED", global[1]}})) {
        std::cerr << "field_dot: cannot write " << output << "\n";
        return 1;
    }
    if (Mpi::Root()) {
        std::cout << std::setprecision(17) << "[field_dot] DOT=" << global[0]
                  << " DOT_WEIGHTED=" << global[1] << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
