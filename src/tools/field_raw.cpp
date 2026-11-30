// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file field_raw.cpp
 * @brief Move a MaterialField between a .bp and a flat binary Python can read
 *
 * The .bp files encode the writer's `nprocs` and per-rank `ne_local`, and
 * `LoadFieldBP` refuses a different rank count (ADIOS2IO.cpp, `nprocs ==
 * file_nprocs`). That is the right check for the solver, but it leaves a
 * driver written in Python with no way to look at a field: there are no ADIOS2
 * Python bindings in this deployment. This tool is the bridge, and it keeps
 * the rank layout intact by construction -- a `--dump` followed by a `--load`
 * through the same template reproduces the original file bit for bit.
 *
 * It also answers the two questions a sampler has to ask about a field that
 * the values alone cannot:
 *
 *   --measure   `w_q detJ_q` at every GLL point. **A sensitivity kernel is a
 *               density**: `K += -(div u)(div lambda*) dt` carries no
 *               quadrature weight, while the material enters the stiffness
 *               kernel as a raw nodal value with `w detJ` applied separately,
 *               so the derivative with respect to a nodal model value is
 *               `dJ/dm_q = w_q detJ_q K_q` (see field_dot.cpp, which prints
 *               DOT and DOT_WEIGHTED side by side for the same reason).
 *               A driver that treats the kernel file as the gradient is off
 *               by this factor.
 *   --coords    the physical position of every GLL point, in the same order.
 *               Needed to restrict the inversion to a depth window, or to
 *               taper one, without guessing at the ordering.
 *
 * Ordering, for all four modes: `loc = q + e * ngll^dim` with
 * `q = ix + ngll iy (+ ngll^2 iz)` -- x fastest, lexicographic within the
 * element, which is the `MaterialField` layout and the kernels' own `loc`.
 * Ranks are concatenated in rank order, so the flat array is rank 0's dofs
 * then rank 1's, and the per-rank counts are in the header.
 *
 * Binary format (little-endian, which is both ends here):
 *
 *   char[8]        "SEMRAW1"
 *   int64          nprocs
 *   int64          ncomp          (1 for a field or the measure, dim for coords)
 *   int64          ndof_total     (per component, summed over ranks)
 *   int64          dim
 *   int64[nprocs]  ndof_per_rank
 *   float64[ncomp * ndof_total]   (component-major: all of 0, then all of 1)
 *
 * Usage:
 *   mpirun -np N field_raw --config C.yaml --dump    vs.bp        --output vs.raw
 *   mpirun -np N field_raw --config C.yaml --measure              --output w.raw
 *   mpirun -np N field_raw --config C.yaml --coords               --output xz.raw
 *   mpirun -np N field_raw --config C.yaml --load    vs.raw \
 *                                          --like    vs.bp  --output new.bp [--as vs]
 *   mpirun -np N field_raw --config C.yaml --batch   jobs.txt
 *
 * `--batch` runs many of these in one launch, one per line of jobs.txt, on
 * the mesh loaded once -- a launch costs seconds (the process, the mesh, the
 * space) for milliseconds of work, and a Gauss-Newton CG step needs several
 * per field:
 *
 *   dump    OUT.raw IN.bp [IN2.bp ...]   the sum of the inputs (in double), as --dump
 *   load    OUT.bp  IN.raw LIKE.bp [AS]  as --load
 *   measure OUT.raw                      as --measure
 *   coords  OUT.raw                      as --coords
 *   nodes   OUT.raw                      per value, two components: the
 *                                        global true DOF of its node and the
 *                                        attribute of its element
 *
 * `nodes` lets a driver reproduce, in numpy, what a walk into a grid
 * function (Freeze::ToGridFunction) does to an element-local field. `mask`
 * and `smooth_kernel` do not take that walk: mask scales each value in place,
 * and smooth_kernel forms its right-hand side from the element values.
 *
 * Blank lines and lines starting with '#' are skipped.
 *
 * MPI: `-np N` must be the N the .bp files were written with.
 */

#include "integ/core/SEMGeometry.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"
#include "material/ADIOS2IO.hpp"
#include "FieldRaw.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace SEM;
using namespace mfem;

namespace {

/// `w_q detJ_q` at every GLL point (GllMeasure, the kernels' own geometry)
/// and, when `coords` is non-null, the position of each, in the same
/// `loc = ix + iy*ngll (+ iz*ngll^2) + e*ngll^dim` order.
void GllMeasureAndCoords(ParFiniteElementSpace& fes, int order, int dim,
                         std::vector<double>& measure,
                         std::vector<double>* coords)
{
    const int ne = fes.GetNE();
    const IntegrationRule& ir = GllTensorRule(dim, order);
    const int nq = ir.GetNPoints();

    // The measure the kernels and the other tools use (GllMeasure); only the
    // coordinates are evaluated here.
    measure = GllMeasure(fes);
    MFEM_VERIFY(measure.size() == static_cast<size_t>(ne) * nq,
                "field_raw: the measure has " << measure.size() << " points, "
                << ne << " elements of " << nq << " expected");
    if (!coords) { return; }
    coords->assign(static_cast<size_t>(dim) * ne * nq, 0.0);

    Vector phys(dim);
    for (int e = 0; e < ne; ++e) {
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        for (int q = 0; q < nq; ++q) {
            // q = ix + ngll*iy (+ ngll^2*iz): x fastest, the same tensor
            // ordering mfem's product IntegrationRule uses and the same
            // `loc` the kernels index with.
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);

            const size_t loc = static_cast<size_t>(e) * nq + q;
            Tr->Transform(ip, phys);
            for (int c = 0; c < dim; ++c) {
                (*coords)[static_cast<size_t>(c) * ne * nq + loc] = phys(c);
            }
        }
    }
}

/// --dump of one file, or of the sum of several (the per-shot kernels of a
/// gradient or a Hessian product), accumulated in double.
bool Dump(const std::vector<std::string>& inputs, const std::string& out,
          int n_local, int nq, int ne, int dim, MPI_Comm comm) {
    std::vector<double> local(static_cast<size_t>(n_local), 0.0);
    for (const std::string& in : inputs) {
        int file_ne = 0, per_elem = 0;
        Vector f = LoadFieldFlatBP(in, "data", comm, file_ne, per_elem);
        MFEM_VERIFY(file_ne == ne && per_elem == nq,
                    "field_raw: " << in << " holds " << file_ne << " x "
                    << per_elem << " on this rank, the mesh has "
                    << ne << " x " << nq);
        const real_t* d = f.HostRead();
        for (int i = 0; i < n_local; ++i) local[i] += static_cast<double>(d[i]);
    }
    return WriteRaw(out, local, n_local, 1, dim, comm);
}

/// --load: the template's layout and quantity, the raw file's values. Only
/// the template's header is read; its values would be overwritten.
bool Load(const std::string& raw, const std::string& like, const std::string& out,
          const std::string& as_quantity, int n_local, MPI_Comm comm) {
    FieldHeaderBP header = ReadFieldHeaderBP(like, comm);
    MFEM_VERIFY(header.ne_local * header.PerElement() == n_local,
                "field_raw: template " << like << " holds "
                << header.ne_local * header.PerElement()
                << " values on this rank, the mesh has " << n_local);
    std::vector<double> vals;
    if (!ReadRawScatter(raw, n_local, vals, comm)) return false;
    Vector values(n_local);
    real_t* w = values.HostWrite();
    for (int i = 0; i < n_local; ++i) w[i] = static_cast<real_t>(vals[i]);

    if (!as_quantity.empty()) { header.quantity = as_quantity; }
    SaveFieldShapedBP(out, "data", header, values, comm);
    if (Mpi::Root()) {
        std::cout << "[field_raw] wrote " << out << " (like " << like
                  << ", quantity " << header.quantity << ")" << std::endl;
    }
    return true;
}

/// --batch `nodes`: per value, the global true DOF of its node and the
/// attribute of its element. With the per-rank counts in the header that is
/// all ToParGridFunction's walk depends on: on each rank the last value
/// written to a node wins, in flat order.
bool Nodes(ParFiniteElementSpace& fes, int nq, int dim, const std::string& out,
           MPI_Comm comm) {
    const int ne = fes.GetNE();
    const int n_local = ne * nq;
    std::vector<double> vals(2 * static_cast<size_t>(n_local), 0.0);
    if (ne > 0) {
        const auto* nodal = static_cast<const NodalFiniteElement*>(fes.GetFE(0));
        const Array<int>& lex = nodal->GetLexicographicOrdering();
        Array<int> dofs;
        for (int e = 0; e < ne; ++e) {
            fes.GetElementDofs(e, dofs);
            const double attr = fes.GetParMesh()->GetAttribute(e);
            for (int q = 0; q < nq; ++q) {
                int d = dofs[lex.Size() > 0 ? lex[q] : q];
                if (d < 0) d = -1 - d;
                vals[e * nq + q] = static_cast<double>(fes.GetGlobalTDofNumber(d));
                vals[n_local + e * nq + q] = attr;
            }
        }
    }
    return WriteRaw(out, vals, n_local, 2, dim, comm);
}

/// One --batch line split on whitespace.
std::vector<std::string> Words(const std::string& line) {
    std::vector<std::string> w;
    std::istringstream is(line);
    for (std::string t; is >> t;) w.push_back(t);
    return w;
}

}  // namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string config_file, dump_file, load_file, like_file, out_file, batch_file;
    std::string as_quantity, device_str = "cpu";
    bool want_measure = false, want_coords = false;

    ToolArgs args("field_raw", argc, argv);
    args.Usage(
        "Usage: mpirun -np N field_raw --config C.yaml --output F [one mode]\n"
        "  --dump A.bp                      field values -> raw\n"
        "  --measure                        w*detJ per GLL point -> raw\n"
        "  --coords                         positions per GLL point -> raw\n"
        "  --load A.raw --like T.bp [--as vs]   raw -> .bp in T's layout, quantity vs\n"
        "                                   (T's own when --as is not given)\n"
        "  --batch jobs.txt                 many jobs in one launch, no --output;\n"
        "                                   one per line ('#' and blank lines skipped):\n"
        "    dump    OUT.raw IN.bp [IN2.bp ...]   the sum of the inputs, as --dump\n"
        "    load    OUT.bp  IN.raw LIKE.bp [AS]  as --load\n"
        "    measure OUT.raw                      as --measure\n"
        "    coords  OUT.raw                      as --coords\n"
        "    nodes   OUT.raw                      per value, the global true DOF of\n"
        "                                         its node and its element's attribute\n"
        "N is the rank count the .bp files were written with.\n");
    args.Add({"--config"}, config_file);
    args.Add({"--dump"}, dump_file);
    args.Add({"--load"}, load_file);
    args.Add({"--like"}, like_file);
    // --out is the FWI driver's spelling (semsws_fwi.tools.cpp_tools).
    args.Add({"--output", "--out"}, out_file);
    args.Add({"--as"}, as_quantity);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    args.Add({"--batch"}, batch_file);
    args.Flag({"--measure"}, want_measure);
    args.Flag({"--coords"}, want_coords);
    if (!args.Parse()) { return args.ExitCode(); }

    const int modes = (!dump_file.empty()) + (!load_file.empty())
                    + want_measure + want_coords + (!batch_file.empty());
    if (config_file.empty()) {
        return args.Fail("--config is required");
    }
    if (modes != 1) {
        return args.Fail("exactly one of --dump, --load, --measure, --coords "
                         "and --batch is required");
    }
    if (batch_file.empty() && out_file.empty()) {
        return args.Fail("--output is required");
    }
    if (!batch_file.empty() && !out_file.empty()) {
        return args.Fail("--batch names each output on its own line; --output "
                         "is not used");
    }
    if (!load_file.empty() && like_file.empty()) {
        return args.Fail("--load needs --like, the .bp whose rank layout the "
                         "output copies");
    }
    if (load_file.empty() && (args.Given("--like") || args.Given("--as"))) {
        return args.Fail("--like and --as go with --load, and nothing else reads them");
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
    ParFiniteElementSpace& fes = *space.fes;
    const int order = space.order;
    const int dim = space.dim;
    const int nq = PointsPerElement(dim, order + 1);
    const int n_local = fes.GetNE() * nq;

    const auto measure_or_coords = [&](bool coords_wanted, const std::string& out) {
        std::vector<double> measure, coords;
        GllMeasureAndCoords(fes, order, dim, measure, coords_wanted ? &coords : nullptr);
        return WriteRaw(out, coords_wanted ? coords : measure, n_local,
                        coords_wanted ? dim : 1, dim, comm);
    };

    if (!batch_file.empty()) {
        // Every rank reads the list: it is a few lines, and each job is
        // collective.
        std::ifstream jobs(batch_file);
        MFEM_VERIFY(jobs.good(), "field_raw: cannot read " << batch_file);
        int line_no = 0;
        for (std::string line; std::getline(jobs, line);) {
            ++line_no;
            const std::vector<std::string> w = Words(line);
            if (w.empty() || w[0][0] == '#') continue;
            const std::string& op = w[0];
            bool ok = false;
            if (op == "dump" && w.size() >= 3) {
                ok = Dump({w.begin() + 2, w.end()}, w[1], n_local, nq, fes.GetNE(), dim,
                          comm);
            } else if (op == "load" && (w.size() == 4 || w.size() == 5)) {
                ok = Load(w[2], w[3], w[1], w.size() == 5 ? w[4] : "", n_local, comm);
            } else if ((op == "measure" || op == "coords") && w.size() == 2) {
                ok = measure_or_coords(op == "coords", w[1]);
            } else if (op == "nodes" && w.size() == 2) {
                ok = Nodes(fes, nq, dim, w[1], comm);
            } else {
                if (Mpi::Root()) {
                    std::cerr << "field_raw: " << batch_file << ":" << line_no
                              << ": cannot read '" << line << "'" << std::endl;
                }
                return 1;
            }
            if (!ok) return 1;
        }
        return 0;
    }

    if (want_measure || want_coords) {
        return measure_or_coords(want_coords, out_file) ? 0 : 1;
    }
    if (!dump_file.empty()) {
        return Dump({dump_file}, out_file, n_local, nq, fes.GetNE(), dim, comm) ? 0 : 1;
    }
    return Load(load_file, like_file, out_file, as_quantity, n_local, comm) ? 0 : 1;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
