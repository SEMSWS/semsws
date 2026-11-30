// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file smooth_kernel.cpp
 * @brief Helmholtz smoothing tool for FWI sensitivity kernels
 *
 * Reads a kernel from ADIOS2 .bp, smooths via Helmholtz filter, saves result.
 * Mesh and order are read from config.yaml for consistency with forward/adjoint.
 *
 * Usage:
 *   # Constant isotropic smoothing (sigma = alpha directly in meters)
 *   mpirun -np N smooth_kernel \
 *       --config sim.yaml \
 *       --input kernel.bp --output kernel_smooth.bp \
 *       --constant --alpha 150.0 --device cuda
 *
 *   # Variable isotropic smoothing (sigma = alpha * Vp / freq)
 *   mpirun -np N smooth_kernel \
 *       --config sim.yaml \
 *       --input kernel.bp --output kernel_smooth.bp \
 *       --var --vref vp.bp --alpha 1.0 --freq 10.0
 *
 *   # Constant anisotropic smoothing
 *   mpirun -np N smooth_kernel \
 *       --config sim.yaml \
 *       --input kernel.bp --output kernel_smooth.bp \
 *       --constant --alpha-x 50.0 --alpha-y 200.0        # 3D adds --alpha-z
 *
 *   # Variable anisotropic smoothing
 *   mpirun -np N smooth_kernel \
 *       --config sim.yaml \
 *       --input kernel.bp --output kernel_smooth.bp \
 *       --var --vref vp.bp --alpha-x 1.0 --alpha-y 3.0 --freq 10.0   # 3D adds --alpha-z
 *
 * A pair named `.raw` in and out is field_raw's flat binary (FieldRaw.hpp)
 * rather than a .bp: the FWI driver holds its fields in numpy, and a .bp each
 * way cost a field_raw launch on either side of every smoothing.
 *
 *   # Resident: the operator built once, applied on request
 *   mpirun -np N smooth_kernel --config sim.yaml --constant --alpha 150.0 \
 *       --serve DIR
 *
 * `--serve DIR` takes no --input. It builds the operator and then answers
 * requests until told to stop: request n (1, 2, ...) is the file DIR/<n>.jobs,
 * one `IN OUT` pair a line, each smoothed as --input IN --output OUT would be;
 * once they are written, DIR/<n>.done appears. A request holding the word
 * `end`, or DIR going away, stops it. A Gauss-Newton preconditioner smooths
 * once every CG step with the same operator, and built it again in a launch
 * of its own each time. While it waits the ranks sleep between looks, so a
 * server left idle through the shots beside it takes no CPU from them.
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "fwi/HelmholtzSmoothing.hpp"
#include "material/AttributeMask.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigLoaders.hpp"
#include "mesher/common/ElevationGrid.hpp"
#include "srcrecv/DatumPlacement.hpp"
#include "util/SurfaceProjector.hpp"
#include "FieldRaw.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <cmath>

using namespace SEM;
using namespace mfem;

namespace {

/// The text of request @a n of a `--serve` directory, on every rank; "end"
/// once the directory is gone. Rank 0 looks for the file; the others wait on a
/// barrier they test between naps rather than spinning in a collective, so an
/// idle server costs the shots sharing its cores nothing.
std::string NextRequest(const std::string& dir, long n, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const auto naps = [](auto ready) {
        auto nap = std::chrono::milliseconds(1);
        while (!ready()) {
            std::this_thread::sleep_for(nap);
            nap = std::min(nap * 2, std::chrono::milliseconds(20));
        }
    };
    std::string text;
    if (rank == 0) {
        const std::string path = dir + "/" + std::to_string(n) + ".jobs";
        naps([&] {
            std::ifstream f(path);
            if (f.good()) {
                text.assign(std::istreambuf_iterator<char>(f),
                            std::istreambuf_iterator<char>());
                return true;
            }
            if (!std::filesystem::is_directory(dir)) {
                text = "end";
                return true;
            }
            return false;
        });
    }
    MPI_Request arrived;
    MPI_Ibarrier(comm, &arrived);
    naps([&] {
        int done = 0;
        MPI_Test(&arrived, &done, MPI_STATUS_IGNORE);
        return done != 0;
    });
    long long size = static_cast<long long>(text.size());
    MPI_Bcast(&size, 1, MPI_LONG_LONG, 0, comm);
    text.resize(static_cast<std::size_t>(size));
    MPI_Bcast(text.data(), static_cast<int>(size), MPI_CHAR, 0, comm);
    return text;
}

/// Request @a n is answered: DIR/<n>.done, renamed into place so that it is
/// never seen half written.
bool MarkDone(const std::string& dir, long n) {
    const std::string done = dir + "/" + std::to_string(n) + ".done";
    {
        std::ofstream f(done + ".tmp");
        f << "ok\n";
        if (!f.good()) { return false; }
    }
    return std::rename((done + ".tmp").c_str(), done.c_str()) == 0;
}

/// The height of the boundary `datum` names, sampled from the mesh on a
/// regular horizontal grid of step `spacing` over the mesh's horizontal
/// extent: what an elevation grid file holds, taken from the mesh itself.
/// A grid node over no part of that boundary (beyond a sloping edge, say)
/// takes its nearest sampled neighbour's height, so the slope is flat there
/// as a grid file's is beyond its ends. Collective.
std::string SampleDatumHeights(ParMesh& mesh, const VerticalReference& datum,
                               real_t spacing, mesher::common::ElevationGrid& grid) {
    const int dim = mesh.SpaceDimension();
    const SurfaceProjector proj(mesh, DatumBoundaryAttributes(datum, mesh, dim),
                                Ray::LastAxis);
    Vector lo, hi;
    mesh.GetBoundingBox(lo, hi, 1);
    MPI_Allreduce(MPI_IN_PLACE, lo.GetData(), dim, MPITypeMap<real_t>::mpi_type, MPI_MIN,
                  mesh.GetComm());
    MPI_Allreduce(MPI_IN_PLACE, hi.GetData(), dim, MPITypeMap<real_t>::mpi_type, MPI_MAX,
                  mesh.GetComm());
    const int nh = dim - 1;
    int n[2] = {1, 1};
    real_t step[2] = {1, 1};
    for (int a = 0; a < nh; ++a) {
        n[a] = std::max(2, static_cast<int>(std::ceil((hi(a) - lo(a)) / spacing)) + 1);
        step[a] = (hi(a) - lo(a)) / (n[a] - 1);
    }
    const int total = n[0] * n[1];
    std::vector<Vector> pts(total, Vector(dim));
    std::vector<Vector*> ptrs(total);
    for (int j = 0; j < n[1]; ++j) {
        for (int i = 0; i < n[0]; ++i) {
            Vector& p = pts[j * n[0] + i];
            p(0) = lo(0) + i * step[0];
            if (dim == 3) { p(1) = lo(1) + j * step[1]; }
            p(dim - 1) = hi(dim - 1);
            ptrs[j * n[0] + i] = &p;
        }
    }
    const auto res = proj.ProjectAll(ptrs, std::vector<real_t>(total, real_t(0)));
    std::vector<real_t> h(total);
    std::vector<char> known(total, 0);
    int placed = 0;
    for (int k = 0; k < total; ++k) {
        if (res[k] == ProjectionResult::Placed) {
            h[k] = pts[k](dim - 1);
            known[k] = 1;
            ++placed;
        }
    }
    if (placed == 0) {
        return "no point of the mesh's horizontal extent is over the boundary '"
               + datum.text + "'";
    }
    // Fill the nodes over no boundary from their placed neighbours, a ring a
    // pass, so each takes the height of the nearest edge of the surface.
    while (placed < total) {
        std::vector<char> next = known;
        for (int j = 0; j < n[1]; ++j) {
            for (int i = 0; i < n[0]; ++i) {
                const int k = j * n[0] + i;
                if (known[k]) { continue; }
                real_t sum = 0;
                int c = 0;
                const int nb[4][2] = {{i - 1, j}, {i + 1, j}, {i, j - 1}, {i, j + 1}};
                for (const auto& q : nb) {
                    if (q[0] < 0 || q[0] >= n[0] || q[1] < 0 || q[1] >= n[1]) { continue; }
                    const int m = q[1] * n[0] + q[0];
                    if (known[m]) { sum += h[m]; ++c; }
                }
                if (c) { h[k] = sum / c; next[k] = 1; ++placed; }
            }
        }
        known.swap(next);
    }
    // One node more at each end of each horizontal axis, extrapolated
    // linearly: the slope is taken by central differences half a step either
    // side, and at the mesh's edge the half beyond it would read the clamped
    // grid as flat and halve the slope there.
    const int m0 = n[0] + 2, m1 = dim == 3 ? n[1] + 2 : 1;
    std::vector<real_t> e(static_cast<size_t>(m0) * m1);
    const auto at = [&](int i, int j) { return h[static_cast<size_t>(j) * n[0] + i]; };
    const auto ext = [](real_t edge, real_t inner) { return 2 * edge - inner; };
    for (int j = 0; j < m1; ++j) {
        // Rows beyond the ends in y are extrapolated from the two rows inside.
        const int jj = dim == 3 ? std::min(std::max(j - 1, 0), n[1] - 1) : 0;
        const int jn = dim == 3 ? (j == 0 ? 1 : (j == m1 - 1 ? n[1] - 2 : jj)) : 0;
        for (int i = 0; i < m0; ++i) {
            const int ii = std::min(std::max(i - 1, 0), n[0] - 1);
            const int in = i == 0 ? 1 : (i == m0 - 1 ? n[0] - 2 : ii);
            real_t v = (i == ii + 1) ? at(ii, jj) : ext(at(ii, jj), at(in, jj));
            if (dim == 3 && j != jj + 1) {
                const real_t w = (i == ii + 1) ? at(ii, jn) : ext(at(ii, jn), at(in, jn));
                v = ext(v, w);
            }
            e[static_cast<size_t>(j) * m0 + i] = v;
        }
    }
    grid.Set(std::move(e), m0, m1, step[0], dim == 3 ? step[1] : 1,
             lo(0) - step[0], dim == 3 ? lo(1) - step[1] : 0);
    return "";
}

}  // namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    // Parse arguments
    std::string config_file, vref_file, surface_file, surface_datum, serve_dir;
    real_t surface_spacing = -1.0;
    // Several --input/--output pairs smooth several fields in one launch, with
    // the mesh loaded and the operator built once: a launch costs seconds (the
    // process, the mesh, the space), and the driver smoothed every field of
    // every Gauss-Newton CG step in a launch of its own.
    std::vector<std::string> inputs, outputs;
    std::string device_str = "cpu";
    real_t alpha = -1.0, freq = -1.0;
    real_t alpha_x = -1.0, alpha_y = -1.0, alpha_z = -1.0;
    int niter = 1;
    bool mode_constant = false;
    bool mode_var = false;
    Freeze freeze;

    ToolArgs args("smooth_kernel", argc, argv);
    args.Usage(
        "Usage: smooth_kernel --config C.yaml --input X.bp --output Y.bp\n"
        "  (--input/--output may repeat: each pair is smoothed alike)\n"
        "  --constant --alpha S              (isotropic, sigma=S meters)\n"
        "  --constant --alpha-x Sx --alpha-y Sy [--alpha-z Sz]  (anisotropic, meters; -z required in 3D)\n"
        "  --var --vref V.bp --alpha A --freq F  (isotropic, sigma=A*Vref/F)\n"
        "  --var --vref V.bp --alpha-x Ax --alpha-y Ay [--alpha-z Az] --freq F (anisotropic)\n"
        "  [--device cpu|cuda]\n"
        "  [--niter N]  (N >= 1 passes, each at sigma / sqrt(N))\n"
        "  [--surface GRID]  the widths follow the ground: the vertical one\n"
        "      along depth below the elevation grid (the box mesher's\n"
        "      format), the others along it\n"
        "  [--surface-datum surface|ground|seafloor|NAME]  the same, with the\n"
        "      ground taken from the mesh: the boundary a station's datum\n"
        "      names, sampled on a horizontal grid of step\n"
        "      [--surface-spacing H] (default half the smallest element)\n"
        "  [--freeze-attr ID1,ID2,...]  elements of these attributes are zero\n"
        "      in the output and not part of the smoothing operator, so\n"
        "      nothing is smoothed across into them\n"
        "  A pair named .raw in and out is field_raw's flat binary.\n"
        "  --serve DIR  in place of --input/--output: build the operator once\n"
        "      and smooth the pairs of DIR/1.jobs, DIR/2.jobs, ... (`IN OUT` a\n"
        "      line) as they appear, writing DIR/<n>.done after each, until a\n"
        "      request says `end` or DIR is removed\n");
    args.Add({"--config"}, config_file);
    args.Repeat({"--input"}, inputs);
    args.Repeat({"--output"}, outputs);
    args.Add({"--vref"}, vref_file);
    args.Add({"--surface"}, surface_file);
    args.Add({"--surface-datum"}, surface_datum);
    args.Add({"--surface-spacing"}, surface_spacing);
    args.Add({"--serve"}, serve_dir);
    args.Add({"--alpha"}, alpha);
    args.Add({"--alpha-x"}, alpha_x);
    args.Add({"--alpha-y"}, alpha_y);
    args.Add({"--alpha-z"}, alpha_z);
    args.Add({"--freq"}, freq);
    args.Add({"--niter"}, niter);
    args.Add({"--device"}, device_str);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    args.Flag({"--constant"}, mode_constant);
    args.Flag({"--var"}, mode_var);
    if (!args.Parse()) { return args.ExitCode(); }

    // Validate required arguments
    if (config_file.empty() || inputs.empty() == serve_dir.empty()) {
        return args.Fail("--config is required, and one of --input and --serve");
    }
    if (inputs.size() != outputs.size()) {
        return args.Fail("every --input needs its own --output");
    }
    for (std::size_t pair = 0; pair < inputs.size(); ++pair) {
        if (IsRawPath(inputs[pair]) != IsRawPath(outputs[pair])) {
            return args.Fail("a pair is .raw in and out, or .bp in and out: "
                             + inputs[pair] + " -> " + outputs[pair]);
        }
    }

    if (!surface_file.empty() && !surface_datum.empty()) {
        return args.Fail("--surface and --surface-datum are two ways to give the ground; give one");
    }
    if (surface_spacing > 0.0 && surface_datum.empty()) {
        return args.Fail("--surface-spacing is the step --surface-datum samples the mesh at");
    }
    const bool follow = !surface_file.empty() || !surface_datum.empty();

    if (!mode_constant && !mode_var) {
        return args.Fail("must specify --constant or --var mode");
    }

    if (mode_constant && mode_var) {
        return args.Fail("cannot specify both --constant and --var");
    }
    if (niter < 1) {
        return args.Fail("--niter is a number of passes and has to be at "
                         "least 1");
    }
    // One width or one per axis: with both, --alpha was dropped unread.
    if (args.Given("--alpha") && (args.Given("--alpha-x") ||
        args.Given("--alpha-y") || args.Given("--alpha-z"))) {
        return args.Fail("--alpha is one width for every axis; give it or "
                         "--alpha-x/--alpha-y[/--alpha-z], not both");
    }

    // Determine isotropic vs anisotropic. Following a surface is a tensor
    // whatever the widths, so one width is the same width on every axis.
    if (follow && alpha > 0.0 && !(alpha_x > 0.0 && alpha_y > 0.0)) {
        alpha_x = alpha_y = alpha_z = alpha;
    }
    bool is_aniso = (alpha_x > 0.0 && alpha_y > 0.0);
    bool is_iso = (alpha > 0.0 && !is_aniso);

    if (!is_iso && !is_aniso) {
        if (Mpi::Root()) {
            std::cerr << "Error: Must specify --alpha (isotropic) "
                      << "or --alpha-x and --alpha-y (anisotropic)\n";
        }
        return 1;
    }

    // Validate --var mode requirements
    if (mode_var) {
        if (vref_file.empty()) {
            return args.Fail("--var mode requires --vref");
        }
        if (freq <= 0.0) {
            return args.Fail("--var mode requires --freq > 0");
        }
    }

    Device device(device_str);

    MPI_Comm comm = MPI_COMM_WORLD;

    const std::unique_ptr<YamlConfig> config = LoadToolConfig(config_file);
    SemSpace space = LoadSemSpace(*config, comm);
    const int dim = space.dim;

    // Anisotropic smoothing needs one width per axis, and in 3D that is three.
    if (is_aniso && dim == 3 && alpha_z <= 0.0) {
        if (Mpi::Root()) {
            std::cerr << "Error: --alpha-x and --alpha-y are two of three axes "
                         "in 3D; give --alpha-z as well (the vertical width)\n";
        }
        return 1;
    }

    // The ground the widths follow, and its slope by central differences of
    // half a grid step (the grid is interpolated linearly, so that is its
    // slope inside a cell; clamped outside, so flat beyond its ends).
    mesher::common::ElevationGrid surface_grid;
    SurfaceSlope surface_slope;
    if (follow) {
        std::string err;
        if (!surface_file.empty()) {
            err = surface_grid.Read(surface_file, dim);
        } else {
            VerticalReference datum;
            datum.text = surface_datum;
            if (surface_datum == "surface") { datum.datum = VerticalDatum::Surface; }
            else if (surface_datum == "ground") { datum.datum = VerticalDatum::Ground; }
            else if (surface_datum == "seafloor") {
                datum.datum = VerticalDatum::Seafloor;
                datum.sea_is_a_load = config->GetOceanLoadConfig().enabled;
            } else { datum.datum = VerticalDatum::Named; }
            real_t h = surface_spacing;
            if (!(h > 0.0)) {
                real_t hmin, hmax, kmin, kmax;
                space.mesh->GetCharacteristics(hmin, hmax, kmin, kmax);
                MPI_Allreduce(MPI_IN_PLACE, &hmin, 1, MPITypeMap<real_t>::mpi_type, MPI_MIN, comm);
                h = real_t(0.5) * hmin;
            }
            err = SampleDatumHeights(*space.mesh, datum, h, surface_grid);
        }
        if (!err.empty()) {
            if (Mpi::Root()) {
                std::cerr << "Error: " << (surface_file.empty() ? "--surface-datum: " : "--surface: ")
                          << err << "\n";
            }
            return 1;
        }
        const real_t hx = real_t(0.5) * surface_grid.Dx();
        const real_t hy = real_t(0.5) * (dim == 3 ? surface_grid.Dy() : real_t(1));
        surface_slope = [&surface_grid, hx, hy, dim](const real_t* x, real_t* g) {
            const real_t y = (dim == 3) ? x[1] : real_t(0);
            g[0] = (surface_grid.At(x[0] + hx, y) - surface_grid.At(x[0] - hx, y))
                   / (2 * hx);
            g[1] = (dim == 3)
                ? (surface_grid.At(x[0], y + hy) - surface_grid.At(x[0], y - hy)) / (2 * hy)
                : real_t(0);
        };
    }
    const SurfaceSlope* surface = follow ? &surface_slope : nullptr;

    // Load mesh from config (supports external, internal, partitioned)
    if (Mpi::Root()) {
        std::cout << "Loading mesh from config: " << config_file << std::endl;
    }
    ParFiniteElementSpace& fes = *space.fes;

    if (!freeze.Setup(fes, "smooth_kernel")) { return 1; }
    // The smoothing operator is assembled over the unfrozen elements alone.
    // A node they share with a frozen element is free (natural boundary), so
    // nothing diffuses across the boundary in either direction.
    const std::vector<int>& restrict_attrs = freeze.KeptAttrs();

    // The operator, built once for every field and every pass. Sigma is scaled
    // by 1/sqrt(niter) so the total smoothing width is preserved.
    const real_t scale = 1.0 / std::sqrt(static_cast<real_t>(niter));
    SmoothWidths widths;
    widths.per_axis = is_aniso;
    widths.surface = is_aniso ? surface : nullptr;
    widths.width[0] = (is_aniso ? alpha_x : alpha) * scale;
    widths.width[1] = alpha_y * scale;
    widths.width[2] = alpha_z * scale;
    std::unique_ptr<ParGridFunction> vp_gf;
    if (mode_var) {
        if (Mpi::Root()) {
            std::cout << "Loading velocity reference: " << vref_file << std::endl;
        }
        vp_gf = std::make_unique<ParGridFunction>(&fes);
        MaterialField vp_field = LoadFieldBP(vref_file, "data", comm);
        freeze.ToGridFunction(vp_field.Data(), fes, *vp_gf);
        widths.vp = vp_gf.get();
        widths.freq = freq;
    }
    if (Mpi::Root()) {
        if (niter > 1) {
            std::cout << "Repeated smoothing: niter = " << niter
                      << ", sigma scale = " << scale << std::endl;
        }
        std::cout << (is_aniso ? "Anisotropic" : "Isotropic") << " smoothing ("
                  << (mode_var ? "variable" : "constant") << "):";
        const char* axes[3] = {"_x", "_y", "_z"};
        for (int d = 0; d < (is_aniso ? dim : 1); d++) {
            std::cout << (d > 0 ? "," : "") << " sigma" << (is_aniso ? axes[d] : "")
                      << " = " << widths.width[d];
            if (mode_var) { std::cout << " * Vp / " << freq; }
            else { std::cout << " m"; }
        }
        std::cout << std::endl;
    }
    // Matrix-free Jacobi (see SmoothPrecond in
    // include/fwi/HelmholtzSmoothing.hpp).
    HelmholtzSmoother smoother(fes, widths, restrict_attrs, SmoothPrecond::kJacobi);

    // One field, element-local: smoothed from its own values (the
    // right-hand side is assembled element by element, so a field that jumps
    // between elements is not first collapsed onto one value per node), then
    // read back off the smooth result, zero where frozen.
    int per_elem = 1;
    for (int d = 0; d < dim; d++) { per_elem *= space.order + 1; }
    const int n_local = fes.GetNE() * per_elem;
    const auto smooth_values = [&](Vector& values, const std::string& name) {
        RequireSameSize(values.Size(), n_local, name,
                        "the space of " + config_file);
        freeze.Zero(values);
        ParGridFunction gf(&fes);
        for (int n = 0; n < niter; n++) {
            if (Mpi::Root() && niter > 1) {
                std::cout << "  Smoothing pass " << (n + 1) << " / " << niter
                          << std::endl;
            }
            if (n == 0) { smoother.Smooth(values, gf); }
            else { smoother.Smooth(gf); }
        }
        values = FieldFromParGridFunction(fes, gf);
        freeze.Zero(values);
    };

    // One pair. A .raw field is cast to real_t on the way in and back to
    // double on the way out, as field_raw's --load and --dump cast it, so a
    // field smooths to the same values by either route.
    const auto smooth_pair = [&](const std::string& input_file,
                                 const std::string& output_file) -> bool {
        if (Mpi::Root()) {
            std::cout << "Loading kernel: " << input_file << std::endl;
        }
        if (IsRawPath(input_file)) {
            std::vector<double> raw;
            if (!ReadRawScatter(input_file, n_local, raw, comm, "smooth_kernel")) {
                return false;
            }
            Vector values(n_local);
            for (int i = 0; i < n_local; i++) { values(i) = static_cast<real_t>(raw[i]); }
            smooth_values(values, input_file);
            if (Mpi::Root()) {
                std::cout << "Saving smoothed kernel: " << output_file << std::endl;
            }
            const real_t* v = values.HostRead();
            for (int i = 0; i < n_local; i++) { raw[i] = static_cast<double>(v[i]); }
            return WriteRaw(output_file, raw, n_local, 1, dim, comm, "smooth_kernel");
        }
        // polish_final_model smooths a *model*, not only kernels, so the
        // identity has to survive this too.
        const std::string quantity = ReadFieldQuantityBP(input_file, comm);
        MaterialField kernel = LoadFieldBP(input_file, "data", comm);
        smooth_values(kernel.Data(), input_file);
        if (Mpi::Root()) {
            std::cout << "Saving smoothed kernel: " << output_file << std::endl;
        }
        SaveFieldLikeBP(output_file, "data", kernel, input_file, comm, quantity);
        return true;
    };

    // Every rank's answer: WriteRaw fails on the rank that writes alone.
    const auto all = [&](bool ok) {
        int mine = ok ? 1 : 0, every = 0;
        MPI_Allreduce(&mine, &every, 1, MPI_INT, MPI_MIN, comm);
        return every == 1;
    };

    for (std::size_t pair = 0; pair < inputs.size(); ++pair) {
        if (!all(smooth_pair(inputs[pair], outputs[pair]))) { return 1; }
    }

    for (long n = 1; !serve_dir.empty(); ++n) {
        std::istringstream lines(NextRequest(serve_dir, n, comm));
        for (std::string line; std::getline(lines, line);) {
            std::istringstream is(line);
            std::vector<std::string> w;
            for (std::string t; is >> t;) { w.push_back(t); }
            if (w.empty()) { continue; }
            if (w.size() == 1 && w[0] == "end") { return 0; }
            if (w.size() != 2 || IsRawPath(w[0]) != IsRawPath(w[1])) {
                if (Mpi::Root()) {
                    std::cerr << "smooth_kernel: " << serve_dir << "/" << n
                              << ".jobs: cannot read '" << line << "'" << std::endl;
                }
                return 1;
            }
            if (!all(smooth_pair(w[0], w[1]))) { return 1; }
        }
        if (!all(!Mpi::Root() || MarkDone(serve_dir, n))) {
            if (Mpi::Root()) {
                std::cerr << "smooth_kernel: cannot write " << serve_dir << "/" << n
                          << ".done" << std::endl;
            }
            return 1;
        }
    }

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
