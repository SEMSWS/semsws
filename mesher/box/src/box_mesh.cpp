// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file box_mesh.cpp
 * @brief Build a Cartesian mesh from a YAML description and write it out
 *
 * Usage:
 *   box_mesh --config run.yaml
 *
 * The run's own config: the geometry is `mesh.box`, the mesh goes to
 * `mesh.file`, and the dimension is `simulation.dimension`, where the solver
 * reads them too.
 *
 *   simulation:
 *     dimension: 2                    # 2 or 3
 *   mesh:
 *     type: box
 *     file: box.mesh
 *     box:
 *       origin: [0.0, -3000.0]        # the lowest corner; default zeros
 *       size: [4000.0]                # lateral extent; [sx] in 2D, [sx, sy] in 3D
 *       elements: [64]                # lateral counts, at the *finest* resolution
 *       geometry_order: 2             # degree the element shape is written in;
 *                                     # default 2, since relief needs at least 2
 *       topography_nodes: 5           # see below; default 5
 *       bands:                        # from the free surface downward
 *         - {name: upper, thickness: 1000.0, elements: 20, attribute: 1}
 *         - {name: lower, thickness: 2000.0, elements: 20, attribute: 2,
 *            double_below: true}
 *
 * A file of its own with a top-level `box:` -- the same keys, with `dimension`
 * among them and `topography_nodes` called `ppw` -- is the older form, still
 * read with a warning; it takes `--output FILE`.
 *
 * `double_below` puts a transition at that band's base, so everything under it
 * is laterally twice as coarse. `elements` is the count at the top; each
 * transition halves it going down.
 *
 * Relief, optional, one entry per surface:
 *
 *     surfaces:
 *       - name: free surface
 *         at: top                   # or the name of a band, for its base
 *         file: topo.grid           # elevations, as offsets from the surface
 *         taper_depth: 1000.0
 *       - name: seafloor
 *         at: water
 *         file: bathy.grid
 *         taper_depth: 900.0
 *         taper_above: 600.0        # an interface needs a falling limb too, or
 *                                   # the material above rides up with it
 *
 * A sea that ends at a coast, optional, on the top band (2D only):
 *
 *       - {name: water, thickness: 300.0, elements: 2, attribute: 1,
 *          fluid: true, dry: {attribute: 2, min_thickness: 20.0}}
 *
 * Columns where the relief at the band's base leaves no water become the solid
 * `attribute`; elsewhere the water is kept at least `min_thickness` thick, so
 * the coast is a step of that height at an element boundary.
 *
 * Each grid is low-passed before it is sampled, to the width the mesh's own
 * geometry can carry -- `topography_nodes` of its nodes across the shortest
 * relief that is kept, as in mesh.cubed_sphere. Relief
 * finer than that cannot be represented, and sampling it anyway distorts
 * elements rather than describing them. `--topo-report <prefix>` writes what was
 * kept and what was removed, so the cost of that filter is visible rather than
 * asserted.
 *
 * The mesh is written in MFEM's native format with the requested geometry
 * order. The solver reads it with `mesh.type: box` (or `external`) and computes
 * with the mesh's own nodes, at that order, whatever the simulation order is
 * (SimulationFacade::SetupMeshFromConfig); only a mesh without nodes is given
 * first-order ones. The geometry order is the shape's resolution and the
 * simulation order the field's, and the two need not agree.
 */

#include "mesher/box/BandedBox.hpp"
#include "mesher/box/BoxConfig.hpp"
#include "mesher/box/ElevationFit.hpp"
#include "mesher/box/ElevationGrid.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <yaml-cpp/yaml.h>

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using mesher::box::BoxBand;
using mesher::box::BoxConfig;
using mesher::box::BoxSpec;
using mesher::box::BoxSurface;
using mesher::box::ElevationGrid;
using mfem::real_t;

namespace {

const char* const kUsage =
        "Usage: box_mesh --config <run.yaml>\n\n"
        "Options:\n"
        "  --config FILE   the run's own YAML (required): mesh.box is the geometry,\n"
        "                  mesh.file where the mesh goes, simulation.dimension the\n"
        "                  dimension\n"
        "  --output FILE   where to write the mesh, for a file of the older form\n"
        "                  with a top-level `box:`, and only for one\n"
        "  --vtk FILE      also write a VTK file, to look at\n"
        "  --topo-report P what the relief filter kept and removed\n"
        "  --surface-samples N  points per element along a surface;\n"
        "                  default twice the geometry nodes\n"
        "  -h, --help      this message\n";

/**
 * @brief Mark the land columns of a band that runs dry.
 *
 *     bands:
 *       - name: water
 *         thickness: 300.0
 *         elements: 2
 *         attribute: 1
 *         fluid: true
 *         dry: {attribute: 2, min_thickness: 20.0}
 *     surfaces:
 *       - {name: seafloor, at: water, file: bathy.grid,
 *          taper_depth: 2000.0, taper_above: 300.0}
 *
 * The coastline comes from the relief at the band's base: a column is land
 * where the water over its centre is no thicker than zero. Land columns of the
 * band become `attribute` -- a solid band's -- and every sea column keeps at
 * least `min_thickness` of water.
 *
 * Returns what went wrong, "" when nothing did.
 */
std::string MarkLand(BoxConfig& config) {
    BoxSpec& spec = config.spec;
    for (std::size_t i = 0; i < spec.bands.size(); ++i) {
        BoxBand& band = spec.bands[i];
        if (band.dry.empty()) { continue; }
        std::string file;
        for (const BoxSurface& s : config.surfaces) {
            if (s.at == band.name) { file = s.file; }
        }
        mesher::box::ElevationGrid raw;
        const std::string gerr = raw.Read(file, spec.dim);
        if (!gerr.empty()) { return gerr; }
        band.dry = mesher::box::DryColumns(raw, band.thickness, spec.origin[0],
                                           spec.sx, spec.nx);
        int n = 0;
        for (char c : band.dry) { n += c ? 1 : 0; }
        std::printf("  %s: %d of %d columns are land (attribute %d), at least "
                    "%.4g m of water elsewhere\n",
                    band.name.c_str(), n, spec.nx, band.dry_attribute,
                    static_cast<double>(config.dry_min[i]));
    }
    return {};
}

/// Write a file through @a print at every digit of real_t, or throw naming it.
template <typename Print>
void WriteChecked(const std::string& path, Print print) {
    std::ofstream out(path);
    if (!out) { throw std::runtime_error("cannot open " + path + " to write"); }
    out.precision(std::numeric_limits<real_t>::max_digits10);
    print(out);
    out.close();
    if (!out) { throw std::runtime_error("writing " + path + " failed"); }
}

/// Write a grid back out in the format it was read in, so a report can be
/// re-read by anything that reads topography.
void WriteGrid(const std::string& path, const ElevationGrid& g, int dim) {
    std::ofstream out(path);
    out.precision(9);
    if (dim == 2) {
        out << g.Nx() << '\n' << g.Dx() << '\n' << g.X0() << '\n';
    } else {
        out << g.Nx() << ' ' << g.Ny() << '\n'
            << g.Dx() << ' ' << g.Dy() << '\n'
            << g.X0() << ' ' << g.Y0() << '\n';
    }
    for (int j = 0; j < g.Ny(); ++j) {
        for (int i = 0; i < g.Nx(); ++i) {
            out << g.At(g.X0() + i * g.Dx(), g.Y0() + j * g.Dy()) << '\n';
        }
    }
}

}  // namespace

static int Main(int argc, char* argv[]) {
    std::string config_file, output_file, vtk_file, report_prefix;
    // Zero means twice the node count, which is the density that
    // shows what the geometry does between its own nodes.
    int surface_samples = 0;
    SEM::ToolArgs args("box_mesh", argc, argv);
    args.Usage(kUsage);
    args.Add({"--config"}, config_file);
    args.Add({"--output"}, output_file);
    args.Add({"--vtk"}, vtk_file);
    args.Add({"--topo-report"}, report_prefix);
    args.Add({"--surface-samples"}, surface_samples);
    if (!args.Parse()) { return args.ExitCode(); }
    if (config_file.empty()) { return args.Fail("--config is required"); }
    if (surface_samples < 0) {
        return args.Fail("--surface-samples must be 0 (the default) or more");
    }

    YAML::Node root;
    try {
        root = YAML::LoadFile(config_file);
    } catch (const YAML::Exception& e) {
        std::fprintf(stderr, "Error reading %s: %s\n",
                     config_file.c_str(), e.what());
        return 1;
    }

    BoxConfig config;
    const std::string err = mesher::box::ReadBoxConfig(root, config);
    for (const std::string& w : config.warnings) {
        std::fprintf(stderr, "WARNING: %s: %s\n", config_file.c_str(), w.c_str());
    }
    if (!err.empty()) {
        std::fprintf(stderr, "Error in %s: %s\n", config_file.c_str(),
                     err.c_str());
        return 1;
    }
    // Where the mesh goes is part of what a run's config says of it. Two
    // answers to one question is what reading that config removes.
    if (!config.mesh_file.empty() && !output_file.empty()) {
        std::fprintf(stderr, "--output says where the mesh goes, and mesh.file of %s already "
                     "does.\n  Drop --output.\n", config_file.c_str());
        return 1;
    }
    if (!config.mesh_file.empty()) { output_file = config.mesh_file; }
    if (output_file.empty()) {
        std::fprintf(stderr, "%s has a top-level `box:` and no mesh.file, so --output is "
                     "required\n", config_file.c_str());
        return 1;
    }

    const std::string land = MarkLand(config);
    if (!land.empty()) {
        std::fprintf(stderr, "Error in %s: %s\n", config_file.c_str(),
                     land.c_str());
        return 1;
    }
    const BoxSpec& spec = config.spec;

    mfem::Mesh mesh = mesher::box::BuildLayeredBox(spec);

    // --- relief ------------------------------------------------------------
    if (!config.surfaces.empty()) {
        std::vector<mesher::box::SurfaceFit> fits;
        for (const BoxSurface& s : config.surfaces) {
            mesher::box::SurfaceFit fit;
            fit.name = s.name;
            fit.level = s.level;
            fit.taper_depth = s.taper_depth;
            fit.taper_above = s.taper_above;
            const std::string gerr = fit.grid.Read(s.file, spec.dim);
            if (!gerr.empty()) {
                std::fprintf(stderr, "Error: %s\n", gerr.c_str());
                return 1;
            }

            // Low-pass to what the geometry can carry, before sampling it.
            // Afterwards would be too late: the aliased part is already in the
            // nodes by then.
            const mesher::box::ElevationGrid raw = fit.grid;
            real_t width = 0.0, spacing = 0.0;
            const real_t sigma = mesher::box::FilterWidthForSurface(
                mesh, fit.level, config.topography_nodes, &width, &spacing);
            const std::string note = fit.grid.Smooth(sigma);
            std::printf("  %s: elements %.4g m, geometry nodes %.4g m apart, "
                        "sigma %.4g m\n    %s\n",
                        fit.name.c_str(), static_cast<double>(width),
                        static_cast<double>(spacing),
                        static_cast<double>(sigma), note.c_str());

            // The base of a band that runs dry: keep the water open up to the
            // coast, and lower the base again under the land.
            for (std::size_t b = 0; b < spec.bands.size(); ++b) {
                if (spec.bands[b].dry.empty() || spec.bands[b].name != s.at) {
                    continue;
                }
                std::printf("    shoreline: %s\n",
                            mesher::box::ShapeShoreline(
                                fit.grid, spec.bands[b].dry, spec.origin[0],
                                spec.sx, spec.bands[b].thickness,
                                config.dry_min[b]).c_str());
            }

            if (!report_prefix.empty()) {
                const std::string stem = report_prefix + "_" + fit.name;
                WriteGrid(stem + "_raw.grid", raw, spec.dim);
                WriteGrid(stem + "_smooth.grid", fit.grid, spec.dim);

                // What the filter removed, sample by sample. The residual is
                // the honest statement of the cost: relief the mesh could not
                // have represented, so it is not lost accuracy so much as
                // accuracy that was never available -- but its size is worth
                // seeing rather than taking on trust.
                std::vector<real_t> diff;
                real_t worst = 0.0, sumsq = 0.0;
                for (int j = 0; j < raw.Ny(); ++j) {
                    for (int i = 0; i < raw.Nx(); ++i) {
                        const real_t x = raw.X0() + i * raw.Dx();
                        const real_t y = raw.Y0() + j * raw.Dy();
                        const real_t d = raw.At(x, y) - fit.grid.At(x, y);
                        diff.push_back(d);
                        worst = std::max(worst, std::fabs(d));
                        sumsq += d * d;
                    }
                }
                mesher::box::ElevationGrid dg;
                dg.Set(diff, raw.Nx(), raw.Ny(), raw.Dx(), raw.Dy(),
                       raw.X0(), raw.Y0());
                WriteGrid(stem + "_diff.grid", dg, spec.dim);

                real_t lo, hi;
                raw.Range(lo, hi);
                const real_t rms = std::sqrt(sumsq / std::max<std::size_t>(
                    1, raw.Nx() * static_cast<std::size_t>(raw.Ny())));
                std::printf("    removed: worst %.4g m, rms %.4g m, "
                            "against relief of %.4g m (%.2f%% and %.2f%%)\n",
                            static_cast<double>(worst),
                            static_cast<double>(rms),
                            static_cast<double>(hi - lo),
                            100.0 * worst / std::max(real_t(1e-30), hi - lo),
                            100.0 * rms / std::max(real_t(1e-30), hi - lo));
            }
            fits.push_back(std::move(fit));
        }

        // Keep the grids as given, to measure the finished surface against.
        std::vector<mesher::box::ElevationGrid> as_given;
        for (const BoxSurface& s : config.surfaces) {
            mesher::box::ElevationGrid g;
            g.Read(s.file, spec.dim);
            as_given.push_back(std::move(g));
        }

        std::vector<mesher::box::SurfaceFitReport> reports;
        const std::string ferr = mesher::box::FitSurfaces(mesh, fits, reports);
        for (const auto& r : reports) std::printf("  %s\n", r.note.c_str());
        if (!ferr.empty()) {
            std::fprintf(stderr, "Error: %s\n", ferr.c_str());
            return 1;
        }

        // The boundary data the computation runs on, and what it costs against
        // the relief as given. FitSurfaces reorders its input deepest-first, so
        // the reports are matched back by name rather than by position.
        if (!report_prefix.empty()) {
            for (const auto& r : reports) {
                const std::string name = r.note.substr(0, r.note.find(':'));
                std::size_t which = 0;
                for (std::size_t k = 0; k < fits.size(); ++k) {
                    if (fits[k].name == name) { which = k; break; }
                }
                const mesher::box::ElevationGrid& raw = as_given[which];
                const real_t level = fits[which].level;

                std::ofstream out(report_prefix + "_" + name + "_nodes.xyz");
                out.precision(9);
                out << (spec.dim == 2 ? "# x z z_asked error\n"
                                      : "# x y z z_asked error\n");
                real_t worst = 0.0, sumsq = 0.0;
                const int n = r.NumSurfacePoints();
                for (int k = 0; k < n; ++k) {
                    const real_t* p = &r.surface_points[k * r.point_stride];
                    const real_t asked = level +
                        raw.At(p[0], spec.dim == 3 ? p[1] : real_t(0.0));
                    const real_t z = p[r.point_stride - 1];
                    const real_t e = z - asked;
                    for (int c = 0; c < r.point_stride; ++c) out << p[c] << ' ';
                    out << asked << ' ' << e << '\n';
                    worst = std::max(worst, std::fabs(e));
                    sumsq += e * e;
                }
                std::printf("    %s: %d boundary points, against the relief as "
                            "given worst %.4g m rms %.4g m\n",
                            name.c_str(), n, static_cast<double>(worst),
                            static_cast<double>(std::sqrt(sumsq /
                                std::max(1, n))));

                // And the surface between its nodes. The taper puts the nodes
                // themselves on the data, so measuring only there reports
                // almost nothing whatever the shape does in between -- and in
                // between is what the solver integrates over.
                const int per = surface_samples > 0 ? surface_samples
                                                    : 2 * (spec.geometry_order + 1);
                const std::vector<real_t> dense =
                    mesher::box::SampleFittedSurface(mesh, fits[which], per);
                const int stride = spec.dim;
                std::ofstream dout(report_prefix + "_" + name + "_dense.xyz");
                dout.precision(9);
                dout << (spec.dim == 2 ? "# x z z_asked error\n"
                                       : "# x y z z_asked error\n");
                real_t dworst = 0.0, dsum = 0.0;
                const int dn = static_cast<int>(dense.size()) / stride;
                for (int k = 0; k < dn; ++k) {
                    const real_t* q = &dense[k * stride];
                    const real_t asked = level +
                        raw.At(q[0], spec.dim == 3 ? q[1] : real_t(0.0));
                    const real_t e = q[stride - 1] - asked;
                    for (int c = 0; c < stride; ++c) dout << q[c] << ' ';
                    dout << asked << ' ' << e << '\n';
                    dworst = std::max(dworst, std::fabs(e));
                    dsum += e * e;
                }
                std::printf("    %s: %d points at %d per element -- between the "
                            "nodes, worst %.4g m rms %.4g m\n",
                            name.c_str(), dn, per,
                            static_cast<double>(dworst),
                            static_cast<double>(std::sqrt(dsum /
                                std::max(1, dn))));
            }
        }
    }

    // Every digit of the nodes, and an error rather than silence when the
    // file cannot be written: the solver's tools write theirs the same way
    // (SEM::WriteMesh), which this mesher, sharing no sem_* library, does not
    // include.
    WriteChecked(output_file, [&](std::ostream& out) { mesh.Print(out); });
    if (!vtk_file.empty()) {
        WriteChecked(vtk_file, [&](std::ostream& out) { mesh.PrintVTK(out); });
    }

    std::printf("%s: %d elements, %d vertices, %d boundary, geometry order %d\n",
                output_file.c_str(), mesh.GetNE(), mesh.GetNV(), mesh.GetNBE(),
                spec.geometry_order);
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
