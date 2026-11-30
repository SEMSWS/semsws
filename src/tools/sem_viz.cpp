// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file sem_viz.cpp
 * @brief Offline visualisation tool: ADIOS2 .bp (MaterialField layout) → GLVis / ParaView / GMT
 *
 * Reads one or more BP files that were written in the SEM `MaterialField`
 * layout (materials and kernels both use this layout), reconstructs them
 * as `ParGridFunction`s on the mesh/FES described by the YAML config, and
 * emits visualisation files using the same writer backend that the
 * runtime `MaterialWriter` uses. This guarantees that offline kernel /
 * material plots match exactly what the simulator would produce at
 * runtime — no ad-hoc coordinate reconstruction in a Python script.
 *
 * Typical usage (2D):
 *   mpirun -np N build/src/sem_viz \
 *       --config config_inversion_hand.yaml \
 *       --input kernel_vp=output_hand/kernels/kernel_vp_src001.bp \
 *       --input kernel_rho=output_hand/kernels/kernel_rho_src001.bp \
 *       --output-dir viz_hand \
 *       --format paraview,glvis,gmt \
 *       --resolution 400,400
 *
 * Typical usage (3D with cross-sections):
 *   mpirun -np N build/src/sem_viz \
 *       --config run3d.yaml \
 *       --input vp=kernel_vp_src001.bp \
 *       --output-dir viz \
 *       --format gmt \
 *       --resolution 400,200 \
 *       --cross-sections 'xz=5000;xy=-1000'
 *
 * MPI: must be invoked with the same `-np N` used when writing the .bp.
 */

#include "config/ConfigError.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"
#include "material/ADIOS2IO.hpp"
#include "io/FieldVizWriter.hpp"
#include "material/MaterialField.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace SEM;
using namespace mfem;

namespace {

struct NamedInput {
    std::string name;   // display name used in viz outputs
    std::string path;   // .bp path
};

struct CliArgs {
    std::string config_file;
    std::string output_dir = "viz";
    std::string device_str = "cpu";
    std::vector<std::string> formats;            // field formats of OutputFormatTable
    std::array<int, 2> resolution = {200, 200};
    int refinement = 1;
    std::string data_format = "binary32";
    int compression = -1;
    std::vector<NamedInput> inputs;
    GMTCrossSections cross_sections;
    std::unique_ptr<YamlConfig> config;
};

std::vector<std::string> SplitCsv(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep)) {
        if (!tok.empty()) out.push_back(tok);
    }
    return out;
}

// Parse "name=path". If no "=" is present, derive `name` from the file
// stem (strip directory and .bp suffix).
NamedInput ParseInputSpec(const std::string& spec) {
    auto eq = spec.find('=');
    if (eq != std::string::npos) {
        return {spec.substr(0, eq), spec.substr(eq + 1)};
    }
    std::string name = spec;
    auto slash = name.find_last_of('/');
    if (slash != std::string::npos) name = name.substr(slash + 1);
    auto dot = name.rfind(".bp");
    if (dot != std::string::npos) name = name.substr(0, dot);
    return {name, spec};
}

// Parse "yz=1,2;xz=3;xy=-1000" into a GMTCrossSections. False on anything
// else, so a typo in a plane name or a coordinate is not dropped in silence.
bool ParseCrossSections(const std::string& spec, GMTCrossSections& cs) {
    for (const auto& group : SplitCsv(spec, ';')) {
        auto eq = group.find('=');
        if (eq == std::string::npos) return false;
        std::string plane = group.substr(0, eq);
        std::vector<real_t>* target = nullptr;
        if (plane == "yz") target = &cs.yz;
        else if (plane == "xz") target = &cs.xz;
        else if (plane == "xy") target = &cs.xy;
        else return false;
        for (const auto& v : SplitCsv(group.substr(eq + 1), ',')) {
            double x = 0.0;
            if (!ToolArgs::ToDouble(v, x)) return false;
            target->push_back(static_cast<real_t>(x));
        }
    }
    return true;
}

std::string Usage() {
    std::string formats;
    for (const std::string& f : OutputFormatNames(true)) { formats += f + ","; }
    return
"Usage: mpirun -np N sem_viz --config C.yaml [options] --input name=X.bp [...]\n\n"
"Required:\n"
"  --config <yaml>            Config used when generating the .bp files\n"
"  --input  <name=path.bp>    Repeatable. 'name' becomes the field label\n"
"                             in viz outputs. If '=' is omitted, the name\n"
"                             is derived from the filename stem.\n\n"
"Common options:\n"
"  --output-dir <path>        Output root (default: viz)\n"
"  --format <list>            Comma-separated subset of\n"
"                             {" + formats + "all} (default: all)\n"
"  --resolution <nx,ny>       GMT grid size (default: 200,200)\n"
"  --refinement <k>           ParaView element subdivision (default: 1)\n"
"  --data-format <fmt>        ParaView data encoding:\n"
"                             ascii|binary|binary32 (default: binary32)\n"
"  --compression <n>          ParaView zlib level 0-9, -1=default\n"
"  --cross-sections <spec>    3D GMT slice spec, e.g.\n"
"                             'yz=5000;xz=5000;xy=-1000'\n"
"  --device <name>            Accepted and ignored: this tool runs on the host\n";
}

/// -1 when the tool should run, otherwise the exit code.
int ParseCli(int argc, char** argv, CliArgs& out) {
    std::string fmt_spec = "all";
    std::vector<std::string> input_specs;
    std::vector<int> resolution;
    std::string cross_sections;
    ToolArgs args("sem_viz", argc, argv);
    args.Usage(Usage());
    args.Add({"--config"}, out.config_file);
    args.Repeat({"--input"}, input_specs);
    args.Add({"--output-dir"}, out.output_dir);
    args.Add({"--format"}, fmt_spec);
    args.Add({"--resolution"}, resolution);
    args.Add({"--refinement"}, out.refinement);
    args.Add({"--data-format"}, out.data_format);
    args.Add({"--compression"}, out.compression);
    args.Add({"--cross-sections"}, cross_sections);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, out.device_str);
    if (!args.Parse()) { return args.ExitCode(); }

    if (out.config_file.empty() || input_specs.empty()) {
        return args.Fail("--config and --input are required");
    }
    for (const auto& spec : input_specs) {
        out.inputs.push_back(ParseInputSpec(spec));
        const std::string& name = out.inputs.back().name;
        if (name.empty() || out.inputs.back().path.empty()) {
            return args.Fail("--input expects name=path.bp or path.bp, got '" + spec + "'");
        }
        for (std::size_t k = 0; k + 1 < out.inputs.size(); k++) {
            if (out.inputs[k].name == name) {
                return args.Fail("two inputs are named '" + name + "', and the second "
                                 "would overwrite the first's files; name them apart "
                                 "with --input name=path.bp");
            }
        }
    }
    if (out.refinement < 1) {
        return args.Fail("--refinement expects 1 or more, got "
                         + std::to_string(out.refinement));
    }
    if (out.data_format != "ascii" && out.data_format != "binary"
        && out.data_format != "binary32") {
        return args.Fail("--data-format expects ascii, binary or binary32, got '"
                         + out.data_format + "'");
    }
    if (out.compression < -1 || out.compression > 9) {
        return args.Fail("--compression expects -1 (the default) or 0 to 9, got "
                         + std::to_string(out.compression));
    }
    if (args.Given("--resolution")) {
        if (resolution.size() != 2 || resolution[0] < 2 || resolution[1] < 2) {
            return args.Fail("--resolution expects nx,ny, each at least 2");
        }
        out.resolution = {resolution[0], resolution[1]};
    }
    if (!ParseCrossSections(cross_sections, out.cross_sections)) {
        return args.Fail("--cross-sections expects e.g. 'yz=5000;xz=5000;xy=-1000', got '"
                         + cross_sections + "'");
    }

    // Expand format list
    const std::vector<std::string> known = OutputFormatNames(true);
    if (fmt_spec == "all") {
        out.formats = known;
    } else {
        out.formats = SplitCsv(fmt_spec);
        const bool every_known = std::all_of(
            out.formats.begin(), out.formats.end(), [&](const std::string& f) {
                return std::find(known.begin(), known.end(), f) != known.end();
            });
        // SplitCsv drops an empty item; an empty item is a typo all the same.
        const auto items = std::count(fmt_spec.begin(), fmt_spec.end(), ',') + 1;
        if (!every_known || static_cast<std::size_t>(items) != out.formats.size()) {
            return args.Fail("--format expects a comma-separated list of the "
                             "formats above, or all; got '" + fmt_spec + "'");
        }
    }

    out.config = std::make_unique<YamlConfig>(out.config_file);
    SEM_CONFIG_REQUIRE(out.config->IsValid(),
                       "Config error: " << out.config->GetValidationError());
    if (!out.cross_sections.Empty() && out.config->GetDimension() == 2) {
        return args.Fail("--cross-sections slices a 3D mesh; this config is 2D");
    }
    return -1;
}

}  // anonymous namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    CliArgs args;
    if (const int rc = ParseCli(argc, argv, args); rc >= 0) {
        return rc;
    }

    MPI_Comm comm = MPI_COMM_WORLD;

    // ---- Load mesh / FES ---------------------------------------------------
    SemSpace space = LoadSemSpace(*args.config, comm);
    const int dim = space.dim;

    ParMesh* pmesh = space.mesh.get();
    // Drawn on the points the values are at, every element its own.
    FieldVizWriter::PointSpace drawn(*pmesh, space.order);

    // ---- Load each BP input as a ParGridFunction --------------------------
    // Kept in parallel vectors so the writer API's expected layout
    // (vector<pair<string, ParGridFunction*>>) can be built cheaply.
    std::vector<std::unique_ptr<ParGridFunction>> owned;
    FieldVizWriter::FieldList fields;
    owned.reserve(args.inputs.size());

    for (const auto& in : args.inputs) {
        if (Mpi::Root()) {
            std::cout << "Loading [" << in.name << "] from " << in.path << "\n";
        }
        auto gf = std::make_unique<ParGridFunction>(&drawn.fes);
        if (dim == 2) {
            LoadFieldBP(in.path, "data", comm).ToL2GridFunction(*gf);
        } else {
            LoadFieldBP3D(in.path, "data", comm).ToL2GridFunction(*gf);
        }
        fields.emplace_back(in.name, gf.get());
        owned.push_back(std::move(gf));
    }

    // ---- Build a single OutputFormatConfig reused across formats ----------
    OutputFormatConfig fmt;
    fmt.refinement      = args.refinement;
    fmt.data_format     = args.data_format;
    fmt.compression     = args.compression;
    fmt.resolution      = args.resolution;
    fmt.cross_sections  = args.cross_sections;

    // ---- Dispatch ----------------------------------------------------------
    for (const auto& f : args.formats) {
        fmt.type = f;
        FieldVizWriter::Write(args.output_dir, "", fields, fmt, *pmesh, comm);
    }

    if (Mpi::Root()) {
        std::cout << "sem_viz: wrote to " << args.output_dir << " (formats:";
        for (const auto& f : args.formats) std::cout << " " << f;
        std::cout << ")" << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
