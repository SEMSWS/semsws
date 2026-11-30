// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file evaluate_mesh.cpp
 * @brief The mesh report of a run, with histograms
 *
 * Sets the run up exactly as semsws does -- the same facade, so the same mesh
 * geometry, materials (a coupled run's sides included), sources, stations and
 * setup checks -- and prints the per-element report `semsws --check` prints
 * (MeshReport.hpp). On top of it: the CFL factor can be overridden, and the
 * distributions can be written as histogram CSVs for
 * scripts/plot/plot_mesh_quality.py.
 *
 * Usage:
 *   mpirun -np N evaluate_mesh --config config.yaml [options]
 */

#include <mfem.hpp>
#include "config/YamlConfig.hpp"
#include "coupling/CoupledAdjointSimulation.hpp"
#include "coupling/SetupReport.hpp"
#include "simulation/AdjointSimulation.hpp"
#include "simulation/ForwardSimulation.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <iostream>
#include <memory>

using namespace mfem;
using namespace SEM;

namespace {

const char* const kUsage =
    "Usage: mpirun -np N evaluate_mesh --config config.yaml [options]\n"
    "\n"
    "Sets the run up as semsws does and reports every element: size, CFL\n"
    "dt_max, points per wavelength, aspect ratio, det(J), per attribute.\n"
    "\n"
    "Required:\n"
    "  --config <file>        The run's YAML config\n"
    "\n"
    "Optional:\n"
    "  --cfl <factor>         CFL factor override (default: from config)\n"
    "  --histogram <prefix>   Write histogram CSV files with this prefix\n"
    "  --nbins <N>            Number of histogram bins (default: 50)\n"
    "  -h, --help             Show this help\n"
    "\n"
    "Output:\n"
    "  The report (console), and with --histogram, per side of a coupled run\n"
    "  (<prefix>_fluid_..., <prefix>_solid_...):\n"
    "  <prefix>_element_size.csv, _dt_cfl.csv, _ppw.csv, _aspect_ratio.csv,\n"
    "  _jacobian_det.csv\n";

/// Set the run up with the facade semsws would use, and report it.
template<class Sim>
void SetUpAndReport(std::unique_ptr<YamlConfig> config, const MeshReportOptions& o) {
    Sim sim(MPI_COMM_WORLD);
    sim.LoadConfig(std::move(config));
    sim.SetupFromConfig();
    ReportSetup(sim, o);
}

template<int Dim>
void Report(std::unique_ptr<YamlConfig> config, const MeshReportOptions& o) {
    const bool coupled = config->GetMaterialType() == "coupled";
    if (config->RunsAdjoint()) {
        if (coupled) {
            SetUpAndReport<CoupledAdjointSimulation<Dim>>(std::move(config), o);
        } else {
            SetUpAndReport<AdjointSimulation<Dim>>(std::move(config), o);
        }
    } else if (coupled) {
        SetUpAndReport<CoupledSimulationFacade<Dim>>(std::move(config), o);
    } else {
        SetUpAndReport<ForwardSimulation<Dim>>(std::move(config), o);
    }
}

int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    std::string config_file;
    std::string histogram_prefix;
    int nbins = 50;
    real_t cfl_override = -1.0;

    ToolArgs args("evaluate_mesh", argc, argv);
    args.Usage(kUsage);
    args.Add({"--config"}, config_file);
    args.Add({"--cfl"}, cfl_override);
    args.Add({"--histogram"}, histogram_prefix);
    args.Add({"--nbins"}, nbins);
    if (!args.Parse()) { return args.ExitCode(); }
    if (config_file.empty()) { return args.Fail("--config is required"); }
    if (nbins < 1) { return args.Fail("--nbins must be at least 1"); }

    auto config = std::make_unique<YamlConfig>(config_file);
    if (!config->IsValid()) {
        if (Mpi::Root()) {
            std::cerr << "Error: Invalid config: " << config->GetValidationError()
                      << std::endl;
        }
        return 1;
    }

    MeshReportOptions o = MeshReportOptionsOf(*config);
    if (cfl_override > 0) { o.cfl_factor = cfl_override; }
    o.histogram_prefix = histogram_prefix;
    o.nbins = nbins;
    o.config_file = config_file;

    const int dim = config->GetDimension();
    if (dim == 2) {
        Report<2>(std::move(config), o);
    } else {
        Report<3>(std::move(config), o);
    }
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
