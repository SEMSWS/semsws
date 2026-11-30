// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file test_forward_simulation.cpp
 * @brief Test executable for ForwardSimulation with detailed progress output
 *
 * Demonstrates:
 * - ForwardSimulation fluent interface (2D and 3D)
 * - Custom progress callback with wavefield statistics
 * - GLVisWavefieldWriter integration
 *
 * Usage:
 *   mpirun -np 4 ./test_forward_simulation -config config.yaml
 */

#include "simulation/ForwardSimulation.hpp"
#include "coupling/CoupledSimulationFacade.hpp"
#include "coupling/CoupledAdjointSimulation.hpp"
#include "simulation/AdjointSimulation.hpp"
#include "simulation/FieldDft.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include "io/WavefieldWriter.hpp"
#include "io/WavefieldWriterFactory.hpp"
#include "io/MaterialWriter.hpp"
#include "config/ConfigTypes.hpp"
#include "util/Profiler.hpp"
#include "util/FloatEnv.hpp"
#include "coupling/SetupReport.hpp"
#include <yaml-cpp/yaml.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>

using namespace SEM;
using namespace mfem;

namespace {

/// The Q-approximation diagnostic for one material, written by rank 0 with the
/// values of the lowest rank that holds any of its elements.
///
/// The representative Q is "the first GLL point", which is a statement about
/// some rank's local data, and rank 0 need not have any: a coupled run splits
/// the mesh into fluid and solid submeshes over the parent's partition, so at
/// eight ranks rank 0 can own no fluid at all. It then read element 0 of an
/// empty field and the run died with SIGSEGV after the time loop had finished.
/// Collective: every rank must call it.
void WriteQApproximationCollective(const MaterialBase& m,
                                   const std::string& path, MPI_Comm comm) {
    int rank = 0, nranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    const bool here = m.HasAttenuation() && m.NumElements() > 0;
    int mine = here ? rank : nranks;
    int owner = nranks;
    MPI_Allreduce(&mine, &owner, 1, MPI_INT, MPI_MIN, comm);
    if (owner == nranks) { return; }  // no rank carries attenuation here

    double v[4] = {0.0, 0.0, 0.0, 0.0};
    if (rank == owner) {
        v[0] = m.AttenuationNumUnits();
        v[1] = m.AttenuationQkappa();
        v[2] = m.AttenuationQmu();
        v[3] = m.AttenuationF0();
    }
    MPI_Bcast(v, 4, MPI_DOUBLE, owner, comm);
    if (rank == 0) {
        // The coupled run writes under fluid/ and solid/, which exist only if
        // wavefield output made them.
        const auto dir = std::filesystem::path(path).parent_path();
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
        }
        SEM::WriteQApproximationFile(path, static_cast<int>(v[0]),
                                     static_cast<real_t>(v[1]),
                                     static_cast<real_t>(v[2]),
                                     static_cast<real_t>(v[3]));
    }
}

/// The rank's device, the one place every Run* gets it from: a GPU run puts
/// the node-local ranks on the node's GPUs round robin, so no mode can leave
/// all ranks on GPU 0, and turns on GPU-aware MPI when the build asserts it.
/// Made before the simulation so it outlives it: the simulation's GPU-backed
/// members free memory in their destructors, which the MFEM Device backend
/// (and Umpire allocators) must still own at that point.
///
/// What the run actually got is printed once by the root rank
/// (Device::Print: the backends mfem ended up with, not the request). A coupled
/// run's interface exchange stages through the host without GPU-aware MPI,
/// which is said too.
std::unique_ptr<Device> MakeDevice(const YamlConfig& config, bool coupled) {
    const std::string device_str =
        config.GetDevice().empty() ? std::string("cpu") : config.GetDevice();
    const bool use_gpu = (device_str.find("cuda") != std::string::npos ||
                          device_str.find("hip") != std::string::npos);
    int device_id = 0;
    if (use_gpu) {
        const int num_devices = Device::GetDeviceCount();
        if (num_devices > 0) {
            int rank;
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm local_comm;
            MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                                MPI_INFO_NULL, &local_comm);
            int local_rank;
            MPI_Comm_rank(local_comm, &local_rank);
            MPI_Comm_free(&local_comm);
            device_id = local_rank % num_devices;
        }
    }
    auto device = std::make_unique<Device>(device_str, device_id);
#ifdef SEM_USE_GPU_AWARE_MPI
    if (use_gpu) { Device::SetGPUAwareMPI(true); }
#endif
    if (Mpi::Root()) {
        std::cout << "Device requested: " << device_str
                  << "  id=" << device_id
                  << "  gpu_aware_mpi="
                  << (Device::GetGPUAwareMPI() ? "on" : "off") << "\n";
        device->Print();
        if (coupled && use_gpu && !Device::GetGPUAwareMPI()) {
            std::cout << "WARNING: GPU enabled but MPI stack is not "
                         "GPU-aware; fluid-solid coupling will stage "
                         "interface exchange through host memory "
                         "(correct but slower)." << std::endl;
        }
        std::cout << std::flush;
    }
    return device;
}

/// The simulation's state, operators, sources and stations on the device,
/// when there is one.
template <class Sim>
void DeviceInit(Sim& sim) {
    if (Device::Allows(Backend::DEVICE_MASK)) { sim.DeviceInit(); }
}

/// Wait for the device before a time is taken.
void DeviceSync() {
    if (Device::Allows(Backend::DEVICE_MASK)) { MFEM_DEVICE_SYNC; }
}

/// `--check`: the run is set up -- mesh, materials, sources, stations and
/// every setup check, exactly as it would run -- and stops here with the mesh
/// report instead of taking a step. True if the caller should return.
template <class Sim>
bool StopAfterCheck(Sim& sim, bool check) {
    if (!check) { return false; }
    ReportSetup(sim, MeshReportOptionsOf(sim.Config()));
    if (Mpi::Root()) {
        std::cout << "\nChecked: set up without error; no step was taken.\n"
                  << std::flush;
    }
    return true;
}

}  // namespace

// =============================================================================
// Template function to run simulation
// =============================================================================

template<int Dim>
int RunSimulation(std::unique_ptr<YamlConfig> config, bool check) {
    double t_start_setup = MPI_Wtime();

    const auto device = MakeDevice(*config, /*coupled=*/false);

    ForwardSimulation<Dim> sim(MPI_COMM_WORLD);
    sim.LoadConfig(std::move(config));

    // Setup all components from config
    sim.SetupFromConfig();
    if (StopAfterCheck(sim, check)) { return 0; }
    DeviceInit(sim);

    // Enable progress output using log_interval from config
    sim.EnableProgressOutput(sim.LogInterval());

    // Setup wavefield output if enabled in config
    if (sim.IsWavefieldOutputEnabled()) {
        auto wf_config = sim.Config().GetWavefieldOutputConfig();
        if (!wf_config.formats.empty()) {
            sim.SetWavefieldWriters(
                CreateWavefieldWriters(wf_config, sim.Config().GetVisDirectory(),
                                       sim.Config().GeoTransformOrNull()));
        }
    }

    // Material output if enabled in config
    auto mat_config = sim.Config().GetMaterialOutputConfig();
    if (mat_config.enabled) {
        MaterialWriter::Write(sim.Material(), sim.FESpaceScalar(),
                              mat_config, sim.Config().GetVisDirectory(),
                              MPI_COMM_WORLD);
    }
    sim.Material().ReleaseAfterSetup(MaterialUse::Forward);

    // Running DFT of the field (`dft:`), for an explicit Jacobian.
    // Accumulated from the step callback, so the time loop is untouched.
    const std::unique_ptr<FieldDft> dft = FieldDft::FromConfig(
        sim.Config(), sim.Dt(), sim.GetScales(),
        {DftSide{"", sim.FESpace(), sim.Material(), sim.Operator(), &sim.Sources(),
                 sim.Displacement(), sim.Velocity(), sim.Acceleration()}});
    if (dft) {
        FieldDft* d = dft.get();
        sim.SetStepCallback([d](const SimulationState& st, const ParGridFunction&,
                                const ParGridFunction&, const ParGridFunction&) {
            d->Accumulate(st.step, st.time);
        });
    }

    double t_end_setup = MPI_Wtime();

    // Run simulation (receivers are saved internally by Run)
    double t_start = MPI_Wtime();
    sim.Run();

    if (dft) { dft->Write(sim.OutputDir()); }
    DeviceSync();
    double t_end = MPI_Wtime();

    // Collect timing info
    TimingInfo timing;
    timing.setup_time = t_end_setup - t_start_setup;
    timing.run_time = t_end - t_start;
    timing.io_time = 0.0;
    timing.total_time = t_end - t_start_setup;

    // Always write summary file to output directory
    const std::string summary_file = sim.SummaryFile();
    if (!summary_file.empty()) {
        sim.WriteSummaryToFile(summary_file, timing);
    }

    // Q-approximation diagnostic, written by rank 0 (collective).
    WriteQApproximationCollective(sim.Material(),
                                  sim.OutputDir() + "/q_approximation.dat", sim.Comm());

    return 0;
}

// =============================================================================
// Template function to run FWI inversion
// =============================================================================

// Coupled fluid-solid FWI: misfit and kernels on the coupled model, on the
// host or the device. See CoupledAdjointSimulation for the formulation.
template<int Dim>
int RunCoupledInversion(std::unique_ptr<YamlConfig> config, bool check) {
    const auto device = MakeDevice(*config, /*coupled=*/true);

    const double t_start_setup = MPI_Wtime();
    CoupledAdjointSimulation<Dim> sim(MPI_COMM_WORLD);
    sim.LoadConfig(std::move(config));
    sim.SetupFromConfig();
    if (StopAfterCheck(sim, check)) { return 0; }
    // The facade's state, operators, sources and stations on the device; the
    // inversion's own stations and adjoint state follow in RunInversion.
    DeviceInit(sim);
    sim.FluidMaterial().ReleaseAfterSetup(MaterialUse::Gradient);
    sim.SolidMaterial().ReleaseAfterSetup(MaterialUse::Gradient);
    const double t_end_setup = MPI_Wtime();
    sim.RunInversion();
    const double t_end_run = MPI_Wtime();

    // The summary every other run writes; a coupled inversion wrote none.
    const std::string summary_path = sim.SummaryFile();
    if (!summary_path.empty()) {
        TimingInfo timing;
        timing.setup_time = t_end_setup - t_start_setup;
        timing.run_time   = t_end_run - t_end_setup;
        timing.io_time    = 0.0;   // the kernels are written inside the run
        timing.total_time = t_end_run - t_start_setup;
        sim.WriteSummaryToFile(summary_path, timing);
    }
    if (Mpi::Root()) {
        std::cout << "Coupled " << sim.Config().GetSimulationMode()
                  << ": misfit = " << std::scientific << std::setprecision(6)
                  << sim.TotalMisfit() << std::endl;
    }
    return 0;
}

template<int Dim>
int RunCoupled(std::unique_ptr<YamlConfig> config, bool check) {
    // Dispatch path for fluid-solid coupled material.type = "coupled".
    // The stateful machinery lives in CoupledSimulationFacade; all this
    // function does is drive it through LoadConfig → SetupFromConfig →
    // Initialize → Run → SaveReceivers and report timings. Kept silent
    // during normal setup so stdout/stderr stays as quiet as the pure
    // RunSimulation path — debugging prints belong in the facade itself
    // (gated by env var when needed).
    double t_start_setup = MPI_Wtime();

    // Device must outlive sim (see MakeDevice).
    const auto device = MakeDevice(*config, /*coupled=*/true);

    CoupledSimulationFacade<Dim> sim(MPI_COMM_WORLD);
    sim.LoadConfig(std::move(config));

    sim.SetupFromConfig();
    if (StopAfterCheck(sim, check)) { return 0; }
    DeviceInit(sim);

    // Material output (vp/vs/rho, optional Q). Each submesh gets its
    // own `MaterialOutputConfig` via the per-side overload, so YAMLs
    // can declare `simulation.output.material.fluid: { fields: [vp] }`
    // and `material.solid: { fields: [vp, vs, rho] }` to customise
    // per-domain (or mute one side entirely with `enabled: false`).
    // Absent per-side blocks inherit the top-level defaults.
    {
        const std::string vis_dir = sim.Config().GetVisDirectory();
        auto fluid_cfg = sim.Config().GetMaterialOutputConfig("fluid");
        auto solid_cfg = sim.Config().GetMaterialOutputConfig("solid");
        if (fluid_cfg.enabled) {
            MaterialWriter::Write(sim.FluidMaterial(),
                                  sim.FluidComponents().FESScalar(),
                                  fluid_cfg, vis_dir + "/fluid",
                                  MPI_COMM_WORLD);
        }
        if (solid_cfg.enabled) {
            MaterialWriter::Write(sim.SolidMaterial(),
                                  sim.SolidComponents().FESScalar(),
                                  solid_cfg, vis_dir + "/solid",
                                  MPI_COMM_WORLD);
        }
    }

    sim.FluidMaterial().ReleaseAfterSetup(MaterialUse::Forward);
    sim.SolidMaterial().ReleaseAfterSetup(MaterialUse::Forward);

    // Enable per-step progress output (stdout + <output_dir>/log.txt) at
    // the log_interval cadence from the YAML, mirroring ForwardSimulation.
    sim.EnableProgressOutput(sim.LogInterval());

    // Wavefield output: route through the same factory as the pure side so
    // coupled runs honor every format (glvis / paraview / gmt) declared
    // under `output.wavefield.formats` in the YAML. One writer set per
    // submesh so fluid / solid files don't collide. The config is
    // fetched via the per-side overload so YAMLs can set distinct
    // interval / fields / formats under `output.wavefield.fluid:` and
    // `output.wavefield.solid:`; absent overrides inherit the
    // top-level values.
    if (sim.IsWavefieldOutputEnabled()) {
        const std::string vis_dir = sim.Config().GetVisDirectory();
        auto fluid_cfg = sim.Config().GetWavefieldOutputConfig("fluid");
        auto solid_cfg = sim.Config().GetWavefieldOutputConfig("solid");
        auto build = [&](const WavefieldOutputConfig& cfg,
                         const std::string& side) {
            std::vector<std::unique_ptr<WavefieldWriter>> ws;
            if (cfg.enabled && !cfg.formats.empty()) {
                ws = CreateWavefieldWriters(cfg, vis_dir + "/" + side,
                                            sim.Config().GeoTransformOrNull());
            }
            return ws;
        };
        sim.SetFluidWavefieldWriters(build(fluid_cfg, "fluid"));
        sim.SetSolidWavefieldWriters(build(solid_cfg, "solid"));
    }

    sim.Initialize();

    // `dft:` on both sides: the fluid's potential and the solid's strain,
    // each on its own submesh, written as <file>_fluid / <file>_solid.
    const std::unique_ptr<FieldDft> dft = FieldDft::FromConfig(
        sim.Config(), sim.Dt(), sim.GetScales(),
        {DftSide{"fluid", sim.FluidComponents().FES(), sim.FluidMaterial(),
                 sim.FluidOperator(), sim.FluidSources(), sim.FluidComponents().U(),
                 sim.FluidComponents().V(), sim.FluidComponents().A()},
         DftSide{"solid", sim.SolidComponents().FES(), sim.SolidMaterial(),
                 sim.SolidOperator(), sim.SolidSources(), sim.SolidComponents().U(),
                 sim.SolidComponents().V(), sim.SolidComponents().A()}});
    if (dft) {
        FieldDft* d = dft.get();
        sim.SetStepCallback([d](int step, real_t t) { d->Accumulate(step, t); });
    }
    double t_end_setup = MPI_Wtime();

    double t_start_run = MPI_Wtime();
    sim.Run();
    if (dft) { dft->Write(sim.OutputDir()); }
    DeviceSync();
    double t_end_run = MPI_Wtime();

    double t_start_save = MPI_Wtime();
    sim.SaveReceivers();
    double t_end_save = MPI_Wtime();

    // Always write summary file mirroring the ForwardSimulation path.
    const std::string summary_path = sim.SummaryFile();
    if (!summary_path.empty()) {
        TimingInfo timing;
        timing.setup_time = t_end_setup - t_start_setup;
        timing.run_time   = t_end_run   - t_start_run;
        timing.io_time    = t_end_save  - t_start_save;
        timing.total_time = t_end_save  - t_start_setup;
        sim.WriteSummaryToFile(summary_path, timing);
    }

    // Q-approximation diagnostic (rank 0). Pure RunSimulation writes
    // q_approximation.dat under OutputDir when attenuation is enabled;
    // coupled has two independent materials so we emit one file per
    // domain that actually carries attenuation, in the corresponding
    // subdirectory (matching the fluid/ and solid/ wavefield layout).
    WriteQApproximationCollective(sim.FluidMaterial(),
                                  sim.OutputDir() + "/fluid/q_approximation.dat",
                                  sim.Comm());
    WriteQApproximationCollective(sim.SolidMaterial(),
                                  sim.OutputDir() + "/solid/q_approximation.dat",
                                  sim.Comm());

    return 0;
}

template<int Dim>
int RunInversion(std::unique_ptr<YamlConfig> config, bool check) {
    double t_start_setup = MPI_Wtime();

    // Device must outlive sim (see MakeDevice): it is declared first so it is
    // destroyed last. Declared after sim, as it was, the device went first
    // and took its memory with it while sim still held vectors there --
    // MFEM's debug device faulted on that in sim's destructor; on a GPU the
    // vectors were freed against a backend already gone.
    const auto device = MakeDevice(*config, /*coupled=*/false);

    AdjointSimulation<Dim> sim(MPI_COMM_WORLD);
    sim.LoadConfig(std::move(config));

    // Setup all components
    sim.SetupFromConfig();
    if (StopAfterCheck(sim, check)) { return 0; }
    DeviceInit(sim);

    sim.Material().ReleaseAfterSetup(MaterialUse::Gradient);
    double t_end_setup = MPI_Wtime();

    // Run FWI
    double t_start = MPI_Wtime();
    sim.Run();
    DeviceSync();
    double t_end = MPI_Wtime();

    // Always write summary file to output directory (mirrors RunSimulation).
    const std::string summary_file = sim.SummaryFile();
    if (!summary_file.empty()) {
        TimingInfo timing;
        timing.setup_time = t_end_setup - t_start_setup;
        timing.run_time = t_end - t_start;
        timing.io_time = 0.0;
        timing.total_time = t_end - t_start_setup;
        sim.WriteSummaryToFile(summary_file, timing);
    }

    // Q-approximation diagnostic, written by rank 0 (collective).
    WriteQApproximationCollective(sim.Material(),
                                  sim.OutputDir() + "/q_approximation.dat", sim.Comm());

    return 0;
}

// =============================================================================
// Main
// =============================================================================

namespace {

/// Route a validated config to its simulation; see the comments inside.
int Dispatch(std::unique_ptr<YamlConfig> config, bool check) {
    const int dimension          = config->GetDimension();
    const std::string mode       = config->GetSimulationMode();
    const std::string mat_type   = config->GetMaterialType();


    // Mode dispatch: inversion path takes precedence over material-type
    // routing. A coupled material goes to the coupled adjoint, every
    // other material to AdjointSimulation.
    if (config->RunsAdjoint()) {
        if (mat_type == "coupled") {
            if (dimension == 2) return RunCoupledInversion<2>(std::move(config), check);
            if (dimension == 3) return RunCoupledInversion<3>(std::move(config), check);
            if (Mpi::Root()) {
                std::cerr << "Error: a coupled fluid-solid inversion needs "
                             "dimension 2 or 3, got " << dimension << ".\n";
            }
            return 1;
        }
        if (dimension == 2) return RunInversion<2>(std::move(config), check);
        if (dimension == 3) return RunInversion<3>(std::move(config), check);
        if (Mpi::Root()) {
            std::cerr << "Error: mode='" << mode
                      << "' requires dim=2 or 3, got " << dimension << ".\n";
        }
        return 1;
    }

    // Forward-mode material-type dispatch. Coupled fluid-solid uses
    // CoupledSimulationFacade (submesh machinery); everything else
    // (isotropic elastic/acoustic, anisotropic) flows through the
    // single-physics ForwardSimulation path.
    if (mat_type == "coupled") {
        if (dimension == 2) return RunCoupled<2>(std::move(config), check);
        if (dimension == 3) return RunCoupled<3>(std::move(config), check);
        if (Mpi::Root()) {
            std::cerr << "Error: coupled material requires dim=2 or 3, got "
                      << dimension << "\n";
        }
        return 1;
    }

    if (dimension == 2) return RunSimulation<2>(std::move(config), check);
    if (dimension == 3) return RunSimulation<3>(std::move(config), check);
    if (Mpi::Root()) {
        std::cerr << "Error: Invalid dimension " << dimension
                  << " (must be 2 or 3)\n";
    }
    return 1;
}

}  // namespace

int main(int argc, char* argv[]) {
    // Initialize MPI and Hypre
    Mpi::Init(argc, argv);
    Hypre::Init();
    // The facades set it too; this covers whatever runs before them.
    EnableFlushToZero();

    // Parse command line
    std::string config_file;
    bool check = false;
    OptionsParser args(argc, argv);
    args.AddOption(&config_file, "-config", "--config", "Configuration file (YAML)");
    args.AddOption(&check, "-check", "--check", "-no-check", "--no-check",
                   "Set the run up, report the mesh, and stop before the first step");
    args.Parse();

    if (!args.Good() || config_file.empty()) {
        if (Mpi::Root()) {
            std::cout << "\nUsage: " << argv[0] << " -config <config.yaml>\n\n";
            args.PrintUsage(std::cout);
        }
        return 1;
    }


    // Parse YAML exactly once. Validation runs in the constructor; if
    // the config is malformed or uses removed legacy syntax, we abort
    // here with a single pointed error message instead of propagating
    // half-parsed state through the dispatcher.
    std::unique_ptr<YamlConfig> config;
    try {
        config = std::make_unique<YamlConfig>(config_file);
    } catch (const std::exception& e) {
        if (Mpi::Root()) {
            std::cerr << "Error reading config: " << e.what() << std::endl;
        }
        return 1;
    }
    if (!config->IsValid()) {
        if (Mpi::Root()) {
            std::cerr << "Error validating config: "
                      << config->GetValidationError() << std::endl;
        }
        return 1;
    }

    // One place for an error raised as an exception anywhere below -- a
    // model coefficient refusing a point, a reader refusing a file. Uncaught,
    // it terminated the rank that hit it with whatever the runtime printed,
    // and left the others waiting in a collective for the launcher to notice.
    try {
        return Dispatch(std::move(config), check);
    } catch (const std::exception& e) {
        std::cerr << "Error on rank " << Mpi::WorldRank() << ": " << e.what()
                  << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return 1;
}
