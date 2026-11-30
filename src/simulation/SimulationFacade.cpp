// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SimulationFacade.cpp
 * @brief Core implementation of SimulationFacade template
 *
 * Contains: constructor, destructor, basic execution methods
 *
 * Setup methods are in SimulationFacadeSetup.cpp
 */

#include "simulation/SimulationFacade.hpp"
#include "simulation/CFLReport.hpp"
#include "simulation/WavelengthReport.hpp"
#include "util/ElementMetrics.hpp"
#include "util/FloatEnv.hpp"

#include <limits>
#include <iomanip>
#include <fstream>
#include <sstream>


using mfem::real_t;
using mfem::ParMesh;
using mfem::ElementTransformation;
using mfem::IntegrationRule;
using mfem::IntegrationRules;
using mfem::IntRules;
using mfem::Quadrature1D;
using mfem::DenseMatrix;

// =============================================================================
// Anonymous namespace for helper functions
// =============================================================================

namespace {

// (ComputeElementMinGLLDistance moved to include/util/ElementMetrics.hpp
// so CoupledSimulationFacade's CFL reporter can share the same routine.)

}  // anonymous namespace

namespace SEM {

// =============================================================================
// Constructor / Destructor
// =============================================================================

template<int Dim>
SimulationFacade<Dim>::SimulationFacade(MPI_Comm comm)
    : comm_(comm),
      fwd_(comm),
      io_(comm)
{
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &num_procs_);

    // Subnormals cost an x86 core tens of times an ordinary operand, and an
    // explicit solver makes them in bulk. See util/FloatEnv.hpp.
    EnableFlushToZero();
}

template<int Dim>
SimulationFacade<Dim>::~SimulationFacade() = default;

template<int Dim>
void SimulationFacade<Dim>::ConvertState(bool to_si) {
    fwd_.ConvertState(scales_, to_si);
}

// =============================================================================
// Execution Methods
// =============================================================================

template<int Dim>
void SimulationFacade<Dim>::Initialize() {
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up before initialization");
    MFEM_VERIFY(material_ready_, "Material must be set up before initialization");
    MFEM_VERIFY(operator_ready_, "Operator must be set up before initialization");

    // Setup runner dependencies
    fwd_.runner.SetOperator(fwd_.op.get());
    fwd_.runner.SetIntegrator(fwd_.integrator.get());
    if (config_) fwd_.runner.SetT0(config_->GetT0());

    // Initialize via runner
    fwd_.runner.Initialize(fwd_.comp.U(), fwd_.comp.V(), fwd_.comp.A());
}

template<int Dim>
bool SimulationFacade<Dim>::Step() {
    // Record receivers at current step (0-based) BEFORE time integration
    RecordReceivers();

    // Time integration and step increment
    bool more = fwd_.runner.Step(fwd_.comp.U(), fwd_.comp.V(), fwd_.comp.A());

    return more;
}

template<int Dim>
void SimulationFacade<Dim>::Reset() {
    fwd_.Reset();
}

// =============================================================================
// Callbacks
// =============================================================================

template<int Dim>
void SimulationFacade<Dim>::SetStepCallback(StepCallback callback) {
    fwd_.runner.SetStepCallback(std::move(callback));
}

template<int Dim>
void SimulationFacade<Dim>::SetProgressCallback(ProgressCallback callback, int interval) {
    fwd_.runner.SetProgressCallback(std::move(callback), interval);
}

// =============================================================================
// Output Methods
// =============================================================================

template<int Dim>
void SimulationFacade<Dim>::PrintSummary(std::ostream& os) const {
    io_.PrintSummary(os, fwd_.comp, fwd_.material.get(),
                     fwd_.runner.Dt(), fwd_.runner.NumSteps(), num_procs_,
                     fwd_.sources.get(), fwd_.receivers.get());

    // CFL and resolution info (MPI collective operations — all ranks must participate)
    real_t dt_cfl = 0.0;
    real_t ppw_achieved = 0.0;
    real_t cfl_ratio = 0.0;
    real_t f_source = 0.0;
    bool has_cfl_info = false;

    if (mesh_ready_ && material_ready_ && config_) {
        for (const auto& src : config_->GetAllSources()) {
            f_source = std::max(f_source, src.wavelet.frequency);
        }
        // const_cast: MFEM's GetElementSize/GetElementTransformation are
        // non-const but logically read-only.
        const auto stats = BuildDomainStats<Dim>(
            const_cast<SimulationComponents<Dim>&>(fwd_.comp), *fwd_.material,
            config_->GetCflFactor(), f_source, comm_);
        dt_cfl = stats.dt_cfl;
        cfl_ratio = fwd_.runner.Dt() / dt_cfl;
        ppw_achieved = stats.ppw_achieved;
        has_cfl_info = true;
    }

    // Only root prints
    if (rank_ == 0 && has_cfl_info) {
        os << "Numerical stability:\n";
        os << std::scientific << std::setprecision(4);
        os << "  CFL dt_max: " << dt_cfl << " s"
           << " (dt/dt_max = " << std::fixed << std::setprecision(2)
           << cfl_ratio << ")\n";
        if (ppw_achieved > 0) {
            os << "  PPW: " << std::fixed << std::setprecision(1)
               << ppw_achieved << " (f=" << f_source << " Hz)\n";
        }
        os << std::defaultfloat;
        os << "\n";
    }

    // Print memory report (MPI collective operation)
    memory_report_.PrintSummary(os, comm_);
}


template<int Dim>
void SimulationFacade<Dim>::WriteSummaryToFile(const std::string& filepath,
                                                const TimingInfo& timing) {
    // Gather MPI collective data BEFORE the IsRoot() check
    // GetGlobalNE() and GlobalTrueVSize() are MPI collectives - all ranks must call
    long long global_ne = 0;
    if (fwd_.comp.HasMesh()) {
        global_ne = fwd_.comp.Mesh().GetGlobalNE();
    }
    HYPRE_BigInt global_dofs = 0;
    if (fwd_.comp.HasFESpaces()) {
        global_dofs = fwd_.comp.FES().GlobalTrueVSize();
    }

    // Compute CFL and Resolution info (MPI collective operations)
    real_t h_min = 0.0, h_max = 0.0;
    real_t dt_cfl = 0.0;
    real_t ppw_achieved = 0.0;
    real_t f_source = 0.0;
    bool has_cfl_info = false;

    if (mesh_ready_ && material_ready_ && config_) {
        for (const auto& src : config_->GetAllSources()) {
            f_source = std::max(f_source, src.wavelet.frequency);
        }
        const auto stats = BuildDomainStats<Dim>(
            const_cast<SimulationComponents<Dim>&>(fwd_.comp), *fwd_.material,
            config_->GetCflFactor(), f_source, comm_);
        h_min = stats.h_min;
        h_max = stats.h_max;
        dt_cfl = stats.dt_cfl;
        ppw_achieved = stats.ppw_achieved;
        has_cfl_info = true;
    }

    // Memory report (MPI collective - must call before IsRoot check)
    std::ostringstream mem_buffer;
    memory_report_.PrintSummary(mem_buffer, comm_);

    // Only root process writes the file
    if (!IsRoot()) return;

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        std::cerr << "[Warning] Could not open summary file: " << filepath << "\n";
        return;
    }

    // Write simulation name if available
    if (config_) {
        ofs << "# Simulation: " << config_->GetName() << "\n";
    }
    ofs << "# Generated by SEMSWS\n\n";

    // PrintSummary content (without MPI collective parts - root only)
    ofs << "========================================\n";
    ofs << "        SEMSWS " << Dim << "D Simulation\n";
    ofs << "========================================\n\n";

    // Material info
    if (fwd_.material) {
        ofs << "Material: " << MaterialTypeToString(fwd_.material->GetType()) << "\n";
        ofs << std::fixed << std::setprecision(2);
        ofs << "  Vmax: " << fwd_.material->GetMaxVelocity() << " m/s, ";
        ofs << "Vmin: " << fwd_.material->GetMinVelocity() << " m/s\n";
        if (fwd_.material->HasAttenuation()) {
            ofs << "  Attenuation: enabled (f0=" << fwd_.material->AttenuationF0()
                << " Hz, " << fwd_.material->AttenuationNumUnits() << " SLS units)\n";
        } else {
            ofs << "  Attenuation: disabled\n";
        }
        ofs << std::defaultfloat;
    }

    // Discretization
    ofs << "\nDiscretization:\n";
    ofs << "  Order: " << fwd_.comp.Order() << "\n";
    if (global_ne > 0) {
        ofs << "  Elements: " << global_ne << "\n";
    }
    if (global_dofs > 0) {
        ofs << "  DOFs: " << global_dofs << "\n";
    }

    // Sources
    if (fwd_.sources && fwd_.sources->NumSources() > 0) {
        ofs << "\nSources: " << fwd_.sources->NumSources() << " total\n";
    }

    // Receivers
    if (fwd_.receivers && fwd_.receivers->NumReceivers() > 0) {
        ofs << "\nReceivers: " << fwd_.receivers->NumReceivers() << " total\n";
        const auto& all_receivers = fwd_.receivers->GetAllReceivers();
        std::vector<std::pair<std::string, int>> type_counts;
        for (const auto& entry : all_receivers) {
            int count = static_cast<int>(entry.second.size());
            if (count > 0) {
                type_counts.push_back({ReceiverTypeToString(entry.first), count});
            }
        }
        if (!type_counts.empty()) {
            ofs << "  Types: ";
            for (size_t i = 0; i < type_counts.size(); ++i) {
                if (i > 0) ofs << ", ";
                ofs << type_counts[i].second << " " << type_counts[i].first;
            }
            ofs << "\n";
        }
    }

    // Operator info
    if (fwd_.op) {
        ofs << "\nOperator:\n";
        std::ostringstream op_oss;
        fwd_.op->PrintInfo(op_oss);
        // Indent each line
        std::string line;
        std::istringstream op_iss(op_oss.str());
        while (std::getline(op_iss, line)) {
            ofs << "  " << line << "\n";
        }
    }

    // Time stepping
    ofs << "\nTime stepping:\n";
    ofs << "  dt: " << fwd_.runner.Dt() << " s\n";
    ofs << "  nt: " << fwd_.runner.NumSteps() << "\n";
    ofs << "  Simulation time: " << fwd_.runner.Dt() * fwd_.runner.NumSteps() << " s\n";

    // CFL and Resolution
    if (has_cfl_info) {
        ofs << "\nNumerical stability:\n";
        ofs << std::fixed << std::setprecision(2);
        ofs << "  h_min: " << h_min << " m, h_max: " << h_max << " m\n";
        ofs << "  CFL dt_max: " << std::scientific << std::setprecision(4) << dt_cfl << " s";
        real_t cfl_ratio = fwd_.runner.Dt() / dt_cfl;
        ofs << " (dt/dt_max = " << std::fixed << std::setprecision(2) << cfl_ratio << ")\n";
        if (ppw_achieved > 0) {
            ofs << "  PPW: " << std::fixed << std::setprecision(1) << ppw_achieved
                << " (f=" << f_source << " Hz)\n";
        }
        ofs << std::defaultfloat;
    }

    ofs << "\n";
    scales_.Print(ofs);
    ofs << "Flush-to-zero: " << (FlushToZeroEnabled() ? "on" : "off") << "\n";

    // Parallel configuration
    ofs << "\nParallel configuration:\n";
    ofs << "  Device: " << DeviceString() << "\n";
    ofs << "  MPI processes: " << num_procs_ << "\n";

    // Performance metrics
    ofs << "\nPerformance:\n";
    ofs << std::fixed << std::setprecision(4);
    ofs << "  Setup time:  " << timing.setup_time << " s\n";
    ofs << "  Run time:    " << timing.run_time << " s\n";
    ofs << "  IO time:     " << timing.io_time << " s\n";
    ofs << "  Total time:  " << timing.total_time << " s\n";
    if (timing.run_time > 0) {
        int nt = fwd_.runner.NumSteps();
        ofs << "  Steps/sec:   " << std::fixed << std::setprecision(4)
            << (nt / timing.run_time) << "\n";
        ofs << "  Time/step:   " << std::fixed << std::setprecision(4)
            << (timing.run_time / nt * 1000.0) << " ms\n";
        // DOFs/sec = (total DOFs * num_steps) / run_time
        double dofs_per_sec = static_cast<double>(global_dofs) * nt / timing.run_time;
        ofs << "  DOFs/sec:    " << std::scientific << std::setprecision(2)
            << dofs_per_sec << "\n";
    }
    ofs << std::defaultfloat;

    // Memory report
    ofs << mem_buffer.str();

    ofs << "========================================\n";

    ofs.close();
}

// =============================================================================
// CFL Condition Check
// =============================================================================

template<int Dim>
bool SimulationFacade<Dim>::CheckCFL(real_t cfl_factor, bool abort_on_violation) {
    // Delegate to the shared helper used by CoupledSimulationFacade too
    // (include/simulation/CFLReport.hpp). Label left empty for single-physics
    // runs so the stderr tag stays "[CFL]" exactly as before.
    return CheckCFLOnSubmesh<Dim>(
        fwd_.comp.Mesh(),
        fwd_.comp.Order(),
        *fwd_.material,
        fwd_.runner.Dt(),
        cfl_factor,
        comm_,
        /*label=*/"",
        abort_on_violation);
}

// =============================================================================
// Wavelength Sampling Check
// =============================================================================

template<int Dim>
bool SimulationFacade<Dim>::CheckWavelengthSampling(real_t f_max, real_t ppw_required,
                                                      bool warn_on_insufficient) {
    MFEM_VERIFY(mesh_ready_, "Mesh must be set up for wavelength sampling check");
    MFEM_VERIFY(material_ready_, "Material must be set up for wavelength sampling check");

    // The shared helper, as the coupled facade uses (WavelengthReport.hpp).
    return CheckWavelengthSamplingOnSubmesh<Dim>(
        fwd_.comp.Mesh(), fwd_.comp.Order(), *fwd_.material, f_max,
        ppw_required, comm_, /*label=*/"", warn_on_insufficient);
}


// =============================================================================
// Internal Helpers
// =============================================================================

template<int Dim>
void SimulationFacade<Dim>::RecordReceivers() {
    if (receivers_ready_ && fwd_.receivers) {
        int buffer_steps = config_ ? config_->GetReceiverBufferSteps() : 0;
        fwd_.receivers->Record(fwd_.runner.CurrentStep(), buffer_steps);
    }
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

template class SimulationFacade<2>;
template class SimulationFacade<3>;

}  // namespace SEM
