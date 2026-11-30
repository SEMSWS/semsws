// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SetupReport.hpp
 * @brief The mesh report of a run that has been set up: one report for a
 *        single-physics run, one per side for a coupled one.
 *
 * Used by `semsws --check` and `evaluate_mesh`, after SetupFromConfig, so the
 * mesh, the materials and every setup check are exactly the run's.
 */

#ifndef SEM_COUPLING_SETUP_REPORT_HPP
#define SEM_COUPLING_SETUP_REPORT_HPP

#include "coupling/CoupledSimulationFacade.hpp"
#include "simulation/MeshReport.hpp"
#include "simulation/SimulationFacade.hpp"

namespace SEM {

/// The options a run's config states; the histograms are the caller's.
inline MeshReportOptions MeshReportOptionsOf(const YamlConfig& config) {
    MeshReportOptions o;
    o.cfl_factor = config.GetCflFactor();
    o.max_freq = config.GetMaxFreq();
    o.ppw = config.GetPPW();
    return o;
}

template<int Dim>
void ReportSetup(SimulationFacade<Dim>& sim, const MeshReportOptions& o) {
    ReportMesh<Dim>(sim.Mesh(), sim.Order(), sim.Material(), o, sim.Comm());
}

template<int Dim>
void ReportSetup(CoupledSimulationFacade<Dim>& sim, const MeshReportOptions& o) {
    ReportMesh<Dim>(sim.FluidComponents().Mesh(), sim.FluidComponents().Order(),
                    sim.FluidMaterial(), o, sim.Comm(), "fluid");
    ReportMesh<Dim>(sim.SolidComponents().Mesh(), sim.SolidComponents().Order(),
                    sim.SolidMaterial(), o, sim.Comm(), "solid");
}

}  // namespace SEM

#endif  // SEM_COUPLING_SETUP_REPORT_HPP
