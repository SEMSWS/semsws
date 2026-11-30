// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SimulationIO.hpp
 * @brief The run summary (PrintSummary) and the names a run's output goes by
 *
 * Receivers are recorded by the runner's step callbacks and wavefields by the
 * facade's writers; what is left here is the summary of a set-up run, and the
 * one place a single-domain and a coupled run name what they write.
 */

#ifndef SEM_SIMULATION_IO_HPP
#define SEM_SIMULATION_IO_HPP

#include <mfem.hpp>
#include <memory>
#include <string>
#include <iostream>

#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"
#include "simulation/SimulationComponents.hpp"
#include "simulation/SimulationRunner.hpp"
#include "material/MaterialBase.hpp"
#include "common/Types.hpp"

namespace SEM {

class YamlConfig;

/// Where a run's summary goes: simulation.summary_file, under the output
/// directory unless it is absolute, and <output directory>/summary.txt when
/// the key is absent. Empty when neither names a place.
std::string SummaryPath(const YamlConfig& config);

/**
 * @brief Write a forward run's recorded traces under the shot's name.
 *
 * The files and their /shots/<id>/ group carry sources.shot_id, the shot's
 * sources are embedded at the positions they were placed at (so the file
 * reads back as an input), and the first source's placed position goes into
 * the SU headers. Writes whatever formats `receivers` was configured with.
 *
 * `sources` holds the run's sources in the order the config lists them
 * (forces, pressures, moment tensors). A coupled run splits them by side:
 * then `sources` is the solid's (forces, then moment tensors) and
 * `pressures` the fluid's.
 */
template<int Dim>
void SaveShotReceivers(ReceiverArray& receivers, const YamlConfig& config,
                       int nt, real_t dt, real_t t0,
                       const PointSourceCollection* sources,
                       const PointSourceCollection* pressures = nullptr);

/// Write an inversion's recorded traces to <dir>/<name><shot>.h5, HDF5 only
/// (which records no source position). The group inside is the array's own
/// shot id, which for the arrays an inversion builds is 0: the FWI driver
/// reads a synthetic as /shots/0000.
void SaveShotTraces(ReceiverArray& receivers, const std::string& dir,
                    const std::string& name, int shot_id, real_t t0);


using namespace mfem;

/**
 * @class SimulationIO
 * @brief Prints the summary of a set-up run
 * @tparam Dim Spatial dimension (2 or 3)
 */
template<int Dim>
class SimulationIO {
public:
    /**
     * @brief Construct IO manager with MPI communicator
     * @param comm MPI communicator
     */
    explicit SimulationIO(MPI_Comm comm);

    /// Destructor
    ~SimulationIO() = default;

    // -------------------------------------------------------------------------
    // Diagnostics
    // -------------------------------------------------------------------------

    /**
     * @brief Print simulation summary
     * @param os Output stream
     * @param components Simulation components (for mesh/FES info)
     * @param material Material (for type info)
     * @param dt Time step
     * @param nt Number of time steps
     * @param num_procs Number of MPI processes
     * @param sources Source collection (optional, for source info)
     * @param receivers Receiver array (optional, for receiver info)
     */
    void PrintSummary(std::ostream& os,
                      const SimulationComponents<Dim>& components,
                      const MaterialBase* material,
                      real_t dt, int nt, int num_procs,
                      const PointSourceCollection* sources = nullptr,
                      const ReceiverArray* receivers = nullptr) const;

    // -------------------------------------------------------------------------
    // Query
    // -------------------------------------------------------------------------

    /// Get MPI communicator
    MPI_Comm Comm() const { return comm_; }

    /// Check if root process
    bool IsRoot() const { return rank_ == 0; }

private:
    MPI_Comm comm_;
    int rank_ = 0;

};

// Type aliases
using SimulationIO2D = SimulationIO<2>;
using SimulationIO3D = SimulationIO<3>;

}  // namespace SEM

#endif  // SEM_SIMULATION_IO_HPP
