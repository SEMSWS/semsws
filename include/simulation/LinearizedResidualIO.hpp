// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file LinearizedResidualIO.hpp
 * @brief The traces simulation.mode: linearized_residual reads and the
 *        gradient it writes, for AdjointSimulation and the coupled adjoint
 */

#ifndef SEM_SIMULATION_LINEARIZED_RESIDUAL_IO_HPP
#define SEM_SIMULATION_LINEARIZED_RESIDUAL_IO_HPP

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"

#include <mpi.h>
#include <mfem.hpp>

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace SEM {

/// Fill `receivers` with the traces of the bundle at `path`, by the observed
/// data's own reader: the same catalog walk, the same owned slabs, the same
/// alignment onto the run's time axis. With `keep`, only those channels are
/// read (a coupled side's).
void FillReceiversFromBundle(ReceiverArray& receivers, const std::string& path, int dim,
                             int nt, mfem::real_t dt, mfem::real_t t0, MPI_Comm comm,
                             const std::set<ReceiverType>* keep = nullptr);

/// Write each channel's dJ_lin/d(J v) (AdjointSource::LinearizedDataGradient,
/// a density) to `path` as /gradient/<station>/<CHANNEL> [nt, ncomp], with
/// attributes dt, n_samples and misfit. `sides` are (observed data, adjoint
/// source) pairs whose channels are all written: one for a single medium,
/// a coupled run's fluid and solid. Collective; rank 0 writes, and each
/// channel reaches it point to point from the rank that holds it.
void WriteDataGradient(
    const std::string& path, MPI_Comm comm, int nt, double dt, double misfit,
    const std::vector<std::pair<const ObservedData*, const AdjointSource*>>& sides);

}  // namespace SEM

#endif  // SEM_SIMULATION_LINEARIZED_RESIDUAL_IO_HPP
