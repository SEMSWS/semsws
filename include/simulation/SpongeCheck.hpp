// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SpongeCheck.hpp
 * @brief Refuse a source or receiver placed inside the absorbing sponge.
 *
 * The Cerjan taper multiplies the whole state every step wherever it is below
 * one. A receiver there records a field the taper has already reduced, and a
 * source there radiates into a medium that is not the one being modelled.
 * Neither shows up as an error: the traces look like seismograms, and in an
 * inversion the residual they leave is blamed on the model. The energy-
 * normalised misfits make it worse, because they scale a trace damped toward
 * zero back up to the size of a healthy one.
 */

#ifndef SEM_SIMULATION_SPONGE_CHECK_HPP
#define SEM_SIMULATION_SPONGE_CHECK_HPP

#include <mfem.hpp>

#include <string>

namespace SEM {

class WaveOperator;
class PointSourceCollection;
class ReceiverArray;

/**
 * @brief Stop when a source or receiver lies where the sponge damps.
 *
 * "Inside" is measured with the distances the taper itself uses (bounding-box
 * faces, or the chunk's boundaries for `geometry: spherical`), at the point's
 * placed position: a point on the sponge's inner edge or short of it passes.
 * Each offending point is named with its coordinates and how far into the
 * sponge it lies. A receiver whose inversion weights are all zero is not
 * counted: it takes no part in the misfit, which is how a bundle drops the
 * stations it keeps for the record. Call after the weights are in.
 *
 * With `allow` set the points are reported on rank 0 as a warning and the run
 * continues (`boundary.absorbing.allow_points_inside: true`).
 *
 * Collective on `comm`, the run's communicator, which `mesh` must be
 * partitioned over. Does nothing when `op` has no sponge, which every rank
 * agrees on. Either collection may be null.
 *
 * A point inside with `allow` false stops the run as the other setup checks
 * do (MFEM_ABORT, as CheckMeshWasBuiltForThisRun): every rank holds the whole
 * list, so whichever rank's message is printed names every point.
 *
 * @param side  Prefix for the message, e.g. "fluid" on one side of a coupled
 *              run; empty for a single-physics run.
 */
void CheckPointsOutsideSponge(const WaveOperator& op, mfem::ParMesh& mesh,
                              const PointSourceCollection* sources,
                              const ReceiverArray* receivers, bool allow,
                              MPI_Comm comm, const std::string& side = "");

}  // namespace SEM

#endif  // SEM_SIMULATION_SPONGE_CHECK_HPP
