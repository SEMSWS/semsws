// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MeshRecordCheck.hpp
 * @brief Refuse a run whose mesh was built for something else.
 *
 * Called by every facade that reads a mesh -- the single-physics one and the
 * coupled one -- so a whole-Earth run, which is always coupled, is checked
 * the same way a box run is.
 */

#ifndef SEM_SIMULATION_MESH_RECORD_CHECK_HPP
#define SEM_SIMULATION_MESH_RECORD_CHECK_HPP

#include <mpi.h>

#include <string>

namespace mfem { class ParMesh; }

namespace SEM {

class YamlConfig;

/**
 * @brief The identity of a mesh's geometry an observation file records
 *        (`@mesh_id`): its element count, total volume and first volume
 *        moments, as text. Collective. The same mesh gives the same numbers
 *        whatever it is partitioned into, up to the order of the sums.
 */
std::string MeshIdentity(mfem::ParMesh& mesh);

/**
 * @brief Stop when the run's observation file (sources.file) was placed on
 *        another mesh than the run's: its @mesh_id and this mesh's identity
 *        differ in the element count, or in the volume or a moment by more
 *        than 1e-6 of it. A file without @mesh_id, or no observation file, is
 *        not checked. Collective.
 */
void CheckObservationFileMesh(const YamlConfig& config, mfem::ParMesh& mesh);

/**
 * @brief Stop when the mesh on disk was not built for the run about to use it.
 *
 * Compares the record `sphere_mesh` writes beside the mesh against what the
 * config asks for: the 1D model, the ellipticity and the CRUST1.0 directory
 * are fatal; a different `simulation.order` is reported on rank 0 and the run
 * continues.
 *
 * The CRUST1.0 a run asks for is wherever the config names it -- the top-level
 * `material.crust1`, or the bands of a `by_attribute_mixed` material (on either
 * side of a coupled one) that say `mode: crust1`.
 *
 * Collective only in that every rank reads the same files and reaches the
 * same verdict; it communicates nothing but the rank used for the warning.
 */
void CheckMeshWasBuiltForThisRun(const YamlConfig& config, MPI_Comm comm);

/**
 * @brief The CRUST1.0 directory the run evaluates, or empty for none.
 *
 * Several different directories in one config are not one answer; the
 * returned string then lists them, which cannot match any record and so is
 * reported as the mismatch it is.
 */
std::string Crust1DirectoryOfRun(const YamlConfig& config);

}  // namespace SEM

#endif  // SEM_SIMULATION_MESH_RECORD_CHECK_HPP
