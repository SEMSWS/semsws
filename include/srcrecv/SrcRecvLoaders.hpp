// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SrcRecvLoaders.hpp
 * @brief Source/Receiver loader functions from YamlConfig
 *
 * Separated from ConfigLoaders.hpp to break the circular dependency
 * between sem_material (which contains ConfigLoaders) and sem_srcrecv.
 */

#ifndef SEM_SRCRECV_LOADERS_HPP
#define SEM_SRCRECV_LOADERS_HPP

#include "config/YamlConfig.hpp"
#include "srcrecv/Source.hpp"
#include "srcrecv/Receiver.hpp"
#include <mfem.hpp>

namespace SEM {


using namespace mfem;


// =============================================================================
// Receiver Loading
// =============================================================================

/**
 * @brief Load receivers from YAML configuration
 * @param config YAML configuration
 * @param fes Finite element space
 * @param comm MPI communicator
 * @param domain Domain type (Solid/Fluid)
 * @param nt Number of time steps
 * @param dt Time step
 * @return Pointer to receiver array (caller owns memory)
 */
/**
 * @param parent  the mesh boundaries are named and measured on, or null for
 *                `fes`'s own.
 *
 * Not `fes`'s mesh on a coupled run: that is a ParSubMesh, which carries none
 * of the parent's names, and cutting a surface out of one comes back the right
 * size and the wrong shape. The parent has the names and the geometry; the
 * numbers it gives are the ones the submesh inherited, so a point placed on the
 * parent's boundary is on the submesh's too.
 */
ReceiverArray* LoadReceivers(
    const YamlConfig& config,
    ParFiniteElementSpace& fes,
    MPI_Comm comm,
    DomainType domain,
    int nt,
    real_t dt,
    /// The mesh whose boundary names a `relative_to` resolves against. Null
    /// means `fes`'s own; a coupled run must pass the parent, because a
    /// ParSubMesh carries none of the names.
    const mfem::ParMesh* parent = nullptr);

}  // namespace SEM

#endif  // SEM_SRCRECV_LOADERS_HPP
