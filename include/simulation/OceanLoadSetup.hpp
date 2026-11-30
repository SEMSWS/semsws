// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OceanLoadSetup.hpp
 * @brief The ocean as a load on the free surface, from a run's config
 *
 * Shared because a whole Earth is always a coupled run -- its outer core is
 * fluid -- and the coupled facade builds its own operator configuration rather
 * than going through SimulationFacade's. With this living inside that one
 * function, `boundary.ocean_load: enabled: true` was read, validated, and then
 * quietly dropped on the only kind of run that can carry an ocean.
 */

#ifndef SEM_SIMULATION_OCEAN_LOAD_SETUP_HPP
#define SEM_SIMULATION_OCEAN_LOAD_SETUP_HPP

#include "config/YamlConfig.hpp"
#include "operator/OceanLoad.hpp"

#include <mfem.hpp>

#include <functional>

namespace SEM {

/**
 * @brief The ocean-load callback for a run, or an empty one when it has none.
 *
 * Empty when `boundary.ocean_load` is absent or disabled, so a caller can
 * assign the result unconditionally -- OperatorFactory tests the callback
 * rather than a flag.
 *
 * @param config the run's config
 * @param fes    the space the load is assembled on. The solid one: the fluid
 *               region of a coupled run is the outer core, which has no free
 *               surface for water to sit on
 * @param parent the mesh the names live on. Not `fes`'s: on the solid side of
 *               a coupled run that is a ParSubMesh, which inherits no
 *               attribute sets. The numbers it inherits are the parent's, so
 *               a name resolved against the parent selects the right faces of
 *               the submesh.
 * @throws when the ocean is asked for and something it needs is missing --
 *         the mesh's ellipticity, or which boundary is the free surface
 */
std::function<OceanLoadReport(mfem::Vector&, mfem::Vector&)> MakeOceanLoadForConfig(
    const YamlConfig& config, mfem::ParFiniteElementSpace& fes,
    const mfem::Mesh& parent);

/**
 * @brief Say what the ocean came to, on the root rank.
 *
 * The load is assembled deep inside the operator factory and its report was
 * kept and never read, so a run could carry an ocean of nothing -- one wet
 * point, or a boundary that is not the surface -- and look exactly like a run
 * that carried the right one. Prints nothing when there was no ocean.
 */
void ReportOceanLoad(const OceanLoadReport& report);

}  // namespace SEM

#endif  // SEM_SIMULATION_OCEAN_LOAD_SETUP_HPP
