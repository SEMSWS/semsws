// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DatumPlacement.hpp
 * @brief Placing a point on the boundary its `relative_to` names.
 *
 * Sources and receivers ask the same question of a mesh -- which boundary is
 * this datum, and how high is it over here -- and this is the one answer. On
 * a mesh with water `ground` is the fluid-solid interface, and the projector
 * is built on the parent mesh, which carries the names. What differs: a
 * receiver that ends up outside the mesh is dropped and written to
 * `filtered_receivers.txt`, while a source that does stops the run, and each
 * side reports its own way.
 */

#ifndef SEM_SRCRECV_DATUM_PLACEMENT_HPP
#define SEM_SRCRECV_DATUM_PLACEMENT_HPP

#include <mfem.hpp>

#include "common/Types.hpp"
#include "config/ConfigTypes.hpp"
#include "util/SurfaceProjector.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

/**
 * @brief Move `pos` onto the boundary `datum` names, and say how far it went.
 *
 * The vertical coordinate of `pos` is read as an offset from that boundary
 * rather than as a coordinate: zero sits on it, and a negative value is that
 * far below it, whichever way the axis counts. Horizontal coordinates are left
 * alone. Does nothing and returns 0 when the config named no datum.
 *
 * @param pos       in/out; only the vertical component is written
 * @param datum     what the config's `relative_to` said
 * @param names_on  the mesh whose boundary names and geometry are used. In a
 *                  coupled run this must be the *parent*: a `ParSubMesh` does
 *                  not carry `bdr_attribute_sets`, so a name looked up on one
 *                  is not found, and the interface's own attribute is on the
 *                  parent's boundary.
 * @param what      the thing being placed, for the message -- "receiver 'R01'"
 *                  or "source 3"
 * @param made      projector cache, one per distinct datum text; owned by the
 *                  caller because building one walks a boundary and cuts a
 *                  submesh, which is not worth repeating per station
 * @param ray       which line to drop the station along. A box means the last
 *                  axis; a globe means radial, where "vertical" is a different
 *                  direction at every station
 * @param height    how far above the boundary to sit, if the caller has it as
 *                  a number of its own. Null means take it from the position's
 *                  vertical coordinate, which is what a box writes and what
 *                  every config here means.
 *
 *                  A radial ray needs this. Its position carries a direction
 *                  and a radius, and a radius is not an offset -- there is no
 *                  zero to measure it from -- so a globe states the depth
 *                  separately and this is where it arrives.
 *
 * Collective on `names_on`'s communicator: every rank must call it for the same
 * points in the same order.
 */
real_t PlaceOnDatum(
    mfem::Vector& pos,
    const VerticalReference& datum,
    mfem::ParMesh& names_on,
    const std::string& what,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& made,
    Ray ray = Ray::LastAxis,
    const real_t* height = nullptr);

/**
 * @brief The boundary attributes a datum names on `mesh`: `surface`, `ground`
 * and `seafloor` worked out from the mesh's names (and `sea_is_a_load`),
 * anything else resolved as `boundary.absorbing.sides` resolves a side.
 * Refuses a word that names nothing on this mesh, with the names it carries.
 * The boundary PlaceOnDatum places on, for a caller that wants the surface
 * itself rather than a point on it.
 */
mfem::Array<int> DatumBoundaryAttributes(const VerticalReference& datum,
                                         const mfem::Mesh& mesh, int dim,
                                         Ray ray = Ray::LastAxis);

/// One point for the batched PlaceOnDatum: the arguments of the single form.
struct DatumRequest {
    mfem::Vector* pos;
    const VerticalReference* datum;
    std::string what;
    const real_t* height = nullptr;
};

/**
 * @brief PlaceOnDatum for many points at once; returns how far each moved.
 *
 * The same placement and the same checks as the single form point by point,
 * with one collective per distinct datum instead of two per point. Collective:
 * every rank must pass the same points in the same order.
 */
std::vector<real_t> PlaceOnDatum(
    const std::vector<DatumRequest>& points,
    mfem::ParMesh& names_on,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& made,
    Ray ray = Ray::LastAxis);

}  // namespace SEM

#endif  // SEM_SRCRECV_DATUM_PLACEMENT_HPP
