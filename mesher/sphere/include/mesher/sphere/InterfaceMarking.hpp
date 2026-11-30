// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceMarking.hpp
 * @brief Give every band interface a boundary element, and a name.
 *
 * An interface between two bands is a face with a different element attribute
 * on each side, and nothing else in the mesh says where it is. Marking it makes
 * it answerable by the same means as every other boundary: a config can name
 * it, a station can be placed on it, and the fluid-solid interface stops being
 * the one boundary found by a run-time trick.
 *
 * That last one is what makes it worth doing rather than merely tidy. A coupled
 * run cuts a submesh per side, and each cut generates a fresh attribute for
 * every face it newly exposes -- one number covering the inner-core boundary
 * and the core-mantle boundary together, neither of them in the mesh. A face
 * that is already a boundary keeps its number through the cut, on both sides,
 * so marking here leaves numbers the mesh itself carries.
 *
 * Shared by the chunk and the ball, which arrive at the same point by different
 * routes, and with the box mesher and `tag_interface`: the rule itself is
 * mesher/common/InterfaceMarking.hpp, and this hands it the bands.
 */

#ifndef SEM_MESH_INTERFACE_MARKING_HPP
#define SEM_MESH_INTERFACE_MARKING_HPP

#include <mfem.hpp>

#include "mesher/sphere/RadialLayering.hpp"

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/**
 * @brief Mark and name every face between two bands of different attribute.
 *
 * Numbers start past the boundary attributes the mesh already uses. Interior
 * faces are handed to `AddBdrElement` and the topology rebuilt, which is legal
 * and leaves the face with an element still on each side -- it does not become
 * an outside face.
 *
 * Names, per interface: `base of <the band above it>`. Bands here ascend with
 * radius, and so do their attributes, so the band above is the one with the
 * *larger* attribute -- an interface between `outer_core` and
 * `d_double_prime` is `base of d_double_prime`, the core-mantle boundary.
 *
 * And the one name a solver needs without being told: `fluid_solid`, gathering
 * every interface where the bands either side disagree about `is_fluid`. It
 * gathers rather than replaces because a fluid layer has two boundaries: an
 * Earth's outer core meets the inner core below it and the mantle above, and
 * naming one of those would leave the other with no exchange across it.
 *
 * @pre Must be called while the mesh is still straight-sided. `AddBdrElement`
 *      plus `Finalize(fix_orientation=true)` does not permute a nodal
 *      GridFunction, so this has to happen before `SetCurvature`.
 *
 * @return how many faces were marked, zero if no two bands differ.
 */
int MarkBandInterfaces(mfem::Mesh& mesh, const RadialLayering& layering);

}  // namespace mesher::sphere

#endif  // SEM_MESH_INTERFACE_MARKING_HPP
