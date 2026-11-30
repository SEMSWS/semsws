// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceMarking.hpp
 * @brief Give the faces between element attributes a boundary element, and a name.
 *
 * An interface between two layers is a face with a different element attribute
 * on each side, and nothing else in the mesh says where it is. Marking it makes
 * it answerable by the same means as every other boundary: a config can name
 * it, a station can be placed on it, and the fluid-solid interface stops being
 * the one boundary found by a run-time trick.
 *
 * That last one is what makes it worth doing rather than merely tidy. A coupled
 * run cuts a submesh per side, and each cut generates a fresh attribute for
 * every face it newly exposes -- one surface with two numbers, neither of them
 * in the mesh. A face that is already a boundary keeps its number through the
 * cut, on both sides, so marking it leaves one number that everything can use.
 *
 * Both meshers mark the interfaces of the meshes they build, and
 * `tag_interface` marks a seam in a mesh from elsewhere; this is the shared
 * loop and the meshers' naming rule.
 */

#ifndef SEM_MESHER_COMMON_INTERFACE_MARKING_HPP
#define SEM_MESHER_COMMON_INTERFACE_MARKING_HPP

#include <mfem.hpp>

#include <functional>
#include <string>
#include <vector>

namespace mesher::common {

/**
 * @brief Give a boundary element to every face between two attributes that
 *        `attribute_for` asks for.
 *
 * Interior faces only: an outside face has one element and cannot be between
 * anything. `attribute_for(a, b)` is called with the two element attributes in
 * ascending order, once per face whose sides differ, in face order, and
 * returns the boundary attribute for that face or 0 to leave it.
 *
 * A face that already carries a boundary element is not given a second one --
 * the interface would then be two boundaries at the same place, with whichever
 * attribute a lookup happened to reach -- and is counted in @a already_bounded
 * instead.
 *
 * Interior faces are handed to `AddBdrElement` and the topology rebuilt, which
 * is legal and leaves the face with an element still on each side: it does not
 * become an outside face.
 *
 * @pre The mesh is still straight-sided. `AddBdrElement` plus
 *      `Finalize(fix_orientation=true)` does not permute a nodal
 *      GridFunction, so this has to happen before `SetCurvature`.
 *
 * @return how many faces were marked; the mesh is untouched when none were.
 */
int MarkFacesBetween(mfem::Mesh& mesh,
                     const std::function<int(int, int)>& attribute_for,
                     int* already_bounded = nullptr);

/// A layer of a mesh, as far as naming its interfaces needs to know it.
struct InterfaceLayer {
    int attribute = 1;
    std::string name;
    bool is_fluid = false;
};

/**
 * @brief Mark and name every face between two layers of different attribute.
 *
 * One boundary attribute per pair of attributes that meet, numbered past the
 * largest boundary attribute already in use, in the order the faces are met:
 * two interfaces between different pairs are different boundaries even where
 * the same pair of materials repeats at depth.
 *
 * Names, per interface: `base of <the layer immediately above it>`, that
 * layer being the first of @a top_down that carries either attribute -- the
 * same layer a relief surface's `at:` names in the box mesher. When that layer
 * is unnamed the interface is marked and left unnamed: the next named layer
 * down is a different surface, and its base is a different name. A layer
 * can sit on more than one attribute -- a sea over the rock and, at a coast,
 * over the land columns -- and each of those interfaces is its base, so
 * `base of X` gathers every interface directly below X rather than naming
 * whichever came last. Several layers may carry one attribute (a sphere's band
 * re-cut into sub-bands, a coast's land columns taking the rock's
 * attribute); for the fluid test below, an attribute is the last of
 * @a top_down that carries it.
 *
 * And the one name a solver needs without being told: `fluid_solid`,
 * gathering every interface whose two sides disagree about `is_fluid`. It
 * gathers rather than replaces because a fluid layer has two boundaries -- an
 * Earth's outer core meets the inner core below it and the mantle above, a
 * box can hold water over crust over magma -- and naming one of them would
 * leave the others with no exchange across them.
 *
 * @param top_down the layers from the surface down
 * @return how many faces were marked, zero if no two layers differ
 */
int MarkLayerInterfaces(mfem::Mesh& mesh,
                        const std::vector<InterfaceLayer>& top_down);

}  // namespace mesher::common

#endif  // SEM_MESHER_COMMON_INTERFACE_MARKING_HPP
