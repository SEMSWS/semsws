// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BandedBox.hpp
 * @brief A Cartesian box whose vertical axis is a list of bands
 *
 * The vertical direction is the one that carries the structure. Every material
 * discontinuity in a layered model is a surface of constant depth, and an
 * element that straddles one averages across a jump in velocity and density
 * that the spectral element method cannot represent inside an element.
 *
 * So the box is described as an ordered list of *bands*, each spanning two
 * consecutive interfaces and meshed with a whole number of element rows. The
 * map from node row to depth is then piecewise linear and monotone, and element
 * boundaries land on the interfaces by construction rather than by luck.
 *
 * Bands are listed from the free surface downward, which is how a section is
 * drawn and read: `bands[0]` is the shallowest.
 *
 * This file knows nothing about topography, doubling or YAML. It turns a
 * description into an mfem::Mesh and stops there.
 *
 * ---- Agreement with Mesh::MakeCartesian2D ---------------------------------
 *
 * With one band and no deformation the result is the mesh
 * `Mesh::MakeCartesian2D(nx, n, QUADRILATERAL, false, sx, thickness)` builds --
 * the same vertices in the same order, the same elements, the same boundary
 * attributes. That is not a coincidence to be rediscovered later: it is the
 * control the tests rest on, because it makes `type: box` demonstrably a
 * no-op against the existing `type: internal` before any band, slab or relief
 * is added on top. Reproducing it costs only using the same loop order and the
 * same arithmetic, including dividing before multiplying when placing a node.
 */

#ifndef SEM_MESHER_LAYERED_BOX_HPP
#define SEM_MESHER_LAYERED_BOX_HPP

#include <mfem.hpp>

#include <string>
#include <vector>

namespace mesher::box {

using mfem::real_t;

/**
 * @brief One band of the box: the region between two consecutive interfaces.
 *
 * A band is homogeneous in the sense that matters to the mesher -- no material
 * discontinuity lies strictly inside it -- so all of its elements can carry one
 * attribute and its fluid/solid character is well defined.
 */
struct BoxBand {
    real_t thickness = 0.0;   ///< [m], must be positive
    int    elements  = 1;     ///< element rows across the band, at least one
    int    attribute = 1;     ///< mesh element attribute; must be >= 1
    bool   is_fluid  = false; ///< no shear strength -- an ocean, a fluid inclusion
    std::string name;         ///< optional, for reports and named attribute sets

    /// Put a doubling transition at the *bottom* of this band: everything below
    /// is laterally twice as coarse. Costs two of the band's element rows and
    /// the band must therefore have at least two.
    ///
    /// At the bottom rather than the top so that a band's own resolution is the
    /// one its `elements` and `thickness` describe, and the transition is paid
    /// for on the way down into the coarser material -- which is where the
    /// reason for coarsening is.
    ///
    /// The transition consumes coarse cells in pairs, so the lateral element
    /// count *below* it must be even; ValidateBoxSpec says so if it is not.
    bool double_below = false;

    /// Where this band runs dry: a sea that ends at a coast. Element columns
    /// marked here take `dry_attribute` instead of `attribute`, so the band is
    /// water on one side of the coastline and rock on the other, and the
    /// coastline itself is a vertical face between the two.
    ///
    /// A quadrilateral cannot pinch to nothing, and the spectral element method
    /// has no triangle to finish the wedge with -- its mass matrix is diagonal
    /// because its elements are tensor products. So the water does not thin to
    /// zero at the shore: it ends at an element boundary, against a step of
    /// rock, and the mesher keeps it at least some minimum thickness up to that
    /// step (`ShapeShoreline` in ElevationFit.hpp).
    ///
    /// One entry per lateral column, `nx` of them; nonzero is dry. 2D only, and
    /// only on the top band, which is a fluid: a coast is where the sea meets
    /// the free surface. Empty when the band does not run dry.
    std::vector<char> dry = {};
    int dry_attribute = 0;    ///< attribute the dry columns take; a solid band's
};

/**
 * @brief The box to build.
 *
 * `origin` is the *lowest* corner: (x0, z0) in 2D, (x0, y0, z0) in 3D. Bands are
 * stacked upward from it but listed downward from the top, so `bands.back()`
 * sits on `origin`.
 */
struct BoxSpec {
    int dim = 2;                     ///< 2 or 3
    std::vector<real_t> origin{0.0, 0.0};  ///< length dim
    real_t sx = 1.0;                 ///< lateral extent in x [m]
    real_t sy = 1.0;                 ///< lateral extent in y [m]; 3D only
    int nx = 1;                      ///< elements across x
    int ny = 1;                      ///< elements across y; 3D only
    std::vector<BoxBand> bands;      ///< top-down; must be non-empty

    /// Degree the element shape is written in, independent of the SEM order the
    /// run uses. A degree-2 hexahedron carries 27 control points where a
    /// degree-4 one carries 125, and the solver re-projects on load, so writing
    /// the coarser one costs no accuracy as long as it does not exceed the
    /// simulation order -- only the file gets smaller. Above that order the
    /// solver truncates it silently.
    ///
    /// Default 2, not 1. Relief needs at least 2 -- at order 1 the free surface
    /// is a straight chord across it in every element, which is not a surface
    /// that follows topography at all -- and a default that has to be raised
    /// before the main feature works is a default that will be forgotten.
    /// A straight-sided box is still available by asking for 1, and the tests
    /// that compare against MakeCartesian do exactly that.
    int geometry_order = 2;

    /// Element rows over the whole vertical axis.
    int TotalVerticalElements() const;

    /// Total extent in the vertical direction [m].
    real_t TotalThickness() const;
};

/**
 * @brief Check a spec and say what is wrong with it.
 * @return empty when the spec is usable, otherwise a message naming the field.
 *
 * Returned rather than thrown so a caller can report several specs, and so the
 * tests can assert on the message instead of on a process dying.
 */
std::string ValidateBoxSpec(const BoxSpec& spec);

/**
 * @brief Build the mesh.
 *
 * Boundary attributes reproduce MakeCartesian2D / MakeCartesian3D exactly --
 * 2D `1 = bottom, 2 = right, 3 = top, 4 = left`; 3D `1 = bottom, 2 = front,
 * 3 = right, 4 = back, 5 = left, 6 = top` -- because `BoundaryUtils` in the
 * solver hardcodes that mapping and `boundary.absorbing.sides` names sides
 * rather than numbers. A mesh that numbers them differently damps the wrong
 * face and still runs.
 *
 * Aborts via MFEM_VERIFY if the spec does not validate; call ValidateBoxSpec
 * first if you want to handle that.
 */
mfem::Mesh BuildLayeredBox(const BoxSpec& spec);

}  // namespace mesher::box

#endif  // SEM_MESHER_LAYERED_BOX_HPP
