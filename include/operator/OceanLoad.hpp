// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OceanLoad.hpp
 * @brief The inertia of the water column, as a term in the mass matrix
 *
 * The oceans are not meshed. A four-kilometre water column is thin against any
 * wavelength a global run resolves, so it carries no structure of its own and
 * acts only as a weight sitting on the free surface. Meshing it would cost far
 * more than it returns: elements a few kilometres thick set the time step for
 * the entire mesh, and the crust already binds it.
 *
 * What the approximation keeps is the inertia, which is what shifts the phase
 * velocity of long-period surface waves under the oceans. What it gives up is
 * anything the water propagates on its own — acoustic phases in the water
 * column, and tsunamis.
 *
 * The water mass at each free-surface quadrature point is
 *
 *     w_i w_j |J| rho_w h
 *
 * with `h` the water depth there, gathered onto the nodes.
 *
 * It acts on the normal component of the motion only. Inviscid water presses
 * on the seafloor along the normal and cannot drag it sideways, so the
 * seafloor carries the water when it moves up and down and slides under it
 * when it moves along it (Komatitsch & Tromp 2002, and SPECFEM3D_GLOBE's
 * compute_coupling_ocean). The operator therefore keeps the solid's own mass
 * on the diagonal and rescales only the normal acceleration at wet nodes,
 * a_n <- a_n M / (M + M_w); the mass matrix stays diagonal and the explicit
 * time integration is untouched. Putting the water on all three components
 * instead would make the horizontal motion under the oceans too heavy, which
 * is the Love wave and the horizontal Rayleigh component.
 */

#ifndef SEM_OPERATOR_OCEAN_LOAD_HPP
#define SEM_OPERATOR_OCEAN_LOAD_HPP

#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "geo/RadialSurface.hpp"

#include <mfem.hpp>

#include <memory>
#include <string>

namespace SEM {

using namespace mfem;

/// Where the water depth comes from.
enum class OceanDepthSource {
    /**
     * @brief From the mesh itself.
     *
     * A mesh fitted to bathymetry already carries the seafloor: the radius of
     * a free-surface node *is* where the solid surface sits. Taking the depth
     * from there needs no second file and cannot disagree with the geometry
     * the waves reflect off — which two separate files, differently sampled or
     * separately updated, eventually will.
     *
     * Requires a mesh that was fitted; on a spherical one every node sits at
     * sea level and the load would silently be zero.
     */
    Mesh,

    /// From a bathymetry grid, for a mesh that carries no relief of its own.
    Grid,

    /// One thickness everywhere, as a 1D model would have it.
    Constant
};

struct OceanLoadOptions {
    OceanDepthSource source = OceanDepthSource::Mesh;

    /// Bathymetry, for OceanDepthSource::Grid. Values are elevations, so the
    /// ocean is negative.
    const RadialSurface* grid = nullptr;

    /// Water thickness for OceanDepthSource::Constant [m].
    double thickness = 3000.0;

    /**
     * @brief Water density [kg/m^3]; zero takes it from the model.
     *
     * A model that carries an ocean layer states its own density, which is
     * where this should come from — that is what makes the term work for
     * models other than the one it was written against. Models without an
     * ocean layer fall back to this value.
     */
    double density = 0.0;

    /**
     * @brief Ignore water shallower than this [m].
     *
     * Fifty metres of water is a twentieth of a percent of the mass of the
     * element beneath it, and a four-arc-minute grid cannot say whether a
     * point that shallow is sea or land anyway.
     */
    double min_depth = 50.0;

    /// Boundary attribute of the free surface.
    int surface_attribute = 6;

    /**
     * @brief The spheroid the mesh was stretched onto, or null.
     *
     * A shell is a sphere in the coordinates the mesh was built in. Measuring
     * depth against the physical radius instead puts sea level 21 km out
     * between pole and equator, which is five times the depth of the ocean.
     */
    const Geo::EllipticityModel* ellipticity = nullptr;
};

/// What the load came to, for reporting and for refusing a mesh that has none.
struct OceanLoadReport {
    long long wet_points = 0;    ///< quadrature points carrying water
    long long dry_points = 0;
    double max_depth = 0.0;      ///< [m]
    double mean_depth = 0.0;     ///< over the wet points [m]
    double added_mass = 0.0;     ///< total water mass added [kg]
    double density = 0.0;        ///< the density actually used
};

/**
 * @brief Add the water column's inertia to a diagonal mass vector.
 *
 * @param mass   diagonal mass, a vector of fes.GetVSize(), added to in place:
 *               a node's water at its vdof of component 0, the only one of a
 *               scalar field, under either dof ordering
 * @param fes    the space the mass belongs to
 * @param model  the 1D model, consulted for the water density and sea level
 * @param normal if not null, a vector of fes.GetVSize() on a three-component
 *               @a fes, filled with the unit outward normal of the free
 *               surface at every wet node (zero elsewhere): the face normals
 *               averaged with the same weights as the mass and assembled
 *               across ranks, so every rank holding a node agrees on it
 *
 * @throws std::invalid_argument if the mesh has no free surface with the given
 *         attribute, or if the depth source is the mesh and no node lies below
 *         sea level — which means the mesh carries no bathymetry, and would
 *         otherwise produce a silently empty load
 */
OceanLoadReport AddOceanLoad(Vector& mass, ParFiniteElementSpace& fes,
                             const Geo::RadialModel1D& model,
                             const OceanLoadOptions& options,
                             Vector* normal = nullptr);

}  // namespace SEM

#endif  // SEM_OPERATOR_OCEAN_LOAD_HPP
