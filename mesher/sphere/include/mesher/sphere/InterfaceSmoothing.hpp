// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceSmoothing.hpp
 * @brief How much to smooth an internal interface before fitting a mesh to it
 *
 * The free surface already answers this: a Gaussian whose width comes from the
 * mesh rather than from a constant, sized so the shortest surviving feature
 * spans a chosen number of elements (mesh/GmtGrid.hpp). An internal interface
 * is smoothed the same way and for the same reason, but the width that comes
 * out is not the same number, and the difference is worth stating because it
 * looks like an inconsistency and is not.
 *
 * ---- Why an interface needs more smoothing than the surface --------------
 *
 * A free surface node can move as far as it likes: there is nothing above it.
 * An interface node is pinned between the element above and the element below,
 * so the interface may only tilt as far as those elements are tall. Write the
 * relief the interface takes across one element as R and the radial size of the
 * thinner neighbouring element as h; the fit inverts when R exceeds h.
 *
 * Measured on CRUST1.0's Moho, which is the case this was built for:
 *
 *     sigma = 78 km    R = 16.2 km    0.5% of the sphere has R > h
 *     sigma = 156 km   R = 10.0 km    0.1%
 *     sigma = 312 km   R =  5.0 km    none
 *
 * Refining is not the way out, though the first measurement here overstated
 * why. Read with a nearest-cell lookup, CRUST1.0's Moho is a staircase and R
 * saturates at the full step height however fine the mesh gets. Read the way
 * Crust1Model actually presents it -- bilinear between cell centres -- R does
 * fall, by about a quarter per halving of the element: 21.7 km at 128 elements
 * a side against 15.6 at 256. So refining works, at a price nobody will pay.
 * Continuing that sequence to the 5.5 km the thinnest crust has room for takes
 * roughly 2048 elements a side, which is 25 million elements in one shell.
 *
 * Tying sigma to the element size the way the free surface does makes it worse
 * rather than better: at a fixed ratio of two, halving the elements halves
 * sigma, and R went from 16.2 to 26.6 km.
 *
 * The width that does work has a closed form. The largest step in the Moho is
 * 28.80 km, at 24.5 S 71.5 W where the Peru-Chile margin crosses from oceanic
 * to continental crust over 101 km. Smoothing a step of height H whose
 * data-side width is w leaves a maximum slope of about H/sigma over that width,
 * so
 *
 *     R ~ H * w / sigma    and honouring wants R < h, i.e.  sigma > H * w / h
 *
 *     28.80 km * 54 km / 5.5 km = 283 km,  against 287 measured
 *
 * There is no mesh quantity on the right. The width is set by the data's step
 * and by how thin the crust gets, and that is why it is roughly constant in
 * kilometres while its value in elements-per-wavelength runs from 6.7 to 15.2
 * over the same range of meshes.
 *
 * So the width is solved rather than assumed: raise sigma until the interface is
 * followable at the element size the mesh actually has, and report both what
 * that cost and what it is in the units the free surface is quoted in, so the
 * two can be compared.
 *
 * ---- The floor is the free surface's rule ---------------------------------
 *
 * The room constraint is the only thing above that is particular to an
 * interface, and it can only ever ask for *more* smoothing. Everything the
 * free surface's filter says still applies underneath it: relief shorter than
 * the geometry's node spacing is not represented but aliased, whether it sits
 * on the surface or on the Moho.
 *
 * So the search starts at the width the free surface would have chosen for
 * elements this size, and raises it only if the room demands. Where the crust
 * is thick enough for the elements to have room, the two rules give the same
 * answer and the interface is smoothed exactly as much as the surface is.
 */

#ifndef SEM_MESH_INTERFACE_SMOOTHING_HPP
#define SEM_MESH_INTERFACE_SMOOTHING_HPP

#include <functional>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/**
 * @brief Elevation of an interface at a geographic position [m], smoothed to a
 *        given Gaussian width.
 *
 * The kernel is the caller's, not this file's. Smoothing a field on a sphere is
 * already solved once for the free surface and once more for whatever supplies
 * this interface, and a third copy here would be a third thing to get wrong at
 * the poles, where a degree of longitude is a kilometre.
 *
 * A width of zero must return the raw value, which is how the report measures
 * what the smoothing took out.
 */
using InterfaceSampler =
    std::function<double(double lat_deg, double lon_deg, double sigma)>;

/**
 * @brief Radial room the fit has at a position [m].
 *
 * The thinner of the two elements meeting at the interface. For the Moho with
 * the crust split into two bands of one element each, that is half the crustal
 * thickness — which is where the 5.5 km above comes from, and why splitting the
 * crust doubles the smoothing the Moho needs.
 */
using ThicknessSampler = std::function<double(double lat_deg, double lon_deg)>;

/// What the search settled on, and what it cost.
struct InterfaceSmoothingReport {
    double sigma = 0.0;              ///< Gaussian width [m]
    double element_width = 0.0;      ///< lateral element size at the interface [m]

    /// The same number the free surface is quoted in, so the two are
    /// comparable: sigma expressed as geometry nodes per wavelength through
    /// the transfer function GmtGrid uses. Quoted in nodes and not in
    /// elements because that is what the surface counts, and two numbers that
    /// differ by the node gap are not comparable however they are labelled.
    double nodes_per_wavelength = 0.0;

    /// Whether the room constraint decided the width, or the geometry did.
    /// False means the interface was smoothed no further than the free
    /// surface would have been -- the elements had room to spare.
    bool room_decided = false;

    /// Whether the interface is followable everywhere at this width.
    bool honoured = false;

    /// Worst relief across one element after smoothing, and the room it had.
    double worst_relief = 0.0;       ///< [m]
    double worst_room = 0.0;         ///< [m]
    double worst_lat_deg = 0.0;
    double worst_lon_deg = 0.0;

    /// Fraction of the sampled area where the relief still exceeds the room.
    double unfollowable_fraction = 0.0;

    /// What the smoothing took out: the difference against the raw interface.
    double removed_rms = 0.0;        ///< [m]
    double removed_max = 0.0;        ///< [m]
    double removed_max_lat_deg = 0.0;
    double removed_max_lon_deg = 0.0;
};

/// Where to look, and how hard.
struct InterfaceSmoothingOptions {
    /// Restrict the search to a lat/lon box. A regional chunk has no reason to
    /// be smoothed by a step on the far side of the planet, and the whole point
    /// of solving for the width is that one bad cell anywhere sets it.
    double lat_min_deg = -90.0, lat_max_deg = 90.0;
    double lon_min_deg = -180.0, lon_max_deg = 180.0;

    /// Radius the interface sits at [m], for turning a distance into an
    /// angular step. The surface radius is close enough for the Moho -- 0.4 per
    /// cent -- but not for the core-mantle boundary, which is half of it.
    double radius = 6371000.0;

    /// Largest width worth trying [m]. Reaching it means the interface cannot
    /// be followed at this element size, which is an answer and not a failure.
    double max_sigma = 1.0e6;

    /**
     * @brief Node spacing at the interface [m]: widest GLL gap x element
     *        width, the same product the free surface measures.
     *
     * Sets the floor. Below it the interface is being fitted to detail the
     * geometry cannot hold, which is the fault the free surface's filter was
     * rewritten to remove; solving only the room constraint would have left
     * it here. Zero leaves the floor off.
     */
    double node_spacing = 0.0;

    /// Wavelengths per node spacing to keep, matching the surface's
    /// `topography_nodes`. Only used with `node_spacing`.
    double points_per_wavelength = 5.0;
};

/**
 * @brief Smallest Gaussian width that lets the mesh follow the interface.
 *
 * Bisects on sigma. The predicate is that the relief the interface takes across
 * one element of width @a element_width is smaller than the room reported at
 * that position, everywhere in the search box.
 *
 * @param raw            the interface as the data has it
 * @param room           radial room at a position
 * @param element_width  lateral element size at the interface [m]
 *
 * The report is filled whether or not a width was found: when none was,
 * `honoured` is false, `sigma` is `max_sigma`, and `unfollowable_fraction`
 * says how much of the area is still beyond reach — which is the number a
 * caller needs to decide between smoothing further, meshing differently, and
 * accepting it.
 */
InterfaceSmoothingReport SolveInterfaceSmoothing(
    const InterfaceSampler& raw, const ThicknessSampler& room,
    double element_width, const InterfaceSmoothingOptions& options = {});

}  // namespace mesher::sphere

#endif  // SEM_MESH_INTERFACE_SMOOTHING_HPP
