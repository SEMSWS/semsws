// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialSurface.hpp
 * @brief A surface given as a radius over the sphere
 *
 * Everything the mesher fits to and the solver loads against — topography, the
 * Moho, the seafloor — is single-valued in radius, so this is the whole
 * interface.
 *
 * It lives in the geodesy layer rather than with the mesher because the
 * operator layer needs it too, to find the depth of water over a point, and
 * that layer does not depend on the mesher. Nothing here touches a mesh.
 */

#ifndef SEM_GEO_RADIAL_SURFACE_HPP
#define SEM_GEO_RADIAL_SURFACE_HPP

#include "geo/GeoCoords.hpp"

namespace SEM {

using Geo::Latitude;

class RadialSurface {
public:
    virtual ~RadialSurface() = default;

    /**
     * @brief Radius of the surface [m] in the given direction.
     *
     * The latitude carries its own frame, so an implementation that wraps a
     * dataset drawn on a map has to write `.Geographic()` and one that works in
     * the mesh's own frame has to write `.Geocentric()`. Neither can be reached
     * by accident, which is the point: this was a sentence in a comment, and
     * three implementations in a row read it in the wrong frame.
     */
    virtual double RadiusAt(Latitude lat, double lon_deg) const = 0;

    /// The spherical shell this surface replaces; nodes there get moved.
    virtual double NominalRadius() const = 0;

    virtual const char* Name() const = 0;
};

}  // namespace SEM

#endif  // SEM_GEO_RADIAL_SURFACE_HPP
