// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoTransform.hpp
 * @brief The boundary between how users describe the Earth and how the solver does
 *
 * Everything downstream of this works in metres of Cartesian x/y/z and knows
 * nothing about the planet. Everything a user writes — a station's latitude
 * and longitude, an earthquake's depth, a moment tensor in the r/theta/phi
 * convention every catalogue publishes — is translated here, once, and the
 * rest of the pipeline is unchanged.
 *
 * Two things have to agree with the mesh, and both are silent when they do not:
 *
 * - **Ellipticity.** If the mesh was stretched onto the reference spheroid, a
 *   station placed on the sphere is wrong by up to 14 km at the poles. That is
 *   more than the thickness of a crustal element, so the station lands in the
 *   wrong layer.
 * - **Latitude convention.** Catalogues report geographic latitude; the mesh is
 *   built in geocentric. Confusing them is a 0.19 degree error, about 21 km on
 *   the ground.
 *
 * Neither can be detected from a mesh file, so both are stated explicitly.
 */

#ifndef SEM_GEO_TRANSFORM_HPP
#define SEM_GEO_TRANSFORM_HPP

#include "geo/EllipticityModel.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/RadialModel1D.hpp"

#include <memory>
#include <string>

namespace SEM {
namespace Geo {

class GeoTransform {
public:
    /**
     * @param model_name   1D model whose density sets the ellipticity profile,
     *                     and whose surface radius depths are measured from
     * @param ellipticity  whether the mesh was stretched onto the spheroid;
     *                     must match how it was built
     *
     * @throws std::invalid_argument for an unknown model name
     */
    GeoTransform(const std::string& model_name, bool ellipticity);

    /**
     * @brief Place a point given its geographic latitude, longitude and depth.
     *
     * Depth is below the reference surface, positive downward. The latitude is
     * geographic unless @a geocentric_latitude says otherwise.
     */
    Point3 ToCartesian(double lat_deg, double lon_deg, double depth_m,
                       bool geocentric_latitude = false) const;

    /// Inverse of ToCartesian; the latitude returned is geographic.
    void ToGeographic(const Point3& p, double& lat_deg, double& lon_deg,
                      double& depth_m) const;

    /**
     * @brief Rotate a moment tensor from the catalogue convention to Cartesian.
     *
     * Global CMT publishes Mrr, Mtt, Mpp, Mrt, Mrp, Mtp with r up, theta south
     * and phi east. The rotation needs the *geocentric* colatitude, which this
     * derives from the geographic latitude it is given.
     */
    SymTensor3 MomentTensorToCartesian(const MomentTensorRTP& m,
                                       double lat_deg, double lon_deg,
                                       bool geocentric_latitude = false) const;

    /// The local up/north/east triad, for rotating recorded vectors.
    LocalFrame FrameAtGeographic(double lat_deg, double lon_deg,
                                 bool geocentric_latitude = false) const;

    double SurfaceRadius() const { return model_->SurfaceRadius(); }

    /// The model itself, for callers that need more than a coordinate change —
    /// the ocean load asks it for sea level and for the density of water.
    const RadialModel1D& Model() const { return *model_; }

    /// The spheroid, or null on a spherical mesh. A shell is a sphere in the
    /// coordinates the mesh was built in, so anything measuring a radius
    /// against one needs this to undo the stretch first.
    const EllipticityModel* Spheroid() const { return ellipticity_.get(); }
    bool HasEllipticity() const { return ellipticity_ != nullptr; }
    const char* ModelName() const { return model_->Name(); }

private:
    /// Geocentric colatitude [rad] from whichever latitude convention is in use.
    double Colatitude(double lat_deg, bool geocentric_latitude) const;

    std::unique_ptr<RadialModel1D> model_;
    std::unique_ptr<EllipticityModel> ellipticity_;
};

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_TRANSFORM_HPP
