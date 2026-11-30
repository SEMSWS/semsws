// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoTransform.cpp
 * @brief Geographic to Cartesian, with the ellipticity the mesh was built with
 */

#include "geo/GeoTransform.hpp"

#include "geo/LayeredModel.hpp"

#include <cmath>

namespace SEM {
namespace Geo {

GeoTransform::GeoTransform(const std::string& model_name, bool ellipticity) {
    // A file too: a mesh cut from one records its path, and a station goes on
    // the surface of the model its mesh was cut from.
    model_ = MakeRadialModelOrFile(model_name);
    if (ellipticity) {
        ellipticity_.reset(new EllipticityModel(*model_));
    }
}

double GeoTransform::Colatitude(double lat_deg, bool geocentric_latitude) const {
    const double lat = geocentric_latitude
                           ? lat_deg
                           : GeographicToGeocentricLatitude(lat_deg);
    return (90.0 - lat) * kDegToRad;
}

Point3 GeoTransform::ToCartesian(double lat_deg, double lon_deg,
                                 double depth_m,
                                 bool geocentric_latitude) const {
    Spherical s;
    s.r = model_->SurfaceRadius() - depth_m;
    s.theta = Colatitude(lat_deg, geocentric_latitude);
    s.phi = lon_deg * kDegToRad;

    const Point3 on_sphere = SphericalToCartesian(s);
    // The same stretch the mesher applied, so the point lands in the element
    // the user meant rather than one shell off.
    return ellipticity_ ? ellipticity_->Apply(on_sphere) : on_sphere;
}

void GeoTransform::ToGeographic(const Point3& p, double& lat_deg,
                                double& lon_deg, double& depth_m) const {
    const Point3 on_sphere = ellipticity_ ? ellipticity_->Remove(p) : p;
    const Spherical s = CartesianToSpherical(on_sphere);

    lat_deg = GeocentricToGeographicLatitude(90.0 - s.theta * kRadToDeg);
    lon_deg = NormalizeLongitude(s.phi * kRadToDeg);
    depth_m = model_->SurfaceRadius() - s.r;
}

SymTensor3 GeoTransform::MomentTensorToCartesian(
    const MomentTensorRTP& m, double lat_deg, double lon_deg,
    bool geocentric_latitude) const {
    return Geo::MomentTensorToCartesian(
        m, Colatitude(lat_deg, geocentric_latitude), lon_deg * kDegToRad);
}

LocalFrame GeoTransform::FrameAtGeographic(double lat_deg, double lon_deg,
                                           bool geocentric_latitude) const {
    return FrameAt(Colatitude(lat_deg, geocentric_latitude),
                   lon_deg * kDegToRad);
}

}  // namespace Geo
}  // namespace SEM
