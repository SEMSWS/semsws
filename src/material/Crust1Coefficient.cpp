// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Coefficient.cpp
 * @brief Placing CRUST1.0 on a mesh built on shells
 */

#include "material/Crust1Coefficient.hpp"

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace SEM {

using namespace mfem;

namespace {

/**
 * @brief Refuse a crustal model on a band that is not crust.
 *
 * CRUST1.0 stops at the Moho, so a band below it has nothing to take from the
 * model: with the stretch on, the band is mapped onto the real crust wherever
 * it happens to sit, and a piece of the lower mantle comes back filled with
 * sediment. Nothing downstream can tell that from a crustal band, so it is
 * caught here, from the mesher's own record of what the band is.
 *
 * Silent when the mesh carries no record -- there is then nothing to check
 * against, and refusing on that would refuse every mesh built elsewhere.
 */
void VerifyBandIsCrustal(const RadialModelBundle& bundle,
                         const Geo::Crust1Settings& settings, int attribute) {
    const int layer = RecordedLayer(bundle.layer_of_attribute, attribute);
    if (layer < 0) { return; }

    const double moho = settings.moho_radius > 0.0
                            ? settings.moho_radius
                            : bundle.model->MohoRadius();
    const Geo::RadialLayer& band = bundle.model->Layers()[layer];
    if (band.r_top > moho) { return; }

    std::ostringstream oss;
    oss << "material: attribute " << attribute << " is the model's '"
        << band.name << "' band, which reaches " << band.r_top / 1000.0
        << " km and so lies at or below the Moho at " << moho / 1000.0
        << " km. CRUST1.0 has nothing there; give this band mode 'radial_1d' "
           "and keep 'crust1' for the bands above the Moho";
    throw std::invalid_argument(oss.str());
}

}  // namespace

bool IsCrustal(const Geo::RadialModel1D& model, int layer, double radius,
               double moho_radius) {
    // No record, or none for this attribute: the radius is the only thing
    // there is to ask. A mesh built elsewhere is legitimate and this is what
    // it costs -- the row of points on the Moho face is decided one at a time.
    if (layer < 0 || layer >= static_cast<int>(model.Layers().size())) {
        return radius >= moho_radius;
    }
    // A layer of the model lies wholly above the Moho or wholly below it --
    // the Moho is one of the boundaries between them -- so its top says which,
    // and every point of every element of that band gets the same answer.
    // This is the same test VerifyBandIsCrustal makes when it refuses a
    // crustal model on a mantle band.
    return model.Layers()[layer].r_top > moho_radius;
}

Geo::Crust1Sample Crust1AtRadius(const Geo::Crust1Model& crust, double lat,
                                 double lon, double radius,
                                 double model_surface, double moho_radius,
                                 double surface_radius, bool stretch) {
    double elevation = radius - model_surface;
    if (stretch) {
        // Where in the mesh's crust this point sits, then the same fraction of
        // the way down the real one. Anchoring on the solid surface rather
        // than on sea level is what keeps the seafloor at the top of the
        // column under the oceans, where sea level is inside the water.
        const double fraction =
            (radius - moho_radius) / (surface_radius - moho_radius);
        const double moho = crust.MohoElevation(lat, lon);
        const double top = crust.SolidSurfaceElevation(lat, lon);
        elevation = moho + std::min(1.0, std::max(0.0, fraction)) *
                               (top - moho);
    }
    return crust.At(lat, lon, elevation);
}

Crust1Coefficient::Crust1Coefficient(
    std::shared_ptr<const Geo::Crust1Model> crust,
    std::shared_ptr<const Geo::RadialModel1D> fallback, RadialField field,
    Crust1Options options)
    : crust_(std::move(crust)),
      fallback_(std::move(fallback)),
      field_(field),
      options_(std::move(options)) {
    if (!crust_) {
        throw std::invalid_argument("Crust1Coefficient: no crustal model");
    }
    if (!fallback_) {
        throw std::invalid_argument(
            "Crust1Coefficient: a 1D model is required for below the Moho and "
            "for the attenuation, which CRUST1.0 does not carry");
    }

    surface_radius_ = options_.mesh_surface_radius > 0.0
                          ? options_.mesh_surface_radius
                          : fallback_->SurfaceRadius();
    moho_radius_ = options_.mesh_moho_radius > 0.0
                       ? options_.mesh_moho_radius
                       : fallback_->MohoRadius();

    if (!(moho_radius_ < surface_radius_)) {
        std::ostringstream oss;
        oss << "Crust1Coefficient: the Moho radius " << moho_radius_
            << " m is not below the surface radius " << surface_radius_
            << " m, so there is no crust to fill";
        throw std::invalid_argument(oss.str());
    }
}

ModelValues Crust1Coefficient::Fallback(double radius, int attribute) const {
    // The mesher's record, when there is one, exactly as a radial_1d band
    // reads it. Below the Moho of a crustal band that is the mantle lid.
    const int layer = RecordedLayer(options_.layer_of_attribute, attribute);
    const Geo::RadialProperties p = layer >= 0
                                        ? fallback_->AtLayer(radius, layer)
                                        : fallback_->At(radius);
    ModelValues v;
    v.vp = static_cast<real_t>(p.vp);
    v.vs = static_cast<real_t>(p.vs);
    v.rho = static_cast<real_t>(p.rho);
    v.qkappa = static_cast<real_t>(p.qkappa);
    v.qmu = static_cast<real_t>(p.qmu);
    return v;
}

bool Crust1Coefficient::IsCrustalBand(int attribute, double radius) const {
    return IsCrustal(*fallback_,
                     RecordedLayer(options_.layer_of_attribute, attribute),
                     radius, moho_radius_);
}

real_t Crust1Coefficient::Eval(ElementTransformation& T,
                               const IntegrationPoint& ip) {
    return Sample(T, ip)[field_];
}

ModelValues Crust1Coefficient::Sample(ElementTransformation& T,
                                      const IntegrationPoint& ip) {
    Vector xyz(3);
    T.Transform(ip, xyz);

    Geo::Point3 p{xyz(0), xyz(1), xyz(2)};
    if (options_.ellipticity) { p = options_.ellipticity->Remove(p); }
    const double radius = Geo::Norm(p);

    // Attenuation is not in CRUST1.0, and below the Moho neither is anything
    // else. Which side of the Moho this is, is a question about the element:
    // see Crust1Options::layer_of_attribute.
    ModelValues v = Fallback(radius, T.Attribute);
    if (!IsCrustalBand(T.Attribute, radius)) { return v; }

    // CRUST1.0 is indexed by *geographic* latitude, as every dataset drawn on
    // a map is, and a point in the mesh gives a geocentric one. Passing it
    // straight through read the crust from up to 21.4 km away -- 0.1924 degrees
    // at latitude 45, always displaced towards the equator -- which is a whole
    // cell of a one-degree model and the width of a continental margin.
    const Geo::Spherical s = Geo::CartesianToSpherical(p);
    const double lat = Geo::GeocentricToGeographicLatitude(
        90.0 - s.theta * Geo::kRadToDeg);
    const double lon = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);

    const Geo::Crust1Sample sample = Crust1AtRadius(
        *crust_, lat, lon, radius, fallback_->SurfaceRadius(), moho_radius_,
        surface_radius_, options_.stretch);
    if (sample.found) {
        v.vp = static_cast<real_t>(sample.vp);
        v.vs = static_cast<real_t>(sample.vs);
        v.rho = static_cast<real_t>(sample.rho);
    }
    return v;
}

namespace {

/// CRUST1.0's velocities and density over the 1D model's Q, which is read as
/// a radial_1d band reads it rather than as the crust's own fallback does.
class CrustOverRadial : public ModelSampler {
public:
    CrustOverRadial(std::unique_ptr<Crust1Coefficient> crust,
                    std::unique_ptr<RadialModelCoefficient> radial)
        : crust_(std::move(crust)), radial_(std::move(radial)) {}

    ModelValues Sample(ElementTransformation& T,
                       const IntegrationPoint& ip) override {
        ModelValues v = radial_->Sample(T, ip);
        const ModelValues c = crust_->Sample(T, ip);
        v.vp = c.vp;
        v.vs = c.vs;
        v.rho = c.rho;
        return v;
    }

private:
    std::unique_ptr<Crust1Coefficient> crust_;
    std::unique_ptr<RadialModelCoefficient> radial_;
};

}  // namespace

std::unique_ptr<ModelSampler> MakeEarthSampler(
    const RadialModelBundle& bundle,
    const std::shared_ptr<const Geo::Crust1Model>& crust,
    const Geo::Crust1Settings& settings, int attribute) {
    auto radial = std::make_unique<RadialModelCoefficient>(
        bundle.model, bundle.ellipticity, RadialField::Vp,
        bundle.layer_of_attribute);
    if (!settings.Enabled() || !crust) { return radial; }
    Crust1Options options;
    options.stretch = settings.stretch;
    options.mesh_moho_radius = settings.moho_radius;
    options.mesh_surface_radius = settings.surface_radius;
    options.ellipticity = bundle.ellipticity;
    options.layer_of_attribute = bundle.layer_of_attribute;
    VerifyBandIsCrustal(bundle, settings, attribute);
    return std::make_unique<CrustOverRadial>(
        std::make_unique<Crust1Coefficient>(crust, bundle.model,
                                            RadialField::Vp, options),
        std::move(radial));
}

}  // namespace SEM
