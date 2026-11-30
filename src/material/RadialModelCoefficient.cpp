// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialModelCoefficient.cpp
 * @brief Evaluating a 1D reference model where the solver asks
 */

#include "material/RadialModelCoefficient.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace SEM {

using namespace mfem;

double RadialModelCoefficient::SphericalRadius(ElementTransformation& T,
                                               const IntegrationPoint& ip) const {
    Vector p(3);
    T.Transform(ip, p);

    // The model is a function of the radius the mesh's shells were built at,
    // not of the physical radius. On a spheroidal mesh the two differ by up to
    // 14 km, which next to a discontinuity is the difference between crust and
    // mantle.
    Geo::Point3 point{p(0), p(1), p(2)};
    if (ellipticity_) { point = ellipticity_->Remove(point); }
    return Geo::Norm(point);
}

int RadialModelCoefficient::LayerOfElement(ElementTransformation& T) {
    // The mesher's own answer, when the mesh came with one. It had the
    // layering in front of it; nothing here does, and a radius is a guess that
    // changes with the element.
    const int recorded = RecordedLayer(layer_of_attribute_, T.Attribute);
    if (recorded >= 0) { return recorded; }

    if (T.mesh == cached_mesh_ && T.ElementNo == cached_element_) {
        return cached_layer_;
    }

    // Save and restore the integration point: the caller has one set, and
    // callers of Eval are entitled to assume it survives.
    const IntegrationPoint* saved = &T.GetIntPoint();
    const IntegrationPoint& centre =
        Geometries.GetCenter(T.GetGeometryType());
    T.SetIntPoint(&centre);
    const double r_centre = SphericalRadius(T, centre);
    T.SetIntPoint(saved);

    cached_mesh_ = T.mesh;
    cached_element_ = T.ElementNo;
    cached_layer_ = model_->LayerIndex(r_centre);
    return cached_layer_;
}

real_t RadialModelCoefficient::Eval(ElementTransformation& T,
                                    const IntegrationPoint& ip) {
    return Sample(T, ip)[field_];
}

ModelValues RadialModelCoefficient::Sample(ElementTransformation& T,
                                           const IntegrationPoint& ip) {
    const int layer = LayerOfElement(T);
    const double r = SphericalRadius(T, ip);

    const Geo::RadialProperties props = model_->AtLayer(r, layer);
    ModelValues v;
    v.vp = static_cast<real_t>(props.vp);
    v.vs = static_cast<real_t>(props.vs);
    v.rho = static_cast<real_t>(props.rho);
    v.qkappa = static_cast<real_t>(props.qkappa);
    v.qmu = static_cast<real_t>(props.qmu);
    return v;
}

RadialModelBundle RadialModelBundle::Make(const std::string& model_name,
                                          bool ellipticity,
                                          const std::vector<std::string>& layers) {
    RadialModelBundle bundle;

    std::unique_ptr<Geo::RadialModel1D> model =
        Geo::MakeRadialModel(model_name);
    if (!model) {
        std::ostringstream oss;
        oss << "material: unknown 1D model '" << model_name
            << "' (supported: prem, prem_one_crust)";
        throw std::invalid_argument(oss.str());
    }

    if (!layers.empty()) {
        // The mesh recorded names; this model has to have them. A mesh cut
        // from one model and filled from another is the case this catches,
        // and it is worth catching here rather than at every quadrature
        // point: the name either resolves now or the run does not start.
        const std::vector<Geo::RadialLayer>& table = model->Layers();
        std::vector<int> resolved(layers.size(), -1);
        for (std::size_t i = 0; i < layers.size(); i++) {
            if (layers[i].empty()) { continue; }   // an attribute with no band
            for (std::size_t j = 0; j < table.size(); j++) {
                if (table[j].name == layers[i]) {
                    resolved[i] = static_cast<int>(j);
                    break;
                }
            }
            if (resolved[i] < 0) {
                std::ostringstream oss;
                oss << "material: the mesh records attribute " << i + 1
                    << " as layer '" << layers[i] << "', which the model '"
                    << model_name << "' does not have. Its layers are:";
                for (const Geo::RadialLayer& layer : table) {
                    oss << " " << layer.name;
                }
                oss << ". Fill the mesh from the model it was cut from, or "
                       "rebuild it from this one.";
                throw std::invalid_argument(oss.str());
            }
        }
        bundle.layer_of_attribute =
            std::make_shared<const std::vector<int>>(std::move(resolved));
    }

    if (ellipticity) {
        // Integrated from this model's own density, so a non-Earth model would
        // carry its own flattening rather than the Earth's.
        bundle.ellipticity =
            std::make_shared<Geo::EllipticityModel>(*model);
    }
    bundle.model = std::move(model);
    return bundle;
}

}  // namespace SEM
