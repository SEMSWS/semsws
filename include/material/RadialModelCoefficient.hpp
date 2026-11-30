// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialModelCoefficient.hpp
 * @brief Evaluate a 1D reference Earth model at any point of the mesh
 *
 * PREM and its relatives are piecewise polynomials in radius, so the natural
 * way to give them to the solver is to evaluate them where the solver asks —
 * at every quadrature point — rather than to collapse each layer to one number
 * and hand over a table.
 *
 * That collapsing is what a per-attribute table does, and it costs more than it
 * looks. PREM's lower mantle runs from 13.7 to 11.1 km/s in P; a single value
 * for that band is wrong by over a kilometre per second through most of it, and
 * the gradient that refracts rays is gone entirely.
 *
 * The radius has to be the *spherical* one. If the mesh was stretched onto the
 * spheroid, the physical radius of a point differs from the radius its shell was
 * built at by up to 14 km, which near a discontinuity puts the point on the
 * wrong side of it — a crustal element filled with mantle.
 */

#ifndef SEM_MATERIAL_RADIAL_MODEL_COEFFICIENT_HPP
#define SEM_MATERIAL_RADIAL_MODEL_COEFFICIENT_HPP

#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/ModelSampler.hpp"

#include <mfem.hpp>

#include <memory>
#include <vector>
#include <string>

namespace SEM {

using mfem::real_t;

/// The layer the mesher recorded for @a attribute, or -1 when it recorded
/// none. @a record is null when the mesh has no record.
inline int RecordedLayer(const std::shared_ptr<const std::vector<int>>& record,
                         int attribute) {
    if (!record || attribute < 1 ||
        attribute > static_cast<int>(record->size())) {
        return -1;
    }
    return (*record)[attribute - 1];
}

/**
 * @class RadialModelCoefficient
 * @brief One field of a 1D reference model, as an mfem::Coefficient.
 *
 * Cheap to copy the shared model between fields: several coefficients over the
 * same model share it, so PREM's layer table and the ellipticity spline are
 * built once per material rather than once per field.
 */
class RadialModelCoefficient : public mfem::Coefficient, public ModelSampler {
public:
    /**
     * @param model        shared 1D model
     * @param ellipticity  shared ellipticity profile, or null for a spherical
     *                     mesh; must match how the mesh was built
     * @param field        which property to report
     */
    RadialModelCoefficient(std::shared_ptr<const Geo::RadialModel1D> model,
                           std::shared_ptr<const Geo::EllipticityModel> ellipticity,
                           RadialField field,
                           std::shared_ptr<const std::vector<int>>
                               layer_of_attribute = nullptr)
        : model_(std::move(model)),
          ellipticity_(std::move(ellipticity)),
          field_(field),
          layer_of_attribute_(std::move(layer_of_attribute)) {}

    real_t Eval(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override;

    /// Every property of the model at the point; @a field plays no part.
    ModelValues Sample(mfem::ElementTransformation& T,
                       const mfem::IntegrationPoint& ip) override;

private:
    /// Radius of a point on the sphere the mesh's shells were built on.
    double SphericalRadius(mfem::ElementTransformation& T,
                           const mfem::IntegrationPoint& ip) const;

    /**
     * @brief Which layer the element belongs to.
     *
     * From the mesher's own record when there is one: it had the layering in
     * front of it and wrote which layer each attribute is, so there is nothing
     * to work out here.
     *
     * Without a record, from the element's centre radius. The mesher lands
     * element boundaries exactly on the discontinuities, so an element's
     * quadrature points sit on one at every interface — and whether the radius
     * rounds to one side or the other there is arbitrary. Deciding once per
     * element removes the arbitrariness within an element, though not between
     * two elements of one band whose centres fall either side of a layer edge,
     * which is the case the record settles. Cached because the centre costs
     * another ellipticity inversion, a fixed-point iteration and not free.
     */
    int LayerOfElement(mfem::ElementTransformation& T);

    std::shared_ptr<const Geo::RadialModel1D> model_;
    std::shared_ptr<const Geo::EllipticityModel> ellipticity_;
    RadialField field_;

    /// Attribute `i + 1` is layer `(*layer_of_attribute_)[i]`, from the mesh's
    /// plan. Null when the mesh has no record, and shared because every field
    /// of one material reads the same one.
    std::shared_ptr<const std::vector<int>> layer_of_attribute_;

    const mfem::Mesh* cached_mesh_ = nullptr;
    int cached_element_ = -1;
    int cached_layer_ = 0;
};

/// Everything a radial_1d material needs, built once and shared by its fields.
struct RadialModelBundle {
    std::shared_ptr<const Geo::RadialModel1D> model;
    std::shared_ptr<const Geo::EllipticityModel> ellipticity;
    /// Which of the model's layers each attribute is, as the mesher recorded
    /// it. Null when the mesh carries no such record.
    std::shared_ptr<const std::vector<int>> layer_of_attribute;

    /**
     * @param model_name  prem or prem_one_crust
     * @param ellipticity whether the mesh carries the spheroidal stretch
     * @param layers      the mesh's attribute-to-layer record by name, or empty
     * @throws std::invalid_argument for an unknown model name, or for a
     *         recorded layer name this model does not have -- which is a mesh
     *         cut from one model and filled from another
     */
    static RadialModelBundle Make(const std::string& model_name,
                                  bool ellipticity,
                                  const std::vector<std::string>& layers = {});
};

}  // namespace SEM

#endif  // SEM_MATERIAL_RADIAL_MODEL_COEFFICIENT_HPP
