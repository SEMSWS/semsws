// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CartesianModelCoefficient.hpp
 * @brief One field of a Cartesian gridded model, as an mfem::Coefficient
 *
 * The counterpart of GeographicModelCoefficient for a model written on the
 * mesh's own coordinates. Same table underneath, same interpolator; what
 * differs is the frame -- there is none to convert into -- and what happens at
 * a point the model does not cover.
 *
 * ---- Outside the model ----------------------------------------------------
 *
 * A geographic model refuses. This one continues its edge and warns once, and
 * the difference is deliberate: a mesh node landing a rounding error outside
 * the box it was cut to match is the ordinary case here rather than a
 * modelling error, and the values either side of that decision are identical
 * because the table clamps too. Refusing would turn every such run into a
 * failed one for no change in what it computes. The reader this replaced
 * clamped as well, so nothing about a Cartesian model moved.
 *
 * The warning is once per object, and every field of one material reads
 * through one object, so a run hears it once rather than once per field.
 */

#ifndef SEM_CARTESIAN_MODEL_COEFFICIENT_HPP
#define SEM_CARTESIAN_MODEL_COEFFICIENT_HPP

#include "geo/CartesianGrid.hpp"
#include "material/ModelSampler.hpp"

#include <mfem.hpp>

#include <memory>
#include <string>
#include <vector>

namespace SEM {

using mfem::Coefficient;
using mfem::ElementTransformation;
using mfem::IntegrationPoint;
using mfem::real_t;

/**
 * @class CartesianModelCoefficient
 * @brief A Cartesian model evaluated on the mesh: one column as a
 *        Coefficient, or the five a material reads as a sampler.
 */
class CartesianModelCoefficient : public Coefficient, public ModelSampler {
public:
    /**
     * @param grid    the model; every field of a material shares one, because
     *                a file large enough to be worth interpolating is large
     *                enough that reading it five times is worth avoiding
     * @param fields  the columns read: Eval reports the first, and Sample
     *                every one of vp, vs, rho, qkappa and qmu the file has
     *
     * @throws std::invalid_argument if the file has no column of one of those
     *         names. The requirement is the band's -- the elastic side needs
     *         `vs` and the acoustic side does not -- so it is stated by the
     *         caller, and refused here where the file is.
     */
    CartesianModelCoefficient(std::shared_ptr<const Geo::CartesianGrid> grid,
                              const std::vector<std::string>& fields);

    CartesianModelCoefficient(std::shared_ptr<const Geo::CartesianGrid> grid,
                              const std::string& field)
        : CartesianModelCoefficient(std::move(grid),
                                    std::vector<std::string>{field}) {}

    /// The model at a quadrature point, its edge continued where the mesh
    /// leaves it.
    real_t Eval(ElementTransformation& T, const IntegrationPoint& ip) override;

    /// vp, vs, rho, qkappa and qmu at a quadrature point, from one lookup.
    ModelValues Sample(ElementTransformation& T,
                       const IntegrationPoint& ip) override;

private:
    /// Every column at the point, warning once if it is outside the grid.
    void Lookup(ElementTransformation& T, const IntegrationPoint& ip,
                double* value);

    std::shared_ptr<const Geo::CartesianGrid> grid_;
    std::string name_;
    int field_;
    int dim_;
    /// Column of vp, vs, rho, qkappa and qmu, or -1 where there is none.
    int columns_[5];

    bool warned_outside_ = false;
};

}  // namespace SEM

#endif  // SEM_CARTESIAN_MODEL_COEFFICIENT_HPP
