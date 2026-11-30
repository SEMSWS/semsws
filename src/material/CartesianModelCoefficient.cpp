// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CartesianModelCoefficient.cpp
 * @brief One field of a Cartesian gridded model, evaluated on the mesh
 */

#include "material/CartesianModelCoefficient.hpp"

#include <stdexcept>

namespace SEM {

CartesianModelCoefficient::CartesianModelCoefficient(
    std::shared_ptr<const Geo::CartesianGrid> grid,
    const std::vector<std::string>& fields)
    : grid_(std::move(grid)) {
    if (!grid_) {
        throw std::invalid_argument(
            "CartesianModelCoefficient: no model to read `" + fields.front() +
            "` from");
    }
    for (const std::string& field : fields) {
        if (grid_->FieldIndex(field) < 0) {
            throw std::invalid_argument(grid_->Path() + ": no `" + field +
                                        "` column, which this material needs");
        }
        name_ += (name_.empty() ? "" : ", ") + field;
    }
    field_ = grid_->FieldIndex(fields.front());
    const char* names[5] = {"vp", "vs", "rho", "qkappa", "qmu"};
    for (int f = 0; f < 5; f++) { columns_[f] = grid_->FieldIndex(names[f]); }
    dim_ = grid_->Dimension();
}

void CartesianModelCoefficient::Lookup(ElementTransformation& T,
                                       const IntegrationPoint& ip,
                                       double* value) {
    mfem::Vector place(dim_);
    T.Transform(ip, place);

    // The table is double-based and the mesh is real_t; the conversion happens
    // here, at the one boundary between them, rather than anywhere inside
    // either side.
    double xyz[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < dim_; d++) {
        xyz[d] = static_cast<double>(place(d));
    }

    const Geo::ColumnTableMiss miss = grid_->ValueAt(xyz, value);

    if (miss.axis >= 0 && !warned_outside_) {
        warned_outside_ = true;
        MFEM_WARNING("Point outside material grid - clamping to boundary. "
                     << "Field: " << name_ << ", "
                     << "Axis: " << grid_->AxisName(miss.axis) << " = "
                     << miss.coordinate << (miss.above ? " above " : " below ")
                     << miss.edge << ", Grid: " << grid_->Extent() << ", File: "
                     << grid_->Path());
    }
}

real_t CartesianModelCoefficient::Eval(ElementTransformation& T,
                                       const IntegrationPoint& ip) {
    double value[Geo::kCartesianFields];
    Lookup(T, ip, value);
    return static_cast<real_t>(value[field_]);
}

ModelValues CartesianModelCoefficient::Sample(ElementTransformation& T,
                                              const IntegrationPoint& ip) {
    double value[Geo::kCartesianFields];
    Lookup(T, ip, value);
    real_t out[5];
    for (int f = 0; f < 5; f++) {
        out[f] = columns_[f] >= 0 ? static_cast<real_t>(value[columns_[f]])
                                  : real_t(0);
    }
    return {out[0], out[1], out[2], out[3], out[4]};
}

}  // namespace SEM
