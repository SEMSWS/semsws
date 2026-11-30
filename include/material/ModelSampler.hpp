// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ModelSampler.hpp
 * @brief Every field of a model at a quadrature point, from one evaluation
 *
 * An mfem::Coefficient answers one field. A material built from five of them
 * transformed each point, took the spheroid out of it and searched the model
 * five times over, to read five numbers that one search had already found. A
 * sampler does the geometry and the search once and hands back all five.
 */

#ifndef SEM_MATERIAL_MODEL_SAMPLER_HPP
#define SEM_MATERIAL_MODEL_SAMPLER_HPP

#include <mfem.hpp>

namespace SEM {

/// Which property of a model a coefficient reports.
enum class RadialField { Vp, Vs, Density, Qkappa, Qmu };

/// A model's properties at one point. A field the model does not carry is 0.
struct ModelValues {
    mfem::real_t vp = 0, vs = 0, rho = 0, qkappa = 0, qmu = 0;

    mfem::real_t operator[](RadialField field) const {
        switch (field) {
            case RadialField::Vp: return vp;
            case RadialField::Vs: return vs;
            case RadialField::Density: return rho;
            case RadialField::Qkappa: return qkappa;
            default: return qmu;
        }
    }
};

/// A model evaluated where the solver asks, every field at once.
class ModelSampler {
public:
    virtual ~ModelSampler() = default;

    /// The model at @a ip of the element @a T is set to.
    virtual ModelValues Sample(mfem::ElementTransformation& T,
                               const mfem::IntegrationPoint& ip) = 0;
};

}  // namespace SEM

#endif  // SEM_MATERIAL_MODEL_SAMPLER_HPP
