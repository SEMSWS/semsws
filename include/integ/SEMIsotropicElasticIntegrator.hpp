// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMIsotropicElasticIntegrator.hpp
 * @brief Isotropic elastic stiffness integrator for SEM
 *
 * Stress computation: sigma = lambda * tr(eps) * I + 2 * mu * eps
 */

#ifndef SEM_ISOTROPIC_ELASTIC_INTEGRATOR_HPP
#define SEM_ISOTROPIC_ELASTIC_INTEGRATOR_HPP

#include <mfem.hpp>
#include "integ/core/SEMIntegratorBase.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

namespace SEM {


using namespace mfem;

/**
 * @class SEMIsotropicElasticIntegrator
 * @brief Isotropic elastic stiffness integrator
 */
template <int Dim>
class SEMIsotropicElasticIntegrator : public SEMIntegratorBase<Dim> {
public:
    /**
     * @param lambda Lame's first parameter per GLL point
     * @param mu Shear modulus per GLL point
     * @param scale Multiplies both (the stiffness unit of a scaled run)
     */
    SEMIsotropicElasticIntegrator(const Vector& lambda, const Vector& mu, real_t scale = 1)
        : material_params_(InterleavedPair(lambda, mu, scale)) {}

    /// Dispatch to the order's kernel: the number of GLL points is a template
    /// parameter there, for vectorization.
    void AddMultPA(const Vector &x, Vector &y) const override {
        SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Opt, x, y);
    }

    /// (0 = lambda | 1 = mu, ix, iy[, iz], e)
    auto ViewMaterialParams() const {
        return CompPointView<Dim>(material_params_.Read(), 2, this->ngll_, this->ne_);
    }

    // Kernels in integ/kernels/ (public for CUDA extended lambda)
    template<int NGLL>
    void AddMultPA_Opt(const Vector &x, Vector &y) const;

protected:
    Vector material_params_;
};

SEM_DECLARE_KERNELS(SEMIsotropicElasticIntegrator, AddMultPA_Opt)

using SEMIsotropicElasticIntegrator2D = SEMIsotropicElasticIntegrator<2>;
using SEMIsotropicElasticIntegrator3D = SEMIsotropicElasticIntegrator<3>;

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ELASTIC_INTEGRATOR_HPP
