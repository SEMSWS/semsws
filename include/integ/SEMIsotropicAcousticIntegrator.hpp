// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMIsotropicAcousticIntegrator.hpp
 * @brief Isotropic acoustic stiffness integrator for SEM
 *
 * Flux computation: q = (1/rho) * grad(p)
 */

#ifndef SEM_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP
#define SEM_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP

#include <mfem.hpp>
#include <utility>
#include "integ/core/SEMIntegratorBase.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

namespace SEM {


using namespace mfem;

/**
 * @class SEMIsotropicAcousticIntegrator
 * @brief Isotropic acoustic stiffness integrator
 */
template <int Dim>
class SEMIsotropicAcousticIntegrator : public SEMIntegratorBase<Dim> {
public:
    /// @param inv_rho Inverse density (1/rho) per GLL point
    explicit SEMIsotropicAcousticIntegrator(Vector inv_rho) : inv_rho_(std::move(inv_rho)) {}

    /// The kernel reads 1/rho only through the flux metric, so the metric
    /// is built here, once the geometry exists, and 1/rho is let go.
    void AssemblePA(const FiniteElementSpace &fes) override {
        SEMIntegratorBase<Dim>::AssemblePA(fes);
        if (metric_.Size() == 0) {
            AcousticFluxMetric(*this->geom_, inv_rho_, metric_);
            inv_rho_.Destroy();
        }
    }

    /// Dispatch to the order's kernel: the number of GLL points is a template
    /// parameter there, for vectorization.
    void AddMultPA(const Vector &x, Vector &y) const override {
        SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Opt, x, y);
    }

    // Kernels in integ/kernels/ (public for CUDA extended lambda)
    template<int NGLL>
    void AddMultPA_Opt(const Vector &x, Vector &y) const;

protected:
    Vector inv_rho_;   ///< 1/rho per GLL point, until AssemblePA builds the metric
    Vector metric_;    ///< detJ (1/rho) invJ invJ^T per GLL point (AcousticFluxMetric)
};

SEM_DECLARE_KERNELS(SEMIsotropicAcousticIntegrator, AddMultPA_Opt)

using SEMIsotropicAcousticIntegrator2D = SEMIsotropicAcousticIntegrator<2>;
using SEMIsotropicAcousticIntegrator3D = SEMIsotropicAcousticIntegrator<3>;

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP
