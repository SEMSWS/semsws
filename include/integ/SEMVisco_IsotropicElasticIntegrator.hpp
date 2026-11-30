// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMVisco_IsotropicElasticIntegrator.hpp
 * @brief Viscoelastic (isotropic elastic with attenuation) stiffness integrator for SEM
 *
 * Isotropic elastic with Generalized Zener (SLS) attenuation.
 */

#ifndef SEM_VISCO_ISOTROPIC_ELASTIC_INTEGRATOR_HPP
#define SEM_VISCO_ISOTROPIC_ELASTIC_INTEGRATOR_HPP

#include <mfem.hpp>
#include "integ/attenuation/SEMAttenuatingIntegrator.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

namespace SEM {


using namespace mfem;

/**
 * @class SEMVisco_IsotropicElasticIntegrator
 * @brief Viscoelastic stiffness integrator (Generalized Zener attenuation)
 */
template <int Dim>
class SEMVisco_IsotropicElasticIntegrator
    : public SEMAttenuatingIntegrator<Dim, ViscoelasticMemory> {
public:
    /**
     * @param kappa Bulk modulus per GLL point, already unrelaxed
     * @param mu Shear modulus per GLL point, already unrelaxed
     * @param scale Multiplies both (the stiffness unit of a scaled run)
     *
     * The unrelaxed modulus correction is applied once by the material class, in
     * `ApplyAttenuationCorrection`, before the operator is built -- so a caller
     * building one of these outside `StiffnessIntegratorFactory` has to hand
     * over corrected moduli. Handing over the user-facing relaxed ones runs the
     * kernel at the wrong phase velocity: 6.3 per cent at Q = 20.
     */
    SEMVisco_IsotropicElasticIntegrator(const Vector& kappa, const Vector& mu,
                                        real_t scale = 1)
        : material_params_(InterleavedPair(kappa, mu, scale)) {}

    /// Dispatch to the order's kernel: the number of GLL points is a template
    /// parameter there, for vectorization.
    void AddMultPA(const Vector &x, Vector &y) const override {
        SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Visco_Opt, x, y);
    }

    /// (0 = kappa | 1 = mu, ix, iy[, iz], e)
    auto ViewMaterialParams() const {
        return CompPointView<Dim>(material_params_.Read(), 2, this->ngll_, this->ne_);
    }

    // Kernels in integ/kernels/ (public for CUDA extended lambda)
    template<int NGLL>
    void AddMultPA_Visco_Opt(const Vector &x, Vector &y) const;

protected:
    Vector material_params_;
};

SEM_DECLARE_KERNELS(SEMVisco_IsotropicElasticIntegrator, AddMultPA_Visco_Opt)

using SEMVisco_IsotropicElasticIntegrator2D = SEMVisco_IsotropicElasticIntegrator<2>;
using SEMVisco_IsotropicElasticIntegrator3D = SEMVisco_IsotropicElasticIntegrator<3>;

}  // namespace SEM

#endif  // SEM_VISCO_ISOTROPIC_ELASTIC_INTEGRATOR_HPP
