// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Visco_IsotropicElasticKernels2D.cpp
 * @brief 2D viscoelastic stiffness: the law on SEMVectorKernel2D.
 *
 * The stress uses the UNRELAXED moduli, and the memory variables (M1-M3)
 * are subtracted from it and advanced at each GLL point in the same pass.
 */

#include "integ/SEMVisco_IsotropicElasticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/kernels/ElasticRelaxationKernel.hpp"
#include <mfem.hpp>

namespace SEM {

/// sigma = kappa ekk I + 2 mu d - memory, with ekk = tr(eps), d = dev(eps).
template <class Relaxation>
struct ViscoIsotropicElasticLaw2D {
    mfem::DeviceTensor<4, const real_t> params;  // (0=kappa | 1=mu, ix, iy, e)
    Relaxation relax;

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int e, const VectorGradient2D& g,
                                 Stress2D& s) const
    {
        const real_t dux_x = g.dux_dx();
        const real_t duy_y = g.duy_dy();
        const real_t duy_x = g.duy_dx();
        const real_t dux_y = g.dux_dy();

        const real_t kappa = params(0, ix, iy, e);
        const real_t mu_val = params(1, ix, iy, e);

        const real_t ekk = dux_x + duy_y;
        const real_t d11 = dux_x - ekk / 2.0_r;
        const real_t d12 = 0.5_r * (dux_y + duy_x);

        s.xx = kappa * ekk + 2.0_r * mu_val * d11;
        s.yy = kappa * ekk - 2.0_r * mu_val * d11;
        s.xy = 2.0_r * mu_val * d12;

        relax.Apply(ix, iy, e, kappa, mu_val, ekk, d11, d12, s);
    }
};

template<>
template<int NGLL>
void SEMVisco_IsotropicElasticIntegrator<2>::AddMultPA_Visco_Opt(const Vector &u, Vector &f) const
{
    const auto params = ViewMaterialParams();
    WithElasticRelaxation<ElasticRelaxation2D>(attenuation_.GetMemory(), [&](const auto& relax) {
        SEMVectorKernel2D<NGLL>(*geom_, *dofs_, ne_, u, f,
                               ViscoIsotropicElasticLaw2D<std::decay_t<decltype(relax)>>{params, relax});
    });
}

#define INSTANTIATE_VISCO_2D(NGLL) \
    template void SEMVisco_IsotropicElasticIntegrator<2>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_VISCO_2D)

#undef INSTANTIATE_VISCO_2D

}  // namespace SEM
