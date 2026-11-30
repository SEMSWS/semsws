// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticKernels2D.cpp
 * @brief 2D isotropic elastic stiffness: the law on SEMVectorKernel2D.
 */

#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include <mfem.hpp>

namespace SEM {

/// sigma = lambda tr(eps) I + 2 mu eps.
struct IsotropicElasticLaw2D {
    mfem::DeviceTensor<4, const real_t> params;  // (0=lambda | 1=mu, ix, iy, e)

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int e, const VectorGradient2D& g,
                                 Stress2D& s) const
    {
        const real_t dux_dx = g.dux_dx();
        const real_t duy_dy = g.duy_dy();
        const real_t duy_dx = g.duy_dx();
        const real_t dux_dy = g.dux_dy();

        const real_t lambda = params(0, ix, iy, e);
        const real_t mu = params(1, ix, iy, e);
        const real_t two_mu = mu + mu;

        const real_t trace = dux_dx + duy_dy;
        s.xx = lambda * trace + two_mu * dux_dx;
        s.yy = lambda * trace + two_mu * duy_dy;
        s.xy = mu * (dux_dy + duy_dx);
    }
};

template<>
template<int NGLL>
void SEMIsotropicElasticIntegrator<2>::AddMultPA_Opt(const Vector &u, Vector &f) const
{
    SEMVectorKernel2D<NGLL>(*geom_, *dofs_, ne_, u, f, IsotropicElasticLaw2D{ViewMaterialParams()});
}

#define INSTANTIATE_ELASTIC_2D(NGLL) \
    template void SEMIsotropicElasticIntegrator<2>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ELASTIC_2D)

#undef INSTANTIATE_ELASTIC_2D

}  // namespace SEM
