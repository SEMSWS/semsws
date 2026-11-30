// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticKernels3D.cpp
 * @brief 3D isotropic elastic stiffness: the law on SEMVectorKernel3D.
 */

#include "integ/SEMIsotropicElasticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include <mfem.hpp>

namespace SEM {

/// sigma = lambda tr(eps) I + 2 mu eps.
struct IsotropicElasticLaw3D {
    mfem::DeviceTensor<5, const real_t> params;  // (0=lambda | 1=mu, ix, iy, iz, e)

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int iz, int e, const VectorGradient3D& g,
                                 Stress3D& s) const
    {
        const real_t dux_x = g.dux_x();
        const real_t duy_y = g.duy_y();
        const real_t duz_z = g.duz_z();

        const real_t lambda = params(0, ix, iy, iz, e);
        const real_t mu = params(1, ix, iy, iz, e);
        const real_t two_mu = mu + mu;

        s.xx = lambda*(dux_x + duy_y + duz_z) + two_mu * dux_x;
        s.yy = lambda*(dux_x + duy_y + duz_z) + two_mu * duy_y;
        s.zz = lambda*(dux_x + duy_y + duz_z) + two_mu * duz_z;

        s.xy = mu * (g.dux_y() + g.duy_x());
        s.xz = mu * (g.dux_z() + g.duz_x());
        s.yz = mu * (g.duy_z() + g.duz_y());
    }
};

template<>
template<int NGLL>
void SEMIsotropicElasticIntegrator<3>::AddMultPA_Opt(const Vector &u, Vector &f) const
{
    SEMVectorKernel3D<NGLL>(*geom_, *dofs_, ne_, u, f, IsotropicElasticLaw3D{ViewMaterialParams()});
}

#define INSTANTIATE_ELASTIC_3D(NGLL) \
    template void SEMIsotropicElasticIntegrator<3>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ELASTIC_3D)

#undef INSTANTIATE_ELASTIC_3D

}  // namespace SEM
