// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticKernels3D.cpp
 * @brief 3D isotropic acoustic stiffness: the law on SEMScalarKernel3D.
 */

#include "integ/SEMIsotropicAcousticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include <mfem.hpp>

namespace SEM {

/// The flux is the integrator's metric times the gradient; the force is the
/// negated divergence, each direction weighted by the product of the other
/// two GLL weights.
struct IsotropicAcousticLaw3D {
    SEM_KERNEL_INLINE real_t Force(int, int, int, int,
                                  real_t sum_x, real_t sum_y, real_t sum_z,
                                  real_t wx, real_t wy, real_t wz) const
    {
        const real_t wyz = wy * wz;
        const real_t wxz = wx * wz;
        const real_t wxy = wx * wy;
        const real_t force = sum_x * wyz + sum_y * wxz + sum_z * wxy;
        return -force;
    }
};

template<>
template<int NGLL>
void SEMIsotropicAcousticIntegrator<3>::AddMultPA_Opt(const Vector &p, Vector &f) const
{
    SEMScalarKernel3D<NGLL>(*geom_, *dofs_, ne_, metric_, p, f, IsotropicAcousticLaw3D{});
}

#define INSTANTIATE_ACOUSTIC_3D(NGLL) \
    template void SEMIsotropicAcousticIntegrator<3>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ACOUSTIC_3D)

#undef INSTANTIATE_ACOUSTIC_3D

}  // namespace SEM
