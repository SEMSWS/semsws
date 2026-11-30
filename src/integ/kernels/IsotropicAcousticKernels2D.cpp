// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticKernels2D.cpp
 * @brief 2D isotropic acoustic stiffness: the law on SEMScalarKernel2D.
 */

#include "integ/SEMIsotropicAcousticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include <mfem.hpp>

namespace SEM {

/// The flux is the integrator's metric times the gradient; the force is the
/// plain negated divergence.
struct IsotropicAcousticLaw2D {
    SEM_KERNEL_INLINE real_t Force(int, int, int, real_t sum_x, real_t sum_y,
                                  real_t wx, real_t wy) const
    {
        const real_t force = sum_x * wy + sum_y * wx;
        return -force;
    }
};

template<>
template<int NGLL>
void SEMIsotropicAcousticIntegrator<2>::AddMultPA_Opt(const Vector &p, Vector &f) const
{
    SEMScalarKernel2D<NGLL>(*geom_, *dofs_, ne_, metric_, p, f, IsotropicAcousticLaw2D{});
}

#define INSTANTIATE_ACOUSTIC_2D(NGLL) \
    template void SEMIsotropicAcousticIntegrator<2>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ACOUSTIC_2D)

#undef INSTANTIATE_ACOUSTIC_2D

}  // namespace SEM
