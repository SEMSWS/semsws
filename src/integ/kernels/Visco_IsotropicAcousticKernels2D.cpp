// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Visco_IsotropicAcousticKernels2D.cpp
 * @brief 2D viscoacoustic stiffness: the law on SEMScalarKernel2D.
 *
 * The lossless action: a fluid's attenuation relaxes the assembled
 * right-hand side, stiffness and every other term together, at the nodes
 * (SEMVisco_IsotropicAcousticIntegrator::RelaxAssembledRHS), not this output.
 */

#include "integ/SEMVisco_IsotropicAcousticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>

namespace SEM {

/// The flux is the integrator's metric times the gradient; the force is the
/// stiffness output, unrelaxed.
struct ViscoAcousticLaw2D {
    SEM_KERNEL_INLINE real_t Force(int ix, int iy, int e, real_t sum_x, real_t sum_y,
                                  real_t wx, real_t wy) const
    {
        const real_t strain_val = sum_x * wy + sum_y * wx;
        return -strain_val;
    }
};

template<>
template<int NGLL>
void SEMVisco_IsotropicAcousticIntegrator<2>::AddMultPA_Visco_Opt(const Vector &phi, Vector &f) const
{
    const ViscoAcousticLaw2D law{};
    SEMScalarKernel2D<NGLL>(*geom_, *dofs_, ne_, metric_, phi, f, law);
}

#define INSTANTIATE_VISCO_ACOUSTIC_2D(NGLL) \
    template void SEMVisco_IsotropicAcousticIntegrator<2>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_VISCO_ACOUSTIC_2D)

#undef INSTANTIATE_VISCO_ACOUSTIC_2D

}  // namespace SEM
