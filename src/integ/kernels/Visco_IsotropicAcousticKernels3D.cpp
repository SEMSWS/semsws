// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Visco_IsotropicAcousticKernels3D.cpp
 * @brief 3D viscoacoustic stiffness: the law on SEMScalarKernel3D.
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
struct ViscoAcousticLaw3D {
    SEM_KERNEL_INLINE real_t Force(int ix, int iy, int iz, int e,
                                  real_t sum_x, real_t sum_y, real_t sum_z,
                                  real_t wx, real_t wy, real_t wz) const
    {
        // Weighted left to right, (sum_x * wy) * wz, unlike the elastic and
        // the isotropic acoustic kernels' sum_x * (wy * wz): the two round
        // differently, and this is the grouping this kernel has always had.
        const real_t strain_val = sum_x * wy * wz + sum_y * wx * wz + sum_z * wx * wy;
        return -strain_val;
    }
};

template<>
template<int NGLL>
void SEMVisco_IsotropicAcousticIntegrator<3>::AddMultPA_Visco_Opt(const Vector &phi, Vector &f) const
{
    const ViscoAcousticLaw3D law{};
    SEMScalarKernel3D<NGLL>(*geom_, *dofs_, ne_, metric_, phi, f, law);
}

#define INSTANTIATE_VISCO_ACOUSTIC_3D(NGLL) \
    template void SEMVisco_IsotropicAcousticIntegrator<3>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_VISCO_ACOUSTIC_3D)

#undef INSTANTIATE_VISCO_ACOUSTIC_3D

}  // namespace SEM
