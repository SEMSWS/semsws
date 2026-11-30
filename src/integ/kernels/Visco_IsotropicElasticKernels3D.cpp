// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Visco_IsotropicElasticKernels3D.cpp
 * @brief 3D viscoelastic stiffness: the law on SEMVectorKernel3D.
 *
 * The stress uses the UNRELAXED moduli, and the memory variables (M1-M6)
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
struct ViscoIsotropicElasticLaw3D {
    mfem::DeviceTensor<5, const real_t> params;  // (0=kappa | 1=mu, ix, iy, iz, e)
    Relaxation relax;

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int iz, int e, const VectorGradient3D& g,
                                 Stress3D& s) const
    {
        // The strain straight from the reference gradient: the trace is one
        // nine-term sum and each shear one six-term sum, not sums of
        // physical-gradient entries, which would round differently.
        const real_t j0 = g.j0, j1 = g.j1, j2 = g.j2;
        const real_t j3 = g.j3, j4 = g.j4, j5 = g.j5;
        const real_t j6 = g.j6, j7 = g.j7, j8 = g.j8;
        const real_t tmpx_x = g.dux_xi, tmpx_y = g.dux_eta, tmpx_z = g.dux_zeta;
        const real_t tmpy_x = g.duy_xi, tmpy_y = g.duy_eta, tmpy_z = g.duy_zeta;
        const real_t tmpz_x = g.duz_xi, tmpz_y = g.duz_eta, tmpz_z = g.duz_zeta;

        const real_t ekk = (tmpx_x * j0 + tmpx_y * j3 + tmpx_z * j6 +
                            tmpy_x * j1 + tmpy_y * j4 + tmpy_z * j7 +
                            tmpz_x * j2 + tmpz_y * j5 + tmpz_z * j8);

        const real_t d11 = (tmpx_x * j0 + tmpx_y * j3 + tmpx_z * j6) - ekk / 3.0_r;
        const real_t d22 = (tmpy_x * j1 + tmpy_y * j4 + tmpy_z * j7) - ekk / 3.0_r;
        const real_t d12 = 0.5_r * (tmpx_x * j1 + tmpx_y * j4 + tmpx_z * j7 +
                                    tmpy_x * j0 + tmpy_y * j3 + tmpy_z * j6);
        const real_t d13 = 0.5_r * (tmpx_x * j2 + tmpx_y * j5 + tmpx_z * j8 +
                                    tmpz_x * j0 + tmpz_y * j3 + tmpz_z * j6);
        const real_t d23 = 0.5_r * (tmpy_x * j2 + tmpy_y * j5 + tmpy_z * j8 +
                                    tmpz_x * j1 + tmpz_y * j4 + tmpz_z * j7);

        const real_t kappa = params(0, ix, iy, iz, e);
        const real_t mu_val = params(1, ix, iy, iz, e);

        s.xx = kappa * ekk + 2.0_r * mu_val * d11;
        s.yy = kappa * ekk + 2.0_r * mu_val * d22;
        s.zz = kappa * ekk - 2.0_r * mu_val * (d11 + d22);
        s.xy = 2.0_r * mu_val * d12;
        s.xz = 2.0_r * mu_val * d13;
        s.yz = 2.0_r * mu_val * d23;

        relax.Apply(ix, iy, iz, e, kappa, mu_val, ekk, d11, d22, d12, d13, d23, s);
    }
};

template<>
template<int NGLL>
void SEMVisco_IsotropicElasticIntegrator<3>::AddMultPA_Visco_Opt(const Vector &u, Vector &f) const
{
    const auto params = ViewMaterialParams();
    WithElasticRelaxation<ElasticRelaxation3D>(attenuation_.GetMemory(), [&](const auto& relax) {
        SEMVectorKernel3D<NGLL>(*geom_, *dofs_, ne_, u, f,
                               ViscoIsotropicElasticLaw3D<std::decay_t<decltype(relax)>>{params, relax});
    });
}

#define INSTANTIATE_VISCO_3D(NGLL) \
    template void SEMVisco_IsotropicElasticIntegrator<3>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_VISCO_3D)

#undef INSTANTIATE_VISCO_3D

}  // namespace SEM
