// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticKernels2D.cpp
 * @brief 2D general-stiffness elastic stiffness: the six-modulus Voigt law on
 *        SEMVectorKernel2D, with and without attenuation.
 */

#include "integ/SEMAnisotropicElasticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/kernels/ElasticRelaxationKernel.hpp"
#include <mfem.hpp>

namespace SEM {

/// sigma_I = sum_J c_IJ e_J over (xx, yy, xy), engineering shear e_xy.
struct AnisotropicElasticLaw2D {
    mfem::DeviceTensor<4, const real_t> params;  // (c11 c13 c15 c33 c35 c55, ix, iy, e)

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int e, const VectorGradient2D& g,
                                 Stress2D& s) const
    {
        const real_t dux_dx = g.dux_dx();
        const real_t duy_dy = g.duy_dy();
        const real_t duy_dx = g.duy_dx();
        const real_t dux_dy = g.dux_dy();

        const real_t c11 = params(0, ix, iy, e);
        const real_t c13 = params(1, ix, iy, e);
        const real_t c15 = params(2, ix, iy, e);
        const real_t c33 = params(3, ix, iy, e);
        const real_t c35 = params(4, ix, iy, e);
        const real_t c55 = params(5, ix, iy, e);

        const real_t gxy = dux_dy + duy_dx;
        s.xx = c11 * dux_dx + c13 * duy_dy + c15 * gxy;
        s.yy = c13 * dux_dx + c33 * duy_dy + c35 * gxy;
        s.xy = c15 * dux_dx + c35 * duy_dy + c55 * gxy;
    }
};

/// The Voigt stress, relaxed as the nearest isotropic medium relaxes (its
/// unrelaxed kappa and mu, the isotropic memory variables).
template <class Relaxation>
struct ViscoAnisotropicElasticLaw2D {
    AnisotropicElasticLaw2D elastic;
    mfem::DeviceTensor<4, const real_t> visco;  // (0=kappa | 1=mu, ix, iy, e)
    Relaxation relax;

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int e, const VectorGradient2D& g,
                                 Stress2D& s) const
    {
        elastic.Stress(ix, iy, e, g, s);

        const real_t dux_dx = g.dux_dx();
        const real_t gxy = g.dux_dy() + g.duy_dx();
        const real_t kappa = visco(0, ix, iy, e);
        const real_t mu_val = visco(1, ix, iy, e);
        const real_t ekk = dux_dx + g.duy_dy();
        const real_t d11 = dux_dx - ekk / real_t(2);
        const real_t d12 = real_t(0.5) * gxy;
        relax.Apply(ix, iy, e, kappa, mu_val, ekk, d11, d12, s);
    }
};

template<>
template<int NGLL>
void SEMAnisotropicElasticIntegrator<2>::AddMultPA_Opt(const Vector &u, Vector &f) const
{
    SEMVectorKernel2D<NGLL>(*geom_, *dofs_, ne_, u, f, AnisotropicElasticLaw2D{ViewMaterialParams()});
}

template<>
template<int NGLL>
void SEMAnisotropicElasticIntegrator<2>::AddMultPA_Visco_Opt(const Vector &u, Vector &f) const
{
    const AnisotropicElasticLaw2D elastic{ViewMaterialParams()};
    const auto visco = ViewViscoParams();
    WithElasticRelaxation<ElasticRelaxation2D>(attenuation_.GetMemory(), [&](const auto& relax) {
        SEMVectorKernel2D<NGLL>(*geom_, *dofs_, ne_, u, f,
                               ViscoAnisotropicElasticLaw2D<std::decay_t<decltype(relax)>>{
                                   elastic, visco, relax});
    });
}

#define INSTANTIATE_ANISO_ELASTIC_2D(NGLL) \
    template void SEMAnisotropicElasticIntegrator<2>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const; \
    template void SEMAnisotropicElasticIntegrator<2>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_2D(INSTANTIATE_ANISO_ELASTIC_2D)

#undef INSTANTIATE_ANISO_ELASTIC_2D

}  // namespace SEM
