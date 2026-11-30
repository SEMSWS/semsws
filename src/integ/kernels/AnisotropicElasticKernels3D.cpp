// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticKernels3D.cpp
 * @brief 3D general-stiffness elastic stiffness: the 21-modulus Voigt law on
 *        SEMVectorKernel3D, with and without attenuation.
 */

#include "integ/SEMAnisotropicElasticIntegrator.hpp"
#include "integ/core/SEMElementKernel.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "integ/kernels/ElasticRelaxationKernel.hpp"
#include <mfem.hpp>

namespace SEM {

/// sigma_I = sum_J c_IJ e_J in Voigt order (xx yy zz yz xz xy), engineering
/// shears e4 e5 e6.
struct AnisotropicElasticLaw3D {
    mfem::DeviceTensor<5, const real_t> params;  // (ix, iy, iz, e, c11 c12 ... c66)

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int iz, int e, const VectorGradient3D& g,
                                 Stress3D& s) const
    {
        const real_t dux_x = g.dux_x();
        const real_t duy_y = g.duy_y();
        const real_t duz_z = g.duz_z();
        const real_t e4 = g.duy_z() + g.duz_y();  // yz
        const real_t e5 = g.dux_z() + g.duz_x();  // xz
        const real_t e6 = g.dux_y() + g.duy_x();  // xy

        // Each modulus read once (coalesced, structure of arrays), where it
        // is used, and applied to both rows it belongs to.
        real_t m;
        m = params(ix, iy, iz, e, 0);  real_t sigmaxx = m * dux_x;
        m = params(ix, iy, iz, e, 1);  sigmaxx += m * duy_y; real_t sigmayy = m * dux_x;
        m = params(ix, iy, iz, e, 2);  sigmaxx += m * duz_z; real_t sigmazz = m * dux_x;
        m = params(ix, iy, iz, e, 3);  sigmaxx += m * e4;    real_t sigmayz = m * dux_x;
        m = params(ix, iy, iz, e, 4);  sigmaxx += m * e5;    real_t sigmaxz = m * dux_x;
        m = params(ix, iy, iz, e, 5);  sigmaxx += m * e6;    real_t sigmaxy = m * dux_x;
        m = params(ix, iy, iz, e, 6);  sigmayy += m * duy_y;
        m = params(ix, iy, iz, e, 7);  sigmayy += m * duz_z; sigmazz += m * duy_y;
        m = params(ix, iy, iz, e, 8);  sigmayy += m * e4;    sigmayz += m * duy_y;
        m = params(ix, iy, iz, e, 9);  sigmayy += m * e5;    sigmaxz += m * duy_y;
        m = params(ix, iy, iz, e, 10); sigmayy += m * e6;    sigmaxy += m * duy_y;
        m = params(ix, iy, iz, e, 11); sigmazz += m * duz_z;
        m = params(ix, iy, iz, e, 12); sigmazz += m * e4;    sigmayz += m * duz_z;
        m = params(ix, iy, iz, e, 13); sigmazz += m * e5;    sigmaxz += m * duz_z;
        m = params(ix, iy, iz, e, 14); sigmazz += m * e6;    sigmaxy += m * duz_z;
        m = params(ix, iy, iz, e, 15); sigmayz += m * e4;
        m = params(ix, iy, iz, e, 16); sigmayz += m * e5;    sigmaxz += m * e4;
        m = params(ix, iy, iz, e, 17); sigmayz += m * e6;    sigmaxy += m * e4;
        m = params(ix, iy, iz, e, 18); sigmaxz += m * e5;
        m = params(ix, iy, iz, e, 19); sigmaxz += m * e6;    sigmaxy += m * e5;
        m = params(ix, iy, iz, e, 20); sigmaxy += m * e6;

        s.xx = sigmaxx; s.yy = sigmayy; s.zz = sigmazz;
        s.xy = sigmaxy; s.xz = sigmaxz; s.yz = sigmayz;
    }
};

/// The Voigt stress, relaxed as the nearest isotropic medium relaxes (its
/// unrelaxed kappa and mu, the isotropic memory variables).
template <class Relaxation>
struct ViscoAnisotropicElasticLaw3D {
    AnisotropicElasticLaw3D elastic;
    mfem::DeviceTensor<5, const real_t> visco;  // (0=kappa | 1=mu, ix, iy, iz, e)
    Relaxation relax;

    SEM_KERNEL_INLINE void Stress(int ix, int iy, int iz, int e, const VectorGradient3D& g,
                                 Stress3D& s) const
    {
        elastic.Stress(ix, iy, iz, e, g, s);

        const real_t dux_x = g.dux_x();
        const real_t duy_y = g.duy_y();
        const real_t kappa = visco(0, ix, iy, iz, e);
        const real_t mu_val = visco(1, ix, iy, iz, e);
        const real_t ekk = dux_x + duy_y + g.duz_z();
        const real_t d11 = dux_x - ekk / real_t(3);
        const real_t d22 = duy_y - ekk / real_t(3);
        const real_t d12 = real_t(0.5) * (g.dux_y() + g.duy_x());
        const real_t d13 = real_t(0.5) * (g.dux_z() + g.duz_x());
        const real_t d23 = real_t(0.5) * (g.duy_z() + g.duz_y());
        relax.Apply(ix, iy, iz, e, kappa, mu_val, ekk, d11, d22, d12, d13, d23, s);
    }
};

template<>
template<int NGLL>
void SEMAnisotropicElasticIntegrator<3>::AddMultPA_Opt(const Vector &u, Vector &f) const
{
    SEMVectorKernel3D<NGLL>(*geom_, *dofs_, ne_, u, f, AnisotropicElasticLaw3D{ViewMaterialParams()});
}

template<>
template<int NGLL>
void SEMAnisotropicElasticIntegrator<3>::AddMultPA_Visco_Opt(const Vector &u, Vector &f) const
{
    const AnisotropicElasticLaw3D elastic{ViewMaterialParams()};
    const auto visco = ViewViscoParams();
    WithElasticRelaxation<ElasticRelaxation3D>(attenuation_.GetMemory(), [&](const auto& relax) {
        SEMVectorKernel3D<NGLL>(*geom_, *dofs_, ne_, u, f,
                               ViscoAnisotropicElasticLaw3D<std::decay_t<decltype(relax)>>{
                                   elastic, visco, relax});
    });
}

#define INSTANTIATE_ANISO_ELASTIC_3D(NGLL) \
    template void SEMAnisotropicElasticIntegrator<3>::AddMultPA_Opt<NGLL>(const Vector&, Vector&) const; \
    template void SEMAnisotropicElasticIntegrator<3>::AddMultPA_Visco_Opt<NGLL>(const Vector&, Vector&) const;

SEM_INSTANTIATE_NGLL_3D(INSTANTIATE_ANISO_ELASTIC_3D)

#undef INSTANTIATE_ANISO_ELASTIC_3D

}  // namespace SEM
