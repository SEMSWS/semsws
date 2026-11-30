// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElasticRelaxationKernel.hpp
 * @brief The isotropic Generalized Zener relaxation applied to a stress at
 *        one GLL point, shared by the isotropic and anisotropic viscoelastic
 *        laws.
 *
 * An attenuating anisotropic solid relaxes as its nearest isotropic medium
 * does, so both laws end their Stress hook the same way: each memory
 * variable M is advanced by Crank-Nicolson and the NEW one comes out of the
 * stress, in the same pass,
 *
 *     M_new = alpha * M_old + strain_coeff * (strain_old + strain_new),
 *
 * one read of every M, from the buffer being stepped or from another that is
 * left as it was (ViscoelasticMemory::StepFrom). The strain (trace ekk and
 * deviator d_ij) is the law's, because the two laws form it with different
 * arithmetic from the gradient.
 * The stress reads the memory of its own step. Read before the advance, it
 * lags the relaxation by dt, which adds about omega dt to 1/Q and makes the
 * scheme first order in dt (test_attenuation_time_order.py).
 * The strain coefficients carry a sign (Newmark's B < 0), which is why the
 * memory is subtracted.
 */

#ifndef SEM_ELASTIC_RELAXATION_KERNEL_HPP
#define SEM_ELASTIC_RELAXATION_KERNEL_HPP

#include "integ/core/SEMElementKernel.hpp"
#include "integ/attenuation/AttenuationModel.hpp"
#include "common/GpuMacros.hpp"
#include <mfem.hpp>
#include <type_traits>

namespace SEM {

/// 2D: M [3, ngll, ngll, ne, n_units] (0=M1 bulk, 1=M2 d11, 2=M3 d12),
/// old strain [3, ngll, ngll, ne] (ekk, d11, d12).
template <bool InPlace = false>
struct ElasticRelaxation2D {
    mfem::DeviceTensor<5, real_t> M;
    mfem::DeviceTensor<4, real_t> strain_old;
    mfem::DeviceTensor<5, const real_t> M_from;        // the state stepped from
    mfem::DeviceTensor<4, const real_t> strain_from;   // (ViscoelasticMemory::StepFrom)
    mfem::DeviceTensor<5, const real_t> coeffs;  // 0=kappa, 1=mu
    mfem::DeviceTensor<2, const real_t> alpha;   // (0=kappa | 1=mu, unit)
    int n_units;

    static ElasticRelaxation2D Of(ViscoelasticMemory2D* memory)
    {
        MFEM_VERIFY(memory != nullptr, "Viscoelastic memory not initialized");
        return {memory->ViewMWrite(), memory->ViewStrainOldWrite(),
                memory->ViewMFrom(), memory->ViewStrainFrom(),
                memory->ViewCoeffs(), memory->ViewAlpha(), memory->NumUnits()};
    }

    /// The state stepped from. In place it is the one stepped to, read through
    /// its own views: two views of one buffer are two indices to a compiler.
    template <class... I>
    SEM_KERNEL_INLINE real_t OldM(I... i) const
    {
        if constexpr (InPlace) { return M(i...); } else { return M_from(i...); }
    }
    template <class... I>
    SEM_KERNEL_INLINE real_t OldStrain(I... i) const
    {
        if constexpr (InPlace) { return strain_old(i...); } else { return strain_from(i...); }
    }

    SEM_KERNEL_INLINE void Apply(int ix, int iy, int e,
                                real_t kappa, real_t mu_val,
                                real_t ekk, real_t d11, real_t d12,
                                Stress2D& s) const
    {
        const real_t ekk_old = OldStrain(0, ix, iy, e);
        const real_t d11_old = OldStrain(1, ix, iy, e);
        const real_t d12_old = OldStrain(2, ix, iy, e);
        SEM_NOUNROLL
        for (int uu = 0; uu < n_units; uu++)
        {
            const real_t m1_old = OldM(0, ix, iy, e, uu);
            const real_t m2_old = OldM(1, ix, iy, e, uu);
            const real_t m3_old = OldM(2, ix, iy, e, uu);
            const real_t alpha_kappa = alpha(0, uu);
            const real_t alpha_mu = alpha(1, uu);
            const real_t sc_kappa = coeffs(0, ix, iy, e, uu);
            const real_t sc_mu = coeffs(1, ix, iy, e, uu);
            const real_t m1 = alpha_kappa * m1_old + sc_kappa * (ekk_old + ekk);
            const real_t m2 = alpha_mu * m2_old + sc_mu * (d11_old + d11);
            const real_t m3 = alpha_mu * m3_old + sc_mu * (d12_old + d12);
            M(0, ix, iy, e, uu) = m1;
            M(1, ix, iy, e, uu) = m2;
            M(2, ix, iy, e, uu) = m3;
            s.xx -= kappa * m1 + mu_val * m2;
            s.yy -= kappa * m1 - mu_val * m2;
            s.xy -= mu_val * m3;
        }
        strain_old(0, ix, iy, e) = ekk;
        strain_old(1, ix, iy, e) = d11;
        strain_old(2, ix, iy, e) = d12;
    }
};

/// 3D: M [6, ngll, ngll, ngll, ne, n_units] (M1 bulk, then d11 d22 d12 d13
/// d23), old strain [6, ngll, ngll, ngll, ne] (ekk d11 d22 d12 d13 d23).
template <bool InPlace = false>
struct ElasticRelaxation3D {
    mfem::DeviceTensor<6, real_t> M;
    mfem::DeviceTensor<5, real_t> strain_old;
    mfem::DeviceTensor<6, const real_t> M_from;        // the state stepped from
    mfem::DeviceTensor<5, const real_t> strain_from;   // (ViscoelasticMemory::StepFrom)
    mfem::DeviceTensor<6, const real_t> coeffs;  // 0=kappa, 1=mu
    mfem::DeviceTensor<2, const real_t> alpha;   // (0=kappa | 1=mu, unit)
    int n_units;

    static ElasticRelaxation3D Of(ViscoelasticMemory3D* memory)
    {
        MFEM_VERIFY(memory != nullptr, "Viscoelastic memory not initialized");
        return {memory->ViewMWrite(), memory->ViewStrainOldWrite(),
                memory->ViewMFrom(), memory->ViewStrainFrom(),
                memory->ViewCoeffs(), memory->ViewAlpha(), memory->NumUnits()};
    }

    /// The state stepped from. In place it is the one stepped to, read through
    /// its own views: two views of one buffer are two indices to a compiler.
    template <class... I>
    SEM_KERNEL_INLINE real_t OldM(I... i) const
    {
        if constexpr (InPlace) { return M(i...); } else { return M_from(i...); }
    }
    template <class... I>
    SEM_KERNEL_INLINE real_t OldStrain(I... i) const
    {
        if constexpr (InPlace) { return strain_old(i...); } else { return strain_from(i...); }
    }

    SEM_KERNEL_INLINE void Apply(int ix, int iy, int iz, int e,
                                real_t kappa, real_t mu_val, real_t ekk,
                                real_t d11, real_t d22, real_t d12,
                                real_t d13, real_t d23, Stress3D& s) const
    {
        const real_t ekk_old = OldStrain(0, ix, iy, iz, e);
        const real_t d11_old = OldStrain(1, ix, iy, iz, e);
        const real_t d22_old = OldStrain(2, ix, iy, iz, e);
        const real_t d12_old = OldStrain(3, ix, iy, iz, e);
        const real_t d13_old = OldStrain(4, ix, iy, iz, e);
        const real_t d23_old = OldStrain(5, ix, iy, iz, e);
        SEM_NOUNROLL
        for (int uu = 0; uu < n_units; uu++)
        {
            const real_t m1_old = OldM(0, ix, iy, iz, e, uu);
            const real_t m2_old = OldM(1, ix, iy, iz, e, uu);
            const real_t m3_old = OldM(2, ix, iy, iz, e, uu);
            const real_t m4_old = OldM(3, ix, iy, iz, e, uu);
            const real_t m5_old = OldM(4, ix, iy, iz, e, uu);
            const real_t m6_old = OldM(5, ix, iy, iz, e, uu);
            const real_t alpha_kappa = alpha(0, uu);
            const real_t alpha_mu = alpha(1, uu);
            const real_t sc_kappa = coeffs(0, ix, iy, iz, e, uu);
            const real_t sc_mu = coeffs(1, ix, iy, iz, e, uu);
            // Each component advanced, stored and subtracted in turn, so the new
            // values are not all live at once: holding all six took the 3D
            // kernels from 64 to 72 registers per thread. The old values are
            // loaded first, as before, which keeps the in-place and the
            // stepped-from kernels rounding alike.
            const real_t m1 = alpha_kappa * m1_old + sc_kappa * (ekk_old + ekk);
            const real_t m2 = alpha_mu * m2_old + sc_mu * (d11_old + d11);
            const real_t m3 = alpha_mu * m3_old + sc_mu * (d22_old + d22);
            M(0, ix, iy, iz, e, uu) = m1;
            M(1, ix, iy, iz, e, uu) = m2;
            M(2, ix, iy, iz, e, uu) = m3;
            s.xx -= kappa * m1 + mu_val * m2;
            s.yy -= kappa * m1 + mu_val * m3;
            s.zz -= kappa * m1 - mu_val * (m2 + m3);
            const real_t m4 = alpha_mu * m4_old + sc_mu * (d12_old + d12);
            M(3, ix, iy, iz, e, uu) = m4;
            s.xy -= mu_val * m4;
            const real_t m5 = alpha_mu * m5_old + sc_mu * (d13_old + d13);
            M(4, ix, iy, iz, e, uu) = m5;
            s.xz -= mu_val * m5;
            const real_t m6 = alpha_mu * m6_old + sc_mu * (d23_old + d23);
            M(5, ix, iy, iz, e, uu) = m6;
            s.yz -= mu_val * m6;
        }
        strain_old(0, ix, iy, iz, e) = ekk;
        strain_old(1, ix, iy, iz, e) = d11;
        strain_old(2, ix, iy, iz, e) = d22;
        strain_old(3, ix, iy, iz, e) = d12;
        strain_old(4, ix, iy, iz, e) = d13;
        strain_old(5, ix, iy, iz, e) = d23;
    }
};

/// Run `kernel(relax)` with the relaxation a step of `memory` takes. A host
/// steps in place -- every step of a forward run -- through a kernel of its
/// own: the second pair of views costs 2-8% of the run there (gcc 11-14, up to
/// 17% with 14). A device has one kernel.
template <template <bool> class Relaxation, class Memory, class Kernel>
void WithElasticRelaxation(Memory* memory, const Kernel& kernel)
{
    MFEM_VERIFY(memory != nullptr, "Viscoelastic memory not initialized");
#if !defined(__CUDACC__) && !defined(__HIP__) && !defined(__HIPCC__)
    if (memory->StepsInPlace()) {
        kernel(Relaxation<true>::Of(memory));
        return;
    }
#endif
    kernel(Relaxation<false>::Of(memory));
}

}  // namespace SEM

#endif  // SEM_ELASTIC_RELAXATION_KERNEL_HPP
