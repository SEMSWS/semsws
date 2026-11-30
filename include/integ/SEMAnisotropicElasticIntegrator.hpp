// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMAnisotropicElasticIntegrator.hpp
 * @brief General-stiffness elastic stiffness integrator for SEM (2D, 3D)
 *
 * 2D:
 * Stress from the six Voigt moduli (1 = xx, 3 = yy, 5 = xy, engineering
 * shear; see AnisotropicElasticMaterial.hpp):
 *
 *     sigma_xx = c11 e_xx + c13 e_yy + c15 g
 *     sigma_yy = c13 e_xx + c33 e_yy + c35 g
 *     sigma_xy = c15 e_xx + c35 e_yy + c55 g        g = du_x/dy + du_y/dx
 *
 * 3D: sigma_I = sum_J c_IJ e_J over the 21 Voigt moduli (1 = xx, 2 = yy,
 * 3 = zz, 4 = yz, 5 = xz, 6 = xy, engineering shear).
 *
 * Everything else -- the gather, the geometry, the weak form and the
 * scatter -- is SEMIsotropicElasticIntegrator's, so the two differ only in
 * the constitutive line.
 */

#ifndef SEM_ANISOTROPIC_ELASTIC_INTEGRATOR_HPP
#define SEM_ANISOTROPIC_ELASTIC_INTEGRATOR_HPP

#include <mfem.hpp>
#include <algorithm>
#include <array>
#include <vector>
#include "integ/attenuation/SEMAttenuatingIntegrator.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

namespace SEM {

using namespace mfem;

/// Fill @a v, @a size long, a block at a time straight into the memory the
/// kernels read: @a fill(begin, count, out) gives the values [begin, begin +
/// count) on the host. On a device no host copy of the whole is written, so
/// the moduli are held once.
template <class Fill>
void FillKernelMemory(Vector& v, int size, Fill&& fill) {
    constexpr int kBlock = 1 << 18;
    v.SetSize(size, Device::GetDeviceMemoryType());
    v.UseDevice(true);
    std::vector<real_t> block(std::min(size, kBlock));
    for (int count, begin = 0; begin < size; begin += count) {
        count = std::min(kBlock, size - begin);
        fill(begin, count, block.data());
        Memory<real_t> part;
        part.MakeAlias(v.GetMemory(), begin, count);
        part.CopyFromHost(block.data(), count);
        part.Delete();
    }
}

/**
 * 2D interleaves the six moduli per point. 3D stores one array per modulus
 * (structure of arrays): c(point, k) = data[point + npts * k]. Neighbouring
 * threads handle neighbouring points, so each modulus is read as one coalesced
 * line, and the kernel reads each modulus where the stress uses it -- the 21
 * are never all live in registers at once. The isotropic integrators
 * interleave their two moduli per point instead; for 21 that would stride the
 * reads of a warp across 21 cache lines.
 */
template <int Dim>
class SEMAnisotropicElasticIntegrator
    : public SEMAttenuatingIntegrator<Dim, ViscoelasticMemory> {
public:
    static constexpr int kComps = (Dim == 2) ? 6 : 21;

    /// The moduli per GLL point, in c11 c13 c15 c33 c35 c55 order in 2D and
    /// c11 c12 ... c66 in 3D, and what multiplies them all (the stiffness unit
    /// of a scaled run).
    explicit SEMAnisotropicElasticIntegrator(const std::array<const Vector*, kComps>& c,
                                             real_t scale = 1) {
        const int n = c[0]->Size();
        std::array<const real_t*, kComps> src;
        for (int k = 0; k < kComps; k++) {
            MFEM_VERIFY(c[k]->Size() == n, "anisotropic integrator: modulus sizes differ");
            src[k] = c[k]->HostRead();
        }
        FillKernelMemory(material_params_, kComps * n,
                         [&](int begin, int count, real_t* out) {
            // 2D: modulus fastest. 3D: point fastest.
            const int fast = (Dim == 2) ? kComps : n;
            for (int j = 0, hi = begin / fast, lo = begin % fast; j < count; j++) {
                out[j] = (Dim == 2 ? src[lo][hi] : src[hi][lo]) * scale;
                if (++lo == fast) { lo = 0; hi++; }
            }
        });
    }

    void AddMultPA(const Vector &x, Vector &y) const override {
        if (this->attenuation_.IsInitialized()) {
            SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Visco_Opt, x, y);
        } else {
            SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Opt, x, y);
        }
    }

    // ---- Attenuation (the nearest isotropic medium's, AnisotropicElasticMaterial)
    //
    // The moduli given to the constructor are then the unrelaxed C_U, and the
    // Generalized Zener memory of the isotropic solid relaxes kappa and mu:
    // sigma = C_U : eps - kappa_U sum m_vol I - 2 mu_U sum m_dev. Without it
    // the elastic kernel runs, unchanged.

    /// After AssemblePA: Q, the unrelaxed nearest isotropic kappa and mu at
    /// every point (as the operator scales them), f0, the units and dt.
    void EnableAttenuation(const Vector& qkappa, const Vector& qmu, const Vector& kappa,
                           const Vector& mu, real_t f0, int n_units, real_t dt) {
        this->attenuation_.EnableAttenuation(this->ne_, this->ngll_, qkappa, qmu, f0,
                                             n_units, dt);
        visco_params_ = InterleavedPair(kappa, mu);
    }

    /// 2D: (comp, ix, iy, e); 3D: (ix, iy, iz, e, comp).
    auto ViewMaterialParams() const {
        if constexpr (Dim == 2) {
            return CompPointView<2>(material_params_.Read(), kComps, this->ngll_, this->ne_);
        } else {
            return PointView<3>(material_params_.Read(), this->ngll_, this->ne_, kComps);
        }
    }

    /// (0 = kappa_U | 1 = mu_U, ix, iy[, iz], e)
    auto ViewViscoParams() const {
        return CompPointView<Dim>(visco_params_.Read(), 2, this->ngll_, this->ne_);
    }

    // Kernels in integ/kernels/ (public for CUDA extended lambda)
    template<int NGLL>
    void AddMultPA_Opt(const Vector &x, Vector &y) const;
    template<int NGLL>
    void AddMultPA_Visco_Opt(const Vector &x, Vector &y) const;

protected:
    Vector material_params_;
    Vector visco_params_;
};

SEM_DECLARE_KERNELS(SEMAnisotropicElasticIntegrator, AddMultPA_Opt)
SEM_DECLARE_KERNELS(SEMAnisotropicElasticIntegrator, AddMultPA_Visco_Opt)

using SEMAnisotropicElasticIntegrator2D = SEMAnisotropicElasticIntegrator<2>;
using SEMAnisotropicElasticIntegrator3D = SEMAnisotropicElasticIntegrator<3>;

}  // namespace SEM

#endif  // SEM_ANISOTROPIC_ELASTIC_INTEGRATOR_HPP
