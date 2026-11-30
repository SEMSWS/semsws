// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMVisco_IsotropicAcousticIntegrator.hpp
 * @brief Viscoacoustic (isotropic acoustic with attenuation) stiffness integrator for SEM
 *
 * Isotropic acoustic with Generalized Zener (SLS) attenuation.
 *
 * Wave equation (displacement potential), the bulk modulus relaxing:
 *   (1/kappa(w)) d2phi/dt2 = R + F/kappa_U,   R = div((1/rho) grad phi) + interface
 * which with kappa(w) = kappa_U r(w) is
 *   (1/kappa_U) d2phi/dt2 = r(w) R + F = R - sum_l e_l + F,
 *   e_l(new) = alpha_l e_l(old) + c_l (R(old) + R(new))     (Crank-Nicolson)
 * at every local DOF, on the assembled R (RelaxAssembledRHS), after the
 * medium's terms are in and before the source and the mass. The stiffness
 * action itself (AddMultPA) is the lossless one: relaxing it alone would leave
 * the fluid-solid interface out, and the fluid would have a complex density
 * rather than a complex bulk modulus. The source is not relaxed: its time
 * function is the moment the medium is driven with, as an elastic moment
 * tensor's is (and as SPECFEM2D's viscoacoustic source is).
 *
 * The strain coefficients c_l come from each GLL point's Q, as for a solid
 * (GeneralizedZener), and go to the nodes as volume-weighted means.
 */

#ifndef SEM_VISCO_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP
#define SEM_VISCO_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP

#include <mfem.hpp>
#include <utility>
#include "integ/attenuation/SEMAttenuatingIntegrator.hpp"
#include "integ/core/SEMKernelDispatch.hpp"

namespace SEM {


using namespace mfem;

/**
 * @class SEMVisco_IsotropicAcousticIntegrator
 * @brief Viscoacoustic stiffness integrator (Crank-Nicolson scheme)
 */
template <int Dim>
class SEMVisco_IsotropicAcousticIntegrator
    : public SEMAttenuatingIntegrator<Dim, ViscoacousticMemory> {
public:
    /**
     * @param inv_rho Inverse density (1/ρ) per GLL point
     *
     * The bulk modulus is not the integrator's: it is in the mass, unrelaxed,
     * and the memory relaxes the assembled right-hand side.
     */
    explicit SEMVisco_IsotropicAcousticIntegrator(Vector inv_rho)
        : inv_rho_(std::move(inv_rho)) {}

    /// Relax the assembled right-hand side `rhs` (the local DOFs, summed over
    /// ranks) and advance the memory, in one pass.
    void RelaxAssembledRHS(Vector& rhs, Vector* source = nullptr) override
    {
        auto* memory = this->attenuation_.GetMemory();
        if (!memory || transposed_) { return; }
        if (memory->nodal_coeffs.Size() == 0) { BuildNodalCoeffs(*memory); }
        RelaxNodes(*memory, rhs, source);
    }

    /// The pass of RelaxAssembledRHS; public for nvcc.
    static void RelaxNodes(ViscoacousticMemory<Dim>& memory, Vector& rhs,
                           Vector* source = nullptr)
    {
        const int n = memory.NumNodes();
        const int nu = memory.NumUnits();
        MFEM_VERIFY(rhs.Size() == n, "viscoacoustic: the right-hand side has "
                    << rhs.Size() << " entries, the memory " << n << " nodes");
        const real_t* c = memory.nodal_coeffs.Read();
        const real_t* alpha = memory.alpha.Read();
        real_t* m = memory.State().ReadWrite();
        real_t* r_old = m + static_cast<size_t>(nu) * n;
        real_t* r = rhs.ReadWrite();
        real_t* s = source ? source->ReadWrite() : nullptr;
        mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) {
            const real_t drive = r_old[i] + r[i];
            real_t sum = 0;
            for (int l = 0; l < nu; l++) {
                const size_t k = i + static_cast<size_t>(n) * l;
                const real_t v = alpha[l] * m[k] + c[k] * drive;
                m[k] = v;
                sum += v;
            }
            r_old[i] = r[i];
            r[i] -= sum;
            if (s) { r[i] += s[i]; s[i] = 0; }
        });
    }

    /// In an adjoint sweep the transpose: the stiffness reads r^T lambda,
    /// and the assembled right-hand side is left alone.
    void SetTransposed(bool on) override { transposed_ = on; }

    /// Whether RelaxAssembledRHS acts in the steps that follow.
    bool RelaxesAssembledRHS() const override
    {
        return this->attenuation_.GetMemory() && !transposed_;
    }

    /// The transposed memory's step, on the input `x` (local DOFs) into
    /// `out`. With the memory holding xi,
    ///     xi_l = alpha_l xi_l(later) - x,   out = x + sum_l c_l (xi_l + xi_l(later)),
    /// which is the transpose of RelaxNodes' recursion run backward in time.
    /// Public for nvcc.
    static void RelaxInputNodes(ViscoacousticMemory<Dim>& memory, const Vector& x,
                                Vector& out)
    {
        const int n = memory.NumNodes();
        const int nu = memory.NumUnits();
        MFEM_VERIFY(x.Size() == n, "viscoacoustic: the input has "
                    << x.Size() << " entries, the memory " << n << " nodes");
        out.SetSize(n);
        out.UseDevice(true);
        const real_t* c = memory.nodal_coeffs.Read();
        const real_t* alpha = memory.alpha.Read();
        real_t* xi = memory.State().ReadWrite();
        const real_t* in = x.Read();
        real_t* o = out.Write();
        mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) {
            const real_t lam = in[i];
            real_t sum = 0;
            for (int l = 0; l < nu; l++) {
                const size_t k = i + static_cast<size_t>(n) * l;
                const real_t v = alpha[l] * xi[k] - lam;
                sum += c[k] * (v + xi[k]);
                xi[k] = v;
            }
            o[i] = lam + sum;
        });
    }

    /// Build the nodes' coefficients from the points' now, outside any time
    /// loop: after EnableAttenuation, and again after the points' are
    /// rescaled (a Born perturbation). RelaxAssembledRHS builds them itself
    /// if this was never called.
    void PrepareRelaxation()
    {
        if (auto* memory = this->attenuation_.GetMemory()) { BuildNodalCoeffs(*memory); }
    }

    /// The nodes' strain coefficients from the points' (NodalMeans).
    void BuildNodalCoeffs(ViscoacousticMemory<Dim>& memory) const
    {
        MFEM_VERIFY(pfes_ && pfes_->GetVSize() == memory.NumNodes(),
                    "viscoacoustic: no parallel space; AssemblePA first");
        Vector vol;
        NodalMeans(*pfes_, this->dofs_->gather_map.HostRead(), GllMeasure(*this->geom_),
                   memory.coeffs_packed.HostRead(), memory.NumUnits(),
                   memory.nodal_coeffs, vol);
        memory.nodal_coeffs.UseDevice(true);
        memory.nodal_coeffs.Read();
    }

    /// The kernel reads 1/rho only through the flux metric, so the metric
    /// is built here, once the geometry exists, and 1/rho is let go.
    void AssemblePA(const FiniteElementSpace &fes) override {
        SEMIntegratorBase<Dim>::AssemblePA(fes);
        n_nodes_ = fes.GetVSize();
        pfes_ = dynamic_cast<const ParFiniteElementSpace*>(&fes);
        if (metric_.Size() == 0) {
            AcousticFluxMetric(*this->geom_, inv_rho_, metric_);
            inv_rho_.Destroy();
        }
    }

    /// Dispatch to the order's kernel: the number of GLL points is a template
    /// parameter there, for vectorization.
    void AddMultPA(const Vector &x, Vector &y) const override {
        auto* memory = this->attenuation_.GetMemory();
        if (!transposed_ || !memory) {
            SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Visco_Opt, x, y);
            return;
        }
        if (memory->nodal_coeffs.Size() == 0) { BuildNodalCoeffs(*memory); }
        RelaxInputNodes(*memory, x, relaxed_);
        SEM_DISPATCH_NGLL_DIM(Dim, this->ngll_, this->template AddMultPA_Visco_Opt,
                              relaxed_, y);
    }

    // Kernels in integ/kernels/ (public for CUDA extended lambda)
    template<int NGLL>
    void AddMultPA_Visco_Opt(const Vector &x, Vector &y) const;

protected:
    Vector inv_rho_;   ///< 1/rho per GLL point, until AssemblePA builds the metric
    Vector metric_;    ///< detJ (1/rho) invJ invJ^T per GLL point (AcousticFluxMetric)
    const ParFiniteElementSpace* pfes_ = nullptr;  ///< for BuildNodalCoeffs
    bool transposed_ = false;   ///< SetTransposed
    mutable Vector relaxed_;    ///< r^T lambda, the transposed stiffness input
    int n_nodes_ = 0;

public:
    /// Local DOFs of the space, the size of the memory; after AssemblePA.
    int NumNodes() const { return n_nodes_; }
};

SEM_DECLARE_KERNELS(SEMVisco_IsotropicAcousticIntegrator, AddMultPA_Visco_Opt)

using SEMVisco_IsotropicAcousticIntegrator2D = SEMVisco_IsotropicAcousticIntegrator<2>;
using SEMVisco_IsotropicAcousticIntegrator3D = SEMVisco_IsotropicAcousticIntegrator<3>;

}  // namespace SEM

#endif  // SEM_VISCO_ISOTROPIC_ACOUSTIC_INTEGRATOR_HPP
