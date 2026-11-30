// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMIntegratorBase.hpp
 * @brief Dimension-templated base class for SEM integrators
 *
 * Provides the common base functionality for all SEM stiffness integrators.
 * Uses SEMGeometry and SEMDofOrdering for geometry and DOF management.
 */

#ifndef SEM_INTEGRATOR_BASE_HPP
#define SEM_INTEGRATOR_BASE_HPP

#include <mfem.hpp>
#include <memory>
#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"
#include "integ/core/SEMKernelDispatch.hpp"
#include "util/FESOrder.hpp"

namespace SEM {


using namespace mfem;

/**
 * @brief What the operators ask of any stiffness integrator, whatever its
 *        dimension and material: MFEM's partial-assembly action, its device
 *        memory, and the attenuation state it carries (none by default).
 */
class SEMIntegrator : public BilinearFormIntegrator {
public:
    /// Reset attenuation state (no-op for non-viscoelastic integrators)
    virtual void ResetAttenuationState() {}

    /// The evolving memory variables, in the layout a checkpoint packs, or
    /// nullptr without attenuation.
    virtual Vector* AttenuationState() { return nullptr; }

    /// Exchange the memory variables with `state` (same size) without
    /// copying. No-op without attenuation.
    virtual void SwapAttenuationState(Vector& /*state*/) {}

    /// Read the old memory variables from `old` in the steps that follow (see
    /// WaveOperator::StepAttenuationFrom); nullptr steps in place again.
    virtual void StepAttenuationFrom(const Vector* old) {
        MFEM_VERIFY(!old, "this integrator steps its attenuation state in place only");
    }

    /// Relax the assembled right-hand side (local DOFs, summed over ranks)
    /// and advance the memory: what a fluid's attenuation acts on. No-op for
    /// any other integrator, whose memory is in its stiffness kernels.
    /// With `source`, also rhs += source after the relaxation, and source
    /// zeroed for the next step's assembly, in the same pass.
    virtual void RelaxAssembledRHS(Vector& /*rhs*/, Vector* /*source*/ = nullptr) {}

    /// Whether RelaxAssembledRHS does anything: the operator then keeps the
    /// point sources out of what it relaxes.
    virtual bool RelaxesAssembledRHS() const { return false; }

    /// Step the transpose of the attenuation, for an adjoint sweep driving
    /// this operator: a fluid then relaxes the stiffness input instead of the
    /// assembled right-hand side (WaveOperator::SetTransposedAttenuation).
    /// No-op for any other integrator, whose memory is its own transpose.
    virtual void SetTransposed(bool /*on*/) {}

    /// Initialize device memory for geometry and DOF data
    virtual void DeviceInit() = 0;
};

/// A modulus pair as the elastic kernels read it, (a, b) interleaved per GLL
/// point and multiplied by `scale`, on the device: the integrator's only copy.
inline Vector InterleavedPair(const Vector& a, const Vector& b, real_t scale = 1) {
    const int n = a.Size();
    MFEM_VERIFY(b.Size() == n, "InterleavedPair: " << n << " and " << b.Size() << " points");
    Vector out(2 * n);
    out.UseDevice(true);
    real_t* d = out.HostWrite();
    const real_t* pa = a.HostRead();
    const real_t* pb = b.HostRead();
    for (int i = 0; i < n; i++) {
        d[2 * i + 0] = pa[i] * scale;
        d[2 * i + 1] = pb[i] * scale;
    }
    out.Read();
    return out;
}

/**
 * @brief Base class of the stiffness integrators in Dim dimensions
 *
 * Holds the geometry and the gather map of the space. Derived classes hold the
 * material and call their physics' kernel, written per dimension.
 */
template <int Dim>
class SEMIntegratorBase : public SEMIntegrator {
public:
    /**
     * @brief Called once, before the first AddMultPA
     *
     * Takes the space's geometry and gather map, computed if no integrator
     * holds them yet. Derived classes override to build what depends on the
     * material too.
     */
    void AssemblePA(const FiniteElementSpace &fes) override {
        ne_ = fes.GetMesh()->GetNE();
        ngll_ = SafeFESOrder(fes) + 1;
        geom_ = GeometryOf<Dim>(fes);
        dofs_ = DofsOf<Dim>(fes);
    }

    /// y += K*x
    void AddMultPA(const Vector &x, Vector &y) const override = 0;

    /// The transpose is the forward: the operators are symmetric
    void AddMultTransposePA(const Vector &x, Vector &y) const override { AddMultPA(x, y); }

    void DeviceInit() override {
        geom_->EnableDevice();
        geom_->SyncToDevice();
        dofs_->SyncToDevice();
    }

    const SEMGeometry<Dim>& Geometry() const { return *geom_; }
    const SEMDofOrdering<Dim>& Dofs() const { return *dofs_; }

protected:
    int ngll_ = 0;
    int ne_ = 0;

    // Shared with every other integrator on the space (PerSpace.hpp)
    std::shared_ptr<SEMGeometry<Dim>> geom_;
    std::shared_ptr<SEMDofOrdering<Dim>> dofs_;
};

using SEMIntegratorBase2D = SEMIntegratorBase<2>;
using SEMIntegratorBase3D = SEMIntegratorBase<3>;

}  // namespace SEM

#endif  // SEM_INTEGRATOR_BASE_HPP
