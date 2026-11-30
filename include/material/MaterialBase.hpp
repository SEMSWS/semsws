// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialBase.hpp
 * @brief Abstract base class for all material types
 *
 * Provides common interface:
 * - GetType(): Material type identifier
 * - MemoryUsage(): Memory footprint in bytes
 * - HasAttenuation(): Whether Q factors are available
 * - GetDomainType(): Solid or Fluid domain
 *
 * MaterialBaseT<Dim> adds what every medium of one dimension has.
 */

#ifndef SEM_MATERIAL_BASE_HPP
#define SEM_MATERIAL_BASE_HPP

#include "common/Types.hpp"
#include "material/MaterialField.hpp"
#include <mfem.hpp>

namespace SEM {

using mfem::real_t;

/// What a run reads of its material after setup: nothing but its velocity
/// ranges and its representative Q for a forward run; for one that forms
/// gradients or a Born run, also what the kernels' chain rule and the
/// perturbation of the operator take.
enum class MaterialUse { Forward, Gradient };

/**
 * @class MaterialBase
 * @brief Abstract base for all material models
 *
 * This is the root of the material hierarchy. Specific interfaces
 * (ElasticMaterialBase, AcousticMaterialBase) inherit from this.
 */
class MaterialBase {
public:
    virtual ~MaterialBase() = default;

    // No copy (materials are typically large)
    MaterialBase(const MaterialBase&) = delete;
    MaterialBase& operator=(const MaterialBase&) = delete;

    // Move is OK
    MaterialBase(MaterialBase&&) = default;
    MaterialBase& operator=(MaterialBase&&) = default;

    /// Material type identifier
    virtual MaterialType GetType() const = 0;

    /// Memory usage in bytes
    virtual size_t MemoryUsage() const = 0;

    /// Whether attenuation (Q factors) is enabled
    virtual bool HasAttenuation() const { return false; }

    /// Attenuation reference frequency (Hz)
    virtual real_t AttenuationF0() const { return 0.0; }

    /// Number of standard linear solid units for attenuation
    virtual int AttenuationNumUnits() const { return 0; }

    /// Representative Q factor for bulk modulus (for diagnostics)
    virtual real_t AttenuationQkappa() const { return 0.0; }

    /// Representative Q factor for shear modulus (for diagnostics, 0 for acoustic)
    virtual real_t AttenuationQmu() const { return 0.0; }

    /// Domain type derived from material type
    DomainType GetDomainType() const {
        return GetDomainFromMaterial(GetType());
    }

    /// Number of elements
    virtual int NumElements() const = 0;

    /// Maximum wave velocity across all elements (for CFL calculation)
    /// For elastic: max(Vp), for acoustic: max(Vp)
    virtual real_t GetMaxVelocity() const = 0;

    /// Minimum wave velocity across all elements (for wavelength sampling check)
    /// Note: Physical meaning differs by material type:
    /// - Elastic: min(Vs) - the slowest wave for spatial resolution
    /// - Acoustic: min(Vp) - the only wave type present
    virtual real_t GetMinVelocity() const = 0;

    /// Minimum wave velocity for a specific element (for per-element PPW check)
    /// Returns the minimum velocity among all GLL points within the element.
    /// - Elastic: min(Vs) within element e
    /// - Acoustic: min(Vp) within element e
    virtual real_t GetElementMinVelocity(int e) const = 0;

    /// Maximum wave velocity for a specific element (for per-element CFL check)
    /// Returns the maximum velocity among all GLL points within the element.
    /// - Elastic: max(Vp) within element e
    /// - Acoustic: max(Vp) within element e
    virtual real_t GetElementMaxVelocity(int e) const = 0;

    /// Let go of what the run no longer reads, once its operator is built and
    /// its material output is written: the operator holds the moduli it needs
    /// itself. What @a use still reads stays; anything else refuses to be read
    /// from then on.
    virtual void ReleaseAfterSetup(MaterialUse /*use*/) {}

    // Note: stiffness integrator construction is handled by the free-function
    // factories in integ/StiffnessIntegratorFactory.hpp. MaterialBase does not
    // declare a virtual for this because the operator layer already carries
    // the physics/dimension type information needed to dispatch directly.

protected:
    MaterialBase() = default;
};

/**
 * @class MaterialBaseT
 * @brief A material on the GLL points of a 2D or 3D mesh: the bulk modulus and
 *        its attenuation, which a fluid and a solid both have.
 */
template <int Dim>
class MaterialBaseT : public MaterialBase {
public:
    static constexpr int kDim = Dim;
    using Field = MaterialFieldT<Dim>;

    /// Bulk modulus (kappa)
    virtual const Field& Kappa() const = 0;
    virtual Field& Kappa() = 0;

    /// Q factor for bulk modulus (requires HasAttenuation() == true)
    virtual const Field& Qkappa() const = 0;
    virtual Field& Qkappa() = 0;

    /// Per-GLL unrelaxed correction c = M_u / M_user, or nullptr when the
    /// material does not attenuate. Anything that reports a *velocity* has to
    /// divide it out: the stored moduli are unrelaxed, so sqrt(M/rho) is the
    /// omega -> infinity velocity, not the phase velocity at f0 that the user
    /// supplied. They coincide exactly when c = 1, i.e. without attenuation.
    virtual const Field* UnrelaxedCorrectionKappa() const = 0;

    /// GLL points per direction
    int NumGLLx() const { return ngll_; }
    int NumElements() const override { return ne_; }

protected:
    MaterialBaseT(int ne, int ngll) : ne_(ne), ngll_(ngll) {}

    /// Entry of element @a e's first point in a field
    int ElementBegin(int e) const { return e * (Dim == 2 ? ngll_ * ngll_ : ngll_ * ngll_ * ngll_); }

    int ne_;
    int ngll_;
};

}  // namespace SEM

#endif  // SEM_MATERIAL_BASE_HPP
