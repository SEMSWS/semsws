// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicAcousticMaterial.hpp
 * @brief Isotropic acoustic material, 2D and 3D, with optional attenuation
 *
 * When attenuation is enabled (HasAttenuation() == true), the material also
 * stores Qkappa field and attenuation parameters (f0, n_units).
 * Note: Acoustic materials only have Qkappa (no Qmu since there are no shear waves).
 */

#ifndef SEM_ISOTROPIC_ACOUSTIC_MATERIAL_HPP
#define SEM_ISOTROPIC_ACOUSTIC_MATERIAL_HPP

#include "config/ConfigError.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/IsotropicChainRule.hpp"
#include <memory>

namespace SEM {

struct MaterialConfig;

/**
 * @class IsotropicAcousticMaterialT
 * @brief Isotropic acoustic material with optional attenuation
 *
 * Core properties: kappa (bulk modulus), inv_rho (inverse density)
 * Optional attenuation: Qkappa, f0, n_units (when HasAttenuation() == true)
 */
template <int Dim>
class IsotropicAcousticMaterialT : public AcousticMaterialBaseT<Dim> {
public:
    using Field = MaterialFieldT<Dim>;

    /// Zero-initialized fields
    IsotropicAcousticMaterialT(int ne, int ngll);

    /// The material a configuration describes, its modulus unrelaxed when it
    /// attenuates.
    static std::unique_ptr<IsotropicAcousticMaterialT> FromConfig(
        const MaterialConfig& config,
        mfem::ParFiniteElementSpace& fes,
        const mfem::IntegrationRule& ir);

    MaterialType GetType() const override { return MaterialType::IsotropicAcoustic; }

    // =========================================================================
    // Core property access
    // =========================================================================

    const Field& Kappa() const override { return kappa_; }
    const Field& InvRho() const override { return inv_rho_; }

    Field& Kappa() override { return kappa_; }
    Field& InvRho() override { return inv_rho_; }

    // =========================================================================
    // Attenuation
    // =========================================================================

    /// Check if attenuation is enabled
    bool HasAttenuation() const override { return qkappa_ != nullptr; }

    /// Q factor for bulk modulus (only valid if HasAttenuation())
    const Field& Qkappa() const override {
        SEM_CONFIG_REQUIRE(qkappa_, "Qkappa not available - attenuation not enabled");
        return *qkappa_;
    }
    Field& Qkappa() override {
        SEM_CONFIG_REQUIRE(qkappa_, "Qkappa not available - attenuation not enabled");
        return *qkappa_;
    }

    /// Reference frequency for Q fitting (Hz)
    real_t AttenuationF0() const override { return f0_; }

    /// Number of SLS units (N_SLS)
    int AttenuationNumUnits() const override { return n_units_; }

    /// Representative Qkappa (first GLL point value, for diagnostics)
    real_t AttenuationQkappa() const override {
        return (qkappa_ && qkappa_->Size() > 0) ? qkappa_->Data().HostRead()[0] : 0.0;
    }

    /// Allocate the Q field
    void AllocateAttenuationFields(real_t f0, int n_units);

    /// Apply attenuation correction to kappa (unrelaxed modulus)
    void ApplyAttenuationCorrection();

    /// Per-GLL-point unrelaxed correction factor c_i = κ_u(i) / κ_user(i).
    /// Populated during ApplyAttenuationCorrection; returns nullptr when
    /// attenuation is not enabled (in which case κ_u == κ_user, c ≡ 1).
    const Field* UnrelaxedCorrectionKappa() const override {
        return unrelaxed_correction_.get();
    }

    /// The parameters a model of this medium is written in, and the
    /// sensitivity kernels' raw sums (against 1/kappa_U and 1/rho; host, SI)
    /// taken to them -- with `hessian`, the pseudo-Hessian's sums to
    /// theirs. IsotropicChainRule.hpp.
    std::vector<std::string> ParameterNames() const { return IsotropicAcousticParameterNames(); }
    void ChainToParameters(const real_t* s_vp, const real_t* s_rho, bool hessian,
                           std::vector<mfem::Vector>& out) const {
        const Field* c = UnrelaxedCorrectionKappa();
        AcousticChainToParameters(inv_rho_.Data().Size(), kappa_.Data().HostRead(),
                                  inv_rho_.Data().HostRead(),
                                  c ? c->Data().HostRead() : nullptr, s_vp, s_rho, hessian,
                                  out);
    }

    size_t MemoryUsage() const override;

    // =========================================================================
    // Velocities
    // =========================================================================

    /// Maximum P-wave velocity: max(sqrt(kappa * inv_rho))
    real_t GetMaxVelocity() const override { return MaxVp(0, kappa_.Size()); }
    real_t GetElementMaxVelocity(int e) const override {
        return MaxVp(this->ElementBegin(e), this->ElementBegin(e + 1));
    }

    /// Minimum velocity, at f0. Acoustic only has P-waves, so it is min(Vp).
    real_t GetMinVelocity() const override { return MinVp(0, kappa_.Size()); }
    real_t GetElementMinVelocity(int e) const override {
        return MinVp(this->ElementBegin(e), this->ElementBegin(e + 1));
    }

    // Stiffness integrator construction is performed by the free-function
    // CreateAcousticStiffnessIntegrator{2,3}D() in integ/StiffnessIntegratorFactory.hpp.

private:
    /// Over the GLL points [begin, end)
    real_t MaxVp(int begin, int end) const;
    real_t MinVp(int begin, int end) const;

    // Core acoustic properties
    Field kappa_;
    Field inv_rho_;

    // Optional attenuation (nullptr if not enabled)
    std::unique_ptr<Field> qkappa_;
    std::unique_ptr<Field> unrelaxed_correction_;  ///< c_i per GLL (κ_u / κ_user), once corrected
    real_t f0_ = 1.0;       ///< Reference frequency for Q fitting
    int n_units_ = 3;       ///< Number of SLS units
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ACOUSTIC_MATERIAL_HPP
