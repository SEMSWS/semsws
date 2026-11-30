// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicElasticMaterial.hpp
 * @brief Isotropic elastic material, 2D and 3D, with optional attenuation
 *
 * When attenuation is enabled (HasAttenuation() == true), the material also
 * stores Qkappa, Qmu fields and attenuation parameters (f0, n_units).
 */

#ifndef SEM_ISOTROPIC_ELASTIC_MATERIAL_HPP
#define SEM_ISOTROPIC_ELASTIC_MATERIAL_HPP

#include "config/ConfigError.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/IsotropicChainRule.hpp"
#include <memory>

namespace SEM {

struct MaterialConfig;

/**
 * @class IsotropicElasticMaterialT
 * @brief Isotropic elastic material with optional attenuation
 *
 * Core properties: kappa (bulk modulus), lambda, mu, rho, with
 * kappa = lambda + mu in 2D (plane strain) and lambda + (2/3) mu in 3D.
 * Optional attenuation: Qkappa, Qmu, f0, n_units (when HasAttenuation() == true)
 */
template <int Dim>
class IsotropicElasticMaterialT : public ElasticMaterialBaseT<Dim> {
public:
    using Field = MaterialFieldT<Dim>;

    /// Zero-initialized fields
    IsotropicElasticMaterialT(int ne, int ngll);

    /// The material a configuration describes, its moduli unrelaxed when it
    /// attenuates.
    static std::unique_ptr<IsotropicElasticMaterialT> FromConfig(
        const MaterialConfig& config,
        mfem::ParFiniteElementSpace& fes,
        const mfem::IntegrationRule& ir);

    MaterialType GetType() const override { return MaterialType::IsotropicElastic; }

    // =========================================================================
    // Elastic property access
    // =========================================================================

    const Field& Kappa() const override { return kappa_; }
    const Field& Mu() const override { return mu_; }
    const Field& Rho() const override { return rho_; }

    Field& Kappa() override { return kappa_; }
    Field& Mu() override { return mu_; }
    Field& Rho() override { return rho_; }

    /// Lambda (Lamé's first parameter) - isotropic specific
    const Field& Lambda() const { return lambda_; }
    Field& Lambda() { return lambda_; }

    /// Compute kappa from lambda and mu (call after lambda/mu are set)
    void ComputeKappaFromLambdaMu();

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

    /// Q factor for shear modulus (only valid if HasAttenuation())
    const Field& Qmu() const override {
        SEM_CONFIG_REQUIRE(qmu_, "Qmu not available - attenuation not enabled");
        return *qmu_;
    }
    Field& Qmu() override {
        SEM_CONFIG_REQUIRE(qmu_, "Qmu not available - attenuation not enabled");
        return *qmu_;
    }

    /// Reference frequency for Q fitting (Hz)
    real_t AttenuationF0() const override { return f0_; }

    /// Number of SLS units (N_SLS)
    int AttenuationNumUnits() const override { return n_units_; }

    /// Representative Q (first GLL point value, for diagnostics)
    real_t AttenuationQkappa() const override {
        return (qkappa_ && qkappa_->Size() > 0) ? qkappa_->Data().HostRead()[0] : 0.0;
    }
    real_t AttenuationQmu() const override {
        return (qmu_ && qmu_->Size() > 0) ? qmu_->Data().HostRead()[0] : 0.0;
    }

    /// Allocate the Q fields
    void AllocateAttenuationFields(real_t f0, int n_units);

    /// Apply attenuation correction to kappa and mu (unrelaxed moduli)
    void ApplyAttenuationCorrection();

    /// Per-GLL c_κ = κ_u / κ_user (populated in ApplyAttenuationCorrection
    /// from Q_κ; nullptr when attenuation is disabled).
    const Field* UnrelaxedCorrectionKappa() const override {
        return unrelaxed_correction_kappa_.get();
    }

    /// Per-GLL c_μ = μ_u / μ_user (populated from Q_μ; nullptr otherwise).
    const Field* UnrelaxedCorrectionMu() const override {
        return unrelaxed_correction_mu_.get();
    }

    /// The parameters a model of this medium is written in, and the
    /// sensitivity kernels' raw sums (dJ/dlambda_U, dJ/dmu_U, dJ/drho at fixed
    /// moduli; host, SI) taken to them -- with `hessian`, the pseudo-Hessian's
    /// sums to theirs. IsotropicChainRule.hpp.
    std::vector<std::string> ParameterNames() const { return IsotropicElasticParameterNames(); }
    void ChainToParameters(const real_t* k_lam, const real_t* k_mu, const real_t* k_rho,
                           bool hessian, std::vector<mfem::Vector>& out) const {
        const Field* ck = UnrelaxedCorrectionKappa();
        const Field* cm = UnrelaxedCorrectionMu();
        ElasticChainToParameters<Dim>(rho_.Data().Size(), lambda_.Data().HostRead(),
                                      mu_.Data().HostRead(), rho_.Data().HostRead(),
                                      ck ? ck->Data().HostRead() : nullptr,
                                      cm ? cm->Data().HostRead() : nullptr,
                                      k_lam, k_mu, k_rho, hessian, out);
    }

    size_t MemoryUsage() const override;

    // =========================================================================
    // Velocities
    // =========================================================================

    /// Maximum P-wave velocity: max(sqrt((lambda + 2*mu) / rho))
    real_t GetMaxVelocity() const override { return MaxVp(0, rho_.Size()); }
    real_t GetElementMaxVelocity(int e) const override {
        return MaxVp(this->ElementBegin(e), this->ElementBegin(e + 1));
    }

    /// Minimum S-wave velocity at f0: min(sqrt(mu / rho))
    real_t GetMinVelocity() const override { return MinVs(0, rho_.Size()); }
    real_t GetElementMinVelocity(int e) const override {
        return MinVs(this->ElementBegin(e), this->ElementBegin(e + 1));
    }

    // Stiffness integrator construction is performed by the free-function
    // CreateElasticStiffnessIntegrator{2,3}D() in integ/StiffnessIntegratorFactory.hpp.

private:
    /// Over the GLL points [begin, end)
    real_t MaxVp(int begin, int end) const;
    real_t MinVs(int begin, int end) const;

    // Core elastic properties
    Field kappa_;
    Field lambda_;
    Field mu_;
    Field rho_;

    // Optional attenuation (nullptr if not enabled)
    std::unique_ptr<Field> qkappa_;
    std::unique_ptr<Field> qmu_;
    std::unique_ptr<Field> unrelaxed_correction_kappa_;  ///< c_κ per GLL, once corrected
    std::unique_ptr<Field> unrelaxed_correction_mu_;     ///< c_μ per GLL, once corrected
    real_t f0_ = 1.0;       ///< Reference frequency for Q fitting
    int n_units_ = 3;       ///< Number of SLS units
};

}  // namespace SEM

#endif  // SEM_ISOTROPIC_ELASTIC_MATERIAL_HPP
