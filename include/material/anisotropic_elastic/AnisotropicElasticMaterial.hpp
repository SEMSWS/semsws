// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicElasticMaterial.hpp
 * @brief Elastic materials with a general stiffness tensor, 2D and 3D
 *
 * The stiffness is held as the independent Voigt moduli per GLL point, in
 * SPECFEM's numbering:
 *
 *   3D  1 = xx, 2 = yy, 3 = zz, 4 = yz, 5 = xz, 6 = xy; the 21 moduli
 *       c11 c12 c13 c14 c15 c16 c22 ... c66, the upper triangle row by row
 *   2D  the x-z plane of the same numbering with SPECFEM2D's z read as the
 *       mesh's y (the vertical): 1 = xx, 3 = yy, 5 = xy, the six moduli
 *       c11 c13 c15 c33 c35 c55, again the upper triangle row by row
 *
 * with the shear strains engineering (twice the tensor components), so that
 * sigma_I = sum_J c_IJ e_J. Files, config keys and kernels use these names,
 * so a SPECFEM model reads across unchanged. An isotropic medium is c_II =
 * lambda + 2 mu for the normal I, c_IJ = lambda between two normal ones,
 * c_II = mu for the shear I, every other modulus zero.
 *
 * Positive definiteness is checked at load in the Kelvin form, and the CFL
 * and points-per-wavelength velocities are bounds on every phase velocity
 * (KelvinForm.hpp); both the same in 2D and 3D.
 *
 * Attenuation acts through the nearest isotropic medium: Q_kappa and Q_mu
 * shift its bulk and shear parts to their unrelaxed values (Attenuation,
 * ApplyAttenuationCorrection).
 */

#ifndef SEM_ANISOTROPIC_ELASTIC_MATERIAL_HPP
#define SEM_ANISOTROPIC_ELASTIC_MATERIAL_HPP

#include "config/ConfigError.hpp"
#include "common/AnisotropicModuli.hpp"
#include "material/ADIOS2IO.hpp"
#include "material/ElasticMaterialBase.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

struct MaterialConfig;

/// The isotropic medium nearest to a stiffness in the tensor (Kelvin,
/// Frobenius) norm -- the projection of Fedorov (1968) and Browaeys & Chevrot
/// (2004). With J the volumetric projector and K = I - J the deviatoric one,
/// C_iso = dim kappa J + 2 mu K, kappa = J::C / dim and mu = K::C / (2 (n - 1)),
/// n the Kelvin size (3 in 2D, 6 in 3D). In the Voigt moduli:
///   2D  kappa = (c11 + c33 + 2 c13) / 4
///       mu    = (c11 + c33 - 2 c13 + 4 c55) / 8
///   3D  kappa = (c11 + c22 + c33 + 2 (c12 + c13 + c23)) / 9
///       mu    = (c11 + c22 + c33 - (c12 + c13 + c23) + 3 (c44 + c55 + c66)) / 15
/// and lambda = kappa - 2 mu / dim. `c` is in AnisotropicModuliNames(dim)
/// order.
void NearestIsotropic(const real_t* c, int dim, real_t& lambda, real_t& mu);

/// The 2D call.
inline void NearestIsotropic2D(const real_t c[6], real_t& lambda, real_t& mu) {
    NearestIsotropic(c, 2, lambda, mu);
}

/// The rotation from the local frame at mesh point x on a globe -- x = east,
/// y = north, z = up, the vertical radial as for the receivers' ZNE -- to the
/// mesh's xyz: r (row-major) has those three directions as its columns.
void LocalFrameRotation(const double x[3], double r[9]);

template <int Dim>
class AnisotropicElasticMaterialT : public ElasticMaterialBaseT<Dim> {
public:
    using Field = MaterialFieldT<Dim>;
    static constexpr int kModuli = AnisotropicModuliCount(Dim);

    /// Q for kappa and mu at every point, f0 and the number of units; none
    /// for a medium that does not attenuate.
    struct Attenuation {
        std::unique_ptr<Field> qkappa, qmu;
        real_t f0 = 0;
        int n_units = 0;
    };

    /// A medium given in `param`'s parameters (AnisotropicParameterNames,
    /// rho last), with azimuth_reference `ref_deg`: the moduli are computed
    /// from them, and the parameters are kept for the export, the kernels'
    /// chain rule and a Born perturbation (Parameterization.hpp).
    ///
    /// `positions`, when not empty, are the GLL points' mesh coordinates on a
    /// globe (3 per point): the parameters are then in each point's local
    /// frame (LocalFrameRotation) -- x = east, y = north, z = up, as on a box
    /// -- and the moduli the solver uses are turned into xyz point by point,
    /// so that everything a user writes or reads stays local; the parameters,
    /// their export, their kernels and a Born perturbation are all local, and
    /// only the moduli are not.
    ///
    /// Aborts if any point is not positive definite or has rho <= 0.
    ///
    /// With `attenuation` the medium is not finished until
    /// ApplyAttenuationCorrection: the moduli are made unrelaxed and their
    /// bounds computed in one pass over the points.
    AnisotropicElasticMaterialT(const std::string& param, double ref_deg,
                                std::vector<Field> params,
                                std::vector<real_t> positions = {},
                                Attenuation attenuation = {});

    static std::unique_ptr<AnisotropicElasticMaterialT> FromConfig(
        const MaterialConfig& config,
        mfem::ParFiniteElementSpace& fes,
        const mfem::IntegrationRule& ir);

    MaterialType GetType() const override { return MaterialType::AnisotropicElastic; }

    /// Modulus `k` in AnisotropicModuliNames(Dim) order.
    const Field& C(int k) const { return Held(c_[k], "the moduli"); }

    const Field& Rho() const override { return Held(rho_, "rho"); }
    Field& Rho() override { return rho_; }

    // ---- The user's parameterization -------------------------------------

    /// "voigt", "thomsen" or "azimuthal".
    const std::string& Parameterization() const { return param_; }
    /// AnisotropicParameterNames(Parameterization(), Dim), rho last.
    std::vector<std::string> ParameterNames() const;
    int NumParameters() const;
    /// Parameter j (for voigt the moduli themselves, then rho).
    const Field& Parameter(int j) const;

    /// dc/dp at GLL point i: kModuli x NumParameters(), row-major. The
    /// moduli are the solver's (xyz), the parameters the user's (local on a
    /// globe), so the frame's rotation is part of it.
    void ParameterJacobian(int i, double* jac) const;

    /// The moduli kernels taken to the parameters: out[j] = sum_k dc_k/dp_j
    /// kc[k] (+ krho for rho). With `squared`, the squares of the
    /// coefficients instead, sum_k (dc_k/dp_j)^2 kc[k] (+ krho), the diagonal
    /// pseudo-Hessian's chain rule. kc has kModuli arrays.
    /// With `local_moduli`, kc are kernels of the moduli in the local frame
    /// of each point rather than in xyz, and the local Jacobian is used: the
    /// globe's kernels are accumulated that way (AnisotropicElasticSensitivity3D).
    void ChainToParameters(const std::vector<const real_t*>& kc, const real_t* krho,
                           bool squared, std::vector<mfem::Vector>& out,
                           bool local_moduli = false) const;

    /// Whether the parameters are in each point's local frame, on a globe,
    /// rather than in the mesh's own axes; and that frame's rotation
    /// local -> xyz at GLL point i (row-major).
    bool HasLocalFrame() const { return !positions_.empty(); }
    void LocalFrame(int i, double r[9]) const;

    /// kappa and mu of the nearest isotropic medium, for code that reports a
    /// single modulus. Nothing that computes a wavefield or a kernel reads them.
    const Field& Kappa() const override { return Held(kappa_, "kappa"); }
    const Field& Mu() const override { return Held(mu_, "mu"); }
    Field& Kappa() override { return kappa_; }
    Field& Mu() override { return mu_; }

    size_t MemoryUsage() const override;

    /// The moduli go whatever the use: the integrator has them in its own
    /// layout and units, and what reads them after setup reads none. A forward
    /// run lets everything else go too. A gradient keeps Q, the corrections
    /// and the relaxing kappa and mu of an attenuating solid, the positions
    /// the local frames come from, and the parameters only where dc/dp
    /// depends on them.
    void ReleaseAfterSetup(MaterialUse use) override;

    // ---- Attenuation ------------------------------------------------------
    //
    // The nearest isotropic medium relaxes, the rest does not: kappa and mu
    // of C_iso take the isotropic solid's Generalized Zener response with
    // Qkappa and Qmu, and dC = C - C_iso stays elastic. The parameters are
    // the medium at the reference frequency f0, as an isotropic solid's vp
    // and vs are; ApplyAttenuationCorrection turns the moduli unrelaxed,
    //   C_U = C + (c_kappa - 1) kappa P_vol + 2 (c_mu - 1) mu P_dev,
    // with the isotropic solid's corrections c(Q), so that C_U's nearest
    // isotropic medium is (c_kappa kappa, c_mu mu) and dC is unchanged.

    bool HasAttenuation() const override { return attenuates_; }
    const Field& Qkappa() const override {
        SEM_CONFIG_REQUIRE(qkappa_, "anisotropic material: no Q, or released after setup");
        return *qkappa_;
    }
    const Field& Qmu() const override {
        SEM_CONFIG_REQUIRE(qmu_, "anisotropic material: no Q, or released after setup");
        return *qmu_;
    }
    Field& Qkappa() override { return *qkappa_; }
    Field& Qmu() override { return *qmu_; }
    const Field* UnrelaxedCorrectionKappa() const override { return corr_kappa_.get(); }
    const Field* UnrelaxedCorrectionMu() const override { return corr_mu_.get(); }
    real_t AttenuationF0() const override { return f0_; }
    int AttenuationNumUnits() const override { return n_units_; }
    /// Representative Q (the first GLL point's), for the diagnostics.
    real_t AttenuationQkappa() const override { return first_q_[0]; }
    real_t AttenuationQmu() const override { return first_q_[1]; }
    void ApplyAttenuationCorrection();

    /// Velocities for the CFL and points-per-wavelength checks, computed once
    /// at construction, the same way in 2D and 3D: rigorous upper and lower
    /// bounds on every phase velocity from the nearest isotropic medium and
    /// the spectral radius of the remainder (kelvin::VelocityBounds), so
    /// both checks err on the safe side.
    real_t GetMaxVelocity() const override;
    real_t GetMinVelocity() const override;
    real_t GetElementMinVelocity(int e) const override;
    real_t GetElementMaxVelocity(int e) const override;

private:
    /// A field still held: one ReleaseAfterSetup has let go is refused.
    const Field& Held(const Field& f, const char* what) const {
        SEM_CONFIG_REQUIRE(f.NumElements() == this->ne_, "anisotropic material: " << what
                           << " was released after setup");
        return f;
    }

    /// The nearest isotropic medium and the velocity bounds at every point;
    /// with @a shift the moduli are first made unrelaxed by corr_kappa_ and
    /// corr_mu_, in the same pass, and the lower bound stays the medium's at
    /// f0.
    void Initialize(bool shift = false);
    /// dc/dp in the parameters' own frame, before any rotation to xyz.
    void LocalJacobian(int i, double* jac) const;

    std::array<Field, kModuli> c_;
    Field rho_;
    std::string param_ = "voigt";
    /// param_ parsed, and its parameter count: what the per-point paths read.
    AnisoParam kind_ = AnisoParam::Voigt;
    int np_ = AnisotropicParameterCount("voigt", Dim);
    double ref_deg_ = 0.0;
    /// The parameters but rho, which rho_ is; empty for voigt (the moduli are
    /// the parameters).
    std::vector<Field> params_;
    std::vector<double> const_jac_;   ///< dc/dp when it does not depend on p
    std::vector<real_t> positions_;   ///< 3 per point on a globe, or empty
    bool attenuates_ = false;
    real_t first_q_[2] = {0, 0};      ///< the first point's Qkappa, Qmu
    std::unique_ptr<Field> qkappa_, qmu_;          ///< null without attenuation
    std::unique_ptr<Field> corr_kappa_, corr_mu_;  ///< c(Q), once corrected
    real_t f0_ = 0;
    int n_units_ = 0;
    Field kappa_;
    Field mu_;
    std::vector<real_t> elem_vmin_;
    std::vector<real_t> elem_vmax_;
};

using AnisotropicElasticMaterial = AnisotropicElasticMaterialT<2>;
using AnisotropicElasticMaterial3D = AnisotropicElasticMaterialT<3>;

/// Hand every parameter (the moduli for voigt) and rho to @a sink, each tagged
/// with its own name as the quantity, and 1/Q when the solid attenuates: the
/// files format=adios2 reads back and update_model steps with kernel_<name>.bp.
template <int Dim>
void ExportFields(const AnisotropicElasticMaterialT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink);

}  // namespace SEM

#endif  // SEM_ANISOTROPIC_ELASTIC_MATERIAL_HPP
