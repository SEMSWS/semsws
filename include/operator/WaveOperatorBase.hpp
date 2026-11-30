// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WaveOperatorBase.hpp
 * @brief What the elastic and acoustic operators share, in 2D and 3D
 */

#ifndef SEM_OPERATOR_WAVE_OPERATOR_BASE_HPP
#define SEM_OPERATOR_WAVE_OPERATOR_BASE_HPP

#include "operator/WaveOperator.hpp"
#include "integ/SEMIntegrators.hpp"
#include "operator/OceanLoad.hpp"

#include <functional>

namespace SEM {

/**
 * @class WaveOperatorBase
 * @brief Intermediate base class with common wave operator implementation
 *
 * The dimension is the mesh's: nothing here is written per dimension, the
 * ocean load, which is a 3D idea, apart. Provides shared functionality for:
 * - Diagonal mass matrix assembly
 * - The Cerjan sponge
 * - Explicit time stepping
 * - Memory management
 *
 * Derived classes only need to implement:
 * - SetupMass() - call AssembleDiagonalMass() with appropriate coefficient
 * - SetupStiffness() - create physics-specific integrators
 * - PrintInfo() - custom information output
 */
class WaveOperatorBase : public WaveOperator {
public:
    /**
     * @brief Construct base operator
     * @param fes Finite element space
     * @param order Polynomial order
     */
    WaveOperatorBase(ParFiniteElementSpace& fes, int order);

    // -------------------------------------------------------------------------
    // WaveOperator interface - common implementations
    // -------------------------------------------------------------------------

    WaveOperator& SetupSource(PointSourceCollection& source) override;

    void ExplicitSolve(const ParGridFunction& u,
                       const ParGridFunction& dudt,
                       ParGridFunction& dudt2,
                       real_t dt) override;

    /**
     * @brief Set time step for viscoelastic integrator
     * @param dt Time step
     *
     * CRITICAL: Must be called BEFORE SetupStiffness() when using viscoelasticity.
     * EnableAttenuation() uses dt to compute Crank-Nicolson coefficients.
     * If dt=0, all viscoelastic effects become zero.
     */
    void SetTimeStep(real_t dt) { dt_ = dt; }

    /// Solve in scaled units (simulation.scaling): the diagonal mass is
    /// divided by `mass_unit` and every modulus by `stiffness_unit`, both
    /// powers of two. Must be called before SetupMass / SetupStiffness.
    void SetUnits(real_t mass_unit, real_t stiffness_unit) {
        inv_mass_unit_ = real_t(1) / mass_unit;
        inv_stiffness_unit_ = real_t(1) / stiffness_unit;
    }

    /**
     * @brief Initialize device memory for all components
     *
     * Call after SetupMass/SetupStiffness are complete.
     * Enables and syncs device memory for:
     * - All domain integrators (geometry, DOFs, material params)
     * - Mass matrix (M_inv_)
     * - RHS workspace
     */
    void DeviceInit() override;

    // -------------------------------------------------------------------------
    // GPU kernel helper methods (must be public for CUDA extended lambda)
    // -------------------------------------------------------------------------

    /**
     * @brief Assemble domain contribution to RHS via domain_integs_
     * @param u Input displacement field
     *
     * Sums the action of all registered domain integrators into rhs_.
     * Note: Must be public for CUDA extended lambda compatibility.
     */
    void AssembleDomainRHS(const ParGridFunction& u);

    /// dudt2 = M^-1 rhs, and the ocean load's rescaling of the normal
    /// component at the wet nodes. Public for nvcc.
    void ApplyInverseMass(ParGridFunction& dudt2);

    /// The ocean's part of ApplyInverseMass, public for nvcc. Rescale: the
    /// normal acceleration at the wet nodes, after an inversion that carried
    /// nothing. Save, StepEnd: around an inversion that carried the end of
    /// the step, the wet nodes' velocity before it, then their a and v
    /// again from the rescaled acceleration, as the scheme would have formed
    /// them (v + weight a, then the taper).
    void RescaleOceanNormal(ParGridFunction& dudt2);
    void SaveOceanVelocity(const ParGridFunction& v);
    void OceanStepEnd(ParGridFunction& v, real_t weight, ParGridFunction& dudt2);

    /**
     * @brief Stage A of ExplicitSolve: assemble rhs_ = -K·u + source on
     *        LDOF (not summed over ranks yet, no mass inversion).
     *
     * After this call, `rhs_` holds the per-rank raw right-hand side with
     * contributions from stiffness and source terms. External callers (e.g.
     * CoupledSimulationFacade) may then scatter additional contributions
     * (fluid-solid coupling surface integrals) into `rhs_` via `Rhs()`
     * before invoking `FinalizeAndApplyMass`.
     *
     * Splitting ExplicitSolve this way lets the facade reproduce the
     * "rhs += stiffness + source + coupling → sum over ranks →
     * M⁻¹" ordering. For non-coupled callers, `ExplicitSolve` calls
     * this + `FinalizeAndApplyMass` back-to-back, preserving the old
     * monolithic behaviour exactly.
     */
    void AssemblePreCouplingRHS(const ParGridFunction& u, real_t dt) override;

    /**
     * @brief Stage B of ExplicitSolve: sum `rhs_` over ranks (in place,
     *        SharedDofSum), then `dudt2 = M⁻¹ · rhs_`.
     *
     * Consumes whatever is in `rhs_` at the time of call — stiffness +
     * source + any facade-added contributions. Must be called after
     * `AssemblePreCouplingRHS` (and any external RHS contributions).
     */
    void FinalizeAndApplyMass(const ParGridFunction& dudt,
                              ParGridFunction& dudt2) override;

    /**
     * @brief Access `rhs_` between Stage A and Stage B so that external
     *        boundary-integral contributions can be scattered into it.
     *
     * Valid only between `AssemblePreCouplingRHS` and `FinalizeAndApplyMass`
     * calls. The returned ParGridFunction is also a `mfem::Vector&`, so it
     * can be passed directly to `FluidSolidInterface::Apply*RHS` overloads
     * that take `Vector&`.
     */
    ParGridFunction& Rhs() { return *rhs_; }
    const ParGridFunction& Rhs() const { return *rhs_; }
    ParGridFunction*       RhsPtr() override { return rhs_.get(); }
    const ParGridFunction* RhsPtr() const override { return rhs_.get(); }

    /**
     * @brief Hand over a water column to add to the diagonal mass.
     *
     * Set before SetupMass. The operator does not know what an ocean is; the
     * simulation layer, which does, supplies a callback that fills a scalar
     * vector with the mass of the water over each node and a vector field
     * with the surface normal there. On a vector field the water acts on the
     * normal component only: the diagonal keeps the solid's mass, and
     * ApplyInverseMass rescales the normal acceleration at wet nodes by
     * M / (M + M_w), as SPECFEM3D_GLOBE's compute_coupling_ocean does.
     */
    void SetOceanLoad(std::function<OceanLoadReport(Vector&, Vector&)> load) {
        ocean_load_ = std::move(load);
    }

    /// What the ocean came to, after SetupMass. Zeroed if there was none.
    const OceanLoadReport& OceanLoad() const { return ocean_report_; }

    /**
     * @brief Access the pre-inverted diagonal mass as a ParGridFunction.
     *
     * Read-only view; used by fluid-solid coupling to add boundary-integral
     * contributions to the acceleration AFTER ExplicitSolve has written
     * `a = M^-1 · (source - K·u)`. Callers compute
     * `a[i] += M_inv[i] · iface_rhs[i]` element-wise to keep the Newmark
     * step second-order accurate at the interface.
     */
    const ParGridFunction& InverseMassDiagonal() const { return *M_inv_; }
    const ParGridFunction* InverseMassDiagonalPtr() const override {
        return M_inv_.get();
    }

    // -------------------------------------------------------------------------
    // Mass assembly (must be public for CUDA extended lambda)
    // -------------------------------------------------------------------------

    /**
     * @brief Assemble diagonal mass matrix with given coefficient
     * @param coef Coefficient at GLL points (rho for elastic, 1/kappa for acoustic)
     *
     * After calling, M_inv_ contains the inverted mass matrix.
     * Note: Must be public for CUDA extended lambda compatibility.
     */
    void AssembleDiagonalMass(const Vector& coef);

    /**
     * @brief Setup Cerjan multiplicative taper
     * @param config Damping configuration (alpha in per cent per step)
     */
    void SetupCerjanTaper(const DampingConfig& config);

    const DampingConfig* SpongeConfig() const override {
        return has_cerjan_taper_ ? &damping_config_ : nullptr;
    }

    /**
     * @brief Apply Cerjan taper to all state vectors (GPU-portable)
     */
    void ApplyCerjanTaper(ParGridFunction& u, ParGridFunction& dudt,
                           ParGridFunction& dudt2) override;

    void UntaperBoundary(const std::set<int>& bdr_attrs) override;

protected:
    /// GLL points of this rank's elements; the moduli are vectors over them.
    int NumPoints() const;

    /// The sponge's lines of PrintInfo.
    void PrintSponge(std::ostream& os) const;

    int order_;

    std::unique_ptr<ParGridFunction> M_inv_;   // Inverse mass (diagonal)

    /**
     * @brief Fills a scalar vector with the water column's mass, or null.
     *
     * A callback rather than the options themselves, so that the operator does
     * not need to know what an ocean is or where a bathymetry file lives; the
     * simulation layer, which does, hands over the one thing the mass matrix
     * needs. Called once, during assembly.
     */
    std::function<OceanLoadReport(Vector&, Vector&)> ocean_load_;
    OceanLoadReport ocean_report_;

    /// Wet nodes of a vector field: three vdofs each (x, y, z).
    Array<int> ocean_vdofs_;
    /// Per wet node: M/(M+M_w) - 1, then the unit normal (nx, ny, nz).
    Vector ocean_coef_;
    /// The wet vdofs' velocity before a carrying inversion (SaveOceanVelocity).
    Vector ocean_v_;
    int ocean_nodes_ = 0;

    // RHS workspace
    std::unique_ptr<ParGridFunction> rhs_;

    // Time step (used by viscoelastic integrator)
    real_t dt_ = 0.0;
    real_t inv_mass_unit_ = 1.0;       ///< see SetUnits
    real_t inv_stiffness_unit_ = 1.0;  ///< see SetUnits

    // Damping configuration (stored for PrintInfo/summary)
    DampingConfig damping_config_;

    // Cerjan taper vector (same size as u, stored on device for GPU kernels)
    std::unique_ptr<ParGridFunction> cerjan_taper_;

    // External source
    PointSourceCollection* source_ = nullptr;
    /// The point sources' RHS kept apart from rhs_ while a fluid relaxes
    /// it (AssemblePreCouplingRHS), and added after the relaxation.
    std::unique_ptr<ParGridFunction> source_rhs_;
    bool source_apart_ = false;
};

}  // namespace SEM

#endif  // SEM_OPERATOR_WAVE_OPERATOR_BASE_HPP
