// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSource.hpp
 * @brief Adjoint source construction for FWI
 *
 * Records at the observed stations, asks the misfit (srcrecv/Misfit.hpp) for J
 * and its adjoint density, and injects that density time-reversed at the same
 * positions:
 *   "l2_waveform":  J = 0.5 * Σ_r ∫ w * |obs - syn|² dt
 *   "normalized_correlation": J = 0.5 * Σ_r ∫ (syn/||syn|| - obs/||obs||)² * w * dt
 *   "vanrossum":    J = Σ_r Σ_c the van Rossum distance, the trace's positive
 *                   and negative parts smoothed by a causal exponential of
 *                   time constant tau and compared in L2 (VanRossumMisfit.hpp)
 *   "cc_pair":      correlations between stations (CCPairMisfit.hpp)
 *
 * Uses composition: wraps existing PointSourceCollection for injection.
 */

#ifndef SEM_ADJOINT_SOURCE_HPP
#define SEM_ADJOINT_SOURCE_HPP

#include <mfem.hpp>
#include <memory>
#include <string>
#include <vector>
#include "common/Types.hpp"
#include "srcrecv/Misfit.hpp"
#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"

namespace SEM {

using mfem::real_t;
using mfem::Vector;
using mfem::DenseMatrix;
using mfem::ParFiniteElementSpace;
using mfem::ParGridFunction;

class CCPairMisfit;

/**
 * @brief Adjoint source for FWI
 *
 * Workflow:
 * 1. SetObservedData() / SetCCObservedData() — the observed data
 * 2. CreateForwardReceivers() — build ReceiverArray at observed positions
 * 3. (run forward, record with ReceiverArray)
 * 4. ComputeResidual() — the misfit value, and what its adjoint needs
 * 5. BuildAdjointSources() — time-reversed adjoint density as point sources
 * 6. GetSourceCollection() — pass to adjoint WaveOperator
 */
class AdjointSource {
public:
    AdjointSource(ParFiniteElementSpace* fes, MPI_Comm comm,
                  DomainType domain,
                  const std::string& misfit_type = "l2_waveform");
    ~AdjointSource();
    AdjointSource(const AdjointSource&) = delete;   // misfit_ reads options_
    AdjointSource& operator=(const AdjointSource&) = delete;

    /**
     * @brief Configure the cosine taper applied to each end of the adjoint
     *        source (`inversion.adjoint_taper`).
     *
     * The taper stops the injected STF from starting abruptly at the first
     * sample of the backward sweep, which is the time-reversed *end* of the
     * record. For the trace-domain misfits it is applied as a **data weight**,
     * multiplying `observed.weight` wherever J and dJ/ds read it, so the
     * accumulated kernel stays the exact gradient of the reported misfit.
     *
     * The kernel is the exact gradient with the taper off as well, the
     * record's ends included (test_adjoint_record_end.py); the taper is there
     * for the data, whose ends a misfit should not weigh abruptly.
     *
     * cc_pair is unaffected: its adjoint source is tapered directly, as before.
     *
     * @param enabled  false disables the taper regardless of `fraction`
     * @param fraction taper length at each end, as a fraction of the record
     */
    void SetAdjointTaper(bool enabled, real_t fraction);

    /**
     * @brief Take a pressure (`PS`) residual into the adjoint unchanged.
     *
     * By default a `PS` channel goes through +d²/dt²: the adjoint field is then
     * that of the displacement potential φ, as the pure-acoustic path wants.
     * The coupled inversion instead solves the adjoint of the pressure
     * formulation (Cao et al. 2022, GJI 229, eq. 14), whose source is the
     * pressure residual itself; that system has the structure of the φ-u_s
     * forward and runs on the same step, and keeps the double time-derivative
     * -- and the noise it amplifies -- out of the adjoint source. The kernel
     * then contracts with the adjoint acceleration, see
     * CoupledAdjointSimulation.
     */
    void SetPressureAdjointIdentity(bool on) { pressure_identity_ = on; }


    /// Time constant (s), polarity split, normalisation and amplitude weight
    /// of misfit_type vanrossum (`inversion.vanrossum_tau`,
    /// `vanrossum_polarity_split`, `vanrossum_normalization: self`,
    /// `vanrossum_amplitude_weight`, `vanrossum_normalize_unit: window`).
    /// See srcrecv/VanRossumMisfit.hpp.
    void SetVanRossum(real_t tau, bool polarity_split, bool self_normalize = false,
                      real_t amplitude_weight = 0, bool per_window = false);

    /// misfit_type envelope on normalised envelopes (`inversion.envelope_normalize`).
    /// See srcrecv/EnvelopeMisfit.hpp.
    void SetEnvelopeNormalize(bool on) { options_.envelope_normalize = on; }
    /// cc_pair's correlations each divided by their own weighted norm
    /// (`inversion.cc_pair_normalize`, srcrecv/CCUnitCorrelation.hpp), so
    /// that J compares shapes alone. Refused for any other misfit.
    void SetCCPairNormalize(bool on);

    /// A constant every reported J, adjoint source and Gauss-Newton product
    /// is multiplied by (inversion.misfit_scale). The forward run is untouched;
    /// it is there so that a misfit with physical units -- l2_waveform in the
    /// data's units squared, cc_pair in s^2 -- gives kernels a float can hold.
    /// Double, because 1/J can be past FLT_MAX. The L2 sidecar is not scaled.
    void SetMisfitScale(double scale);

    /**
     * @brief Leave out of J and of the adjoint source every trace whose
     *        weighted observed energy is below `rel` times the largest of the
     *        shot (`inversion.energy_floor_rel`; 0, the default, keeps all).
     *
     * For the misfits that normalise each trace by its own energy --
     * normalized_correlation (per receiver, its components jointly) and
     * vanrossum (per component). They give a trace with 1e-16 of the peak
     * amplitude the same weight in J as the strongest, and so an adjoint
     * source 1e15 times larger: in single precision the strong stations'
     * share of the adjoint field is then lost under the weak ones'. The
     * reference is the observed data, sum_t w d^2 dt with the end taper, so
     * which traces are left out does not change with the model. Other
     * misfits ignore it.
     */
    void SetEnergyFloor(real_t rel);

    /**
     * @brief Weight every channel of type `type` by `scale` in J and in the
     * adjoint source alike (l2_waveform only).
     *
     * The per-data-type weight of a joint inversion: hydrophone pressure and
     * OBS motion differ by orders of magnitude, so each type is normalised by
     * its own observed energy (eq. 13 of Cao et al. 2022, one weight per data
     * type). Scaling J and the forcing together keeps the kernel the exact
     * gradient of the misfit reported.
     */
    void SetTypeScale(ReceiverType type, real_t scale);

    /// Σ over this rank's channels of type `type` of ½ Σ_t taper(t) d_obs² dt,
    /// reduced over all ranks: the observed energy a type weight is the
    /// inverse of, under the end taper J has (SetAdjointTaper).
    double ObservedEnergy(ReceiverType type) const;

    /// After ComputeLinearizedResidual, for a trace misfit: dJ_lin / d(J v)
    /// at observed channel i, as a density in time ([nt x ncomp], the
    /// derivative divided by dt), misfit_scale in it. What the adjoint
    /// pipeline turns into gn_hvp's adjoint source, before the pipeline; so
    /// sum_t g(t) . (J v)(t) dt = 2 J_lin. Empty on a rank not holding i.
    DenseMatrix LinearizedDataGradient(int i) const;

    /**
     * @brief Set observed data for this source
     */
    void SetObservedData(const ObservedData& observed);

    /**
     * @brief Set observed cross-correlations (misfit_type "cc_pair").
     *
     * Mutually exclusive with SetObservedData: a CC bundle carries no traces,
     * and ObservedData's reader rejects channel-less receiver groups.
     * `split_by_domain` keeps only the endpoints this source's domain records
     * (PS in a fluid, motion in a solid): the coupled run's two sides.
     */
    void SetCCObservedData(const CCObservedData& cc, bool split_by_domain = false);

    /**
     * @brief The other side's stations, for a cc_pair run split across two
     *        fields (the coupled fluid and solid).
     *
     * With SetCCObservedData(cc, true), each side's source takes a pair's
     * partner trace from
     * `background` (or `born`, in the linearised residual) when the partner is
     * on the other side. A pair across the interface counts once, on the side
     * of its first endpoint. Null leaves a single-field run as it was.
     */
    void SetCCPeer(const ReceiverArray* background, const ReceiverArray* born = nullptr);

    /// cc_pair_normalize: refuse what cannot be normalised -- a noise model,
    /// and a weighted pair with a zero observed correlation -- once the rows
    /// are read (CCObservedData::FetchOwnedRows), before the forward run.
    void CheckCCObserved() const;

    /**
     * @brief ReceiverArray at the misfit's points, for forward recording: one
     * receiver per observed channel, or, for cc_pair, per distinct (station,
     * channel) of the endpoints -- a station correlated on several components
     * appears once, since ReceiverArray records the whole vector anyway.
     *
     * @param fes Finite element space
     * @param comm MPI communicator pointer
     * @param domain Domain type (Fluid for acoustic)
     * @param nt Number of time steps
     * @param dt Time step
     * @return ReceiverArray ready for Record() calls during forward
     */
    std::unique_ptr<ReceiverArray> CreateForwardReceivers(
        const ParFiniteElementSpace& fes, MPI_Comm comm,
        DomainType domain, int nt, real_t dt);

    /**
     * @brief The misfit of the recorded synthetics (MPI_Allreduced), leaving
     * the misfit what BuildAdjointSources() needs.
     */
    double ComputeResidual(const ReceiverArray& receivers);

    /**
     * @brief The misfit linearised about `background` along `born`, for a
     *        Gauss-Newton Hessian-vector product.
     *
     * `born` holds the scattered traces dd = J v, recorded by receivers
     * built like `background`'s (CreateForwardReceivers). The adjoint source
     * the following BuildAdjointSources() makes is that of J^T H_d dd, H_d the
     * misfit's Gauss-Newton Hessian in data space:
     *
     *   l2_waveform  r = -dd (the obs - syn convention with the data at zero),
     *                H_d = W, the data weight with the taper and type scale.
     *   cc_pair      dC = du_A * u_B + u_A * du_B, the first-order change of
     *                each correlation, and the adjoint source is the cc_pair
     *                one of dC against the background traces; H_d = W on the
     *                lag axis, or the noise model's precision matrix, whose
     *                likelihood is quadratic in the residual.
     *   normalized_correlation
     *                the residual s/|s| - d/|d| changes by P dd,
     *                P = (I - s^ s^T W) / |s| (s^ = s/|s|, |.| the W norm),
     *                so H_d = W P P = W (I - s^ s^T W) / |s|^2.
     *   vanrossum    H_d = R^T R per component, R the first-order change
     *                of the smoothed polarity parts (VanRossumGaussNewton).
     *
     * Returns 1/2 dd^T H_d dd, reduced over all ranks, so the kernel K = H v
     * satisfies <v, K> = 2 x the returned value. Every H_d is positive
     * semi-definite, and each equals the misfit's full Hessian where the
     * residual is zero.
     *
     * The observed data enter only through their weights (and, for
     * normalized_correlation and vanrossum, the rule that a trace with no
     * observed energy contributes nothing); nothing about ComputeResidual()
     * changes.
     */
    double ComputeLinearizedResidual(const ReceiverArray& background,
                                     const ReceiverArray& born);

    /**
     * @brief Build adjoint sources from the time-reversed adjoint density
     *
     * Creates PointSourceCollection with the misfit's time-reversed adjoint
     * density as source time functions at each of `receivers`' stations,
     * CreateForwardReceivers()' array: the located rows that recorded the
     * traces, transposed (PointSourceCollection::AddStationForce).
     *
     * Acoustic and elastic alike: one `SingleForceSource` per observed
     * channel, carrying the residual through the adjoint pipeline. No modulus
     * enters -- the acoustic kernel is checked against a finite difference in
     * `test_acoustic_kernel_fd.py` with this formulation, so a kappa factor
     * here would be a second one.
     *
     * @param nt Number of time steps
     * @param dt Time step
     */
    void BuildAdjointSources(int nt, real_t dt, const ReceiverArray& receivers);

    /**
     * @brief Get the adjoint PointSourceCollection for injection
     */
    PointSourceCollection* GetSourceCollection() { return sources_.get(); }

    /**
     * @brief Get last computed misfit value
     */
    double MisfitValue() const { return misfit_value_; }

    /**
     * @brief Diagnostic L2 misfit, computed in parallel to MisfitValue() for
     * any misfit kind. NEVER used for adjoint source seeding — exposed only
     * so the driver can log it alongside the primary misfit. For the
     * `l2_waveform` kind this equals MisfitValue() exactly.
     */
    double L2MisfitValue() const { return l2_misfit_value_; }

    /// cc_pair: the residual correlation per pair, empty where this rank does
    /// not hold the pair, and whether this rank counts pair `m` in J -- it
    /// records the pair's first endpoint on this side. Exactly one rank (and
    /// side) does. For tests.
    const std::vector<std::vector<real_t>>& CCResiduals() const;
    bool CCCounted(int m) const;

    /// Apply the (δm/δu)^* time-operator in place for the given receiver
    /// measurement type. Exposed for unit testing.
    ///   Displacement / Gradient → identity
    ///   Velocity                 → -d/dt   (central, one-sided at boundaries)
    ///   Acceleration / Pressure  → +d²/dt² (3-point, zero at boundaries)
    static void ApplyTimeOperator(std::vector<real_t>& x, real_t dt,
                                  ReceiverType recv_type);

private:
    ParFiniteElementSpace* fes_;
    MPI_Comm comm_;
    std::string misfit_type_;
    MisfitOptions options_;
    std::unique_ptr<Misfit> misfit_;
    bool pressure_identity_ = false;   // SetPressureAdjointIdentity
    const ObservedData* observed_ = nullptr;
    std::unique_ptr<PointSourceCollection> sources_;

    CCPairMisfit& CC() const;

    /// Sum the ranks' shares into misfit_value_ and l2_misfit_value_.
    double Reduce(double local, double local_l2);

    /// Column c of the density through time-operator -> time-reverse ->
    /// negate, into column c of `stf`.
    void ApplyAdjointPipeline(const AdjointDensity& d, int c, ReceiverType recv_type,
                              DenseMatrix& stf) const;

    // double, not real_t, and deliberately so in a single-precision build.
    // The misfit is a sum of tens of thousands of squared residuals whose
    // differences are what an inversion reads: a finite-difference probe of
    // the kernel takes J(m+h) - J(m-h), and a line search compares two J's
    // that differ in the fourth digit. Accumulated in float the sum carries an
    // absolute floor around 1e-5 relative, which swamps both. The wavefield
    // stays in real_t; only this scalar and its reduction are widened.
    double misfit_value_ = 0.0;
    double l2_misfit_value_ = 0.0;   // diagnostic, never feeds adjoint
};

}  // namespace SEM

#endif  // SEM_ADJOINT_SOURCE_HPP
