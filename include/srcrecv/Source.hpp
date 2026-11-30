// SPDX-License-Identifier: GPL-3.0-or-later
// Source.hpp — point source classes (single force, moment tensor) and
// collection manager. Sources are batch-located via PointFinder; only the
// owning rank allocates shape functions, DOFs, and STF.

#ifndef SEM_SOURCE_HPP
#define SEM_SOURCE_HPP

#include <mfem.hpp>
#include <memory>
#include <vector>
#include <string>

#include "material/Material.hpp"
#include "config/ConfigTypes.hpp"
#include "util/SurfaceProjector.hpp"

namespace SEM {


using namespace mfem;

class ReceiverData;

// =============================================================================
// SourceTimeFunction
// =============================================================================

/**
 * @class SourceTimeFunction
 * @brief Source time function storage
 *
 * Stores source time function values as a DenseMatrix [nt x ncomp]
 * where ncomp is the number of force components.
 */
class SourceTimeFunction {
public:
    SourceTimeFunction() = default;

    /**
     * @brief Construct from dense matrix
     * @param stf Source time function [nt x ncomp]
     * @param dt Time step
     */
    SourceTimeFunction(const DenseMatrix& stf, real_t dt);

    /**
     * @brief Construct from time vector and values
     * @param times Time values [nt]
     * @param values Function values [nt x ncomp]
     */
    SourceTimeFunction(const Vector& times, const DenseMatrix& values);

    /**
     * @brief Construct single-component Ricker wavelet
     * @param f0 Dominant frequency (Hz)
     * @param t0 Time shift
     * @param dt Time step
     * @param nt Number of time steps
     * @param amplitude Amplitude scaling
     */
    static SourceTimeFunction Ricker(real_t f0, real_t t0, real_t dt, int nt,
                                     real_t amplitude = 1.0);

    /**
     * @brief Construct single-component Gaussian wavelet
     */
    static SourceTimeFunction Gaussian(real_t f0, real_t t0, real_t dt, int nt,
                                       real_t amplitude = 1.0);

    /**
     * @brief Factory from wavelet configuration
     * @param config Wavelet configuration
     * @param nt Number of time steps
     * @param dt Time step
     * @return Source time function (single component)
     */
    static SourceTimeFunction FromConfig(
        const SourceConfig::WaveletConfig& config,
        int nt, real_t dt);

    /**
     * @brief Samples taken at src_t0 + k src_dt, put on the grid t0 + i dt,
     * i < nt.
     *
     * The same grid is copied; the same dt a whole number of steps away is
     * moved sample for sample; anything else is resampled (Lanczos, a = 3).
     * Zero outside the record.
     */
    static std::vector<real_t> OnGrid(const std::vector<real_t>& samples,
                                      real_t src_dt, real_t src_t0,
                                      int nt, real_t dt, real_t t0);

    /**
     * @brief Load from external ASCII file
     * @param filepath Path to STF file
     * @param dt_sim Simulation time step
     * @param nt_sim Number of simulation time steps
     * @return Source time function
     *
     * File format (2 columns, whitespace separated):
     *   time [s]    amplitude
     *   0.0000      0.000000e+00
     *   0.0001      1.234568e-05
     *   ...
     *
     * - Lines starting with '#' are comments
     * - Empty lines are ignored
     * - First column: time in seconds
     * - Second column: amplitude value
     * - File must have at least nt_sim samples
     * - Warning if file dt differs from simulation dt
     */
    static SourceTimeFunction FromExternalFile(
        const std::string& filepath,
        real_t dt_sim,
        int nt_sim);

    /// Convert a pressure-wavelet STF to the phi-source (acoustic phi-u_s
    /// formulation, recorded pressure P = -d^2 phi/dt^2). Applies, per
    /// component, phi = \int\int (-stf) dt dt via cumulative trapezoidal
    /// integration of the demeaned input (the mean is what a raw double
    /// integral turns into a ramp; nothing is removed from the integrals, so
    /// the phi-source starts at zero with the wavelet).
    /// Only used for acoustic sources in inversion / misfit_only mode.
    void ApplyPhiIntegration();

    /// Get value at time step for all components
    void GetValue(int step, Vector& value) const;

    /// Get value at time step for single component
    real_t GetValue(int step, int component) const;

    /// Get reference to underlying data
    const DenseMatrix& Data() const { return stf_; }
    DenseMatrix& Data() { return stf_; }

    /// Query
    int NumTimeSteps() const { return nt_; }
    int NumComponents() const { return ncomp_; }
    real_t DeltaT() const { return dt_; }

    /// Check if initialized
    bool IsValid() const { return nt_ > 0; }

    /// Release STF data (for non-local sources to save memory)
    void Clear() { stf_.SetSize(0, 0); nt_ = 0; ncomp_ = 0; }

private:
    DenseMatrix stf_;  // [nt x ncomp]
    real_t dt_ = 0.0;
    int nt_ = 0;
    int ncomp_ = 0;
};


// =============================================================================
// PointSourceBase
// =============================================================================

/**
 * @class PointSourceBase
 * @brief Base class for point sources
 *
 * Stores source metadata (position, id). Location and shape functions are set by
 * PointSourceCollection::Setup() after batch PointFinder.
 * Only local sources (owning rank) have shape_, source_dofs_, stf_ allocated.
 *
 * Workflow:
 *   1. Constructor — stores only position and id (lightweight, all ranks)
 *   2. SetLocation() — called by Setup() with batch PointFinder results
 *   3. ComputeShapeFunctions() — called by Setup() for local sources only
 *   4. PointSourceCollection::SetSTF() — for local sources only (zero allocation on non-local)
 */
class PointSourceBase {
public:
    PointSourceBase(int id, ParFiniteElementSpace* fes,
                    const Vector& position);

    virtual ~PointSourceBase() = default;

    /**
     * @brief Append this source's injection terms to the collection's pack
     *
     * A source adds `weight * stf(step, column)` to `rhs[vdof]`, once per
     * term. Terms are appended in the order the source adds them, which on
     * the host is the order PointSourceCollection::Assemble sums them in.
     * `column` indexes this source's own STF columns. Called on the owning
     * rank only, at setup, never in the time loop.
     */
    virtual void AppendTerms(std::vector<int>& vdof,
                             std::vector<real_t>& weight,
                             std::vector<int>& column) const = 0;

    /// Called by PointSourceCollection::Setup() to set location from batch PointFinder
    void SetLocation(int elem, int owner_rank, const Vector& ref_pos, bool is_local);

    /// Compute shape functions at source location (called by Setup for local sources)
    void ComputeShapeFunctions();

    /// Take a station's location and interpolation as they are.
    void SetLocation(const ReceiverData& station);

    /// The STF this source will inject. Meaningful only on the owning rank,
    /// since SetSTF is called for local sources alone.
    const SourceTimeFunction& GetSTF() const { return stf_; }

    /// Called after Setup() for acoustic sources to scale shape by 1/kappa
    virtual void ApplyAcousticScaling() {}

    /// The largest nodal term this source adds at any step, max |STF| times
    /// the largest entry of its load vector. 0 on a rank that does not own it.
    /// What simulation.scaling takes the amplitude unit from.
    virtual real_t PeakLoad() const;

    /// Get config source ID
    /// The id this source carries from the input (HDF5 `@id` or YAML), used to
    /// suffix output filenames. **Not a handle**: PointSourceCollection
    /// addresses sources by registration index (`GetSource(i)`), and the input
    /// id is 1-based against a 0-based index, so the two differ by
    /// construction. Never look a source up by this.
    int ExternalId() const { return external_id_; }

    /// Check if source is on this rank
    bool IsLocal() const { return is_local_; }

    /// Whether the location is known: after Setup, or a station's own.
    bool IsLocated() const { return is_found_; }

    /// Whether the source is divided by a modulus (an acoustic one, by kappa),
    /// so that PointSourceCollection::SubtractMassScaledSource removes it.
    /// The same on every rank.
    virtual bool IsModulusScaled() const { return false; }

    /// Get physical position
    const Vector& Position() const { return position_; }

    /// Get reference position
    const Vector& RefPosition() const { return ref_position_; }

    /// Get element index
    int ElementIndex() const { return elem_; }

    /// Enable GPU memory for source data (only meaningful for local sources)
    virtual void EnableDevice() {
        if (!is_local_) return;
        shape_.UseDevice(true);
        source_dofs_.GetMemory().UseDevice(true);
    }

    /// Force host→device sync for source data (only meaningful for local sources)
    virtual void SyncToDevice() {
        if (!is_local_) return;
        shape_.Read();
        source_dofs_.Read();
    }

protected:
    // The STF is set and scaled through PointSourceCollection only, so that
    // the collection's packed copy of it can never go stale.
    friend class PointSourceCollection;
    void SetSTF(SourceTimeFunction&& stf) { stf_ = std::move(stf); }
    void ScaleAmplitude(real_t s) { stf_.Data() *= s; }

    int external_id_;
    ParFiniteElementSpace* fes_;
    Vector position_;
    Vector ref_position_;
    SourceTimeFunction stf_;  // Only allocated for local sources (set via SetSTF after Setup)

    Array<int> source_dofs_;  // Only allocated for local sources
    Vector shape_;            // Only allocated for local sources
    int elem_ = -1;
    int owner_rank_ = -1;
    bool is_found_ = false;
    bool is_local_ = false;
    int dim_ = 0;
    int ndof_ = 0;
};


// =============================================================================
// SingleForceSource
// =============================================================================

/**
 * @class SingleForceSource
 * @brief Single force source for elastic or acoustic media
 *
 * For elastic: applies force in each direction (ncomp = dim)
 * For acoustic: applies pressure source (ncomp = 1)
 */
class SingleForceSource : public PointSourceBase {
public:
    /// Construct single force source (elastic)
    SingleForceSource(int id, ParFiniteElementSpace* fes,
                      const Vector& position);

    /// Construct acoustic source (2D) — kappa stored for post-Setup scaling
    SingleForceSource(int id, ParFiniteElementSpace* fes,
                      const Vector& position,
                      const MaterialField& kappa);

    /// Construct acoustic source (3D) — kappa stored for post-Setup scaling
    SingleForceSource(int id, ParFiniteElementSpace* fes,
                      const Vector& position,
                      const MaterialField3D& kappa);

    void AppendTerms(std::vector<int>& vdof, std::vector<real_t>& weight,
                     std::vector<int>& column) const override;
    void ApplyAcousticScaling() override;

    /// Acoustic only — the elastic branch is a force with no modulus scaling,
    /// so `dF/dm = 0` and there is nothing to remove.
    bool IsModulusScaled() const override { return is_acoustic_; }

private:
    bool is_acoustic_ = false;
    /// kappa at the GLL points, [ngllx, nglly, (ngllz,) ne] with x fastest;
    /// non-owning, for post-Setup scaling. One layout for both dimensions:
    /// in 2D the z extent is 1.
    const mfem::Vector* kappa_ = nullptr;
    int kappa_n_[3] = {0, 0, 1};
};


// =============================================================================
// GaugeForceSource
// =============================================================================

/**
 * @class GaugeForceSource
 * @brief The transpose of a DAS channel's recording: point forces w_m at the
 *        gauge's points x_m, one scalar STF for all of them.
 *
 * The channel is sum_m w_m . u(x_m), recorded on each rank as the terms it
 * holds, sample = sum_j field[vdofs[j]] * weights[j] (ReceiverArray). Its
 * transpose adds weights[j] * stf(t) to rhs[vdofs[j]] on the same ranks: every
 * rank that holds some of the gauge injects its part, so a gauge across a
 * partition seam forces on both sides, and the assembly adds the copies of a
 * shared dof as it adds the recording's parts.
 */
class GaugeForceSource : public PointSourceBase {
public:
    /// @a channel located, its terms cached (ReceiverArray::Setup).
    GaugeForceSource(int id, ParFiniteElementSpace* fes, const ReceiverData& channel);

    void AppendTerms(std::vector<int>& vdof, std::vector<real_t>& weight,
                     std::vector<int>& column) const override;
};


// =============================================================================
// MomentTensorSource
// =============================================================================

/**
 * @class MomentTensorSource
 * @brief Moment tensor source for earthquake simulation
 *
 * Applies equivalent body forces from moment tensor.
 */
class MomentTensorSource : public PointSourceBase {
public:
    MomentTensorSource(int id, ParFiniteElementSpace* fes,
                       const Vector& position,
                       const DenseMatrix& moment);

    void AppendTerms(std::vector<int>& vdof, std::vector<real_t>& weight,
                     std::vector<int>& column) const override;
    real_t PeakLoad() const override;

    /// Compute equivalent forces (called by Setup for local sources)
    void ComputeEquivalentForces();

private:
    DenseMatrix moment_;
    Vector equivalent_force_;  // Pre-computed force vector (local only, host)
};


// =============================================================================
// PointSourceCollection
// =============================================================================

/**
 * @class PointSourceCollection
 * @brief Manager for multiple point sources (batch PointFinder pattern)
 *
 * Workflow:
 *   1. Add*() — register sources (stores position + id only, no PointFinder, no STF)
 *   2. Setup() — one batch PointFinder, compute shape/DOF for local sources only
 *   3. Caller sets STF for local sources via SetSTF(i, ...)
 *   4. Assemble() — inject sources into RHS, all of them in one forall
 *
 * FromConfig*() factory methods handle Add + Setup + SetSTF internally.
 */
class PointSourceCollection {
public:
    /// Constructor with communicator by value (avoids dangling pointer issues)
    explicit PointSourceCollection(ParFiniteElementSpace* fes, MPI_Comm comm);

    // =========================================================================
    // Factory methods from configuration
    // =========================================================================

    /// `parent` is the mesh whose boundary names a `relative_to` is resolved
    /// against. Null means `fes`'s own mesh, which is right for a single-physics
    /// run; a coupled run must pass the parent, because a `ParSubMesh` carries
    /// none of the names and the fluid-solid interface is the parent's boundary.
    static std::unique_ptr<PointSourceCollection> FromConfig(
        const SourceConfig::Config2D& config,
        ParFiniteElementSpace* fes,
        int nt, real_t dt, MPI_Comm comm,
        const ParMesh* parent = nullptr, Ray ray = Ray::LastAxis);

    static std::unique_ptr<PointSourceCollection> FromConfig(
        const SourceConfig::Config3D& config,
        ParFiniteElementSpace* fes,
        int nt, real_t dt, MPI_Comm comm,
        const ParMesh* parent = nullptr, Ray ray = Ray::LastAxis);

    /// `phi_integrate` (acoustic inversion / misfit_only only): convert each
    /// pressure source's STF from a pressure wavelet to the phi-source via
    /// SourceTimeFunction::ApplyPhiIntegration (\int\int (-stf) dt dt). The FWI
    /// driver supplies a plain pressure wavelet.
    static std::unique_ptr<PointSourceCollection> FromConfigAcoustic(
        const SourceConfig::Config2D& config,
        ParFiniteElementSpace* fes,
        const MaterialField& kappa,
        int nt, real_t dt, MPI_Comm comm, bool phi_integrate = false,
        const ParMesh* parent = nullptr, Ray ray = Ray::LastAxis);

    static std::unique_ptr<PointSourceCollection> FromConfigAcoustic(
        const SourceConfig::Config3D& config,
        ParFiniteElementSpace* fes,
        const MaterialField3D& kappa,
        int nt, real_t dt, MPI_Comm comm, bool phi_integrate = false,
        const ParMesh* parent = nullptr, Ray ray = Ray::LastAxis);

    // =========================================================================
    // Source registration (Phase 1: no PointFinder)
    // =========================================================================

    /// Register single force source (elastic)
    /// `external_id` is carried through to output filenames (see ExternalId).
    /// The handle is the registration index: the i-th AddXxx call is
    /// GetSource(i).
    void AddSingleForce(int external_id, const Vector& position);

    /// Register single force source for acoustic. Overloaded on the
    /// bulk-modulus field's dimension so the factory can be one template
    /// rather than a 2D copy and a 3D copy.
    void AddSingleForceAcoustic(int id, const Vector& position,
                                const MaterialField& kappa);
    void AddSingleForceAcoustic(int id, const Vector& position,
                                const MaterialField3D& kappa);

    /// Register moment tensor source
    void AddMomentTensor(int id, const Vector& position,
                         const DenseMatrix& moment);

    /// Register a force at a located station, the transpose of what it
    /// records: its interpolation weights on its dofs, one STF column per
    /// component. Not searched for again, and not moved off an element face as
    /// Setup moves a source: that is for sources that read basis gradients,
    /// and here it would be the transpose of another point's recording.
    void AddStationForce(int external_id, const ReceiverData& station);

    /// Register the transpose of a located DAS channel (GaugeForceSource):
    /// local on every rank that holds some of its gauge, each of which is
    /// given the channel's STF.
    void AddChannelForce(int external_id, const ReceiverData& channel);

    // =========================================================================
    // Setup (Phase 2: batch PointFinder + local-only initialization)
    // =========================================================================

    /**
     * @brief Locate all registered sources and initialize local ones
     *
     * One batch PointFinder::FindPoints() for all sources not located yet
     * (AddStationForce's are).
     * Local sources: compute shape functions.
     * Non-local sources: remain lightweight (position + id only).
     * Must be called after all Add*() calls.
     * After Setup(), caller sets STF for local sources via SetSTF().
     */
    void Setup();

    /// Set source i's STF (registration index; local sources only).
    void SetSTF(int i, SourceTimeFunction stf);

    // =========================================================================
    // Runtime methods
    // =========================================================================

    /**
     * @brief Add every active source's term at `step` to `rhs`
     *
     * One forall over the packed terms of all local sources (or of the one
     * set by SetActiveSource), host and device alike. The pack is built at
     * the first call after Setup, SetSTF or ScaleAmplitude, so a step
     * allocates nothing and copies nothing between host and device. On the
     * host the terms are summed in the order the per-source loop summed
     * them; on a device AtomicAdd orders the adds to one dof arbitrarily,
     * which changes the sum by rounding only.
     */
    void Assemble(int step, ParGridFunction& rhs);

    /**
     * @brief Subtract `M^{-1} F(step)` from a copy of the forward acceleration
     *
     * The acoustic sensitivity kernels differentiate `kappa`, and an acoustic
     * source reaches `kappa` too — `ApplyAcousticScaling` divides the shape
     * function by it — so `dJ/dkappa` contracts the adjoint field against the
     * *internal* force rather than against `M a`. The two differ by exactly the
     * injected force, and `Q_KERNEL.md` section 10 shows the difference is
     * `a - M^{-1} F`. `kappa` cancels in the ratio:
     *
     *     M_jj = m_j/kappa,  F_j = N_j s/kappa  =>  (M^-1 F)_j = N_j s / m_j
     *
     * Every active modulus-scaled source's terms, filtered by
     * `SetActiveSource` exactly as `Assemble` is, so the shot whose kernel is
     * being accumulated is the shot whose source is removed; a no-op for
     * anything not modulus-scaled, which is every elastic source. Only the
     * sources' dofs are touched: `field[d] += l_d`, `l_d` the sum of the
     * terms at `d` over every rank that holds a copy of it, as the assembly
     * (P^T, then P) summed `F` there. A rank whose source has a dof on a
     * partition seam sends its sums to the ranks holding a copy, point to
     * point; nothing else is exchanged.
     *
     * @param step   forward step the field was produced at, the operator's
     *               round(t/dt). Take it from the caller's own forward
     *               bookkeeping — for the adjoint sweep that is
     *               `AdjointSimulation::current_forward_step_`. The operator's
     *               internal step counter is **not** it: the adjoint sweep
     *               drives the same operator and overwrites it every step.
     * @param m_inv  inverse diagonal mass, LDOF-indexed like `field`
     * @param field  modified in place; must not be the live state vector
     *
     * Collective over the ranks of the seams; the plan of who sends what is
     * built at the first call after Setup, collectively.
     */
    void SubtractMassScaledSource(int step, const Vector& m_inv, Vector& field);

    /// Whether an active source is modulus-scaled, so that
    /// SubtractMassScaledSource does anything. The same on every rank.
    bool HasModulusScaledSource() const;

    /// The acceleration `a` of the state at step `step` less M^-1 F: what a
    /// perturbation of the mass contracts against (Q_KERNEL.md section 10).
    /// `a` itself, not copied, when no active source is modulus-scaled or the
    /// operator has no lumped mass (`m_inv` null); `scratch` otherwise.
    /// Collective. `step` is the STF index, the operator's round(t/dt).
    const Vector& InternalAcceleration(int step, const Vector* m_inv, const Vector& a,
                                       Vector& scratch);

    /// Reset all sources (clear for new simulation)
    void Reset();

    /// Restrict assembly to a single source (used by AdjointSimulation's
    /// per-source loop). Forward simulation runs all sources together.
    /// Restrict firing to one source, by **registration index** — the same
    /// number GetSource() takes, not the external id.
    void SetActiveSource(int index);

    /// Clear active source filter so all sources contribute again.
    void ClearActiveSource();

    /// Initialize (alias for Reset for legacy compatibility)
    void Init() { Reset(); }

    /// Number of sources
    int NumSources() const { return static_cast<int>(sources_.size()); }

    /// The largest PeakLoad of the sources on this rank (0 if none).
    real_t PeakLoad() const;

    /// Multiply every source time function by `s` (simulation.scaling).
    void ScaleAmplitude(real_t s);

    /// Get source by index
    PointSourceBase* GetSource(int i) { return sources_[i].get(); }
    const PointSourceBase* GetSource(int i) const { return sources_[i].get(); }

    /// Enable GPU memory for all local sources
    void EnableDevice() {
        for (auto& src : sources_) {
            src->EnableDevice();
        }
    }

    /// Force host→device sync for all local sources
    void SyncToDevice() {
        for (auto& src : sources_) {
            src->SyncToDevice();
        }
    }

private:
    void PackInjection();

    ParFiniteElementSpace* fes_;
    MPI_Comm comm_;  // Store by value to avoid dangling pointer
    std::vector<std::unique_ptr<PointSourceBase>> sources_;
    int active_source_index_ = -1;  // -1 = all sources active (default)
    bool setup_done_ = false;

    /// Every local source's injection terms, packed once for Assemble.
    struct InjectionPack {
        Array<int> vdof;          ///< Dof each term adds to [nterm]
        Vector weight;            ///< Spatial weight of each term [nterm]
        Array<int> column;        ///< STF column of each term [nterm]
        Vector stf;               ///< Samples, step-major [nt][ncol]
        std::vector<int> begin;   ///< Source i's terms at [begin[i], begin[i+1])
        std::vector<char> live;   ///< Whether any sample at a step is nonzero [nt]
        int ncol = 0;             ///< STF columns of all local sources
        int nt = 0;               ///< Steps held; later steps inject nothing
        bool ready = false;
    };
    InjectionPack pack_;

    /// SubtractMassScaledSource's terms: the modulus-scaled sources' pack
    /// terms grouped by the dof they reach, and the sums at the dofs a
    /// partition seam shares. Fixed by the sources' dofs, so built once after
    /// Setup; the pack's samples are read at every call.
    struct MassScaledPlan {
        Array<int> dof;        ///< Dofs the correction reaches here [nd]
        Array<int> begin;      ///< dof k's terms at term[begin[k], begin[k+1])
        Array<int> term;       ///< Pack term indices, in source order per dof
        Array<int> source;     ///< Registration index of each such term
        Array<int> recv_begin; ///< dof k's received sums at recv_slot[...]
        Array<int> recv_slot;  ///< Index into recv, in rank order per dof
        Array<int> send;       ///< dof index k of each sum sent, rank by rank
        std::vector<int> send_rank, send_count, recv_rank, recv_count;
        Vector sum, send_buf, recv;
        bool ready = false;
    };
    MassScaledPlan mass_;
    void PlanMassScaled();
};


}  // namespace SEM

#endif  // SEM_SOURCE_HPP
