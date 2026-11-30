// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Receiver.hpp
 * @brief Modern receiver system for spectral element method
 *
 * This file provides receiver classes using MFEM data structures:
 * - ReceiverType: Enum for measurement types
 * - ReceiverData: Single receiver with recorded data
 * - ReceiverArray: Manager for multiple receivers
 *
 * Key features:
 * - All data stored in MFEM Vectors/DenseMatrix
 * - Automatic receiver location via FindPointsGSLIB
 * - MPI-aware recording and output
 * - HDF5 and text file I/O
 * - Clean interface with RAII
 */

#ifndef SEM_RECEIVER_HPP
#define SEM_RECEIVER_HPP

#include <mfem.hpp>
#include "common/Types.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/HDF5SourceReceiverWriter.hpp"
#include "srcrecv/TraceBundle.hpp"
#include <memory>
#include <vector>
#include <map>
#include <string>

namespace SEM {


using namespace mfem;

// Forward declarations
namespace ReceiverConfig {
    struct Config;
}

// ReceiverType, DomainType and their conversion functions are in common/Types.hpp


// =============================================================================
// ReceiverData
// =============================================================================

/**
 * @class ReceiverData
 * @brief Single receiver with recorded data
 *
 * Stores receiver location, metadata, and time series data.
 */
class ReceiverData {
public:
    ReceiverData() = default;

    /**
     * @brief Construct receiver
     * @param name Receiver name/identifier
     * @param position Physical position
     * @param type Measurement type
     * @param nt Number of time steps
     * @param dt Time step
     * @param ncomp Number of components
     */
    ReceiverData(const std::string& name,
                 const Vector& position,
                 ReceiverType type,
                 int nt, real_t dt, int ncomp);

    // -------------------------------------------------------------------------
    // Data access
    // -------------------------------------------------------------------------

    /// Get reference to recorded data [nt x ncomp]
    const DenseMatrix& Data() const { return data_; }
    DenseMatrix& Data() { return data_; }

    /// Set single time sample
    void SetSample(int step, const Vector& sample);

    /// Add to single time sample
    void AddSample(int step, const Vector& sample);

    /// Reset data to zero
    void ResetData();

    /// Resize data storage (called during Setup)
    void Resize(int nt, real_t dt);

    /// Allocate data storage (for local receivers only)
    void AllocateDataStorage();

    /// Check if data storage is allocated
    bool HasDataStorage() const;

    // -------------------------------------------------------------------------
    // Metadata access
    // -------------------------------------------------------------------------

    const std::string& Name() const { return name_; }
    ReceiverType Type() const { return type_; }
    const Vector& Position() const { return position_; }
    const Vector& RefPosition() const { return ref_position_; }

    /// How far above the boundary this station was asked to sit, when its
    /// config named one. `Position()` is where it ended up; this is what was
    /// asked for, and the two are not recoverable from each other -- an offset
    /// computed from a placed position and applied again only returns the same
    /// point. Written to the bundle so a later run can place it again, on this
    /// mesh or another one.
    real_t HeightAboveBoundary() const { return height_above_boundary_; }
    bool HasHeightAboveBoundary() const { return has_height_above_boundary_; }
    void SetHeightAboveBoundary(real_t h) {
        height_above_boundary_ = h;
        has_height_above_boundary_ = true;
    }

    int NumTimeSteps() const { return nt_; }
    int NumComponents() const { return ncomp_; }
    real_t DeltaT() const { return dt_; }

    /// Get global receiver ID
    int Id() const { return id_; }

    /// Set global receiver ID
    void SetId(int id) { id_ = id; }

    // -------------------------------------------------------------------------
    // Location info
    // -------------------------------------------------------------------------

    bool IsLocal() const { return is_local_; }
    int OwnerRank() const { return owner_rank_; }
    int ElementIndex() const { return elem_; }

    /// Set location info (called by ReceiverArray during setup)
    void SetLocation(int elem, int owner_rank, const Vector& ref_pos, bool is_local);

    // -------------------------------------------------------------------------
    // Cached interpolation data (for efficiency)
    // Shape functions and DOF indices are computed once during setup,
    // not recomputed every time step.
    // -------------------------------------------------------------------------

    /// Get cached shape function values at receiver position
    const Vector& CachedShape() const { return cached_shape_; }

    /// Get cached element DOF indices
    const Array<int>& CachedVDofs() const { return cached_vdofs_; }

    /// Cache interpolation data (shape functions and DOFs)
    void CacheInterpolation(const Vector& shape, const Array<int>& vdofs);

    // -------------------------------------------------------------------------
    // A DAS channel (receivers.das): a gauge, not a point
    // -------------------------------------------------------------------------

    /// The channel's gauge and operator; null for a station.
    const DasChannel* Das() const { return das_.get(); }
    void SetDas(std::shared_ptr<const DasChannel> das) { das_ = std::move(das); }

    /// The ranks other than the owner that hold some of the gauge's points.
    /// Each records its part of the channel; ReceiverArray::Save adds the
    /// parts into the owner's trace.
    const std::vector<int>& PartRanks() const { return part_ranks_; }
    void SetPartRanks(std::vector<int> ranks) { part_ranks_ = std::move(ranks); }

    /// The gauge points this rank holds: index into Das()->points, element,
    /// and reference coordinates (space_dim each).
    struct LocalPoint { int index; int elem; real_t ref[3]; };
    const std::vector<LocalPoint>& LocalPoints() const { return local_points_; }
    void SetLocalPoints(std::vector<LocalPoint> p) { local_points_ = std::move(p); }

    /// This rank's part of a channel as field indices and weights:
    /// sample = sum_j field[vdofs[j]] * weights[j].
    const std::vector<int>& TermVDofs() const { return term_vdofs_; }
    const std::vector<real_t>& TermWeights() const { return term_weights_; }
    void CacheTerms(std::vector<int> vdofs, std::vector<real_t> weights) {
        term_vdofs_ = std::move(vdofs);
        term_weights_ = std::move(weights);
    }

    // -------------------------------------------------------------------------
    // Weight for inversion
    // -------------------------------------------------------------------------

    /// The station's weight: the config's, or 0 for one an inversion's data
    /// weigh to zero throughout (AdjointSide), which nothing it records reaches.
    real_t Weight() const { return weight_; }
    void SetWeight(real_t w) { weight_ = w; }

private:
    std::string name_;
    Vector position_;
    Vector ref_position_;

    /// See HeightAboveBoundary(). Unset unless the config named a boundary.
    real_t height_above_boundary_ = 0.0;
    bool   has_height_above_boundary_ = false;
    ReceiverType type_;
    DenseMatrix data_;    // [nt x ncomp]

    int nt_ = 0;
    int ncomp_ = 0;
    real_t dt_ = 0.0;
    int elem_ = -1;
    int owner_rank_ = -1;
    bool is_local_ = false;
    int id_ = -1;  // Global receiver ID
    real_t weight_ = 1.0;

    // Cached interpolation data (computed once, used every time step)
    Vector cached_shape_;      // Shape function values at ref_position_
    Array<int> cached_vdofs_;  // Element DOF indices

    // A DAS channel's gauge, and this rank's part of it
    std::shared_ptr<const DasChannel> das_;
    std::vector<int> part_ranks_;
    std::vector<LocalPoint> local_points_;
    std::vector<int> term_vdofs_;
    std::vector<real_t> term_weights_;
};


// =============================================================================
// ReceiverArray
// =============================================================================

/**
 * @class ReceiverArray
 * @brief Manager for multiple receivers
 *
 * Handles receiver setup, recording, and output.
 */
class ReceiverArray {
public:
    /**
     * @brief Construct receiver array
     * @param fes Finite element space
     * @param comm MPI communicator
     * @param domain Domain type (Solid or Fluid)
     */
    ReceiverArray(const ParFiniteElementSpace& fes,
                  MPI_Comm comm,
                  DomainType domain);

    // -------------------------------------------------------------------------
    // Factory methods
    // -------------------------------------------------------------------------

    /**
     * @brief Create ReceiverArray from configuration
     * @param config Receiver configuration (Grid already expanded)
     * @param fes Finite element space
     * @param nt Number of time steps
     * @param dt Time step
     * @param comm MPI communicator
     * @param domain Domain type (Solid or Fluid)
     * @return Unique pointer to ReceiverArray
     */
    static std::unique_ptr<ReceiverArray> FromConfig(
        const ReceiverConfig::Config& config,
        const ParFiniteElementSpace& fes,
        int nt, real_t dt,
        MPI_Comm comm,
        DomainType domain = DomainType::Solid);


    // -------------------------------------------------------------------------
    // Programmatic setup (no file needed)
    // -------------------------------------------------------------------------

    /**
     * @brief Add a receiver programmatically
     * @param name Receiver name/identifier
     * @param position Physical position (2D or 3D)
     * @param type Measurement type
     * @param weight Optional weight (default 1.0)
     * @param height_above_boundary What the config asked for, when it named a
     *        boundary to measure from; null when it named none. Carried so the
     *        bundle can record it -- see ReceiverData::HeightAboveBoundary.
     *
     * Call Setup() after adding all receivers to finalize.
     */
    void AddReceiver(const std::string& name,
                     const Vector& position,
                     ReceiverType type,
                     real_t weight = 1.0,
                     const real_t* height_above_boundary = nullptr);

    /**
     * @brief Add one DAS channel: a gauge along a fibre, recorded as
     *        @a type (DasStrain or DasStrainRate). Solid domains only.
     *
     * A channel with a gauge point outside this array's mesh is dropped and
     * listed (SaveFilteredLog), as a station outside the mesh is; one whose
     * gauge reaches the water of a coupled run is refused (SetFluidSideMesh).
     */
    void AddDasChannel(std::shared_ptr<const DasChannel> channel, ReceiverType type);

    /**
     * @brief The whole mesh of a coupled run, whose fluid lies outside this
     *        (solid) array's mesh. A DAS gauge point this mesh does not hold
     *        and that mesh does is in the water, and Setup() refuses it with
     *        the reason; one that neither holds is outside the model, and its
     *        channel is dropped and listed as a station outside the mesh is.
     */
    void SetFluidSideMesh(mfem::ParMesh* whole) { fluid_side_ = whole; }

    /**
     * @brief Finalize receiver setup after AddReceiver() calls
     * @param nt Number of time steps
     * @param dt Time step
     *
     * Receivers whose position is outside the mesh are silently dropped
     * and logged to filtered_log_ (see SaveFilteredLog). This makes
     * coupled fluid-solid simulations work without per-receiver type
     * overrides — each submesh's array auto-keeps only the receivers
     * physically inside it.
     */
    void Setup(int nt, real_t dt);

    /**
     * @brief Record in SI from a run solved in scaled units
     *        (simulation.scaling): displacement-like samples are multiplied by
     *        `field_unit`, their first and second time derivatives by
     *        field_unit / time_unit and field_unit / time_unit^2. Powers of
     *        two, so the samples are the ones an unscaled run records.
     */
    void SetUnits(real_t field_unit, real_t time_unit) {
        unit_[0] = field_unit;
        unit_[1] = field_unit / time_unit;
        unit_[2] = field_unit / (time_unit * time_unit);
    }

    // -------------------------------------------------------------------------
    // Field registration
    // -------------------------------------------------------------------------

    /**
     * @brief Set field pointers for recording
     * @param u Displacement field
     * @param udot Velocity field (optional)
     * @param udot2 Acceleration field (optional)
     */
    void SetFields(ParGridFunction* u,
                   ParGridFunction* udot = nullptr,
                   ParGridFunction* udot2 = nullptr);

    // -------------------------------------------------------------------------
    // Recording
    // -------------------------------------------------------------------------

    /**
     * @brief Sample every local receiver at time step `step`
     * @param step Time step the fields are at, 0 <= step < nt; any order, so
     *        a recording that starts at a non-zero step lands where it belongs
     * @param buffer_steps Steps held on the device between copies to the host
     *        (0 = all steps). Host runs copy after every step, so the traces
     *        are current when Record returns and there is nothing to buffer.
     *
     * One packed pass per receiver type -- a single mfem::forall over all
     * local receiver components, the same code on host and device. Public
     * because it launches that forall (nvcc).
     */
    void Record(int step, int buffer_steps = 0);

    // -------------------------------------------------------------------------
    // Output
    // -------------------------------------------------------------------------

    /**
     * @brief Write vector traces in the local up/north/east triad.
     *
     * Seismograms are reported as vertical, north and east, not as components
     * of whatever Cartesian frame the mesh happens to use, so a spherical run
     * is unreadable against real data without this. The rotation happens at
     * output; the recorded data itself stays in the solver's frame.
     *
     * "Up" is the geocentric radial direction, matching SPECFEM. It is not
     * quite the local vertical a plumb line would give on an ellipsoid, and
     * SPECFEM's own sources note that the distinction is arguable; what
     * matters is that the two codes make the same choice, so their
     * seismograms can be compared component by component.
     *
     * Three-dimensional vector traces only. Scalars have no orientation, and
     * a two-dimensional run has no north.
     *
     * ASCII and HDF5 are rotated; HDF5 also records the frame on each vector
     * channel (`@frame`). SU is not, and the config refuses the pair.
     */
    void SetOutputFrameZNE(bool zne) { output_zne_ = zne; }
    bool OutputFrameIsZNE() const { return output_zne_; }

    /**
     * @brief Set output configuration for Save()
     * @param formats One or more of {"ascii", "hdf5", "su"}
     * @param outdir Output directory
     * @param filename Base filename (e.g., "seismograms"); required if hdf5/su in formats
     */
    void SetOutputConfig(const std::vector<std::string>& formats,
                         const std::string& outdir,
                         const std::string& filename);

    /** @brief Convenience overload for a single output format. */
    void SetOutputConfig(const std::string& format,
                         const std::string& outdir,
                         const std::string& filename);

    /**
     * @brief Register source descriptors to be embedded under
     *        `/shots/0000/sources/...` by the next HDF5 save. Has no
     *        effect on ASCII / SU output. Cleared by Init().
     *
     * Stage-5 self-roundtrip: a per-shot HDF5 file written by SEMSWS can
     * be re-read via the HDF5 input path, since both source metadata and
     * receiver waveforms live in the same file.
     */
    void SetOutputSourceContext(std::vector<HDF5SourceWriteEntry> sources);

    /// Write the HDF5 records on this grid (an observation file's: its t0,
    /// dt and sample count) rather than the run's, resampled band-limited;
    /// unset, the run's grid.
    void SetOutputGrid(real_t t0, real_t dt, int n) { out_t0_ = t0; out_dt_ = dt; out_n_ = n; }

    /// Set the input shot_id used for the internal `/shots/<NNNN>/` group key
    /// in HDF5 output. Defaults to 0 if never called.
    void SetShotId(int id) { shot_id_ = id; }

    /**
     * @brief Save receivers using the configured format
     * @param source_id Source identifier (used as filename suffix)
     * @param t0 Start time offset
     * @param source_pos Source position (for SU offset headers)
     */
    void Save(int source_id, real_t t0 = 0.0,
              const Vector* source_pos = nullptr);

    /**
     * @brief Add each DAS channel's parts, recorded on the ranks that hold
     *        some of its gauge, into its owner's trace. Collective.
     *
     * A gauge can cross a partition boundary, and the displacement at a point
     * is only on the rank that holds it, so each rank records the part of the
     * channel its points give and the parts are added once, after the run,
     * point to point. Save() calls it; a no-op once the parts are in.
     */
    void SumChannelParts();

    /**
     * @brief Save to text files
     * @param outdir Output directory
     * @param source_id Source identifier
     * @param t0 Start time offset
     */
    void SaveToTextFiles(const std::string& outdir,
                         int source_id,
                         real_t t0 = 0.0);

    // -------------------------------------------------------------------------
    // Query
    // -------------------------------------------------------------------------

    /// Total number of receivers
    int NumReceivers() const { return num_total_; }

    /// Number of receiver types
    int NumReceiverTypes() const { return static_cast<int>(receivers_.size()); }

    /// Get all receiver data (map by type)
    std::map<ReceiverType, std::vector<ReceiverData>>& GetAllReceivers();
    const std::map<ReceiverType, std::vector<ReceiverData>>& GetAllReceivers() const;

    /**
     * @brief The traces this rank asks for, from the ranks that own them.
     *
     * Collective on the array's communicator, every rank calling with the same
     * `type`; `want` is this rank's own list (ids of this array, possibly
     * empty, duplicates ignored). Each owner sends only what was asked of it,
     * point to point, so nothing is replicated that no rank needs -- the
     * exchange a cross-correlation pair split across ranks uses, and output
     * gathering (rank 0 asks for all). Leaves the receivers untouched; see
     * TraceBundle.hpp for the layout and the reasoning.
     */
    TraceBundle ExchangeTraces(ReceiverType type, const std::vector<int>& want) const;

    /// Every receiver id of one type, local or not, the same on every rank.
    std::vector<int> Ids(ReceiverType type) const;

    // -------------------------------------------------------------------------
    // Reset
    // -------------------------------------------------------------------------

    /// Reset all data to zero
    void ResetData();

    /// Clear all receivers
    void Init();

    // -------------------------------------------------------------------------
    // Recording buffers
    // -------------------------------------------------------------------------

    /// Move every buffered sample into the traces (a no-op on the host, where
    /// Record leaves nothing buffered). Call before reading Data() on a device.
    void FlushDeviceBuffer();

    /**
     * @brief Build the packed recording buffers ahead of the first Record
     * @param max_buffer_steps Steps held on the device (0 = all steps)
     *
     * Optional: Record builds them itself on first use. Calling it at setup
     * puts the allocation there rather than in the time loop.
     */
    void DeviceInit(int max_buffer_steps = 0);

private:
    void LocateReceivers();
    void RefuseDasPointsInTheFluid(const std::vector<int>& first,
                                   const Array<unsigned int>& code,
                                   const Vector& points);
    void LocateDasChannel(ReceiverData& rec, int first, int n,
                          const Array<unsigned int>& elem,
                          const Array<unsigned int>& code,
                          const Array<unsigned int>& proc,
                          const Vector& ref);
    void PrecomputeInterpolation();  // Cache shape functions and DOFs

    /// Every trace of every type, by type: on rank 0 all of them, elsewhere
    /// none. Collective. A separate value, so rank 0 holds the gathered set
    /// only while Save() writes it, and the receivers it does not own stay
    /// without storage (TraceBundle.hpp).
    using GatheredTraces = std::map<ReceiverType, TraceBundle>;
    GatheredTraces GatherTraces() const;

    /**
     * @brief Save to HDF5 file
     * @param traces Every trace, on rank 0 (GatherTraces)
     * @param outdir Output directory
     * @param filename Base filename
     * @param source_id Source identifier
     * @param overwrite Overwrite existing file
     * @param t0 Start time offset
     */
    void SaveToHDF5(const GatheredTraces& traces,
                    const std::string& outdir,
                    const std::string& filename,
                    int source_id,
                    bool overwrite = true,
                    real_t t0 = 0.0);

    /**
     * @brief Save to Seismic Unix (SU) format files
     * @param traces Every trace, on rank 0 (GatherTraces)
     * @param outdir Output directory
     * @param filename Base filename (e.g., "seismo")
     * @param source_id Source identifier
     * @param t0 Start time offset
     * @param source_pos Source position (optional, sets sx/sy/offset headers)
     *
     * Writes one .su file per ReceiverType per component.
     * Each trace in the file corresponds to one receiver.
     */
    void SaveToSU(const GatheredTraces& traces,
                  const std::string& outdir,
                  const std::string& filename,
                  int source_id,
                  real_t t0 = 0.0,
                  const Vector* source_pos = nullptr);

    struct RecordBuffer;
    void InitRecording(int max_buffer_steps);
    void CacheDasTerms(ReceiverData& rec);
    void PolishReference(int elem, const real_t* target, IntegrationPoint& ip) const;
    void FlushRecordBuffer(ReceiverType type, RecordBuffer& rb);
    ParGridFunction* RecordedField(ReceiverType type, real_t& unit) const;

    std::string GetSingleTraceName(const std::string& outdir,
                                   const ReceiverData& rec,
                                   int comp, int source_id) const;
    std::string GetSUFileName(const std::string& outdir,
                              const std::string& filename,
                              ReceiverType type,
                              int comp, int source_id) const;

    const ParFiniteElementSpace& fes_;
    MPI_Comm comm_;
    DomainType domain_;
    bool output_zne_ = false;
    mfem::ParMesh* fluid_side_ = nullptr;
    int local_rank_;
    int num_procs_;
    int space_dim_;

    std::map<ReceiverType, std::vector<ReceiverData>> receivers_;
    int num_total_ = 0;

    // Field pointers
    ParGridFunction* u_ = nullptr;
    ParGridFunction* udot_ = nullptr;
    ParGridFunction* udot2_ = nullptr;

    // SI units of u, udot, udot2 (SetUnits); 1 for an unscaled run
    real_t unit_[3] = {1.0, 1.0, 1.0};

    // Time parameters
    int nt_ = 0;
    real_t dt_ = 0.0;

    // Output configuration (set by SetOutputConfig)
    std::vector<std::string> output_formats_ = {"ascii"};
    std::string output_dir_ = "./results";
    std::string output_filename_ = "seismograms";

    // Source context for self-roundtrip HDF5 output (set by SetOutputSourceContext).
    // Empty → /shots/<shot_id_>/sources/ is omitted (legacy receiver-only output).
    std::vector<HDF5SourceWriteEntry> output_sources_;

    // Input shot_id used for /shots/<NNNN>/ group key in HDF5 output.
    // Set via SetShotId(); default 0 keeps backward-compat with legacy
    // single-shot pipelines.
    int shot_id_ = 0;

    // The grid the HDF5 records are written on (SetOutputGrid); out_n_ 0: the run's.
    real_t out_t0_ = 0.0;
    real_t out_dt_ = 0.0;
    int out_n_ = 0;

    // -------------------------------------------------------------------------
    // Recording buffers (per ReceiverType), packed over the local receivers
    // in receivers_[type] order
    // -------------------------------------------------------------------------
    //
    // Each sample column i (receiver r = i / ncomp, component c = i % ncomp)
    // is sum_j field[vdofs[j]] * weights[j] over j in [offsets[i],
    // offsets[i+1]): a station's shape values against one component's dofs,
    // or a DAS channel's terms.
    struct RecordBuffer {
        Vector weights;           ///< Term weights, negated for PS
        Array<int> vdofs;         ///< Field index of each term
        Array<int> offsets;       ///< Column i's terms at [offsets[i], offsets[i+1])
        Vector buffer;            ///< Samples [depth][num_local * ncomp]
        std::vector<int> steps;   ///< The step each filled slot holds [depth]
        std::vector<DenseMatrix*> traces;  ///< Where row r of a slot goes
        int num_local = 0;        ///< Receivers of this type recorded here
        int ncomp = 0;            ///< Components per receiver
        int depth = 0;            ///< Slots in buffer
        int filled = 0;           ///< Slots holding samples not yet in the traces
    };
    std::map<ReceiverType, RecordBuffer> record_;
    bool record_ready_ = false;

    /// The parts of DAS channels this rank records and does not own, by id.
    std::map<int, DenseMatrix> parts_;
    /// Parts recorded since they were last added to their owners' traces.
    bool parts_pending_ = false;

    // Filtered receivers log (incompatible domain types)
    struct FilteredEntry {
        std::string name;
        std::string type;
        std::string reason;
    };
    std::vector<FilteredEntry> filtered_log_;

public:
    /// Get filtered receivers log
    const std::vector<FilteredEntry>& GetFilteredLog() const { return filtered_log_; }

    /// Save filtered receivers to text file
    void SaveFilteredLog(const std::string& filepath) const;

    /**
     * @brief Say on stdout how many receivers were dropped, and where to look.
     *
     * The log file has always been written; nothing pointed at it. A station
     * that lands outside the mesh is removed and the run goes on, so the only
     * evidence was a file whose existence you had to already know about.
     * Prints nothing when nothing was dropped, and only from rank 0.
     */
    void ReportFilteredReceivers(const std::string& filepath) const;

    /// Check if any receivers were filtered
    bool HasFilteredReceivers() const { return !filtered_log_.empty(); }
};


// =============================================================================
// Utility Functions
// =============================================================================

/// Create 4-digit source ID string
inline std::string MakeSourceIdString(int source_id) {
    char buffer[8];
    snprintf(buffer, sizeof(buffer), "%04d", source_id);
    return std::string(buffer);
}

}  // namespace SEM

#endif  // SEM_RECEIVER_HPP
