// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCObservedData.hpp
 * @brief Observed cross-correlation input for the `cc_pair` misfit.
 *
 * The observed input **is** the cross-correlation. Raw traces are optional and
 * ignored: `C^obs` comes from `/shots/NNNN/cc/CC` and is never recomputed from
 * `RNNNN/VEL` even when those datasets are present.
 *
 * This is deliberately **not** `ObservedData`:
 *   - `HDF5ObservedReader::ReadCatalog` aborts on a receiver group with no
 *     channel dataset, and a CC bundle's receivers are geometry-only.
 *   - `AlignToSimulation` resamples observed onto the simulation grid. That
 *     rule is wrong for a lag axis and must never reach CC data (C2, C6).
 *
 * MPI phases, mirroring ObservedData's shape:
 *   1. Load()            — rank 0 reads the small tables (endpoints, pairs, lag
 *                          axis, station geometry) and broadcasts them. No bulk
 *                          CC data crosses the wire; at ~800 MB/shot it must not.
 *   2. (ReceiverArray::Setup determines which stations are local)
 *   3. FetchOwnedRows()  — each rank reads the CC rows of the pairs touching one
 *                          of its local stations, one contiguous hyperslab per
 *                          row. Ranks sharing no pair read nothing.
 *
 * Validation rules C1-C17 are specified in CC_FWI_PLAN.md and enforced in
 * Load(). Violations abort: a malformed measurement list would otherwise
 * produce a plausible, silently wrong gradient.
 */

#ifndef SEM_CC_OBSERVED_DATA_HPP
#define SEM_CC_OBSERVED_DATA_HPP

#include <mfem.hpp>
#include <mpi.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/Types.hpp"
#include "srcrecv/DasFibre.hpp"
#include "config/ConfigTypes.hpp"
#include "srcrecv/CCNoiseModel.hpp"
#include "util/SurfaceProjector.hpp"

namespace SEM {

using mfem::real_t;
using mfem::Vector;

class ReceiverArray;

/// One end of a correlation: a single scalar signal.
///
/// The receiver is named, not numbered. A receiver's identity is its HDF5 group
/// name throughout — `@id` is redundant with the key and `@label` must not
/// override it, because the name is what the output group is written under and
/// what the FWI path matches on.
struct CCEndpoint {
    std::string receiver;       ///< HDF5 group name, e.g. "R0007"
    ReceiverType channel = ReceiverType::Pressure;
    int component = 0;          ///< 0-based; always 0 for scalar channels

    Vector position;            ///< from the receiver group's @position

    /// From the receiver group's `@height_above_boundary`, when it has one.
    /// Same rule as `ObservedReceiver`: without it the position is a
    /// coordinate and no datum can be measured from it.
    real_t height_above_boundary = 0.0;
    bool   has_height_above_boundary = false;

    /// A DAS channel's gauge, from the receiver group's gauge attributes; null
    /// for a station. Read as written: a gauge is never re-placed on a datum.
    std::shared_ptr<const DasChannel> das;
};

/// Whether a field of `domain` records endpoint `e`: PS in a fluid, motion in
/// a solid.
inline bool RecordsIn(const CCEndpoint& e, DomainType domain) {
    return IsAcousticReceiverType(e.channel) == (domain == DomainType::Fluid);
}

/// One measurement: C_AB over the stored lag window, with A = endpoint `a`.
struct CCPair {
    int a = -1;                 ///< index into Endpoints()
    int b = -1;
    bool is_local = false;      ///< this rank owns a's or b's station
    std::vector<real_t> cc;     ///< [n_lag], only on ranks with is_local
    std::vector<real_t> weight; ///< [n_lag], all-ones when absent from file
    /// The pair's likelihood when the file carries `noise_psd_CC`; null
    /// otherwise, and the misfit is the plain weighted L2. Built from the rows
    /// above, so only on ranks with is_local. Shared, not copied: it holds
    /// transforms and the whitened jitter directions.
    std::shared_ptr<const CCNoiseModel> noise;
};

class CCObservedData {
public:
    CCObservedData() = default;

    /// Phase 1. Collective: rank 0 reads and broadcasts, all ranks validate the
    /// broadcast result identically. Aborts on any of C1-C13, C15, C17 (C14
    /// and C16 are checked on the rows, in FetchOwnedRows).
    void Load(const std::string& path, int shot_id, int space_dim,
              MPI_Comm comm);

    /// True when `path` carries `/shots/<shot_id>/cc`. Cheap probe used to give
    /// a pointed error when `misfit_type: cc_pair` meets a bundle without it.
    /// Collective: rank 0 probes, the answer is broadcast.
    static bool HasCCGroup(const std::string& path, int shot_id, MPI_Comm comm);

    /// Phase 3. Each rank reads the rows of the pairs touching its local
    /// stations. Ownership comes from `receivers`, so call after its Setup().
    void FetchOwnedRows(const ReceiverArray& receivers, MPI_Comm comm);
    /// The same over several arrays: a coupled run's fluid and solid sides.
    void FetchOwnedRows(const std::vector<const ReceiverArray*>& arrays, MPI_Comm comm);

    /// Simulation-grid compatibility (C2, C6). Returns "" when compatible.
    /// Never resamples — that is the point.
    std::string ValidateCompatibility(int sim_nt, real_t sim_dt, real_t sim_t0) const;

    /// Read the loaded endpoint positions against a boundary, once, in place.
    /// Same rule and same reason as `ObservedData::PlaceOn` -- these positions
    /// are read both to record and, separately, to inject the paired adjoint
    /// sources, and the two must not be able to disagree. A no-op unless a
    /// datum was named. `depth_below` as for `ObservedData::PlaceOn`.
    /// Collective.
    void PlaceOn(const VerticalReference& datum, mfem::ParMesh& mesh,
                 Ray ray = Ray::LastAxis,
                 const std::optional<real_t>& depth_below = std::nullopt);

    const std::vector<CCEndpoint>& Endpoints() const { return endpoints_; }
    const std::vector<CCPair>& Pairs() const { return pairs_; }

    int NumEndpoints() const { return static_cast<int>(endpoints_.size()); }
    int NumPairs() const { return static_cast<int>(pairs_.size()); }

    int NumLags() const { return n_lag_; }
    real_t DtLag() const { return dt_lag_; }
    int LagStart() const { return lag_start_; }
    int NumSamples() const { return n_samples_; }
    real_t Dt() const { return dt_; }
    real_t T0() const { return t0_; }

    /// `noise_psd_CC` is present: the misfit is the noise model's likelihood.
    bool HasNoiseModel() const { return has_noise_; }
    int NumNoiseFreqs() const { return n_noise_freq_; }
    double NoiseDf() const { return noise_df_; }
    /// The `@jitter_*` attributes are present (only ever with the spectrum).
    bool HasJitter() const { return has_jitter_; }
    const CCJitter& Jitter() const { return jitter_; }

    /// Lag in seconds of stored column k.
    real_t LagAt(int k) const {
        return static_cast<real_t>(lag_start_ + k) * dt_lag_;
    }

    /// Distinct (receiver name, channel) pairs referenced by the endpoints —
    /// the recording list for CreateForwardReceivers.
    std::vector<std::pair<std::string, ReceiverType>> RecordingList() const;

private:
    std::vector<CCEndpoint> endpoints_;
    std::vector<CCPair> pairs_;

    int n_lag_ = 0;
    real_t dt_lag_ = 0.0;
    int lag_start_ = 0;

    int n_samples_ = 0;
    real_t dt_ = 0.0;
    real_t t0_ = 0.0;
    int space_dim_ = 0;
    int shot_id_ = 0;
    bool has_weight_ = false;
    bool has_noise_ = false;
    int n_noise_freq_ = 0;
    double noise_df_ = 0.0;
    bool has_jitter_ = false;
    CCJitter jitter_;
    std::string hdf5_path_;

    void BroadcastCatalog(MPI_Comm comm);
    void Validate() const;   ///< C1-C14 on the replicated catalog
};

}  // namespace SEM

#endif  // SEM_CC_OBSERVED_DATA_HPP
