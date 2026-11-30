// SPDX-License-Identifier: GPL-3.0-or-later
// ObservedData.hpp — observed-trace storage for FWI. One ObservedReceiver per
// (physical receiver × channel); its data matrix holds the ncomp vector
// components as columns, mirroring synthetic ReceiverData for natural 1:1
// pairing by (name, type). See HDF5ObservedReader for the on-disk format.
//
// MPI phases (per-rank hyperslab read, no bulk broadcast):
//   1. Load()              — rank 0 reads HDF5 catalog, broadcasts metadata
//   2. ReceiverArray::Setup() — GSLIB locator determines is_local
//   3. FetchOwnedData()    — each rank reads its owned slabs from HDF5 into
//                            (nt, ncomp) matrices (ncomp parallel hyperslabs
//                            per physical receiver)
//   4. AlignToSimulation() — per-rank in-place auto-resample on grid mismatch

#ifndef SEM_OBSERVED_DATA_HPP
#define SEM_OBSERVED_DATA_HPP

#include <mfem.hpp>
#include <mpi.h>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>
#include "common/Types.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/ObservedTypes.hpp"
#include "config/YamlConfig.hpp"
#include "util/SurfaceProjector.hpp"

namespace SEM {

using mfem::real_t;
using mfem::Vector;
using mfem::DenseMatrix;

class ReceiverArray;  // forward declaration

/**
 * @brief Observed receiver entry (one per physical receiver × channel).
 *
 * `ncomp` is 1 for scalar channels (PS) and `space_dim` for vector channels
 * (DISP / VEL / ACC). Gradient (GRAD) is not yet supported for observed
 * data; add new cases here if needed. All ncomp components are stored as
 * columns of `data` and `weight`: access via `data(t, c)`.
 */
struct ObservedReceiver {
    /// What the station was asked to sit above its boundary, if the run
    /// that wrote this bundle placed it against one. Absent otherwise, and
    /// then no datum can be applied to this bundle.
    real_t height_above_boundary = 0.0;
    bool   has_height_above_boundary = false;
    Vector position;
    ReceiverType type;
    int ncomp;                  // 1 scalar, space_dim for vector channels
    int num_samples;
    real_t dt;
    real_t t0;
    DenseMatrix data;           // [nt x ncomp] — only allocated on the owning rank
    DenseMatrix weight;         // [nt x ncomp] — only allocated on the owning rank
    bool has_weight;
    /// The weight's columns are Z, N, E rather than x, y, z: the bundle is in
    /// frame zne and its weight differs between the three. `zne_frame` holds
    /// the station's up, north, east as rows in x/y/z; the misfit rotates the
    /// residual into them, weights it there and rotates back
    /// (ApplyWeight, TraceMisfit.hpp). Off for every other channel.
    bool weight_in_zne = false;
    double zne_frame[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    bool is_local;              // set true after FetchOwnedData on owning rank

    /// A DAS channel's gauge and operator, as the bundle states them; null
    /// for a station. Every rank holds it: every rank locates the gauge.
    std::shared_ptr<const DasChannel> das;

    /// The identity: the HDF5 group name (e.g. "R0001"), which is also the name
    /// the matching ReceiverData carries. Used for the hyperslab fetch and for
    /// pairing observed with synthetic. There is deliberately no second
    /// name-like field — a display string is built where a message needs one.
    std::string source_receiver;

    /// "<group>/<channel>", for diagnostics. Derived, never stored: a stored
    /// copy was one more thing to keep in step, and it was being broadcast to
    /// every rank for the sake of error messages.
    std::string Describe() const {
        return source_receiver + "/" + ObservedChannelName(type);
    }
};

/**
 * @brief Observed data container for a single source.
 */
class ObservedData {
public:
    ObservedData() = default;

    /**
     * @brief Phase 1: load HDF5 catalog, broadcast metadata only.
     *
     * Rank 0 reads `path` (shot `shot_id`) with HDF5ObservedReader::ReadCatalog
     * and expands the hierarchical result into the flat receivers_ list. The
     * catalog (names, positions, types, components, has_weight flags) is
     * broadcast to all ranks. Bulk data/weight buffers stay empty.
     */
    void Load(const std::string& path, int shot_id, int space_dim,
              MPI_Comm comm);

    /**
     * @brief Phase 3: each rank reads only its owned slabs from HDF5.
     *
     * Uses is_local flags set by ReceiverArray::Setup(). Non-owning ranks keep
     * their matrices empty. Every rank opens the HDF5 file independently.
     */
    void FetchOwnedData(const ReceiverArray& receivers, MPI_Comm comm);

    /**
     * @brief Phase 4: per-rank align to simulation grid.
     *
     * Sample s of a simulated trace is at sim_t0 + s * sim_dt, of an observed
     * one at the bundle's @t0 + s * @dt. If the two grids are the same (dt
     * within 1e-12, t0 within 1e-6 of a sample, nt exactly), this is a no-op.
     * Otherwise the trace is auto-resampled onto the simulation's via Lanczos
     * (a=8); rank 0 emits a single WARN line. Aborts if the observed time
     * window does not cover the simulation's, naming both.
     */
    void AlignToSimulation(int sim_nt, real_t sim_dt, real_t sim_t0);

    /// Why the loaded record cannot be put on that time axis -- a resample can
    /// fill neither a missing head nor a missing tail -- or "".
    std::string UncoveredWindow(int sim_nt, real_t sim_dt, real_t sim_t0) const;

    /**
     * @brief Read the loaded positions against a boundary, once, in place.
     *
     * The bundle gives a position per station and says nothing about what its
     * vertical component is measured from. A bundle SEMSWS wrote holds
     * coordinates -- the receiver array records where a station was finally
     * placed -- but one built from field metadata may hold a nominal depth
     * instead: on the surface, 8 m under it, on the seabed. Only the config can
     * say which, and `receivers.relative_to` is where it does.
     *
     * Applied here rather than at each place a position is read, because there
     * are several and they are not one call chain: the recording array is built
     * from these positions and so, separately, are the adjoint sources injected
     * back at them; one set of positions keeps the two together.
     *
     * A no-op unless a datum was named, so a bundle read as coordinates, which
     * is every bundle until a config says otherwise, is untouched. A DAS
     * channel is never moved: its gauge points are the operator the data were
     * recorded with, read as written as a fibre's `file` is.
     *
     * `depth_below` is `receivers.depth_below`: when given, every station sits
     * that far below the datum whatever the bundle records, as the recording
     * stations do (`TakeDepthBelow`), and a bundle with no offset is placed.
     *
     * Collective: one `SurfaceProjector::ProjectAll` reduction for all of them.
     */
    void PlaceOn(const VerticalReference& datum, mfem::ParMesh& mesh,
                 Ray ray = Ray::LastAxis,
                 const std::optional<real_t>& depth_below = std::nullopt);

    /**
     * @brief Drop every channel whose type is not in `keep`, before anything
     * is placed or fetched.
     *
     * A coupled inversion splits one bundle between its two sides: the
     * pressure channels are recorded in the fluid and the motion channels in
     * the solid, at stations that may sit a few metres apart across the
     * seafloor. Each side builds its receivers from its own copy, so a station
     * of the other side is never handed to a submesh that cannot hold it --
     * where it would be dropped, and an inversion that dropped a station
     * refuses to run. Call after Load and before PlaceOn / FetchOwnedData;
     * the catalog is identical on every rank, so every rank keeps the same
     * entries.
     */
    void KeepTypes(const std::set<ReceiverType>& keep);

    int NumReceivers() const { return static_cast<int>(receivers_.size()); }
    int NumSamples() const { return num_samples_; }
    real_t Dt() const { return dt_; }
    real_t T0() const { return t0_; }

    const std::vector<ObservedReceiver>& GetReceivers() const { return receivers_; }

    /**
     * @brief Validate compatibility with simulation parameters
     * @return Empty string if OK, error message otherwise
     */
    std::string ValidateCompatibility(int sim_nt, real_t sim_dt) const;

private:
    std::vector<ObservedReceiver> receivers_;
    int num_samples_ = 0;
    real_t dt_ = 0.0;
    real_t t0_ = 0.0;
    int space_dim_ = 0;
    int shot_id_ = 0;           // shot index (all ranks)
    std::string hdf5_path_;     // source HDF5 file path (all ranks)
    MPI_Comm comm_ = MPI_COMM_NULL;

    void LoadCatalogOnRank0(const std::string& path, int space_dim);
    void BroadcastCatalog(MPI_Comm comm);
};

}  // namespace SEM

#endif  // SEM_OBSERVED_DATA_HPP
