// SPDX-License-Identifier: GPL-3.0-or-later
// Loads source/receiver geometry from an observation file (format 4.0,
// include/config/ObservationSchema.hpp), as make_observation placed it.
// Forward-input use case (positions, types and STFs, no records read); for
// the FWI observed-data use case use HDF5ObservedReader instead.
//
//   /receivers                         the stations, placed
//   /shots/<id>/sources/<k>/           @type, @placed_position, f | m, stf
//                                      on its own grid (@stf_dt, @stf_t0)
//   /shots/<id>/data/<key>/row         what each station records in the
//                                      shot; with no records the run's
//                                      receivers.type, at every station

#ifndef SEM_HDF5_SOURCE_RECEIVER_READER_HPP
#define SEM_HDF5_SOURCE_RECEIVER_READER_HPP

#include "config/ConfigTypes.hpp"
#include "common/Types.hpp"

#include <mpi.h>

#include <string>
#include <vector>

namespace SEM {

/// One source entry read from `/shots/<NNNN>/sources/S<id>/`.
/// Covers `force`, `pressure`, and `moment_tensor` types.
struct HDF5SourceEntry {
    int id = 0;                          ///< @id (positive integer, unique per shot)
    std::string label;                   ///< @label (optional, may be empty)
    std::string type;                    ///< "force" | "pressure" | "moment_tensor"
    std::vector<real_t> position;        ///< size == space_dim
    /// From `@height_above_boundary`, when the group has one: what this
    /// source was asked to sit above its boundary. `position` is where it
    /// ended up, and neither gives the other, so a datum can only be measured
    /// again from a bundle that recorded this.
    real_t height_above_boundary = 0.0;
    bool   has_height_above_boundary = false;
    std::vector<real_t> direction;       ///< size == space_dim, populated for "force"
    std::vector<real_t> stf;             ///< size == n_samples (scalar STF, F2)
    /// Read by ReadSourcesOnRoot: `stf` is held on rank 0 only -- empty on
    /// every other rank, and sent to the source's owner once it is located.
    bool stf_on_root = false;
    /// Moment tensor components, in canonical SEMSWS order (already remapped
    /// from the file's `@component_order`). 3D: 6 entries
    /// {Mxx,Myy,Mzz,Mxy,Mxz,Myz}; 2D: 3 entries {Mxx,Myy,Mxy}. Empty for
    /// non-MT types.
    std::vector<real_t> moment_tensor;
    /// The STF's own grid (an observation file 4.x gives each source one);
    /// 0 means the catalog's dt and t0.
    real_t stf_dt = 0.0;
    real_t stf_t0 = 0.0;
};

struct HDF5SourceCatalog {
    int n_samples = 0;
    real_t dt = 0.0;
    real_t t0 = 0.0;
    int space_dim = 0;
    std::vector<HDF5SourceEntry> sources;
};

class HDF5SourceReceiverReader {
public:
    /// Whether @a path is an observation file (format 4.x), whose positions
    /// make_observation has already placed: a run's `relative_to` does not
    /// apply to them.
    static bool IsObservationFile(const std::string& path);

    /**
     * @brief Read receiver geometry from `path` under `/shots/<shot_id>/receivers/`.
     *
     * @param path Path to the SEMSWS HDF5 file (format_version 3.x).
     * @param shot_id Shot index (default 0). Reader fails if the group is missing.
     * @param default_types Receiver type list to apply when an entry has no
     *        per-receiver `@types` attribute. Comes from YAML `receivers.type:`.
     * @param expected_space_dim Asserted against the file's root `space_dim`.
     * @return ReceiverConfig::Config with `receivers` populated. The
     *         `output_format` field is left at its default; callers fill
     *         it from YAML.
     *
     * @throws std::invalid_argument on any schema violation (missing root attrs,
     *         missing shot, missing receiver group, position size mismatch,
     *         unknown type string, …).
     */
    static ReceiverConfig::Config ReadReceivers(
        const std::string& path,
        int shot_id,
        const std::vector<std::string>& default_types,
        int expected_space_dim);

    /**
     * @brief Read source definitions from `/shots/<shot_id>/sources/`.
     *        Supports `force`, `pressure`, and `moment_tensor` types with
     *        scalar STF (rank-1 in time). Each `/stf` dataset is loaded
     *        as a (n_samples,) f64 array; rank-6 STF (`@layout="moment_tensor"`)
     *        is rejected: the schema carries scalar time functions only.
     *
     * @throws std::invalid_argument on schema violation (missing `@direction` for
     *         force, STF length mismatch, forbidden `@layout` / `@t0`,
     *         duplicate `@id`, missing `/moment_tensor` for MT types,
     *         invalid `@component_order`, unsupported `@coord_system`,
     *         etc.).
     */
    static HDF5SourceCatalog ReadSources(
        const std::string& path,
        int shot_id,
        int expected_space_dim);

    /**
     * @brief ReadReceivers on rank 0 of @a comm, the result on every rank.
     *
     * Every rank locates every receiver (PointFinder searches each point on
     * each rank), so every rank needs the whole list, but only rank 0 opens
     * the file. Collective. A refusal on rank 0 is thrown
     * on every rank as std::invalid_argument with the same message.
     */
    static ReceiverConfig::Config ReadReceiversOnRoot(
        const std::string& path,
        int shot_id,
        const std::vector<std::string>& default_types,
        int expected_space_dim,
        MPI_Comm comm);

    /**
     * @brief ReadSources on rank 0 of @a comm; the geometry on every rank.
     *
     * The positions, types, directions and moment tensors go to every rank,
     * which needs them to locate the sources. The time functions stay on rank
     * 0 -- only a source's owner uses its STF, and the owner is not known
     * until the sources are located -- and every rank's entries carry
     * `stf_on_root`, so that all of them agree which samples are still to be
     * sent. Collective, with refusals as ReadReceiversOnRoot.
     */
    static HDF5SourceCatalog ReadSourcesOnRoot(
        const std::string& path,
        int shot_id,
        int expected_space_dim,
        MPI_Comm comm);
};

}  // namespace SEM

#endif  // SEM_HDF5_SOURCE_RECEIVER_READER_HPP
