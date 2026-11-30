// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file HDF5ObservedReader.hpp
 * @brief Canonical HDF5 observed-data reader (rank-aware, no bulk broadcast).
 *
 * Reads an observation file (format 4.0, include/config/ObservationSchema.hpp):
 *   root attrs: format_version, dt, t0, n_samples, space_dim, coords
 *   /receivers: name, channel, position (placed), kind; /receivers/das the
 *       gauges of the DAS channels
 *   /shots/<id>/data/<key>: name, channel, row (into /receivers), data
 *       (R, n) for PS and DAS keys, (R, space_dim, n) for VEL/DISP/ACC,
 *       weight of the same shape (absent: 1 throughout), zne flag per row
 *
 * A file that is not 4.x is refused.
 *
 * Usage (two-phase):
 *   1. ReadCatalog(path, space_dim, shot_id=0) on rank 0 to discover
 *      structure and broadcast. No bulk reads.
 *   2. ReadOwnedChannels(path, requests, shot_id=0) per-rank to fetch only
 *      owned receiver/channel slabs via HDF5 hyperslabs.
 */

#ifndef SEM_HDF5_OBSERVED_READER_HPP
#define SEM_HDF5_OBSERVED_READER_HPP

#include <mfem.hpp>
#include <string>
#include <vector>
#include "common/Types.hpp"
#include "srcrecv/DasFibre.hpp"

#include <memory>

namespace SEM {

using mfem::real_t;
using mfem::Vector;

struct HDF5ChannelDescriptor {
    ReceiverType type;     // pressure | velocity | displacement | acceleration
    bool has_weight;
};

struct HDF5ReceiverEntry {
    /// From `@height_above_boundary`, when the bundle has it.
    mfem::real_t height_above_boundary = 0.0;
    bool         has_height_above_boundary = false;
    std::string name;                         // e.g. "R0001"
    Vector position;                          // size == space_dim
    std::vector<HDF5ChannelDescriptor> channels;
    /// A DAS channel's gauge and operator, from the group's gauge attributes;
    /// null for a station.
    std::shared_ptr<const DasChannel> das;
};

struct HDF5ObservedCatalog {
    std::string format_version;
    double dt = 0.0;
    double t0 = 0.0;
    int n_samples = 0;
    int space_dim = 0;
    std::vector<HDF5ReceiverEntry> receivers;
};

class HDF5ObservedReader {
public:
    /**
     * @brief Phase-1 metadata walk. Rank 0 only. No bulk data reads.
     *
     * @param shot_id Index into `/shots/<NNNN>/` (default 0). Files written
     *   by the per-shot writer always store data under `/shots/0000/`; the
     *   driver merge tool reorganises multiple per-shot files under
     *   `/shots/0000`, `/shots/0001`, ...
     * @throws MFEM_ABORT on schema violation.
     */
    static HDF5ObservedCatalog ReadCatalog(const std::string& path,
                                           int expected_space_dim,
                                           int shot_id = 0);

    /// Phase-3 hyperslab request descriptor.
    struct OwnedChannelRequest {
        std::string receiver_name;
        ReceiverType type;
        int component;        // -1 scalar; 0..space_dim-1 vector component
        bool want_weight;
    };

    /// Phase-3 result (parallel to requests vector).
    struct OwnedChannelResult {
        std::vector<float> data;
        std::vector<float> weight;
        bool has_weight = false;
        /// A zne channel whose weight differs between Z, N and E. `data` is
        /// still the x/y/z component asked for, but `weight` is then the
        /// weight of the Z, N or E row with that index -- it cannot be carried
        /// to x/y/z on its own -- and `zne_frame` is the station's rows up,
        /// north, east in x/y/z (row-major 3x3), which the misfit applies the
        /// weights in. False when the three agree: the weight is then the same
        /// on any axes and is returned as an ordinary x/y/z weight.
        bool weight_in_zne = false;
        double zne_frame[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    };

    /**
     * @brief Phase-3 per-rank hyperslab read.
     *
     * Opens `path` read-only with an independent handle, reads only the
     * requested (receiver, channel, component) 1-D slabs, closes the file.
     * Works with serial HDF5 on a shared filesystem (no Parallel HDF5).
     *
     * Returned buffers have length == root `n_samples`.
     *
     * @param shot_id Same meaning as in ReadCatalog (default 0).
     */
    static std::vector<OwnedChannelResult>
    ReadOwnedChannels(const std::string& path,
                      const std::vector<OwnedChannelRequest>& requests,
                      int shot_id = 0);
};

}  // namespace SEM

#endif  // SEM_HDF5_OBSERVED_READER_HPP
