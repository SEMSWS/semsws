// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file HDF5SourceReceiverWriter.hpp
 * @brief Writer-side helpers that emit `/shots/<NNNN>/sources/...` into a
 *        v2.0 SEMSWS HDF5 file. Receiver-side writing lives in
 *        ReceiverArray::SaveToHDF5; the helpers in this file plug into
 *        that path so a single per-shot file can carry both source
 *        metadata and receiver waveforms (self-roundtrip).
 */

#ifndef SEM_HDF5_SOURCE_RECEIVER_WRITER_HPP
#define SEM_HDF5_SOURCE_RECEIVER_WRITER_HPP

#include "common/Types.hpp"
#include "config/ConfigTypes.hpp"

#include <hdf5.h>
#include <string>
#include <vector>

namespace SEM {

/// Single-source descriptor used by the writer. Built from
/// `SourceConfig::Config{2D,3D}` plus the scalar STF samples
/// (`SourceTimeFunction::FromConfig(...)` output).
struct HDF5SourceWriteEntry {
    /// What the source was asked to sit above its boundary, when its config
    /// named one. Same meaning as a receiver's: `position` is where it ended
    /// up, this is what was asked for, and neither gives the other.
    real_t height_above_boundary = 0.0;
    bool   has_height_above_boundary = false;
    int id = 0;
    std::string label;                   ///< @label (optional, may be empty)
    std::string type;                    ///< "force" | "pressure" | "moment_tensor"
    std::vector<real_t> position;        ///< size == space_dim
    std::vector<real_t> direction;       ///< force only; size == space_dim
    /// Canonical order: 3D = {Mxx,Myy,Mzz,Mxy,Mxz,Myz}, 2D = {Mxx,Myy,Mxy}.
    /// Empty for non-MT types.
    std::vector<real_t> moment_tensor;
    std::vector<real_t> stf;             ///< scalar (n_samples,)
};

/// Build descriptors from a 2D/3D SourceConfig. Generates the scalar STF
/// samples by calling `SourceTimeFunction::FromConfig` on each wavelet
/// (which already supports `type="hdf5"` with pre-loaded `stf_samples`),
/// at the bundle's times t0 + k dt, as a reader takes them.
std::vector<HDF5SourceWriteEntry>
BuildSourceWriteEntries(const SourceConfig::Config2D& cfg,
                        int n_samples, real_t dt, real_t t0);

std::vector<HDF5SourceWriteEntry>
BuildSourceWriteEntries(const SourceConfig::Config3D& cfg,
                        int n_samples, real_t dt, real_t t0);


}  // namespace SEM

#endif  // SEM_HDF5_SOURCE_RECEIVER_WRITER_HPP
