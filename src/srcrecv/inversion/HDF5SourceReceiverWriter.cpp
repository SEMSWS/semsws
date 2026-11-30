// SPDX-License-Identifier: GPL-3.0-or-later
// HDF5SourceReceiverWriter — the sources a per-shot output file records
// (ReceiverArray::SaveToHDF5 writes them under /shots/<id>/sources/).

#include "srcrecv/HDF5SourceReceiverWriter.hpp"
#include "config/H5Util.hpp"
#include "srcrecv/Source.hpp"

#include <hdf5.h>
#include <mfem.hpp>
#include <cstring>
#include <string>

namespace SEM {

namespace {

// What a kind carries beyond the common fields: a force its direction, a
// moment tensor its components in the canonical order (2D {Mxx, Myy, Mxy},
// 3D {Mxx, Myy, Mzz, Mxy, Mxz, Myz}); nothing otherwise.
template <typename SrcT>
std::vector<real_t> DirectionOf(const SrcT&) { return {}; }
std::vector<real_t> DirectionOf(const SourceConfig::ForceSource& s) {
    return s.direction;
}

template <typename SrcT>
std::vector<real_t> MomentOf(const SrcT&) { return {}; }
std::vector<real_t> MomentOf(const SourceConfig::MomentTensorSource2D& s) {
    return {s.Mxx, s.Myy, s.Mxy};
}
std::vector<real_t> MomentOf(const SourceConfig::MomentTensorSource3D& s) {
    return {s.Mxx, s.Myy, s.Mzz, s.Mxy, s.Mxz, s.Myz};
}

template <int Dim, typename ConfigT>
std::vector<HDF5SourceWriteEntry>
BuildEntries(const ConfigT& cfg, int n_samples, real_t dt, real_t t0) {
    std::vector<HDF5SourceWriteEntry> out;
    out.reserve(cfg.forces.size() + cfg.pressures.size() +
                cfg.moment_tensors.size());

    SourceConfig::ForEachInOrder(cfg, [&](const auto& src) {
        const SourceConfig::KindInfo& kind =
            SourceConfig::InfoOf(SourceConfig::KindOf(src));
        HDF5SourceWriteEntry e;
        e.id = src.id;
        e.type = kind.name;
        e.position.assign(src.location.begin(), src.location.end());
        e.position.resize(Dim, real_t{0});
        if (src.has_height_above_boundary) {
            e.height_above_boundary = src.height_above_boundary;
            e.has_height_above_boundary = true;
        }
        if (kind.has_direction) {
            e.direction = DirectionOf(src);
            e.direction.resize(Dim, real_t{0});
        }
        if (kind.has_moment_tensor) {
            e.moment_tensor = MomentOf(src);
        }
        // FromConfig returns a 1-column matrix here (scalar layout), sample
        // i the value injected at i dt; the bundle's sample k is at t0 + k dt.
        SourceTimeFunction tf =
            SourceTimeFunction::FromConfig(src.wavelet, n_samples, dt);
        const mfem::DenseMatrix& m = tf.Data();
        const std::vector<real_t> injected(m.Data(), m.Data() + n_samples);
        e.stf = SourceTimeFunction::OnGrid(injected, dt, real_t{0}, n_samples, dt, t0);
        out.push_back(std::move(e));
    });
    return out;
}

}  // namespace

std::vector<HDF5SourceWriteEntry>
BuildSourceWriteEntries(const SourceConfig::Config2D& cfg,
                        int n_samples, real_t dt, real_t t0) {
    return BuildEntries<2>(cfg, n_samples, dt, t0);
}

std::vector<HDF5SourceWriteEntry>
BuildSourceWriteEntries(const SourceConfig::Config3D& cfg,
                        int n_samples, real_t dt, real_t t0) {
    return BuildEntries<3>(cfg, n_samples, dt, t0);
}

}  // namespace SEM
