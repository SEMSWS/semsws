// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file HDF5ObservedReader.cpp
 * @brief HDF5 observed-data reader (catalog + per-rank hyperslab).
 *
 * Uses the HDF5 C API only (hdf5.h), so the headers always match the
 * library linked at run time (C++ bindings may come from another HDF5).
 */

#include "srcrecv/HDF5ObservedReader.hpp"
#include "geo/GeoCoords.hpp"
#include "config/H5Read.hpp"
#include "config/H5Util.hpp"
#include "config/ObservationSchema.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/ObservedTypes.hpp"

#include <hdf5.h>
#include <mfem.hpp>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace SEM {

namespace {

// Scoped HDF5 ID holder.
[[noreturn]] void Abort(const std::string& msg) {
    MFEM_ABORT(msg);
}

double Axis(const Geo::Point3& v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : v.z);
}

struct ChannelProbe {
    const char* name;
    ReceiverType type;
};

const ChannelProbe kProbes[] = {
    {"VEL",     ReceiverType::Velocity},
    {"DISP", ReceiverType::Displacement},
    {"ACC", ReceiverType::Acceleration},
    {"PS",     ReceiverType::Pressure},
    {"DAS_STRAIN",    ReceiverType::DasStrain},
    {"DAS_RATE", ReceiverType::DasStrainRate},
};

// The probes are the record keys in the order a station's records are read. They must be the receiver type table's recorded types, by its names,
// all of them: a type added to the table and not here would be refused in
// every bundle that carries it.
void CheckProbesMatchTypeTable() {
    const auto in_probes = [](ReceiverType t) {
        for (const auto& p : kProbes) { if (p.type == t) return true; }
        return false;
    };
    for (const auto& p : kProbes) {
        MFEM_VERIFY(ReceiverTypeToObservedChannel(p.type) == p.name,
                    "HDF5 observed: channel '" << p.name << "' is not the receiver "
                    "type table's name for its type");
    }
    for (bool acoustic : {false, true}) {
        for (ReceiverType t : RecordedReceiverTypes(acoustic)) {
            MFEM_VERIFY(in_probes(t), "HDF5 observed: receiver type "
                        << ReceiverTypeToString(t) << " has no channel probe");
        }
    }
}

// Lightweight error-stack suppression: H5E_BEGIN/END_TRY isn't available as a
// function, so we push a no-op walker over the default error stack.
struct ErrStackGuard {
    H5E_auto2_t old_func = nullptr;
    void* old_data = nullptr;
    ErrStackGuard() {
        H5Eget_auto2(H5E_DEFAULT, &old_func, &old_data);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    ~ErrStackGuard() {
        H5Eset_auto2(H5E_DEFAULT, old_func, old_data);
    }
};


// -----------------------------------------------------------------------------
// Observation file 4.x
// -----------------------------------------------------------------------------

namespace OS = ObservationSchema;

/// An observation file is 4.x; nothing before it is read.
void RefuseNonObservationFile(hid_t file, const std::string& path) {
    const std::string fv = H5Read::AttrText(file, OS::kAttrFormatVersion);
    if (fv.substr(0, fv.find('.')) != OS::kFormatVersionMajor) {
        Abort("HDF5 observed: " + path + " has format_version '" + fv + "'; an observation "
              "file is " + OS::kFormatVersion + " (build it with semsws_driver.io.observation)");
    }
}

std::string ShotDataV4(int shot_id) {
    return std::string(OS::kGroupShots) + "/" + std::to_string(shot_id) + "/" + OS::kGroupData;
}

/// The name a record is asked for by: a station's, or "<fibre>:<k>".
std::string RecordName(const std::string& name, long long channel) {
    return channel ? name + ":" + std::to_string(channel) : name;
}

HDF5ObservedCatalog ReadCatalogV4(hid_t file, const std::string& path, int dim, int shot_id) {
    using namespace H5Read;
    HDF5ObservedCatalog cat;
    cat.format_version = AttrText(file, OS::kAttrFormatVersion);
    cat.dt = AttrDouble(file, OS::kAttrDt);
    cat.t0 = AttrDouble(file, OS::kAttrT0);
    cat.n_samples = static_cast<int>(AttrLong(file, OS::kAttrNSamples));
    cat.space_dim = static_cast<int>(AttrLong(file, OS::kAttrSpaceDim));
    if (cat.space_dim != dim) {
        Abort("observation file " + path + ": space_dim " + std::to_string(cat.space_dim)
              + ", the run is " + std::to_string(dim) + "D");
    }
    if (!Has(file, OS::kGroupReceivers)) {
        Abort(path + " has not been placed on a mesh: run make_observation on it first");
    }
    H5Id rg(H5Gopen2(file, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
    const auto names = Texts(rg, OS::kDatasetName);
    const auto chan = Longs(rg, OS::kDatasetChannel);
    const auto pos = Doubles(rg, OS::kDatasetPosition);
    std::map<long long, DasChannel> das = ReadObservationDas(file, dim);
    std::map<long long, HDF5ReceiverEntry> by_row;
    const std::string data = ShotDataV4(shot_id);
    if (!Has(file, data)) {
        Abort("observation file " + path + ": shot " + std::to_string(shot_id)
              + " has no records");
    }
    if (pos.size() != names.size() * static_cast<size_t>(dim)) {
        Abort(path + ": /receivers/position holds " + std::to_string(pos.size())
              + " values for " + std::to_string(names.size()) + " receivers in "
              + std::to_string(dim) + "D");
    }
    H5Id dg(H5Gopen2(file, data.c_str(), H5P_DEFAULT), H5Id::Group);
    for (const std::string& key : Children(dg)) {
        H5Id kg(H5Gopen2(dg, key.c_str(), H5P_DEFAULT), H5Id::Group);
        const ReceiverType type = ParseObservedType(key);
        const auto rows = Longs(kg, OS::kDatasetRow);
        // (R, n) for a scalar key, (R, dim, n) for a vector one; the weight,
        // when there is one (else 1 throughout), the same.
        const bool vector = key == "VEL" || key == "DISP" || key == "ACC";
        std::vector<hsize_t> want{static_cast<hsize_t>(rows.size())};
        if (vector) { want.push_back(static_cast<hsize_t>(dim)); }
        want.push_back(static_cast<hsize_t>(cat.n_samples));
        const bool has_weight = Has(kg, OS::kDatasetWeight);
        for (const char* what : {OS::kDatasetData, OS::kDatasetWeight}) {
            if (std::string(what) == OS::kDatasetWeight && !has_weight) { continue; }
            H5Id ds(H5Dopen2(kg, what, H5P_DEFAULT), H5Id::Dataset);
            if (ds.id < 0) { Abort(path + ": shot " + std::to_string(shot_id) + " " + key
                                   + " has no " + what); }
            H5Id sp(H5Dget_space(ds), H5Id::Space);
            std::vector<hsize_t> got(static_cast<size_t>(H5Sget_simple_extent_ndims(sp)));
            H5Sget_simple_extent_dims(sp, got.data(), nullptr);
            if (got != want) {
                Abort(path + ": shot " + std::to_string(shot_id) + " " + key + "/" + what
                      + " is not (records" + (vector ? ", space_dim" : "") + ", n_samples)");
            }
        }
        if (Has(kg, OS::kDatasetZne) && dim != 3) {
            for (long long z : Longs(kg, OS::kDatasetZne)) {
                if (z != 0) {
                    Abort(path + ": shot " + std::to_string(shot_id) + " " + key
                          + " has a zne record in a " + std::to_string(dim)
                          + "D file; up/north/east is a frame of a 3D globe");
                }
            }
        }
        for (long long row : rows) {
            if (row < 0 || row >= static_cast<long long>(names.size())) {
                Abort(path + ": shot " + std::to_string(shot_id) + " " + key
                      + " names row " + std::to_string(row) + " of /receivers");
            }
            HDF5ReceiverEntry& e = by_row[row];
            const auto r = static_cast<size_t>(row);
            if (e.name.empty()) {
                e.name = RecordName(names[r], chan[r]);
                e.position.SetSize(dim);
                for (int d = 0; d < dim; d++) { e.position(d) = pos[r * dim + d]; }
                const auto it = das.find(row);
                if (it != das.end()) { e.das = std::make_shared<DasChannel>(it->second); }
            }
            e.channels.push_back({type, has_weight});
        }
    }
    for (auto& [row, e] : by_row) { cat.receivers.push_back(std::move(e)); }
    if (cat.receivers.empty()) { Abort("observation file " + path + " holds no records"); }
    return cat;
}

std::vector<HDF5ObservedReader::OwnedChannelResult> ReadOwnedChannelsV4(
    hid_t file, const std::string& path,
    const std::vector<HDF5ObservedReader::OwnedChannelRequest>& requests, int shot_id) {
    using namespace H5Read;
    std::vector<HDF5ObservedReader::OwnedChannelResult> out(requests.size());
    const int n = static_cast<int>(AttrLong(file, OS::kAttrNSamples));
    H5Id dg(H5Gopen2(file, ShotDataV4(shot_id).c_str(), H5P_DEFAULT), H5Id::Group);
    if (dg.id < 0) { Abort(path + ": no records for shot " + std::to_string(shot_id)); }
    std::map<std::string, std::map<std::string, hsize_t>> index;   // key -> name -> i
    for (size_t q = 0; q < requests.size(); q++) {
        const auto& req = requests[q];
        const std::string key = ObservedChannelName(req.type);
        if (!index.count(key)) {
            H5Id kg(H5Gopen2(dg, key.c_str(), H5P_DEFAULT), H5Id::Group);
            if (kg.id < 0) { Abort(path + ": shot " + std::to_string(shot_id) + " has no " + key); }
            const auto names = Texts(kg, OS::kDatasetName);
            const auto chan = Longs(kg, OS::kDatasetChannel);
            auto& m = index[key];
            for (size_t i = 0; i < names.size(); i++) { m[RecordName(names[i], chan[i])] = i; }
        }
        const auto it = index[key].find(req.receiver_name);
        if (it == index[key].end()) {
            Abort(path + ": shot " + std::to_string(shot_id) + " has no " + key + " of "
                  + req.receiver_name);
        }
        H5Id kg(H5Gopen2(dg, key.c_str(), H5P_DEFAULT), H5Id::Group);
        auto& res = out[q];
        // A record given as up/north/east at its station (a geographic file's):
        // turned to x/y/z with the station's frame, as a run writes zne.
        bool zne = false;
        Geo::LocalFrame frame{};
        if (Has(kg, OS::kDatasetZne)) {
            zne = Longs(kg, OS::kDatasetZne)[it->second] != 0;
            if (zne) {
                const auto rows = Longs(kg, OS::kDatasetRow);
                H5Id rg(H5Gopen2(file, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
                const auto pos = Doubles(rg, OS::kDatasetPosition);
                const double* x = &pos[static_cast<size_t>(rows[it->second]) * 3];
                frame = Geo::FrameAt(Geo::Point3{x[0], x[1], x[2]});
            }
        }
        if (zne) {
            auto block = [&](const char* what) {
                H5Id ds(H5Dopen2(kg, what, H5P_DEFAULT), H5Id::Dataset);
                H5Id fsp(H5Dget_space(ds), H5Id::Space);
                hsize_t start[3] = {it->second, 0, 0}, count[3] = {1, 3, static_cast<hsize_t>(n)};
                H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start, nullptr, count, nullptr);
                hsize_t m = 3 * static_cast<hsize_t>(n);
                H5Id msp(H5Screate_simple(1, &m, nullptr), H5Id::Space);
                std::vector<float> b(static_cast<size_t>(m));
                if (H5Dread(ds, H5T_NATIVE_FLOAT, msp, fsp, H5P_DEFAULT, b.data()) < 0) {
                    Abort(path + ": cannot read " + key + " of " + req.receiver_name);
                }
                return b;
            };
            const std::vector<float> d = block(OS::kDatasetData);
            const double axis[3] = {Axis(frame.up, req.component), Axis(frame.north, req.component),
                                    Axis(frame.east, req.component)};
            res.data.assign(static_cast<size_t>(n), 0.0f);
            for (int t = 0; t < n; ++t) {
                double v = 0.0;
                for (int r = 0; r < 3; ++r) { v += axis[r] * d[static_cast<size_t>(r) * n + t]; }
                res.data[static_cast<size_t>(t)] = static_cast<float>(v);
            }
            if (req.want_weight && Has(kg, OS::kDatasetWeight)) {
                // Equal on Z, N and E: the same weight on any axes. Otherwise
                // the row of Z, N or E with the station's frame, applied there
                // by the misfit.
                const std::vector<float> wb = block(OS::kDatasetWeight);
                const size_t nn = static_cast<size_t>(n);
                bool equal = true;
                for (size_t t = 0; t < nn && equal; ++t) {
                    equal = wb[nn + t] == wb[t] && wb[2 * nn + t] == wb[t];
                }
                const size_t row = equal ? 0 : static_cast<size_t>(req.component);
                res.weight.assign(wb.begin() + static_cast<long>(row * nn),
                                  wb.begin() + static_cast<long>((row + 1) * nn));
                res.has_weight = true;
                if (!equal) {
                    res.weight_in_zne = true;
                    const Geo::Point3* rows3[3] = {&frame.up, &frame.north, &frame.east};
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) { res.zne_frame[3 * r + c] = Axis(*rows3[r], c); }
                    }
                }
            }
            continue;
        }
        for (const char* what : {OS::kDatasetData, OS::kDatasetWeight}) {
            const bool weight = std::string(what) == OS::kDatasetWeight;
            // A key without a weight is weighted 1 throughout.
            if (weight && !(req.want_weight && Has(kg, what))) { continue; }
            H5Id ds(H5Dopen2(kg, what, H5P_DEFAULT), H5Id::Dataset);
            H5Id fsp(H5Dget_space(ds), H5Id::Space);
            const int rank = H5Sget_simple_extent_ndims(fsp);
            std::vector<hsize_t> start(static_cast<size_t>(rank), 0), count(static_cast<size_t>(rank), 1);
            start[0] = it->second;
            if (rank == 3) { start[1] = static_cast<hsize_t>(std::max(req.component, 0)); }
            count[static_cast<size_t>(rank - 1)] = static_cast<hsize_t>(n);
            H5Sselect_hyperslab(fsp, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr);
            hsize_t mdim = static_cast<hsize_t>(n);
            H5Id msp(H5Screate_simple(1, &mdim, nullptr), H5Id::Space);
            std::vector<float>& buf = weight ? res.weight : res.data;
            buf.assign(static_cast<size_t>(n), 0.0f);
            if (H5Dread(ds, H5T_NATIVE_FLOAT, msp, fsp, H5P_DEFAULT, buf.data()) < 0) {
                Abort(path + ": cannot read " + key + " of " + req.receiver_name);
            }
            if (weight) { res.has_weight = true; }
        }
    }
    return out;
}
}  // namespace

// ---------------------------------------------------------------------------
// ReadCatalog
// ---------------------------------------------------------------------------

HDF5ObservedCatalog
HDF5ObservedReader::ReadCatalog(const std::string& path,
                                int expected_space_dim,
                                int shot_id) {
    CheckProbesMatchTypeTable();
    ErrStackGuard eg;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (file < 0) {
        Abort("HDF5 observed: cannot open file " + path);
    }
    RefuseNonObservationFile(file, path);
    return ReadCatalogV4(file, path, expected_space_dim, shot_id);
}

// ---------------------------------------------------------------------------
// ReadOwnedChannels
// ---------------------------------------------------------------------------

std::vector<HDF5ObservedReader::OwnedChannelResult>
HDF5ObservedReader::ReadOwnedChannels(
    const std::string& path,
    const std::vector<OwnedChannelRequest>& requests,
    int shot_id) {

    std::vector<OwnedChannelResult> out(requests.size());
    if (requests.empty()) return out;

    ErrStackGuard eg;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (file < 0) Abort("HDF5 observed: cannot open file " + path);
    RefuseNonObservationFile(file, path);
    return ReadOwnedChannelsV4(file, path, requests, shot_id);
}

}  // namespace SEM
