// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCObservedData.cpp
 * @brief Observed cross-correlation reader (catalog broadcast + per-rank rows).
 *
 * HDF5 C API only, as HDF5ObservedReader.cpp. Each reader in this directory
 * owns its own H5Id holder.
 */

#include "srcrecv/CCObservedData.hpp"
#include "config/ConfigLoaders.hpp"
#include "srcrecv/DatumPlacement.hpp"
#include "srcrecv/ObservedTypes.hpp"
#include "srcrecv/Receiver.hpp"

#include "config/H5Read.hpp"
#include "config/H5Util.hpp"
#include "config/ObservationSchema.hpp"
#include <hdf5.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <tuple>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace SEM {

namespace {


struct ErrStackGuard {
    H5E_auto2_t old_func = nullptr;
    void* old_data = nullptr;
    ErrStackGuard() {
        H5Eget_auto2(H5E_DEFAULT, &old_func, &old_data);
        H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    }
    ~ErrStackGuard() { H5Eset_auto2(H5E_DEFAULT, old_func, old_data); }
};

[[noreturn]] void Abort(const std::string& msg) { MFEM_ABORT("HDF5 CC: " + msg); }

bool LinkExists(hid_t loc, const char* name) {
    return H5Lexists(loc, name, H5P_DEFAULT) > 0;
}
bool AttrExists(hid_t loc, const char* name) { return H5Aexists(loc, name) > 0; }

std::string ReadStringAttr(hid_t loc, const char* name, const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Abort("missing attribute '" + std::string(name) + "' on " + ctx);
    }
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    H5Id t(H5Aget_type(a), H5Id::Type);
    if (H5Tget_class(t) != H5T_STRING) {
        Abort("attribute '" + std::string(name) + "' on " + ctx + " is not a string");
    }
    if (H5Tis_variable_str(t) > 0) {
        char* buf = nullptr;
        H5Id mt(H5Tcopy(H5T_C_S1), H5Id::Type);
        H5Tset_size(mt, H5T_VARIABLE);
        H5Tset_cset(mt, H5T_CSET_UTF8);
        if (H5Aread(a, mt, &buf) < 0 || buf == nullptr) {
            Abort("failed reading '" + std::string(name) + "' on " + ctx);
        }
        std::string out(buf);
        H5Id space(H5Aget_space(a), H5Id::Space);
        H5Dvlen_reclaim(mt, space, H5P_DEFAULT, &buf);
        return out;
    }
    size_t sz = H5Tget_size(t);
    std::string out(sz, '\0');
    if (H5Aread(a, t, out.data()) < 0) {
        Abort("failed reading '" + std::string(name) + "' on " + ctx);
    }
    while (!out.empty() && out.back() == '\0') out.pop_back();
    return out;
}

double ReadDoubleAttr(hid_t loc, const char* name, const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Abort("missing attribute '" + std::string(name) + "' on " + ctx);
    }
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    double v = 0.0;
    if (H5Aread(a, H5T_NATIVE_DOUBLE, &v) < 0) {
        Abort("failed reading '" + std::string(name) + "' on " + ctx);
    }
    return v;
}

/// A 1-D (or scalar) double attribute of any length; the caller checks it.
std::vector<double> ReadDoubleArrayAttr(hid_t loc, const char* name,
                                        const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Abort("missing attribute '" + std::string(name) + "' on " + ctx);
    }
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    H5Id sp(H5Aget_space(a), H5Id::Space);
    const hssize_t n = H5Sget_simple_extent_npoints(sp);
    if (n < 0) Abort("failed reading '" + std::string(name) + "' on " + ctx);
    std::vector<double> v(static_cast<size_t>(n));
    if (n > 0 && H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) < 0) {
        Abort("failed reading '" + std::string(name) + "' on " + ctx);
    }
    return v;
}

int64_t ReadInt64Attr(hid_t loc, const char* name, const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Abort("missing attribute '" + std::string(name) + "' on " + ctx);
    }
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    int64_t v = 0;
    if (H5Aread(a, H5T_NATIVE_INT64, &v) < 0) {
        Abort("failed reading '" + std::string(name) + "' on " + ctx);
    }
    return v;
}

namespace OS = ObservationSchema;

/// Whether @a f is an observation file (4.x) rather than a 3.x bundle.
bool IsV4(hid_t f, const std::string& path) {
    const std::string fv = ReadStringAttr(f, OS::kAttrFormatVersion, path);
    return fv.substr(0, fv.find('.')) == OS::kFormatVersionMajor;
}

std::string ShotCCPath(int shot_id) {
    return std::string(OS::kGroupShots) + "/" + std::to_string(shot_id) + "/" + OS::kGroupCc;
}

}  // namespace

// ---------------------------------------------------------------------------
// HasCCGroup
// ---------------------------------------------------------------------------

bool CCObservedData::HasCCGroup(const std::string& path, int shot_id,
                                MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int found = 0;
    if (rank == 0) {
        ErrStackGuard eg;
        H5Id f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
        if (f >= 0) {
            const std::string p = ShotCCPath(shot_id);
            found = LinkExists(f, p.c_str()) ? 1 : 0;
        }
    }
    MPI_Bcast(&found, 1, MPI_INT, 0, comm);
    return found != 0;
}

// ---------------------------------------------------------------------------
// Load — phase 1
// ---------------------------------------------------------------------------

void CCObservedData::Load(const std::string& path, int shot_id, int space_dim,
                          MPI_Comm comm) {
    hdf5_path_ = path;
    shot_id_ = shot_id;
    space_dim_ = space_dim;

    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    if (rank == 0) {
        ErrStackGuard eg;
        H5Id f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
        if (f < 0) Abort("cannot open file " + path);

        // An observation file is 4.x; nothing before it is read.
        if (!IsV4(f, path)) {
            Abort(path + " has format_version '" + ReadStringAttr(f, OS::kAttrFormatVersion, path)
                  + "'; an observation file is " + OS::kFormatVersion);
        }
        dt_ = static_cast<real_t>(ReadDoubleAttr(f, OS::kAttrDt, path));
        t0_ = static_cast<real_t>(ReadDoubleAttr(f, OS::kAttrT0, path));
        n_samples_ = static_cast<int>(ReadInt64Attr(f, OS::kAttrNSamples, path));
        const int sd = static_cast<int>(ReadInt64Attr(f, OS::kAttrSpaceDim, path));
        if (sd != space_dim) {
            Abort("file " + path + " has space_dim=" + std::to_string(sd) +
                  ", simulation Dim=" + std::to_string(space_dim));
        }

        const std::string cc_path = ShotCCPath(shot_id);
        if (!LinkExists(f, cc_path.c_str())) {
            Abort("file " + path + " has no /" + cc_path +
                  ". misfit_type 'cc_pair' requires an observed "
                  "cross-correlation group for this shot.");
        }
        H5Id gcc(H5Gopen2(f, cc_path.c_str(), H5P_DEFAULT), H5Id::Group);
        if (gcc < 0) Abort("cannot open /" + cc_path + " in " + path);

        // The pairs' records, each distinct (row, key, component) once, in
        // order of first use; a record by its row in /receivers.
        std::vector<std::string> ep_recv, ep_chan;
        std::vector<int> ep_comp, pa, pb;
        const std::string ep_ctx = "/" + cc_path;
        std::vector<long long> ep_row;
        {
            using namespace H5Read;
            H5Id rg(H5Gopen2(f, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
            if (rg < 0) Abort(path + " has not been placed on a mesh (make_observation)");
            const auto names = Texts(rg, OS::kDatasetName);
            const auto chan = Longs(rg, OS::kDatasetChannel);
            std::map<std::tuple<long long, std::string, int>, int> seen;
            for (const char* side : {"a", "b"}) {
                const std::string sd(side);
                const auto rows = Longs(gcc, sd + "_row");
                const auto keys = Texts(gcc, sd + "_key");
                const auto comps = Longs(gcc, sd + "_comp");
                std::vector<int>& p = sd == "a" ? pa : pb;
                for (size_t i = 0; i < rows.size(); i++) {
                    if (rows[i] < 0 || rows[i] >= static_cast<long long>(names.size())) {
                        Abort(ep_ctx + ": pair " + std::to_string(i) + " names row "
                              + std::to_string(rows[i]) + " of /receivers (C7)");
                    }
                    const auto key = std::make_tuple(rows[i], keys[i], static_cast<int>(comps[i]));
                    auto it = seen.find(key);
                    if (it == seen.end()) {
                        it = seen.emplace(key, static_cast<int>(ep_recv.size())).first;
                        const auto r = static_cast<size_t>(rows[i]);
                        ep_recv.push_back(chan[r] ? names[r] + ":" + std::to_string(chan[r])
                                                  : names[r]);
                        ep_chan.push_back(keys[i]);
                        ep_comp.push_back(static_cast<int>(comps[i]));
                        ep_row.push_back(rows[i]);
                    }
                    p.push_back(it->second);
                }
            }
            if (pa.size() != pb.size()) {
                Abort(ep_ctx + ": " + std::to_string(pa.size()) + " a records and "
                      + std::to_string(pb.size()) + " b records (C5)");
            }
            if (pa.empty()) Abort(ep_ctx + " holds no pair (C5)");
            H5Id ds(H5Dopen2(gcc, OS::kDatasetCc, H5P_DEFAULT), H5Id::Dataset);
            if (ds < 0) Abort("/" + cc_path + " has no '" + OS::kDatasetCc + "' dataset");
            H5Id sp(H5Dget_space(ds), H5Id::Space);
            hsize_t dims[2] = {0, 0};
            H5Sget_simple_extent_dims(sp, dims, nullptr);
            n_lag_ = static_cast<int>(dims[1]);
            dt_lag_ = dt_;
            const double first = AttrDouble(gcc, OS::kAttrFirstLag);
            lag_start_ = static_cast<int>(std::lround(first / static_cast<double>(dt_)));
        }

        // ---- C4: CC / weight_CC shape ----
        auto check_matrix = [&](const char* name) {
            H5Id ds(H5Dopen2(gcc, name, H5P_DEFAULT), H5Id::Dataset);
            if (ds < 0) Abort("cannot open /" + cc_path + "/" + name);
            H5Id sp(H5Dget_space(ds), H5Id::Space);
            if (H5Sget_simple_extent_ndims(sp) != 2) {
                Abort("/" + cc_path + "/" + name + " is not 2-D (C4)");
            }
            hsize_t dims[2] = {0, 0};
            H5Sget_simple_extent_dims(sp, dims, nullptr);
            if (static_cast<size_t>(dims[0]) != pa.size() ||
                static_cast<int>(dims[1]) != n_lag_) {
                Abort("/" + cc_path + "/" + name + " has shape [" +
                      std::to_string(dims[0]) + ", " + std::to_string(dims[1]) +
                      "], expected [" + std::to_string(pa.size()) + ", " +
                      std::to_string(n_lag_) + "] (C4)");
            }
        };
        if (!LinkExists(gcc, OS::kDatasetCc)) {
            Abort("/" + cc_path + " has no '" + OS::kDatasetCc + "' dataset");
        }
        check_matrix(OS::kDatasetCc);
        has_weight_ = LinkExists(gcc, OS::kDatasetWeight);
        if (has_weight_) check_matrix(OS::kDatasetWeight);

        // ---- C15: noise_psd_CC, one spectrum per pair, on @noise_df ----
        has_noise_ = LinkExists(gcc, OS::kDatasetNoisePsdCc);
        if (has_noise_) {
            const std::string name =
                "/" + cc_path + "/" + OS::kDatasetNoisePsdCc;
            H5Id ds(H5Dopen2(gcc, OS::kDatasetNoisePsdCc, H5P_DEFAULT),
                    H5Id::Dataset);
            if (ds < 0) Abort("cannot open " + name);
            H5Id sp(H5Dget_space(ds), H5Id::Space);
            if (H5Sget_simple_extent_ndims(sp) != 2) {
                Abort(name + " is not 2-D (C15)");
            }
            hsize_t dims[2] = {0, 0};
            H5Sget_simple_extent_dims(sp, dims, nullptr);
            if (static_cast<size_t>(dims[0]) != pa.size()) {
                Abort(name + " has " + std::to_string(dims[0]) +
                      " rows, expected one per pair (" +
                      std::to_string(pa.size()) + ") (C15)");
            }
            // Two entries is the least an interpolation can use.
            if (dims[1] < 2) {
                Abort(name + " has " + std::to_string(dims[1]) +
                      " frequencies; at least 2 are needed (C15)");
            }
            n_noise_freq_ = static_cast<int>(dims[1]);
            noise_df_ = ReadDoubleAttr(gcc, OS::kAttrNoiseDf, "/" + cc_path);
            if (!std::isfinite(noise_df_) || !(noise_df_ > 0.0)) {
                Abort("/" + cc_path + " has @" + OS::kAttrNoiseDf + "=" +
                      std::to_string(noise_df_) + "; it must be positive (C15)");
            }
        }

        // ---- C17: the jitter attributes, all or none, only with C15 ----
        const bool jv = AttrExists(gcc, OS::kAttrJitterVar);
        const bool jw = AttrExists(gcc, OS::kAttrJitterWidth);
        const bool jb = AttrExists(gcc, OS::kAttrJitterBand);
        has_jitter_ = jv || jw || jb;
        if (has_jitter_) {
            if (!(jv && jw && jb)) {
                Abort("/" + cc_path + " has only some of @" +
                      OS::kAttrJitterVar + ", @" + OS::kAttrJitterWidth +
                      ", @" + OS::kAttrJitterBand +
                      "; they go together or not at all (C17)");
            }
            if (!has_noise_) {
                Abort("/" + cc_path + " has @" + OS::kAttrJitterVar +
                      " but no " + OS::kDatasetNoisePsdCc +
                      "; the jitter term needs a spectrum to whiten by (C17)");
            }
            jitter_.var = ReadDoubleAttr(gcc, OS::kAttrJitterVar, "/" + cc_path);
            jitter_.width = ReadDoubleAttr(gcc, OS::kAttrJitterWidth, "/" + cc_path);
            const std::vector<double> band =
                ReadDoubleArrayAttr(gcc, OS::kAttrJitterBand, "/" + cc_path);
            if (!std::isfinite(jitter_.var) || jitter_.var < 0.0) {
                Abort("/" + cc_path + " has @" + OS::kAttrJitterVar + "=" +
                      std::to_string(jitter_.var) +
                      "; a variance is finite and non-negative (C17)");
            }
            if (!std::isfinite(jitter_.width) || !(jitter_.width > 0.0)) {
                Abort("/" + cc_path + " has @" + OS::kAttrJitterWidth + "=" +
                      std::to_string(jitter_.width) +
                      "; it must be positive (C17)");
            }
            if (band.size() != 2 || !std::isfinite(band[0]) ||
                !std::isfinite(band[1]) || band[0] < 0.0 ||
                !(band[0] < band[1])) {
                Abort("/" + cc_path + " has @" + OS::kAttrJitterBand +
                      " that is not [fmin, fmax] with 0 <= fmin < fmax (C17)");
            }
            jitter_.band_lo = band[0];
            jitter_.band_hi = band[1];
        }

        std::map<std::string, std::vector<double>> station_pos;
        // The gauge of a station that is a DAS channel.
        std::map<std::string, std::shared_ptr<const DasChannel>> station_das;
        {
            using namespace H5Read;
            H5Id rg(H5Gopen2(f, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
            const auto pos = Doubles(rg, OS::kDatasetPosition);
            const std::map<long long, DasChannel> das = ReadObservationDas(f, space_dim);
            for (size_t i = 0; i < ep_recv.size(); i++) {
                const auto r = static_cast<size_t>(ep_row[i]);
                station_pos[ep_recv[i]].assign(pos.begin() + static_cast<long>(r * space_dim),
                                               pos.begin() + static_cast<long>((r + 1) * space_dim));
                const auto it = das.find(ep_row[i]);
                if (it != das.end()) {
                    station_das[ep_recv[i]] = std::make_shared<DasChannel>(it->second);
                }
            }
        }

        endpoints_.resize(ep_recv.size());
        for (size_t i = 0; i < ep_recv.size(); ++i) {
            CCEndpoint& e = endpoints_[i];
            e.receiver = ep_recv[i];
            // ParseObservedType aborts on anything the solver does not record (C8).
            e.channel = ParseObservedType(ep_chan[i]);
            e.component = ep_comp[i];
            const auto dit = station_das.find(e.receiver);
            if (dit != station_das.end()) { e.das = dit->second; }
            if (IsFibreReceiverType(e.channel) != static_cast<bool>(e.das)) {
                Abort(ep_ctx + " endpoint " + std::to_string(i) + " (" + e.receiver +
                      "/" + ep_chan[i] + "): " + (e.das
                      ? "the receiver is a DAS channel, and its key is a station's"
                      : "a DAS key needs a DAS channel, and the receiver is a station")
                      + " (C8)");
            }

            const auto& pos = station_pos.at(e.receiver);
            e.position.SetSize(space_dim);
            for (int d = 0; d < space_dim; ++d) {
                e.position(d) = static_cast<real_t>(pos[d]);
            }
        }

        pairs_.resize(pa.size());
        for (size_t i = 0; i < pa.size(); ++i) {
            pairs_[i].a = pa[i];
            pairs_[i].b = pb[i];
        }
    }

    BroadcastCatalog(comm);
    Validate();
}

// ---------------------------------------------------------------------------
// BroadcastCatalog
// ---------------------------------------------------------------------------

void CCObservedData::BroadcastCatalog(MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    int n_ep = static_cast<int>(endpoints_.size());
    int n_pair = static_cast<int>(pairs_.size());
    int hw = has_weight_ ? 1 : 0;
    int noise[3] = { has_noise_ ? 1 : 0, n_noise_freq_, has_jitter_ ? 1 : 0 };
    double noise_d[5] = { noise_df_, jitter_.var, jitter_.width,
                          jitter_.band_lo, jitter_.band_hi };

    MPI_Bcast(&n_ep, 1, MPI_INT, 0, comm);
    MPI_Bcast(&n_pair, 1, MPI_INT, 0, comm);
    MPI_Bcast(&hw, 1, MPI_INT, 0, comm);
    MPI_Bcast(noise, 3, MPI_INT, 0, comm);
    MPI_Bcast(noise_d, 5, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&n_lag_, 1, MPI_INT, 0, comm);
    MPI_Bcast(&lag_start_, 1, MPI_INT, 0, comm);
    MPI_Bcast(&n_samples_, 1, MPI_INT, 0, comm);
    MPI_Bcast(&space_dim_, 1, MPI_INT, 0, comm);
    MPI_Bcast(&dt_lag_, 1, MFEM_MPI_REAL_T, 0, comm);
    MPI_Bcast(&dt_, 1, MFEM_MPI_REAL_T, 0, comm);
    MPI_Bcast(&t0_, 1, MFEM_MPI_REAL_T, 0, comm);

    if (rank != 0) {
        has_weight_ = (hw != 0);
        has_noise_ = (noise[0] != 0);
        n_noise_freq_ = noise[1];
        has_jitter_ = (noise[2] != 0);
        noise_df_ = noise_d[0];
        jitter_ = CCJitter{noise_d[1], noise_d[2], noise_d[3], noise_d[4]};
        endpoints_.assign(static_cast<size_t>(n_ep), CCEndpoint{});
        pairs_.assign(static_cast<size_t>(n_pair), CCPair{});
    }

    // Endpoints: pack the fixed-width fields, then the group names.
    std::vector<int> ints(static_cast<size_t>(n_ep) * 3);
    std::vector<real_t> hts(static_cast<size_t>(n_ep), 0.0);
    std::vector<real_t> pos(static_cast<size_t>(n_ep) * space_dim_);
    std::vector<int> name_len(static_cast<size_t>(n_ep));
    std::string names;
    if (rank == 0) {
        for (int i = 0; i < n_ep; ++i) {
            const CCEndpoint& e = endpoints_[i];
            ints[3 * i + 0] = static_cast<int>(e.channel);
            ints[3 * i + 1] = e.component;
            ints[3 * i + 2] = e.has_height_above_boundary ? 1 : 0;
            hts[static_cast<size_t>(i)] = e.height_above_boundary;
            for (int d = 0; d < space_dim_; ++d) {
                pos[static_cast<size_t>(i) * space_dim_ + d] = e.position(d);
            }
            name_len[i] = static_cast<int>(e.receiver.size());
            names += e.receiver;
        }
    }
    if (n_ep > 0) {
        MPI_Bcast(ints.data(), 3 * n_ep, MPI_INT, 0, comm);
        MPI_Bcast(hts.data(), n_ep, MFEM_MPI_REAL_T, 0, comm);
        MPI_Bcast(pos.data(), n_ep * space_dim_, MFEM_MPI_REAL_T, 0, comm);
        MPI_Bcast(name_len.data(), n_ep, MPI_INT, 0, comm);
    }
    int names_len = static_cast<int>(names.size());
    MPI_Bcast(&names_len, 1, MPI_INT, 0, comm);
    if (rank != 0) names.resize(static_cast<size_t>(names_len));
    if (names_len > 0) MPI_Bcast(&names[0], names_len, MPI_CHAR, 0, comm);

    if (rank != 0) {
        size_t off = 0;
        for (int i = 0; i < n_ep; ++i) {
            CCEndpoint& e = endpoints_[i];
            e.channel = static_cast<ReceiverType>(ints[3 * i + 0]);
            e.component = ints[3 * i + 1];
            e.has_height_above_boundary = (ints[3 * i + 2] != 0);
            e.height_above_boundary = hts[static_cast<size_t>(i)];
            e.position.SetSize(space_dim_);
            for (int d = 0; d < space_dim_; ++d) {
                e.position(d) = pos[static_cast<size_t>(i) * space_dim_ + d];
            }
            e.receiver = names.substr(off, static_cast<size_t>(name_len[i]));
            off += static_cast<size_t>(name_len[i]);
        }
    }

    // The gauges, which every rank locates.
    std::vector<std::shared_ptr<const DasChannel>> das(static_cast<size_t>(n_ep));
    if (rank == 0) {
        for (int i = 0; i < n_ep; ++i) { das[i] = endpoints_[i].das; }
    }
    BroadcastDasChannels(das, space_dim_, comm);
    if (rank != 0) {
        for (int i = 0; i < n_ep; ++i) { endpoints_[i].das = std::move(das[i]); }
    }

    std::vector<int> ab(static_cast<size_t>(n_pair) * 2);
    if (rank == 0) {
        for (int i = 0; i < n_pair; ++i) {
            ab[2 * i + 0] = pairs_[i].a;
            ab[2 * i + 1] = pairs_[i].b;
        }
    }
    if (n_pair > 0) MPI_Bcast(ab.data(), 2 * n_pair, MPI_INT, 0, comm);
    if (rank != 0) {
        for (int i = 0; i < n_pair; ++i) {
            pairs_[i].a = ab[2 * i + 0];
            pairs_[i].b = ab[2 * i + 1];
        }
    }
}

// ---------------------------------------------------------------------------
// Validate — C2, C3, C6(t0), C8, C9, C10, C11, C13 on the replicated catalog
// ---------------------------------------------------------------------------

void CCObservedData::Validate() const {
    const int n_ep = NumEndpoints();
    const int n_pair = NumPairs();

    // C3 — the stored window must be a lag-aligned subset of [-T, T].
    if (n_lag_ < 1) {
        Abort("CC holds " + std::to_string(n_lag_) + " lags; at least 1 (C3)");
    }
    if (lag_start_ < -(n_samples_ - 1) ||
        lag_start_ + n_lag_ - 1 > n_samples_ - 1) {
        Abort("lag window [" + std::to_string(lag_start_) + ", " +
              std::to_string(lag_start_ + n_lag_ - 1) +
              "] is not inside [" + std::to_string(-(n_samples_ - 1)) + ", " +
              std::to_string(n_samples_ - 1) + "] (C3)");
    }

    // C6 — the [0,T] limit collapse in the derivation assumes u is quiescent
    // before t = 0, so a shifted origin would silently invalidate the adjoint.
    if (t0_ != real_t{0.0}) {
        Abort("root @" + std::string(OS::kAttrT0) + "=" +
              std::to_string(static_cast<double>(t0_)) +
              " must be 0 for cc_pair (C6)");
    }

    // C8 — component must be in range for its channel.
    for (int i = 0; i < n_ep; ++i) {
        const CCEndpoint& e = endpoints_[i];
        const int ncomp = IsVectorObservedType(e.channel) ? space_dim_ : 1;
        if (e.component < 0 || e.component >= ncomp) {
            Abort("endpoint " + std::to_string(i) + " (" + e.receiver +
                  "/" + ObservedChannelName(e.channel) + ") has component " +
                  std::to_string(e.component) + ", outside [0, " +
                  std::to_string(ncomp) + ") (C8)");
        }
    }

    // C9 — pair indices in range.
    for (int m = 0; m < n_pair; ++m) {
        if (pairs_[m].a < 0 || pairs_[m].a >= n_ep ||
            pairs_[m].b < 0 || pairs_[m].b >= n_ep) {
            Abort("pair " + std::to_string(m) + " = (" +
                  std::to_string(pairs_[m].a) + ", " +
                  std::to_string(pairs_[m].b) + ") indexes outside [0, " +
                  std::to_string(n_ep) + ") (C9)");
        }
    }

    // C10 / C11 — a repeated measurement double-counts J with no diagnostic.
    // C_BA(theta) = C_AB(-theta), so the reversed pair carries the same content.
    std::set<std::pair<int, int>> seen;
    for (int m = 0; m < n_pair; ++m) {
        const std::pair<int, int> key{pairs_[m].a, pairs_[m].b};
        if (!seen.insert(key).second) {
            Abort("pair (" + std::to_string(key.first) + ", " +
                  std::to_string(key.second) + ") appears more than once; it "
                  "would double-count J. Use weight_CC to separate branches, "
                  "not a second row (C10)");
        }
        if (key.first != key.second) {
            const std::pair<int, int> rev{key.second, key.first};
            if (seen.count(rev)) {
                Abort("both (" + std::to_string(key.first) + ", " +
                      std::to_string(key.second) + ") and its reverse are "
                      "present; C_BA(t) = C_AB(-t), so they are one "
                      "measurement (C11)");
            }
        }
    }

    // C13 — an endpoint no pair uses would silently add a recorded receiver.
    std::vector<bool> used(static_cast<size_t>(n_ep), false);
    for (int m = 0; m < n_pair; ++m) {
        used[static_cast<size_t>(pairs_[m].a)] = true;
        used[static_cast<size_t>(pairs_[m].b)] = true;
    }
    for (int i = 0; i < n_ep; ++i) {
        if (!used[static_cast<size_t>(i)]) {
            Abort("endpoint " + std::to_string(i) + " (" +
                  endpoints_[i].receiver + "/" +
                  ObservedChannelName(endpoints_[i].channel) +
                  ") is referenced by no pair (C13)");
        }
    }
}

// ---------------------------------------------------------------------------
// ValidateCompatibility — C6 against the simulation grid
// ---------------------------------------------------------------------------

std::string CCObservedData::ValidateCompatibility(int sim_nt,
                                                  real_t sim_dt,
                                                  real_t sim_t0) const {
    if (n_samples_ != sim_nt) {
        return "CC observed n_samples=" + std::to_string(n_samples_) +
               " != simulation nt=" + std::to_string(sim_nt) +
               ". C is an integral over [0,T], so its amplitude depends on the "
               "grid and cannot be resampled (C6).";
    }
    const real_t rel = std::abs(dt_ - sim_dt) /
                       std::max(std::abs(sim_dt), real_t{1e-300});
    if (!(rel <= 1e-12)) {
        return "CC observed dt=" + std::to_string(static_cast<double>(dt_)) +
               " != simulation dt=" + std::to_string(static_cast<double>(sim_dt)) +
               " (C6).";
    }
    // The correlations are integrals over the record from t = 0 (Validate); a
    // run starting elsewhere records another window.
    if (std::abs(t0_ - sim_t0) > real_t(1e-6) * sim_dt) {
        return "CC observed t0=" + std::to_string(static_cast<double>(t0_)) +
               " != simulation.t0=" + std::to_string(static_cast<double>(sim_t0)) +
               " (C6).";
    }
    return "";
}

// ---------------------------------------------------------------------------
// RecordingList
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, ReceiverType>>
CCObservedData::RecordingList() const {
    std::set<std::pair<std::string, ReceiverType>> uniq;
    for (const auto& e : endpoints_) uniq.insert({e.receiver, e.channel});
    return {uniq.begin(), uniq.end()};
}

// ---------------------------------------------------------------------------
// FetchOwnedRows — phase 3
// ---------------------------------------------------------------------------

void CCObservedData::PlaceOn(const VerticalReference& datum,
                             mfem::ParMesh& mesh, Ray ray,
                             const std::optional<real_t>& depth_below) {
    if (!datum.IsProjected()) { return; }

    // One endpoint per (station, channel, component), so a station appears
    // several times carrying the same position; the list stays over what the
    // consumers read, and all of it is projected in one collective.
    std::map<std::string, std::unique_ptr<SurfaceProjector>> made;
    std::vector<DatumRequest> points;
    for (CCEndpoint& e : endpoints_) {
        if (e.das) { continue; }   // the gauge is the operator, as written
        // The same rule the l2 route keeps: a bundle's position is where a run
        // put the station, so a datum can only be re-measured from it if the
        // bundle also says what it was measured from.
        // `receivers.depth_below` states the offset for every station, as it
        // does for the recording ones, so a bundle without one is placed too.
        if (depth_below) {
            TakeDepthBelow(*depth_below, e.height_above_boundary,
                           e.has_height_above_boundary);
        }
        VerifyBundleStatesHeight(e.has_height_above_boundary, "receivers",
                                 "station '" + e.receiver + "'");
        points.push_back({&e.position, &datum, "station '" + e.receiver + "'",
                          &e.height_above_boundary});
    }
    PlaceOnDatum(points, mesh, made, ray);
}

void CCObservedData::FetchOwnedRows(const ReceiverArray& receivers,
                                    MPI_Comm comm) {
    FetchOwnedRows(std::vector<const ReceiverArray*>{&receivers}, comm);
}

void CCObservedData::FetchOwnedRows(const std::vector<const ReceiverArray*>& arrays,
                                    MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    // Which stations does this rank own, on any of the arrays (a coupled run
    // has one per side)? Keyed by receiver name, which is what the endpoint
    // table references and what ReceiverArray carries.
    std::set<std::string> local_names;
    for (const ReceiverArray* receivers : arrays) {
        for (const auto& entry : receivers->GetAllReceivers()) {
            for (const auto& rec : entry.second) {
                if (rec.IsLocal()) local_names.insert(rec.Name());
            }
        }
    }

    auto endpoint_is_local = [&](int ep) {
        return local_names.count(endpoints_[static_cast<size_t>(ep)].receiver) > 0;
    };

    std::vector<int> rows;
    for (int m = 0; m < NumPairs(); ++m) {
        CCPair& p = pairs_[m];
        const bool la = endpoint_is_local(p.a);
        const bool lb = endpoint_is_local(p.b);
        // A pair straddling two ranks is read by both; which of them counts
        // it in J is the consumer's to say (AdjointSource::CCTraces).
        p.is_local = la || lb;
        p.cc.clear();
        p.weight.clear();
        p.noise.reset();
        if (p.is_local) rows.push_back(m);
    }
    if (rows.empty()) return;

    ErrStackGuard eg;
    H5Id f(H5Fopen(hdf5_path_.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (f < 0) Abort("cannot reopen file " + hdf5_path_);
    const std::string cc_path = ShotCCPath(shot_id_);
    H5Id gcc(H5Gopen2(f, cc_path.c_str(), H5P_DEFAULT), H5Id::Group);
    if (gcc < 0) Abort("cannot open /" + cc_path + " in " + hdf5_path_);

    H5Id ds(H5Dopen2(gcc, OS::kDatasetCc, H5P_DEFAULT), H5Id::Dataset);
    if (ds < 0) Abort("cannot open /" + cc_path + "/" + OS::kDatasetCc);
    H5Id fsp(H5Dget_space(ds), H5Id::Space);

    H5Id wds, wsp;
    if (has_weight_) {
        wds = H5Id(H5Dopen2(gcc, OS::kDatasetWeight, H5P_DEFAULT), H5Id::Dataset);
        if (wds < 0) Abort("cannot open /" + cc_path + "/" + OS::kDatasetWeight);
        wsp = H5Id(H5Dget_space(wds), H5Id::Space);
    }

    H5Id nds, nsp, nmsp;
    if (has_noise_) {
        nds = H5Id(H5Dopen2(gcc, OS::kDatasetNoisePsdCc, H5P_DEFAULT),
                   H5Id::Dataset);
        if (nds < 0) {
            Abort("cannot open /" + cc_path + "/" + OS::kDatasetNoisePsdCc);
        }
        nsp = H5Id(H5Dget_space(nds), H5Id::Space);
        hsize_t ndims[1] = { static_cast<hsize_t>(n_noise_freq_) };
        nmsp = H5Id(H5Screate_simple(1, ndims, nullptr), H5Id::Space);
    }

    hsize_t mdims[1] = { static_cast<hsize_t>(n_lag_) };
    H5Id msp(H5Screate_simple(1, mdims, nullptr), H5Id::Space);

    auto read_row = [&](hid_t dset, hid_t space, int row,
                        std::vector<real_t>& out, const char* what) {
        hsize_t offset[2] = { static_cast<hsize_t>(row), 0 };
        hsize_t count[2] = { 1, static_cast<hsize_t>(n_lag_) };
        if (H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr,
                                count, nullptr) < 0) {
            Abort(std::string("hyperslab select failed on ") + what);
        }
        out.assign(static_cast<size_t>(n_lag_), real_t{0});
        // Read straight into real_t and let HDF5 convert from the file's f32.
        if (H5Dread(dset, MFEM_MPI_REAL_T == MPI_DOUBLE ? H5T_NATIVE_DOUBLE
                                                        : H5T_NATIVE_FLOAT,
                    msp, space, H5P_DEFAULT, out.data()) < 0) {
            Abort(std::string("read failed on ") + what);
        }
    };

    for (int m : rows) {
        CCPair& p = pairs_[m];
        read_row(ds, fsp, m, p.cc, "CC");
        if (has_weight_) {
            read_row(wds, wsp, m, p.weight, "weight_CC");
            // C14 — a window, not a signal. A negative or non-finite entry
            // would flip or poison a contribution to J with no diagnostic.
            for (int k = 0; k < n_lag_; ++k) {
                if (!std::isfinite(static_cast<double>(p.weight[k])) ||
                    p.weight[k] < real_t{0}) {
                    Abort("weight_CC[" + std::to_string(m) + "][" +
                          std::to_string(k) + "] = " +
                          std::to_string(static_cast<double>(p.weight[k])) +
                          " must be finite and non-negative (C14)");
                }
            }
        } else {
            p.weight.assign(static_cast<size_t>(n_lag_), real_t{1});
        }

        if (has_noise_) {
            // Read in double whatever real_t is: a spectrum of a correlation
            // of velocities is easily 1e-30, below what float can carry
            // through the 1/sqrt the gain takes of it.
            std::vector<double> psd(static_cast<size_t>(n_noise_freq_));
            hsize_t offset[2] = { static_cast<hsize_t>(m), 0 };
            hsize_t count[2] = { 1, static_cast<hsize_t>(n_noise_freq_) };
            if (H5Sselect_hyperslab(nsp, H5S_SELECT_SET, offset, nullptr,
                                    count, nullptr) < 0 ||
                H5Dread(nds, H5T_NATIVE_DOUBLE, nmsp, nsp, H5P_DEFAULT,
                        psd.data()) < 0) {
                Abort(std::string("read failed on ") + OS::kDatasetNoisePsdCc);
            }
            // C16 — a spectrum is a variance density. A negative or
            // non-finite entry has no meaning, and a row of zeros would
            // silently take the pair out of the misfit.
            bool any = false;
            for (int k = 0; k < n_noise_freq_; ++k) {
                if (!std::isfinite(psd[static_cast<size_t>(k)]) ||
                    psd[static_cast<size_t>(k)] < 0.0) {
                    Abort(std::string(OS::kDatasetNoisePsdCc) + "[" +
                          std::to_string(m) + "][" + std::to_string(k) + "] = " +
                          std::to_string(psd[static_cast<size_t>(k)]) +
                          " must be finite and non-negative (C16)");
                }
                any = any || psd[static_cast<size_t>(k)] > 0.0;
            }
            if (!any) {
                Abort(std::string(OS::kDatasetNoisePsdCc) + " row " +
                      std::to_string(m) + " is zero everywhere: the pair "
                      "would contribute nothing (C16)");
            }
            p.noise = std::make_shared<const CCNoiseModel>(
                n_lag_, dt_lag_, psd, noise_df_, p.weight, p.cc,
                has_jitter_ ? &jitter_ : nullptr);
        }
    }
}

}  // namespace SEM
