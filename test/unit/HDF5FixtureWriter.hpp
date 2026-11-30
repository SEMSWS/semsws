// SPDX-License-Identifier: GPL-3.0-or-later
// HDF5FixtureWriter.hpp — header-only helper for unit tests.
// Writes a placed observation file (format 4.0, include/config/
// ObservationSchema.hpp) using the HDF5 C API: every receiver a station of
// /receivers where it is given, its records per key under
// /shots/<id>/data/<key>, and optionally the shot's /cc. By default
// `shot_id=0`.

#ifndef SEM_TEST_HDF5_FIXTURE_WRITER_HPP
#define SEM_TEST_HDF5_FIXTURE_WRITER_HPP

#include <hdf5.h>
#include <algorithm>
#include <string>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace sem_test {

struct ReceiverSpec {
    std::string name;
    std::vector<double> position;
    // Written as `@id` when non-zero. Informational only for receivers —
    // identity is the group name — but kept so a fixture can mirror what the
    // driver emits. Zero keeps the pre-CC fixtures byte-identical.
    int id = 0;

    std::vector<float> pressure;
    std::vector<float> pressure_weight;
    std::vector<float> velocity;              // dim0 * n_samples row-major
    std::vector<float> velocity_weight;
    std::vector<float> displacement;
    std::vector<float> displacement_weight;
    std::vector<float> acceleration;
    std::vector<float> acceleration_weight;
};

/// One (receiver, channel, component) triple in `/shots/NNNN/cc/endpoints/`.
/// `receiver` is the HDF5 group name — a receiver's identity is its group name.
/// One side of a cc pair: a record (receiver, key, component). `receiver` is
/// a station's name; `component` is 0 for PS.
struct CCEndpointSpec {
    std::string receiver;
    std::string channel = "PS";
    int component = 0;
};

/// `/shots/<id>/cc/`. Values are written verbatim, including invalid ones, so
/// a negative test expresses a violation as data rather than needing a knob
/// per rule. Only shape errors need explicit row/column overrides.
struct CCSpec {
    bool present = false;

    int64_t n_lag = 0;        // 0 => 2*n_samples - 1
    int64_t lag_start = 0;    // 0 with lag_start_set false => -(n_samples - 1)
    bool lag_start_set = false;
    bool skip_first_lag = false;

    std::vector<CCEndpointSpec> endpoints;
    std::vector<std::pair<int, int>> pairs;   // endpoint indices (a, b)

    // Row-major [rows][cols]; rows/cols default to pairs.size() / n_lag so a
    // shape violation is written by setting them to something else.
    std::vector<float> cc;
    int cc_rows = -1;
    int cc_cols = -1;

    std::vector<float> weight;    // empty => dataset omitted (all-ones)
    int weight_rows = -1;
    int weight_cols = -1;

    // Noise model. `noise_psd` empty => dataset omitted (plain weighted L2).
    // Row-major [rows][noise_n_freq], written as float64 like the real files.
    std::vector<double> noise_psd;
    int noise_psd_rows = -1;      // -1 => pairs.size()
    int noise_n_freq = 0;
    bool write_noise_df = true;
    double noise_df = 1.0;
    // Jitter attributes, each written only when its flag is set, so the
    // all-or-none rule can be broken one attribute at a time.
    bool write_jitter_var = false;
    double jitter_var = 0.0;
    bool write_jitter_width = false;
    double jitter_width = 0.0;
    std::vector<double> jitter_band;   // empty => omitted
};

/// A shot's source, as make_observation places it: absolute, @placed_position
/// beside its position. `f` for a force, `m` for a moment tensor.
struct SourceSpec {
    std::string type = "force";
    std::vector<double> position;
    std::vector<double> f;
    std::vector<double> m;
    std::vector<double> stf;
    double stf_dt = 0.0;          // 0 => the file's dt
    double stf_t0 = 0.0;
    bool placed = true;           // false => no @placed_position
};

struct FixtureSpec {
    std::string format_version = "4.0";
    double dt = 1e-3;
    double t0 = 0.0;
    int n_samples = 8;
    int space_dim = 2;
    int shot_id = 0;
    std::vector<ReceiverSpec> receivers;
    std::vector<SourceSpec> sources;
    CCSpec cc;
    bool compress = false;

    bool skip_format_version = false;
    bool skip_dt = false;
    bool skip_t0 = false;
    bool skip_n_samples = false;
    bool skip_space_dim = false;
    std::string override_format_version;
    int override_position_size = 0;
    int override_vector_dim0 = 0;
    int override_weight_nsamples = 0;
};

inline std::string MakeTempH5Path(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_fixture_%s_%d.h5",
                  base.c_str(), tag.c_str(),
                  static_cast<int>(::getpid()));
    return buf;
}

inline void WriteScalarAttr(hid_t loc, const char* name, hid_t type,
                            const void* v) {
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, type, sp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, type, v);
    H5Aclose(a);
    H5Sclose(sp);
}

inline void WriteStringAttr(hid_t loc, const char* name, const std::string& s) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5T_CSET_UTF8);
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t a = H5Acreate2(loc, name, t, sp, H5P_DEFAULT, H5P_DEFAULT);
    const char* cstr = s.c_str();
    H5Awrite(a, t, &cstr);
    H5Aclose(a);
    H5Sclose(sp);
    H5Tclose(t);
}

inline void WritePositionAttr(hid_t g, const std::vector<double>& pos,
                              int size_override) {
    int n = size_override > 0 ? size_override
                              : static_cast<int>(pos.size());
    hsize_t dims[1] = { static_cast<hsize_t>(n) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t a = H5Acreate2(g, "position", H5T_NATIVE_DOUBLE, sp,
                         H5P_DEFAULT, H5P_DEFAULT);
    std::vector<double> buf(n, 0.0);
    for (int i = 0; i < n && i < static_cast<int>(pos.size()); ++i) {
        buf[i] = pos[i];
    }
    H5Awrite(a, H5T_NATIVE_DOUBLE, buf.data());
    H5Aclose(a);
    H5Sclose(sp);
}

inline void Write1D(hid_t g, const char* name,
                    const std::vector<float>& buf, int n_samples,
                    bool compress) {
    hsize_t dims[1] = { static_cast<hsize_t>(n_samples) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t p = H5Pcreate(H5P_DATASET_CREATE);
    if (compress) {
        hsize_t chunks[1] = { static_cast<hsize_t>(
            n_samples < 1024 ? n_samples : 1024) };
        H5Pset_chunk(p, 1, chunks);
        H5Pset_deflate(p, 4);
    }
    hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_FLOAT, sp,
                          H5P_DEFAULT, p, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    H5Dclose(ds);
    H5Pclose(p);
    H5Sclose(sp);
}

inline void Write2D(hid_t g, const char* name,
                    const std::vector<float>& buf,
                    int dim0, int n_samples, bool compress) {
    hsize_t dims[2] = { static_cast<hsize_t>(dim0),
                        static_cast<hsize_t>(n_samples) };
    hid_t sp = H5Screate_simple(2, dims, nullptr);
    hid_t p = H5Pcreate(H5P_DATASET_CREATE);
    if (compress) {
        hsize_t chunks[2] = { static_cast<hsize_t>(dim0),
                              static_cast<hsize_t>(
                                  n_samples < 1024 ? n_samples : 1024) };
        H5Pset_chunk(p, 2, chunks);
        H5Pset_deflate(p, 4);
    }
    hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_FLOAT, sp,
                          H5P_DEFAULT, p, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    H5Dclose(ds);
    H5Pclose(p);
    H5Sclose(sp);
}

inline void Write2DDouble(hid_t g, const char* name,
                          const std::vector<double>& buf, int dim0, int dim1) {
    hsize_t dims[2] = { static_cast<hsize_t>(dim0), static_cast<hsize_t>(dim1) };
    hid_t sp = H5Screate_simple(2, dims, nullptr);
    hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_DOUBLE, sp,
                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    H5Dclose(ds);
    H5Sclose(sp);
}

inline void WriteDoubleArrayAttr(hid_t loc, const char* name,
                                 const std::vector<double>& v) {
    hsize_t dims[1] = { static_cast<hsize_t>(v.size()) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t a = H5Acreate2(loc, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT,
                         H5P_DEFAULT);
    H5Awrite(a, H5T_NATIVE_DOUBLE, v.data());
    H5Aclose(a);
    H5Sclose(sp);
}

inline void WriteInt32Dataset(hid_t g, const char* name,
                              const std::vector<int32_t>& v) {
    hsize_t dims[1] = { static_cast<hsize_t>(v.size()) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_INT32, sp,
                          H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (!v.empty()) {
        H5Dwrite(ds, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
    }
    H5Dclose(ds);
    H5Sclose(sp);
}

inline void WriteStringDataset(hid_t g, const char* name,
                               const std::vector<std::string>& v) {
    hid_t t = H5Tcopy(H5T_C_S1);
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5T_CSET_UTF8);
    hsize_t dims[1] = { static_cast<hsize_t>(v.size()) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t ds = H5Dcreate2(g, name, t, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (!v.empty()) {
        std::vector<const char*> ptrs;
        ptrs.reserve(v.size());
        for (const auto& s : v) ptrs.push_back(s.c_str());
        H5Dwrite(ds, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptrs.data());
    }
    H5Dclose(ds);
    H5Sclose(sp);
    H5Tclose(t);
}

inline void WriteInt64Dataset(hid_t g, const char* name, const std::vector<int64_t>& v) {
    hsize_t dims[1] = { static_cast<hsize_t>(v.size()) };
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_INT64, sp, H5P_DEFAULT, H5P_DEFAULT,
                          H5P_DEFAULT);
    if (!v.empty()) {
        H5Dwrite(ds, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
    }
    H5Dclose(ds);
    H5Sclose(sp);
}

inline void WriteDoubleMatrix(hid_t g, const char* name, const std::vector<double>& v,
                              int rows, int cols) {
    if (rows == 0) {
        hsize_t dims[2] = { 0, static_cast<hsize_t>(cols) };
        hid_t sp = H5Screate_simple(2, dims, nullptr);
        hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT, H5P_DEFAULT,
                              H5P_DEFAULT);
        H5Dclose(ds);
        H5Sclose(sp);
        return;
    }
    Write2DDouble(g, name, v, rows, cols);
}

inline int StationRow(const FixtureSpec& spec, const std::string& name) {
    for (size_t i = 0; i < spec.receivers.size(); ++i) {
        if (spec.receivers[i].name == name) { return static_cast<int>(i); }
    }
    return -1;
}

inline void WriteCCGroup(hid_t gshot, const FixtureSpec& spec) {
    const CCSpec& cc = spec.cc;
    hid_t g = H5Gcreate2(gshot, "cc", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (!cc.skip_first_lag) {
        const int64_t s = cc.lag_start_set ? cc.lag_start
                                           : -static_cast<int64_t>(spec.n_samples - 1);
        const double first = static_cast<double>(s) * spec.dt;
        WriteScalarAttr(g, "first_lag", H5T_NATIVE_DOUBLE, &first);
    }
    static const char* kAxis[3] = {"x", "y", "z"};
    for (const char* side : {"a", "b"}) {
        std::vector<std::string> name, key, sub;
        std::vector<int64_t> row, comp;
        for (const auto& p : cc.pairs) {
            const int e = std::string(side) == "a" ? p.first : p.second;
            const CCEndpointSpec& ep = cc.endpoints[static_cast<size_t>(e)];
            name.push_back(ep.receiver);
            key.push_back(ep.channel);
            sub.push_back(ep.channel == "PS" ? "" : kAxis[ep.component]);
            row.push_back(StationRow(spec, ep.receiver));
            comp.push_back(ep.component);
        }
        const std::string s(side);
        WriteStringDataset(g, (s + "_name").c_str(), name);
        WriteStringDataset(g, (s + "_key").c_str(), key);
        WriteStringDataset(g, (s + "_sub").c_str(), sub);
        WriteInt64Dataset(g, (s + "_row").c_str(), row);
        WriteInt64Dataset(g, (s + "_comp").c_str(), comp);
    }

    const int default_rows = static_cast<int>(cc.pairs.size());
    const int default_cols = cc.n_lag > 0 ? static_cast<int>(cc.n_lag)
                                          : 2 * spec.n_samples - 1;
    auto write_matrix = [&](const char* name, const std::vector<float>& v,
                            int rows, int cols) {
        const int r = rows >= 0 ? rows : default_rows;
        const int c = cols >= 0 ? cols : default_cols;
        std::vector<float> buf(static_cast<size_t>(r) * c, 0.0f);
        for (size_t i = 0; i < v.size() && i < buf.size(); ++i) buf[i] = v[i];
        Write2D(g, name, buf, r, c, spec.compress);
    };
    write_matrix("CC", cc.cc, cc.cc_rows, cc.cc_cols);
    if (!cc.weight.empty()) {
        write_matrix("weight", cc.weight, cc.weight_rows, cc.weight_cols);
    }
    if (!cc.noise_psd.empty()) {
        const int r = cc.noise_psd_rows >= 0 ? cc.noise_psd_rows : default_rows;
        std::vector<double> buf(static_cast<size_t>(r) * cc.noise_n_freq, 0.0);
        for (size_t i = 0; i < cc.noise_psd.size() && i < buf.size(); ++i) {
            buf[i] = cc.noise_psd[i];
        }
        WriteDoubleMatrix(g, "noise_psd_CC", buf, r, cc.noise_n_freq);
    }
    if (cc.write_noise_df && !cc.noise_psd.empty()) {
        WriteScalarAttr(g, "noise_df", H5T_NATIVE_DOUBLE, &cc.noise_df);
    }
    if (cc.write_jitter_var) {
        WriteScalarAttr(g, "jitter_var", H5T_NATIVE_DOUBLE, &cc.jitter_var);
    }
    if (cc.write_jitter_width) {
        WriteScalarAttr(g, "jitter_width", H5T_NATIVE_DOUBLE, &cc.jitter_width);
    }
    if (!cc.jitter_band.empty()) {
        WriteDoubleArrayAttr(g, "jitter_band", cc.jitter_band);
    }
    H5Gclose(g);
}

/// One key's records: the receivers that have one, a row each.
inline void WriteKey(hid_t gdata, const FixtureSpec& spec, const char* key,
                     const std::vector<float> ReceiverSpec::*data,
                     const std::vector<float> ReceiverSpec::*weight, bool vector) {
    std::vector<int> rows;
    for (size_t i = 0; i < spec.receivers.size(); ++i) {
        if (!(spec.receivers[i].*data).empty()) { rows.push_back(static_cast<int>(i)); }
    }
    if (rows.empty()) { return; }
    const int n = spec.n_samples;
    const int d0 = vector ? (spec.override_vector_dim0 > 0 ? spec.override_vector_dim0
                                                           : spec.space_dim) : 1;
    const int nw = (!vector && spec.override_weight_nsamples > 0)
        ? spec.override_weight_nsamples : n;
    std::vector<float> d, w;
    std::vector<std::string> names;
    std::vector<int64_t> chan, row;
    for (int i : rows) {
        const ReceiverSpec& r = spec.receivers[static_cast<size_t>(i)];
        names.push_back(r.name);
        chan.push_back(0);
        row.push_back(i);
        const auto& x = r.*data;
        for (int k = 0; k < d0 * n; ++k) {
            d.push_back(k < static_cast<int>(x.size()) ? x[static_cast<size_t>(k)] : 0.0f);
        }
        const auto& y = r.*weight;
        for (int k = 0; k < d0 * nw; ++k) {
            w.push_back(y.empty() ? 1.0f
                        : (k < static_cast<int>(y.size()) ? y[static_cast<size_t>(k)] : 0.0f));
        }
    }
    hid_t g = H5Gcreate2(gdata, key, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    WriteStringDataset(g, "name", names);
    WriteInt64Dataset(g, "channel", chan);
    WriteInt64Dataset(g, "row", row);
    auto write = [&](const char* name, const std::vector<float>& v, int ns) {
        const int nr = static_cast<int>(rows.size());
        std::vector<hsize_t> dims = vector
            ? std::vector<hsize_t>{hsize_t(nr), hsize_t(d0), hsize_t(ns)}
            : std::vector<hsize_t>{hsize_t(nr), hsize_t(ns)};
        hid_t sp = H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr);
        hid_t pl = H5Pcreate(H5P_DATASET_CREATE);
        if (spec.compress) {
            std::vector<hsize_t> ch(dims);
            ch.back() = std::min<hsize_t>(ch.back(), 1024);
            H5Pset_chunk(pl, static_cast<int>(ch.size()), ch.data());
            H5Pset_deflate(pl, 4);
        }
        hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_FLOAT, sp, H5P_DEFAULT, pl, H5P_DEFAULT);
        H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Dclose(ds);
        H5Pclose(pl);
        H5Sclose(sp);
    };
    write("data", d, n);
    // A key's weight is one dataset for all its records: written when any
    // record has one (the others' are ones), absent (all ones) otherwise.
    bool any_weight = false;
    for (int i : rows) { any_weight |= !(spec.receivers[static_cast<size_t>(i)].*weight).empty(); }
    if (any_weight) { write("weight", w, nw); }
    H5Gclose(g);
}

inline void WriteFixture(const std::string& path, const FixtureSpec& spec) {
    hid_t f = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    if (!spec.skip_format_version) {
        const std::string& fv = spec.override_format_version.empty()
            ? spec.format_version : spec.override_format_version;
        WriteStringAttr(f, "format_version", fv);
    }
    if (!spec.skip_dt) {
        WriteScalarAttr(f, "dt", H5T_NATIVE_DOUBLE, &spec.dt);
    }
    if (!spec.skip_t0) {
        WriteScalarAttr(f, "t0", H5T_NATIVE_DOUBLE, &spec.t0);
    }
    if (!spec.skip_n_samples) {
        int64_t ns = spec.n_samples;
        WriteScalarAttr(f, "n_samples", H5T_NATIVE_INT64, &ns);
    }
    if (!spec.skip_space_dim) {
        int64_t sd = spec.space_dim;
        WriteScalarAttr(f, "space_dim", H5T_NATIVE_INT64, &sd);
    }
    WriteStringAttr(f, "coords", "cartesian");

    // The stations where they are given: the input and the placed table.
    const int pdim = spec.override_position_size > 0 ? spec.override_position_size
                                                     : spec.space_dim;
    std::vector<std::string> names, kinds, datums;
    std::vector<double> pos;
    std::vector<int64_t> chans;
    for (const auto& r : spec.receivers) {
        names.push_back(r.name);
        kinds.push_back("station");
        datums.push_back("absolute");
        chans.push_back(0);
        for (int k = 0; k < pdim; ++k) {
            pos.push_back(k < static_cast<int>(r.position.size())
                          ? r.position[static_cast<size_t>(k)] : 0.0);
        }
    }
    const int nr = static_cast<int>(names.size());
    hid_t gin = H5Gcreate2(f, "input", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t gst = H5Gcreate2(gin, "stations", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    WriteStringDataset(gst, "name", names);
    WriteDoubleMatrix(gst, "position", pos, nr, pdim);
    WriteStringDataset(gst, "datum", datums);
    H5Gclose(gst);
    H5Gclose(gin);
    hid_t grec = H5Gcreate2(f, "receivers", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    WriteStringDataset(grec, "name", names);
    WriteInt64Dataset(grec, "channel", chans);
    WriteDoubleMatrix(grec, "position", pos, nr, pdim);
    WriteStringDataset(grec, "kind", kinds);
    {
        hid_t gd = H5Gcreate2(grec, "das", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        WriteInt64Dataset(gd, "row", {});
        WriteInt64Dataset(gd, "gauge_ptr", {0});
        const std::vector<double> none;
        for (const char* k : {"gauge_points", "gauge_weights", "direction"}) {
            WriteDoubleMatrix(gd, k, none, 0, spec.space_dim);
        }
        for (const char* k : {"arc_length", "gauge_length", "gauge_length_nominal",
                              "gauge_offset"}) {
            hsize_t z[1] = {0};
            hid_t sp = H5Screate_simple(1, z, nullptr);
            hid_t ds = H5Dcreate2(gd, k, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT, H5P_DEFAULT,
                                  H5P_DEFAULT);
            H5Dclose(ds);
            H5Sclose(sp);
        }
        H5Gclose(gd);
    }
    H5Gclose(grec);

    hid_t gshots = H5Gcreate2(f, "/shots", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const std::string key = std::to_string(spec.shot_id);
    hid_t gshot = H5Gcreate2(gshots, key.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    if (!spec.sources.empty()) {
        hid_t gsrc = H5Gcreate2(gshot, "sources", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
        for (size_t k = 0; k < spec.sources.size(); ++k) {
            const SourceSpec& src = spec.sources[k];
            hid_t g = H5Gcreate2(gsrc, std::to_string(k + 1).c_str(), H5P_DEFAULT,
                                 H5P_DEFAULT, H5P_DEFAULT);
            WriteStringAttr(g, "type", src.type);
            WriteStringAttr(g, "datum", "absolute");
            auto vec1 = [&](const char* name, const std::vector<double>& v) {
                if (v.empty()) { return; }
                hsize_t d[1] = {v.size()};
                hid_t sp = H5Screate_simple(1, d, nullptr);
                hid_t ds = H5Dcreate2(g, name, H5T_NATIVE_DOUBLE, sp, H5P_DEFAULT,
                                      H5P_DEFAULT, H5P_DEFAULT);
                H5Dwrite(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
                H5Dclose(ds);
                H5Sclose(sp);
            };
            vec1("position", src.position);
            if (src.placed) { WriteDoubleArrayAttr(g, "placed_position", src.position); }
            vec1("f", src.f);
            vec1("m", src.m);
            vec1("stf", src.stf);
            const double sdt = src.stf_dt > 0.0 ? src.stf_dt : spec.dt;
            WriteScalarAttr(g, "stf_dt", H5T_NATIVE_DOUBLE, &sdt);
            WriteScalarAttr(g, "stf_t0", H5T_NATIVE_DOUBLE, &src.stf_t0);
            H5Gclose(g);
        }
        H5Gclose(gsrc);
    }
    hid_t gdata = H5Gcreate2(gshot, "data", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    WriteKey(gdata, spec, "PS", &ReceiverSpec::pressure, &ReceiverSpec::pressure_weight, false);
    WriteKey(gdata, spec, "VEL", &ReceiverSpec::velocity, &ReceiverSpec::velocity_weight, true);
    WriteKey(gdata, spec, "DISP", &ReceiverSpec::displacement,
             &ReceiverSpec::displacement_weight, true);
    WriteKey(gdata, spec, "ACC", &ReceiverSpec::acceleration,
             &ReceiverSpec::acceleration_weight, true);
    H5Gclose(gdata);
    if (spec.cc.present) {
        WriteCCGroup(gshot, spec);
    }
    H5Gclose(gshot);
    H5Gclose(gshots);
    H5Fclose(f);
}

inline FixtureSpec MakeBasic2DSpec(int n_samples = 8) {
    FixtureSpec s;
    s.space_dim = 2;
    s.n_samples = n_samples;
    s.dt = 1e-3;
    s.t0 = 0.0;
    auto linspace_vec = [&](float seed, int n) {
        std::vector<float> v(n);
        for (int i = 0; i < n; ++i) v[i] = seed + 0.125f * i;
        return v;
    };

    ReceiverSpec r1;
    r1.name = "R0001";
    r1.position = {10.0, 20.0};
    r1.pressure = linspace_vec(1.0f, n_samples);
    r1.velocity.resize(2 * n_samples);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < n_samples; ++i) {
            r1.velocity[c * n_samples + i] = 100.0f * (c + 1) + i;
        }
    }
    s.receivers.push_back(r1);

    ReceiverSpec r2;
    r2.name = "R0002";
    r2.position = {30.0, 40.0};
    r2.velocity.resize(2 * n_samples);
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < n_samples; ++i) {
            r2.velocity[c * n_samples + i] = -5.0f * (c + 1) + i * 0.5f;
        }
    }
    s.receivers.push_back(r2);

    ReceiverSpec r3;
    r3.name = "R0003";
    r3.position = {50.0, 60.0};
    r3.pressure = linspace_vec(7.0f, n_samples);
    r3.pressure_weight.resize(n_samples);
    for (int i = 0; i < n_samples; ++i) {
        r3.pressure_weight[i] = 0.25f + 0.0625f * i;
    }
    s.receivers.push_back(r3);

    return s;
}

struct PathGuard {
    std::string path;
    ~PathGuard() { if (!path.empty()) std::remove(path.c_str()); }
};

}  // namespace sem_test

#endif  // SEM_TEST_HDF5_FIXTURE_WRITER_HPP
