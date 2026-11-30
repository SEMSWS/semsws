// SPDX-License-Identifier: GPL-3.0-or-later
// HDF5SourceReceiverReader — forward-input source/receiver reader.
// Uses the HDF5 C API directly (matches HDF5ObservedReader.cpp's reasoning
// about the runtime header / library version mismatch).

#include "config/HDF5SourceReceiverReader.hpp"
#include "config/ConfigError.hpp"
#include "config/H5Read.hpp"
#include "config/H5Util.hpp"
#include "config/ObservationSchema.hpp"
#include "common/Types.hpp"

#include <hdf5.h>
#include <mfem.hpp>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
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
    ~ErrStackGuard() {
        H5Eset_auto2(H5E_DEFAULT, old_func, old_data);
    }
};

[[noreturn]] void Refuse(const std::string& msg) {
    throw std::invalid_argument(msg);
}

// Forward decls — definitions further down so the source-side helpers can
// call AttrExists / LinkExists / ReadStringAttr / TryReadStringListAttr
// without reordering.
bool LinkExists(hid_t loc, const char* name);
bool AttrExists(hid_t loc, const char* name);
std::string ReadStringAttr(hid_t loc, const char* name,
                           const std::string& ctx);
/// Optional double attribute. True when present, and `out` is then set.
/// Optional double attribute. True when present, and `out` is then set.
bool TryReadDoubleAttr(hid_t loc, const char* name, double& out,
                       const std::string& ctx);
bool TryReadStringListAttr(hid_t loc, const char* name,
                           std::vector<std::string>& out,
                           const std::string& ctx);






bool LinkExists(hid_t loc, const char* name) {
    return H5Lexists(loc, name, H5P_DEFAULT) > 0;
}
bool AttrExists(hid_t loc, const char* name) {
    return H5Aexists(loc, name) > 0;
}

std::string ReadStringAttr(hid_t loc, const char* name,
                           const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Refuse("HDF5 source/receiver: missing required attribute '"
              + std::string(name) + "' on " + ctx);
    }
    H5Id attr(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    H5Id t(H5Aget_type(attr), H5Id::Type);
    if (H5Tget_class(t) != H5T_STRING) {
        Refuse("HDF5 source/receiver: attr '" + std::string(name) + "' on "
              + ctx + " is not a string");
    }
    if (H5Tis_variable_str(t) > 0) {
        char* buf = nullptr;
        H5Id mtype(H5Tcopy(H5T_C_S1), H5Id::Type);
        H5Tset_size(mtype, H5T_VARIABLE);
        H5Tset_cset(mtype, H5T_CSET_UTF8);
        if (H5Aread(attr, mtype, &buf) < 0 || buf == nullptr) {
            Refuse("HDF5 source/receiver: failed reading string attr '"
                  + std::string(name) + "' on " + ctx);
        }
        std::string out(buf);
        H5Id space(H5Aget_space(attr), H5Id::Space);
        H5Dvlen_reclaim(mtype, space, H5P_DEFAULT, &buf);
        return out;
    } else {
        size_t sz = H5Tget_size(t);
        std::string out(sz, '\0');
        if (H5Aread(attr, t, out.data()) < 0) {
            Refuse("HDF5 source/receiver: failed reading string attr '"
                  + std::string(name) + "' on " + ctx);
        }
        while (!out.empty() && out.back() == '\0') out.pop_back();
        return out;
    }
}

double ReadDoubleAttr(hid_t loc, const char* name, const std::string& ctx) {
    if (!AttrExists(loc, name)) {
        Refuse("HDF5 source/receiver: missing required attribute '"
              + std::string(name) + "' on " + ctx);
    }
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    double v = 0.0;
    if (H5Aread(a, H5T_NATIVE_DOUBLE, &v) < 0) {
        Refuse("HDF5 source/receiver: failed reading double attr '"
              + std::string(name) + "' on " + ctx);
    }
    return v;
}

bool TryReadDoubleAttr(hid_t loc, const char* name, double& out,
                       const std::string& ctx) {
    if (!AttrExists(loc, name)) { return false; }
    out = ReadDoubleAttr(loc, name, ctx);
    return true;
}




/// Reads an optional variable-length string-array attribute. Returns true
/// when present (and fills `out`); false when absent.
bool TryReadStringListAttr(hid_t loc, const char* name,
                           std::vector<std::string>& out,
                           const std::string& ctx) {
    if (!AttrExists(loc, name)) return false;
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    H5Id t(H5Aget_type(a), H5Id::Type);
    if (H5Tget_class(t) != H5T_STRING) {
        Refuse("HDF5 source/receiver: attr '" + std::string(name) + "' on "
              + ctx + " is not a string");
    }
    H5Id sp(H5Aget_space(a), H5Id::Space);
    int ndims = H5Sget_simple_extent_ndims(sp);
    if (ndims != 1) {
        Refuse("HDF5 source/receiver: attr '" + std::string(name) + "' on "
              + ctx + " expected 1-D string array, got ndims="
              + std::to_string(ndims));
    }
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    const size_t n = static_cast<size_t>(dims[0]);
    if (H5Tis_variable_str(t) > 0) {
        std::vector<char*> bufs(n, nullptr);
        H5Id mtype(H5Tcopy(H5T_C_S1), H5Id::Type);
        H5Tset_size(mtype, H5T_VARIABLE);
        H5Tset_cset(mtype, H5T_CSET_UTF8);
        if (H5Aread(a, mtype, bufs.data()) < 0) {
            Refuse("HDF5 source/receiver: failed reading string-list attr '"
                  + std::string(name) + "' on " + ctx);
        }
        out.clear();
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.emplace_back(bufs[i] ? bufs[i] : "");
        }
        H5Dvlen_reclaim(mtype, sp, H5P_DEFAULT, bufs.data());
    } else {
        size_t sz = H5Tget_size(t);
        std::vector<char> raw(n * sz, '\0');
        if (H5Aread(a, t, raw.data()) < 0) {
            Refuse("HDF5 source/receiver: failed reading fixed-string-list "
                  "attr '" + std::string(name) + "' on " + ctx);
        }
        out.clear();
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            std::string s(&raw[i * sz], sz);
            while (!s.empty() && s.back() == '\0') s.pop_back();
            out.emplace_back(std::move(s));
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Observation file 4.x: positions as make_observation placed them.
// -----------------------------------------------------------------------------

namespace OS = ObservationSchema;

/// The major version of a file, without refusing anything.
std::string MajorVersion(hid_t file, const std::string& path) {
    const std::string fv = ReadStringAttr(file, OS::kAttrFormatVersion, path);
    return fv.substr(0, fv.find('.'));
}

/// An observation file is 4.x; nothing before it is read.
void RefuseNonObservationFile(hid_t file, const std::string& path) {
    const std::string fv = H5Read::AttrText(file, OS::kAttrFormatVersion);
    if (fv.substr(0, fv.find('.')) != OS::kFormatVersionMajor) {
        Refuse("HDF5 source/receiver: " + path + " has format_version '" + fv + "'; an "
               "observation file is " + OS::kFormatVersion + " (build it with "
               "semsws_driver.io.observation)");
    }
}

/// A 4.x file is read once placed: its /receivers and placed positions are
/// what make_observation wrote, and a description alone has neither.
void RefuseUnplaced(hid_t file, const std::string& path) {
    if (!H5Read::Has(file, OS::kGroupReceivers)) {
        Refuse(path + " is an observation description that has not been placed on a "
               "mesh: run make_observation --config <run.yaml> --in " + path +
               " --out <observation.h5> and give the run its output.");
    }
}

std::string ShotPathV4(int shot_id) {
    return std::string(OS::kGroupShots) + "/" + std::to_string(shot_id);
}

HDF5SourceCatalog ReadSourcesV4(hid_t file, const std::string& path, int shot_id, int dim) {
    using namespace H5Read;
    RefuseUnplaced(file, path);
    HDF5SourceCatalog out;
    out.space_dim = static_cast<int>(AttrLong(file, OS::kAttrSpaceDim));
    if (out.space_dim != dim) {
        Refuse(path + " has space_dim=" + std::to_string(out.space_dim) +
               ", simulation Dim=" + std::to_string(dim));
    }
    out.dt = static_cast<real_t>(AttrDouble(file, OS::kAttrDt));
    out.t0 = static_cast<real_t>(AttrDouble(file, OS::kAttrT0));
    out.n_samples = static_cast<int>(AttrLong(file, OS::kAttrNSamples));
    const std::string shot = ShotPathV4(shot_id) + "/" + OS::kGroupSources;
    if (!Has(file, ShotPathV4(shot_id))) {
        Refuse(path + " has no shot " + std::to_string(shot_id));
    }
    H5Id g(H5Gopen2(file, shot.c_str(), H5P_DEFAULT), H5Id::Group);
    if (g.id < 0) { Refuse(path + ": shot " + std::to_string(shot_id) + " has no sources"); }
    for (const std::string& k : Children(g)) {
        H5Id sg(H5Gopen2(g, k.c_str(), H5P_DEFAULT), H5Id::Group);
        const std::string where = path + ":/" + shot + "/" + k;
        HDF5SourceEntry e;
        e.id = std::stoi(k);
        e.type = AttrText(sg, OS::kAttrType);
        if (!SourceConfig::FindKind(e.type)) {
            Refuse(where + ": unknown source type '" + e.type + "'");
        }
        const std::vector<double> at = [&] {
            H5Id a(H5Aopen(sg, OS::kAttrPlacedPosition, H5P_DEFAULT), H5Id::Attr);
            if (a.id < 0) { Refuse(where + " was not placed (no @placed_position)"); }
            H5Id sp(H5Aget_space(a), H5Id::Space);
            std::vector<double> v(static_cast<size_t>(H5Sget_simple_extent_npoints(sp)));
            H5Aread(a, H5T_NATIVE_DOUBLE, v.data());
            return v;
        }();
        if (static_cast<int>(at.size()) != dim) { Refuse(where + ": placed position size"); }
        e.position.assign(at.begin(), at.end());
        e.direction.assign(dim, real_t{0});
        if (Has(sg, OS::kDatasetF)) {
            const auto f = Doubles(sg, OS::kDatasetF);
            if (static_cast<int>(f.size()) != dim) { Refuse(where + ": f has the wrong size"); }
            e.direction.assign(f.begin(), f.end());    // amplitude and direction
        }
        if (Has(sg, OS::kDatasetM)) {
            const auto m = Doubles(sg, OS::kDatasetM);
            e.moment_tensor.assign(m.begin(), m.end());
        }
        const auto stf = Doubles(sg, OS::kDatasetStf);
        e.stf.assign(stf.begin(), stf.end());
        e.stf_dt = static_cast<real_t>(AttrDouble(sg, OS::kAttrStfDt));
        e.stf_t0 = static_cast<real_t>(AttrDouble(sg, OS::kAttrStfT0));
        out.sources.push_back(std::move(e));
    }
    if (out.sources.empty()) { Refuse(path + ": shot " + std::to_string(shot_id) + " has no source"); }
    return out;
}

/// The shot's stations: those its records name, each with the quantities it
/// records, and those its cc pairs name (a cc_pair shot has no records), each
/// with the keys they correlate; a shot with neither (a forward run's input)
/// takes every station with the run's receivers.type.
ReceiverConfig::Config ReadStationsV4(hid_t file, const std::string& path, int shot_id,
                                      const std::vector<std::string>& default_types, int dim) {
    using namespace H5Read;
    RefuseUnplaced(file, path);
    ReceiverConfig::Config cfg;
    H5Id rg(H5Gopen2(file, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
    const auto names = Texts(rg, OS::kDatasetName);
    const auto kind = Texts(rg, OS::kDatasetKind);
    const auto pos = Doubles(rg, OS::kDatasetPosition);
    std::vector<std::vector<std::string>> types(names.size());
    const std::string data = ShotPathV4(shot_id) + "/" + OS::kGroupData;
    bool any = false;
    const auto record = [&](long long row, const std::string& key) {
        if (row < 0 || row >= static_cast<long long>(names.size())) {
            Refuse(path + ": shot " + std::to_string(shot_id) + " names row "
                   + std::to_string(row) + " of /receivers, which has "
                   + std::to_string(names.size()));
        }
        auto& t = types[static_cast<size_t>(row)];
        if (kind[static_cast<size_t>(row)] != OS::kKindStation) { return; }
        if (std::find(t.begin(), t.end(), key) == t.end()) { t.push_back(key); }
        any = true;
    };
    if (Has(file, data)) {
        H5Id dg(H5Gopen2(file, data.c_str(), H5P_DEFAULT), H5Id::Group);
        for (const std::string& key : Children(dg)) {
            H5Id kg(H5Gopen2(dg, key.c_str(), H5P_DEFAULT), H5Id::Group);
            for (long long row : Longs(kg, OS::kDatasetRow)) { record(row, key); }
        }
    }
    const std::string cc = ShotPathV4(shot_id) + "/" + OS::kGroupCc;
    if (Has(file, cc)) {
        H5Id cg(H5Gopen2(file, cc.c_str(), H5P_DEFAULT), H5Id::Group);
        for (const std::string side : {"a", "b"}) {
            const auto rows = Longs(cg, side + "_row");
            const auto keys = Texts(cg, side + "_key");
            if (rows.size() != keys.size()) {
                Refuse(path + ":/" + cc + ": " + side + "_row and " + side + "_key differ in length");
            }
            for (size_t i = 0; i < rows.size(); i++) { record(rows[i], keys[i]); }
        }
    }
    for (size_t i = 0; i < names.size(); i++) {
        if (kind[i] != OS::kKindStation) { continue; }
        if (!any) {
            if (default_types.empty()) {
                Refuse(path + ": shot " + std::to_string(shot_id) + " has no records to say "
                       "what its stations record; give receivers.type");
            }
            types[i] = default_types;
        }
        if (types[i].empty()) { continue; }
        ReceiverConfig::SingleReceiver r;
        r.name = names[i];
        r.location.assign(pos.begin() + static_cast<long>(i) * dim,
                          pos.begin() + static_cast<long>(i + 1) * dim);
        r.types = types[i];
        r.weight = real_t{1.0};
        cfg.receivers.push_back(std::move(r));
    }
    return cfg;
}

}  // namespace

// -----------------------------------------------------------------------------

ReceiverConfig::Config
HDF5SourceReceiverReader::ReadReceivers(
    const std::string& path,
    int shot_id,
    const std::vector<std::string>& default_types,
    int expected_space_dim) {
    ErrStackGuard eg;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (file < 0) {
        Refuse("HDF5 source/receiver: cannot open file " + path);
    }
    RefuseNonObservationFile(file, path);
    return ReadStationsV4(file, path, shot_id, default_types, expected_space_dim);
}

// -----------------------------------------------------------------------------

bool HDF5SourceReceiverReader::IsObservationFile(const std::string& path) {
    ErrStackGuard eg;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (file < 0) { Refuse("HDF5 source/receiver: cannot open file " + path); }
    return MajorVersion(file, path) == ObservationSchema::kFormatVersionMajor;
}

HDF5SourceCatalog
HDF5SourceReceiverReader::ReadSources(
    const std::string& path,
    int shot_id,
    int expected_space_dim) {
    ErrStackGuard eg;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (file < 0) {
        Refuse("HDF5 source/receiver: cannot open file " + path);
    }
    RefuseNonObservationFile(file, path);
    return ReadSourcesV4(file, path, shot_id, expected_space_dim);
}

// =============================================================================
// Read on one rank, sent to the others
// =============================================================================

namespace {

/// A flat run of sizes, numbers and strings, read back in the order written.
/// Both ends are this file, so it needs no version.
class Packer {
public:
    std::vector<char> bytes;

    void Raw(const void* p, std::size_t n) {
        const char* c = static_cast<const char*>(p);
        bytes.insert(bytes.end(), c, c + n);
    }
    void Size(std::size_t n) { Raw(&n, sizeof n); }
    void Int(int v) { Raw(&v, sizeof v); }
    void Real(real_t v) { Raw(&v, sizeof v); }
    void Bool(bool v) { Int(v ? 1 : 0); }
    void Str(const std::string& s) { Size(s.size()); Raw(s.data(), s.size()); }
    void Reals(const std::vector<real_t>& v) {
        Size(v.size());
        Raw(v.data(), v.size() * sizeof(real_t));
    }
    void Strs(const std::vector<std::string>& v) {
        Size(v.size());
        for (const std::string& s : v) { Str(s); }
    }
};

class Unpacker {
public:
    explicit Unpacker(const std::vector<char>& bytes) : bytes_(bytes) {}

    void Raw(void* p, std::size_t n) {
        SEM_CONFIG_REQUIRE(n <= bytes_.size() - at_, "a source/receiver image is truncated");
        std::memcpy(p, bytes_.data() + at_, n);
        at_ += n;
    }
    std::size_t Size() { std::size_t n = 0; Raw(&n, sizeof n); return n; }
    int Int() { int v = 0; Raw(&v, sizeof v); return v; }
    real_t Real() { real_t v = 0; Raw(&v, sizeof v); return v; }
    bool Bool() { return Int() != 0; }
    std::string Str() {
        std::string s(Size(), '\0');
        Raw(&s[0], s.size());
        return s;
    }
    std::vector<real_t> Reals() {
        std::vector<real_t> v(Size());
        Raw(v.data(), v.size() * sizeof(real_t));
        return v;
    }
    std::vector<std::string> Strs() {
        std::vector<std::string> v(Size());
        for (std::string& s : v) { s = Str(); }
        return v;
    }

private:
    const std::vector<char>& bytes_;
    std::size_t at_ = 0;
};

/// Run @a read on rank 0 of @a comm and hand its image to every rank. A
/// refusal on rank 0 becomes the same std::invalid_argument on all of them,
/// so no rank is left waiting for an image that never comes.
template <typename Read>
std::vector<char> ImageFromRoot(MPI_Comm comm, Read read) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    std::vector<char> image;
    long long head[2] = {0, 0};   // failed, bytes
    if (rank == 0) {
        try {
            image = read();
        } catch (const std::exception& err) {
            const std::string what = err.what();
            image.assign(what.begin(), what.end());
            head[0] = 1;
        }
        head[1] = static_cast<long long>(image.size());
    }
    MPI_Bcast(head, 2, MPI_LONG_LONG, 0, comm);
    image.resize(static_cast<std::size_t>(head[1]));
    MPI_Bcast(image.data(), static_cast<int>(head[1]), MPI_CHAR, 0, comm);
    if (head[0] != 0) {
        throw std::invalid_argument(std::string(image.begin(), image.end()));
    }
    return image;
}

}  // namespace

ReceiverConfig::Config HDF5SourceReceiverReader::ReadReceiversOnRoot(
    const std::string& path, int shot_id,
    const std::vector<std::string>& default_types, int expected_space_dim,
    MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    ReceiverConfig::Config read;
    const std::vector<char> image = ImageFromRoot(comm, [&] {
        read = ReadReceivers(path, shot_id, default_types, expected_space_dim);
        Packer out;
        out.Str(read.output_format);
        out.Size(read.receivers.size());
        for (const ReceiverConfig::SingleReceiver& r : read.receivers) {
            out.Real(r.height_above_boundary);
            out.Bool(r.has_height_above_boundary);
            out.Str(r.name);
            out.Reals(r.location);
            out.Strs(r.types);
            out.Real(r.weight);
        }
        return out.bytes;
    });
    if (rank == 0) { return read; }

    Unpacker in(image);
    ReceiverConfig::Config rc;
    rc.output_format = in.Str();
    rc.receivers.resize(in.Size());
    for (ReceiverConfig::SingleReceiver& r : rc.receivers) {
        r.height_above_boundary = in.Real();
        r.has_height_above_boundary = in.Bool();
        r.name = in.Str();
        r.location = in.Reals();
        r.types = in.Strs();
        r.weight = in.Real();
    }
    return rc;
}

HDF5SourceCatalog HDF5SourceReceiverReader::ReadSourcesOnRoot(
    const std::string& path, int shot_id, int expected_space_dim,
    MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    HDF5SourceCatalog read;
    const std::vector<char> image = ImageFromRoot(comm, [&] {
        read = ReadSources(path, shot_id, expected_space_dim);
        for (HDF5SourceEntry& s : read.sources) { s.stf_on_root = true; }
        Packer out;
        out.Int(read.n_samples);
        out.Real(read.dt);
        out.Real(read.t0);
        out.Int(read.space_dim);
        out.Size(read.sources.size());
        for (const HDF5SourceEntry& s : read.sources) {
            out.Int(s.id);
            out.Str(s.label);
            out.Str(s.type);
            out.Reals(s.position);
            out.Real(s.height_above_boundary);
            out.Bool(s.has_height_above_boundary);
            out.Reals(s.direction);
            out.Reals(s.moment_tensor);
            out.Real(s.stf_dt);
            out.Real(s.stf_t0);
        }
        return out.bytes;
    });
    if (rank == 0) { return read; }

    Unpacker in(image);
    HDF5SourceCatalog cat;
    cat.n_samples = in.Int();
    cat.dt = in.Real();
    cat.t0 = in.Real();
    cat.space_dim = in.Int();
    cat.sources.resize(in.Size());
    for (HDF5SourceEntry& s : cat.sources) {
        s.id = in.Int();
        s.label = in.Str();
        s.type = in.Str();
        s.position = in.Reals();
        s.height_above_boundary = in.Real();
        s.has_height_above_boundary = in.Bool();
        s.direction = in.Reals();
        s.moment_tensor = in.Reals();
        s.stf_dt = in.Real();
        s.stf_t0 = in.Real();
        s.stf_on_root = true;
    }
    return cat;
}

}  // namespace SEM
