// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file H5Util.hpp
 * @brief Small HDF5 C-API helpers shared by the readers and the writers.
 *
 * The writers' helpers check the status of every HDF5 call they make and stop
 * on the first failure with a message naming the file and the object (the
 * dataset, group or `object@attribute`) the call was for. A full disk or a
 * name written twice is then an error at the write, not a truncated file
 * found by whoever reads it next.
 */
#pragma once

#include <hdf5.h>
#include <mfem.hpp>

#include <string>
#include <vector>

namespace SEM {

/// An HDF5 handle closed by the call its kind needs when it goes out of scope.
struct H5Id {
    hid_t id = -1;
    enum Kind { File, Group, Dataset, Attr, Space, Type, Plist, None } kind = None;
    H5Id() = default;
    H5Id(hid_t i, Kind k) : id(i), kind(k) {}
    H5Id(const H5Id&) = delete;
    H5Id& operator=(const H5Id&) = delete;
    H5Id(H5Id&& o) noexcept : id(o.id), kind(o.kind) { o.id = -1; o.kind = None; }
    H5Id& operator=(H5Id&& o) noexcept {
        reset();
        id = o.id; kind = o.kind; o.id = -1; o.kind = None;
        return *this;
    }
    ~H5Id() { reset(); }
    void reset() {
        if (id < 0) return;
        switch (kind) {
            case File:    H5Fclose(id); break;
            case Group:   H5Gclose(id); break;
            case Dataset: H5Dclose(id); break;
            case Attr:    H5Aclose(id); break;
            case Space:   H5Sclose(id); break;
            case Type:    H5Tclose(id); break;
            case Plist:   H5Pclose(id); break;
            case None: break;
        }
        id = -1; kind = None;
    }
    operator hid_t() const { return id; }
};

/// The name of the `idx`-th link of `group` in name order, whatever its
/// length; empty when there is none. H5Lget_name_by_idx returns the full
/// length even when the buffer it was given is shorter, so a fixed buffer
/// read past its end on any name of 256 characters or more.
inline std::string H5LinkName(hid_t group, hsize_t idx) {
    const ssize_t len = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC,
                                           idx, nullptr, 0, H5P_DEFAULT);
    if (len <= 0) return {};
    std::string name(static_cast<size_t>(len) + 1, '\0');
    H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, idx, name.data(),
                       name.size(), H5P_DEFAULT);
    name.resize(static_cast<size_t>(len));
    return name;
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

/// "<file>:<path of loc>" for an error message, from the handle alone.
inline std::string H5Where(hid_t loc) {
    std::string file = "(unknown file)", path = "(unknown object)";
    const ssize_t nf = H5Fget_name(loc, nullptr, 0);
    if (nf > 0) {
        file.assign(static_cast<size_t>(nf) + 1, '\0');
        H5Fget_name(loc, file.data(), file.size());
        file.resize(static_cast<size_t>(nf));
    }
    const ssize_t np = H5Iget_name(loc, nullptr, 0);
    if (np > 0) {
        path.assign(static_cast<size_t>(np) + 1, '\0');
        H5Iget_name(loc, path.data(), path.size());
        path.resize(static_cast<size_t>(np));
    }
    return file + ":" + path;
}

/// Stop unless `status` (any HDF5 return: an id or an herr_t) is >= 0. `what`
/// is the call, `object` the dataset, group or `@attribute` under `loc` it was
/// for.
inline void H5Check(long long status, const char* what, hid_t loc,
                    const std::string& object) {
    MFEM_VERIFY(status >= 0, "HDF5 " << what << " failed for '" << object
                << "' in " << H5Where(loc));
}

/// Close `h` and stop if the close fails: for a file that is the final flush,
/// for a dataset or attribute possibly its data. `object` names it as in
/// H5Check.
inline void H5Close(H5Id& h, const std::string& file, const std::string& object) {
    if (h.id < 0) return;
    herr_t st = 0;
    switch (h.kind) {
        case H5Id::File:    st = H5Fclose(h.id); break;
        case H5Id::Group:   st = H5Gclose(h.id); break;
        case H5Id::Dataset: st = H5Dclose(h.id); break;
        case H5Id::Attr:    st = H5Aclose(h.id); break;
        case H5Id::Space:   st = H5Sclose(h.id); break;
        case H5Id::Type:    st = H5Tclose(h.id); break;
        case H5Id::Plist:   st = H5Pclose(h.id); break;
        case H5Id::None: break;
    }
    h.id = -1;
    h.kind = H5Id::None;
    MFEM_VERIFY(st >= 0, "HDF5 close failed for '" << object << "' in " << file);
}

/// Create (H5F_ACC_TRUNC or H5F_ACC_EXCL) the file at `path`.
inline H5Id H5CreateFile(const std::string& path, unsigned flags = H5F_ACC_TRUNC) {
    H5Id f(H5Fcreate(path.c_str(), flags, H5P_DEFAULT, H5P_DEFAULT), H5Id::File);
    MFEM_VERIFY(f.id >= 0, "HDF5 cannot create file " << path);
    return f;
}

/// Close a file written with these helpers, checking the final flush.
inline void H5CloseFile(H5Id& file, const std::string& path) {
    H5Close(file, path, "/");
}

inline H5Id H5CreateGroup(hid_t loc, const std::string& name) {
    H5Id g(H5Gcreate2(loc, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
           H5Id::Group);
    H5Check(g.id, "group create", loc, name);
    return g;
}

/// A variable-length UTF-8 string type, as every string this code writes.
inline H5Id H5StringType(hid_t loc, const std::string& object) {
    H5Id t(H5Tcopy(H5T_C_S1), H5Id::Type);
    H5Check(t.id, "string type", loc, object);
    H5Check(H5Tset_size(t, H5T_VARIABLE), "string type size", loc, object);
    H5Check(H5Tset_cset(t, H5T_CSET_UTF8), "string type cset", loc, object);
    return t;
}

/// A simple dataspace of `dims`, or a scalar one when `dims` is empty.
inline H5Id H5Space(const std::vector<hsize_t>& dims, hid_t loc,
                    const std::string& object) {
    H5Id sp(dims.empty() ? H5Screate(H5S_SCALAR)
                         : H5Screate_simple(static_cast<int>(dims.size()),
                                            dims.data(), nullptr),
            H5Id::Space);
    H5Check(sp.id, "dataspace create", loc, object);
    return sp;
}

/// Attribute `name` of `loc`, of file type and memory type `type`, shape
/// `dims` (empty: scalar), from `data`.
inline void H5WriteAttr(hid_t loc, const char* name, hid_t type,
                        const std::vector<hsize_t>& dims, const void* data) {
    const std::string object = std::string("@") + name;
    H5Id sp = H5Space(dims, loc, object);
    H5Id a(H5Acreate2(loc, name, type, sp, H5P_DEFAULT, H5P_DEFAULT), H5Id::Attr);
    H5Check(a.id, "attribute create", loc, object);
    H5Check(H5Awrite(a, type, data), "attribute write", loc, object);
    H5Close(a, H5Where(loc), object);
}

inline void H5WriteAttr(hid_t loc, const char* name, double v) {
    H5WriteAttr(loc, name, H5T_NATIVE_DOUBLE, {}, &v);
}
inline void H5WriteAttr(hid_t loc, const char* name, int32_t v) {
    H5WriteAttr(loc, name, H5T_NATIVE_INT32, {}, &v);
}
inline void H5WriteAttr(hid_t loc, const char* name, int64_t v) {
    H5WriteAttr(loc, name, H5T_NATIVE_INT64, {}, &v);
}
inline void H5WriteAttr(hid_t loc, const char* name, const std::vector<double>& v) {
    H5WriteAttr(loc, name, H5T_NATIVE_DOUBLE, {static_cast<hsize_t>(v.size())},
                v.data());
}
inline void H5WriteAttr(hid_t loc, const char* name, const std::string& v) {
    H5Id t = H5StringType(loc, std::string("@") + name);
    const char* c = v.c_str();
    H5WriteAttr(loc, name, t, {}, &c);
}
inline void H5WriteAttr(hid_t loc, const char* name, const char* v) {
    H5WriteAttr(loc, name, std::string(v));
}
inline void H5WriteAttr(hid_t loc, const char* name,
                        const std::vector<std::string>& v) {
    H5Id t = H5StringType(loc, std::string("@") + name);
    std::vector<const char*> c(v.size());
    for (size_t i = 0; i < v.size(); ++i) c[i] = v[i].c_str();
    H5WriteAttr(loc, name, t, {static_cast<hsize_t>(v.size())}, c.data());
}

/// Dataset `name` under `loc` of file and memory type `type`, shape `dims`,
/// from `data`; returned open so the caller can attach attributes, and closed
/// with H5Close when it is done.
inline H5Id H5WriteDataset(hid_t loc, const std::string& name, hid_t type,
                           const std::vector<hsize_t>& dims, const void* data) {
    H5Id sp = H5Space(dims, loc, name);
    H5Id ds(H5Dcreate2(loc, name.c_str(), type, sp, H5P_DEFAULT, H5P_DEFAULT,
                       H5P_DEFAULT),
            H5Id::Dataset);
    H5Check(ds.id, "dataset create", loc, name);
    H5Check(H5Dwrite(ds, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data),
            "dataset write", loc, name);
    return ds;
}

/// As above, closing the dataset (checked) before returning.
inline void H5WriteDatasetAndClose(hid_t loc, const std::string& name, hid_t type,
                                   const std::vector<hsize_t>& dims,
                                   const void* data) {
    H5Id ds = H5WriteDataset(loc, name, type, dims, data);
    H5Close(ds, H5Where(loc), name);
}

}  // namespace SEM
