// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file H5Read.hpp
 * @brief Reading HDF5 the observation file's way: whole datasets and scalar
 *        attributes by name, strings in whatever character set they were
 *        written with (h5py writes UTF-8).
 *
 * Each refuses with std::invalid_argument, naming what is missing and where.
 */

#ifndef SEM_CONFIG_H5READ_HPP
#define SEM_CONFIG_H5READ_HPP

#include "config/H5Util.hpp"

#include <hdf5.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace SEM::H5Read {

[[noreturn]] inline void Refuse(const std::string& why) { throw std::invalid_argument(why); }

inline bool Has(hid_t loc, const std::string& name) {
    return H5Lexists(loc, name.c_str(), H5P_DEFAULT) > 0;
}

inline bool HasAttr(hid_t loc, const char* name) { return H5Aexists(loc, name) > 0; }

inline std::vector<double> Doubles(hid_t loc, const std::string& name) {
    H5Id ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), H5Id::Dataset);
    if (ds.id < 0) { Refuse("no dataset '" + name + "' at " + H5Where(loc)); }
    H5Id sp(H5Dget_space(ds), H5Id::Space);
    std::vector<double> v(static_cast<size_t>(H5Sget_simple_extent_npoints(sp)));
    if (!v.empty()) {
        H5Check(H5Dread(ds, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()),
                "read", loc, name.c_str());
    }
    return v;
}

inline std::vector<long long> Longs(hid_t loc, const std::string& name) {
    H5Id ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), H5Id::Dataset);
    if (ds.id < 0) { Refuse("no dataset '" + name + "' at " + H5Where(loc)); }
    H5Id sp(H5Dget_space(ds), H5Id::Space);
    std::vector<long long> v(static_cast<size_t>(H5Sget_simple_extent_npoints(sp)));
    if (!v.empty()) {
        H5Check(H5Dread(ds, H5T_NATIVE_LLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()),
                "read", loc, name.c_str());
    }
    return v;
}

inline std::vector<std::string> Texts(hid_t loc, const std::string& name) {
    H5Id ds(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), H5Id::Dataset);
    if (ds.id < 0) { Refuse("no dataset '" + name + "' at " + H5Where(loc)); }
    H5Id sp(H5Dget_space(ds), H5Id::Space);
    const auto n = static_cast<size_t>(H5Sget_simple_extent_npoints(sp));
    H5Id ft(H5Dget_type(ds), H5Id::Type);
    H5Id t(H5Tcopy(H5T_C_S1), H5Id::Type);
    H5Tset_size(t, H5T_VARIABLE);
    H5Tset_cset(t, H5Tget_cset(ft));
    std::vector<char*> raw(n, nullptr);
    if (n > 0) {
        H5Check(H5Dread(ds, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()), "read", loc,
                name.c_str());
    }
    std::vector<std::string> out;
    for (char* c : raw) { out.emplace_back(c ? c : ""); }
    if (n > 0) { H5Dvlen_reclaim(t, sp, H5P_DEFAULT, raw.data()); }
    return out;
}

inline double AttrDouble(hid_t loc, const char* name) {
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    if (a.id < 0) { Refuse(std::string("no attribute '") + name + "' at " + H5Where(loc)); }
    double v = 0.0;
    H5Check(H5Aread(a, H5T_NATIVE_DOUBLE, &v), "read", loc, name);
    return v;
}

inline long long AttrLong(hid_t loc, const char* name) {
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    if (a.id < 0) { Refuse(std::string("no attribute '") + name + "' at " + H5Where(loc)); }
    long long v = 0;
    H5Check(H5Aread(a, H5T_NATIVE_LLONG, &v), "read", loc, name);
    return v;
}

inline std::string AttrText(hid_t loc, const char* name) {
    H5Id a(H5Aopen(loc, name, H5P_DEFAULT), H5Id::Attr);
    if (a.id < 0) { Refuse(std::string("no attribute '") + name + "' at " + H5Where(loc)); }
    H5Id ft(H5Aget_type(a), H5Id::Type);
    if (H5Tis_variable_str(ft) > 0) {
        H5Id t(H5Tcopy(H5T_C_S1), H5Id::Type);
        H5Tset_size(t, H5T_VARIABLE);
        H5Tset_cset(t, H5Tget_cset(ft));
        char* c = nullptr;
        H5Check(H5Aread(a, t, &c), "read", loc, name);
        std::string s = c ? c : "";
        H5free_memory(c);
        return s;
    }
    std::string s(H5Tget_size(ft), '\0');
    H5Check(H5Aread(a, ft, s.data()), "read", loc, name);
    return s.substr(0, s.find('\0'));
}

inline std::vector<std::string> Children(hid_t g) {
    H5G_info_t info{};
    H5Gget_info(g, &info);
    std::vector<std::string> out;
    for (hsize_t i = 0; i < info.nlinks; ++i) { out.push_back(H5LinkName(g, i)); }
    return out;
}

}  // namespace SEM::H5Read

#endif  // SEM_CONFIG_H5READ_HPP
