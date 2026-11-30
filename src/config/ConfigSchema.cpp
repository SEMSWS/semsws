// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigSchema.cpp
 * @brief The run YAML's sections, keys and rules; see ConfigSchema.hpp
 */

#include "config/ConfigSchema.hpp"
#include "config/ConfigError.hpp"
#include "config/ConfigTypes.hpp"

#include "common/AnisotropicModuli.hpp"
#include "geo/IsotropicSolid.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/common/BoxRules.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>

#include <mpi.h>

namespace SEM {

using namespace Schema;

namespace {

/// Whether the file can be opened at all. The alternative is to let the reader
/// find out, which is after the mesh is read and the ranks are up.
bool FileIsReadable(const std::string& path) { return std::ifstream(path).good(); }

/// Whether @a path can be opened, asked on rank 0 alone and answered on every
/// rank. Validation runs on every rank of a run, and a bundle path checked by
/// each of them is one metadata operation per rank on a parallel filesystem
/// for a file only rank 0 reads. Collective over MPI_COMM_WORLD when MPI is up.
bool OpensOnRoot(const std::string& path) {
    if (!MpiRunning()) { return FileIsReadable(path); }
    int opens = IsRootRank() && FileIsReadable(path) ? 1 : 0;
    MPI_Bcast(&opens, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return opens != 0;
}

// =============================================================================
// Conditions
// =============================================================================

Condition Is(std::string key, std::vector<std::string> words) {
    return [=](const Place& p) { return p.Is(key, words); };
}
Condition On(std::string key) { return [=](const Place& p) { return p.On(key); }; }
Condition Has(std::string key) { return [=](const Place& p) { return p.Has(key); }; }
Condition Not(Condition c) { return [=](const Place& p) { return !c(p); }; }
Condition Either(Condition a, Condition b) {
    return [=](const Place& p) { return a(p) || b(p); };
}
Condition Both(Condition a, Condition b) {
    return [=](const Place& p) { return a(p) && b(p); };
}
/// The condition on the section around this one.
Condition Around(Condition c) { return [=](const Place& p) { return p.up && c(*p.up); }; }

bool Always(const Place&) { return true; }
bool InARun(const Place& p) { return p.ctx.run; }
bool ForAMesh(const Place& p) { return !p.ctx.run; }
bool Adjoint(const Place& p) { return p.ctx.adjoint; }
bool BornLike(const Place& p) {
    return p.ctx.mode == SimulationMode::Born || p.ctx.mode == SimulationMode::GnHvp;
}
bool Not3D(const Place& p) { return p.ctx.dim != 3; }

/// `keys`, none of them looked at unless the condition holds.
std::vector<Key> UsedWhen(Condition c, std::vector<Key> keys) {
    for (Key& k : keys) { k.Used(c); }
    return keys;
}

Key Latitude(std::string name) {
    return Key(std::move(name), Type::Double).Range(
        [](double v) { return v >= -90.0 && v <= 90.0; }, "must be in [-90, 90]");
}
Key Longitude(std::string name) {
    return Key(std::move(name), Type::Double).Range(
        [](double v) { return v >= -360.0 && v <= 360.0; }, "must be in [-360, 360]");
}

std::vector<Key> Joined(std::vector<Key> a, const std::vector<Key>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

/// The section `path` names, from the root.
YAML::Node FromRoot(const Place& p, const std::string& section) {
    return At(p.ctx.root, section);
}

std::string MaterialType(const Place& p) { return Word(At(FromRoot(p, "material"), "type")); }

// =============================================================================
// Anisotropic parameters
// =============================================================================

/// Every parameter of every parameterization, 2D and 3D, but `rho`: which of
/// them a run takes is checked where its parameterization is known.
const std::vector<std::string>& AllModuli() {
    static const std::vector<std::string> all = [] {
        std::set<std::string> names;
        for (const auto& param : AnisoParams()) {
            for (int dim : {2, 3}) {
                for (const std::string& n : AnisotropicParameterNames(param.first, dim)) {
                    if (n != "rho") { names.insert(n); }
                }
            }
        }
        return std::vector<std::string>(names.begin(), names.end());
    }();
    return all;
}

std::vector<std::string> ParameterizationNames() {
    std::vector<std::string> names;
    for (const auto& p : AnisoParams()) { names.push_back(p.second); }
    return names;
}

/// The parameterization a material block names.
AnisoParam ParamOf(const YAML::Node& material) {
    const YAML::Node text = At(material, "parameterization");
    return ParseAnisoParam(text.IsDefined() ? Word(text)
                                            : kDefaultAnisotropicParameterization);
}

/// Whether `name` is a parameter of this block's parameterization.
bool IsOwn(const Place& p, const std::string& name) {
    const auto own = AnisotropicParameterNames(ParamOf(p.node), p.ctx.dim);
    return std::find(own.begin(), own.end(), name) != own.end();
}

// =============================================================================
// Rules: what is asked of several keys at once
// =============================================================================

std::string FrequenciesRule(const Place&, const YAML::Node& fr, const std::string& name) {
    if (fr.IsMap()) {
        for (const auto& kv : fr) {
            const std::string k = Word(kv.first);
            if (k != "min" && k != "max" && k != "step") {
                return "Unknown key `" + k + "` in " + name + " (allowed: max, min, step)";
            }
        }
        double v[3];
        const char* keys[] = {"min", "max", "step"};
        for (int i = 0; i < 3; i++) {
            if (!fr[keys[i]]) { return name + " needs min, max and step"; }
            if (!YAML::convert<double>::decode(fr[keys[i]], v[i])) {
                return name + "." + keys[i] + " must be a number";
            }
        }
        return v[0] > 0.0 && v[1] >= v[0] && v[2] > 0.0
            ? "" : name + ": need 0 < min <= max and step > 0";
    }
    if (!fr.IsSequence()) { return name + " must be a list or {min, max, step}"; }
    if (fr.size() == 0) { return name + " is empty"; }
    for (const auto& f : fr) {
        double v = 0.0;
        if (!YAML::convert<double>::decode(f, v) || !(v > 0.0)) {
            return name + " must be positive numbers";
        }
    }
    return "";
}

/// The parameters an anisotropic block states belong to its parameterization:
/// one of another, or of another dimension (c12 in 2D, epsilon with voigt),
/// would not be read.
std::string AnisotropicRule(const Place& p) {
    if (!p.Is("type", {"anisotropic_elastic"})) { return ""; }
    for (const std::string& k : AllModuli()) {
        if (!IsOwn(p, k) && (p.Has(k) || p.Has(k + "_file"))) {
            return p.Name(k) + " is not a parameter of the " + AnisoParamName(ParamOf(p.node))
                 + " parameterization in " + std::to_string(p.ctx.dim) + "D";
        }
    }
    return "";
}

/// 1/Q files. `attenuation.enabled` is the only switch: a file never turns
/// attenuation on, so one named with it off is left unread and said so, and an
/// attenuating adios2 material with no 1/Q to read would otherwise run without
/// Q. A file is taken under either name; both at once would leave the reader
/// to pick one, and one named where no format reads it would be dropped.
std::string QinvRule(const Place& p) {
    const YAML::Node atten = p["attenuation"];
    const bool on = At(atten, "enabled").as<bool>(false);
    const bool adios2 = p.Is("format", {"adios2"});
    const bool shear = !p.Is("type", {"isotropic_acoustic"});
    for (const std::string q : {"qinv_kappa", "qinv_mu"}) {
        const std::string in_files = p.Name("attenuation.files." + q);
        const std::string as_key = p.Name(q + "_file");
        const bool has_key = p.Has(q + "_file");
        const bool has_files = At(At(atten, "files"), q).IsDefined();
        const std::string key = has_key ? as_key : in_files;
        if (!has_key && !has_files) {
            if (on && adios2 && (shear || q == "qinv_kappa")) {
                return p.path + ".attenuation.enabled is true with format=adios2, and no 1/Q"
                       " file is named for " + q + ": give " + as_key + " or " + in_files;
            }
        } else if (has_key && has_files) {
            return as_key + " and " + in_files + " name the same file; give one";
        } else if (!on) {
            if (IsRootRank()) {
                std::cerr << "WARNING: " << key << " names a 1/Q file, but " << p.path
                          << ".attenuation.enabled is not true, so attenuation is off and"
                          << " the file is not read\n";
            }
        } else if (!adios2) {
            return key + " is read by format=adios2 only (format is '" + p.Word("format") + "')";
        } else if (!shear && q == "qinv_mu") {
            return key + ": an acoustic material has no shear Q";
        }
    }
    return "";
}

/// Everything asked of a material block as a whole, flat or one side of a
/// coupled one.
std::string MaterialRule(const Place& around, const YAML::Node& node, const std::string& name) {
    const Place p{around.ctx, node, name, &around};
    if (p.Is("type", {"coupled"})) { return ""; }
    const std::string why = AnisotropicRule(p);
    if (!why.empty()) { return why; }
    if (p.Is("type", {"isotropic_elastic"}) && p.Is("format", {"constant"})) {
        const std::string no = Geo::SolidRefusal(p["vp"].as<double>(), p["vs"].as<double>(),
                                                 p.ctx.dim, p.Name("vp"), p.Name("vs"));
        if (!no.empty()) { return no; }
    }
    return QinvRule(p);
}

/// The two domains must not overlap: an attribute claimed by both would put
/// the same elements in both submeshes, and the interface detection downstream
/// would then find no cut face at all.
std::string DomainsRule(const Place&, const YAML::Node& mat, const std::string& name) {
    if (Word(At(mat, "type")) != "coupled") { return ""; }
    const std::vector<int> fluid = ReadDomainAttributes(mat["fluid"]);
    for (int a : ReadDomainAttributes(mat["solid"])) {
        if (std::find(fluid.begin(), fluid.end(), a) != fluid.end()) {
            return name + " attribute " + std::to_string(a) + " is claimed by both "
                 + name + ".fluid and " + name + ".solid";
        }
    }
    return "";
}

/// `model` is a reference model's name for radial_1d, and for geographic_grid
/// a file, taken from the directory the config sits in.
/// What needs the file opened -- its columns, its depth -- names a band, and a
/// band is a mesh attribute, which this layer does not have; that is the
/// builder's (GeographicGrid::CheckBand).
std::string ModelRule(const Place& p, const YAML::Node& value, const std::string& name) {
    if (p.Is("format", {"radial_1d"})) {
        const auto& names = Geo::BuiltinRadialModelNames();
        return p.Is("model", names) ? ""
            : "Invalid " + name + ": must be one of " + Geo::BuiltinRadialModelList() + " (got "
              + value.as<std::string>() + ")";
    }
    if (!p.Is("format", {"geographic_grid"})) { return ""; }
    const std::string resolved = ResolveBesideConfig(value.as<std::string>(), p.ctx.file);
    // Quoted as resolved rather than as written, so that a wrong relative path
    // is a wrong path rather than a mystery.
    return FileIsReadable(resolved) ? "" : name + ": cannot read " + resolved
        + ". A relative path is taken from the directory holding " + p.ctx.file
        + ", not from the working directory.";
}

/// The file is there, asked on rank 0: the one rank that reads it. Its schema
/// is checked when it is parsed.
std::string BundleRule(const Place&, const YAML::Node& value, const std::string&) {
    const std::string file = value.as<std::string>();
    return OpensOnRoot(file) ? "" : "Source file not found: " + file;
}

std::string WaveletFileRule(const Place& p, const YAML::Node& value, const std::string& name) {
    const std::string file = value.as<std::string>();
    return !p.Is("type", {"external"}) || FileIsReadable(file)
        ? "" : "Wavelet file not found: " + file + " (" + name + ")";
}

/// A wavelet's amplitude or delay beside an external file, whose samples are
/// the wavelet: only the value that changes nothing.
Check Samples(double neutral) {
    return [neutral](const Place& p, const YAML::Node& v, const std::string& name) {
        return !p.Is("type", {"external"}) || v.as<double>() == neutral ? std::string()
            : name + " does not apply to wavelet.type=external, whose file's samples are used as"
              " they are; put it into the samples and leave the key out";
    };
}

/// A `list:` in the YAML, or the bundle a `file:` names; never both.
std::string SourcesRule(const Place&, const YAML::Node& sources, const std::string&) {
    const bool list = At(sources, "list").IsDefined();
    const bool file = At(sources, "file").IsDefined();
    if (list && file) {
        return "sources.list and sources.file are mutually exclusive "
               "(inline list OR HDF5 bundle, not both)";
    }
    return list || file ? "" : "sources must define either `list:` (inline) or "
                               "`file:` (HDF5 bundle)";
}

std::string ReceiverTypesRule(const Place&, const YAML::Node& types, const std::string&) {
    for (const auto& t : types) {
        const std::string why = ReceiverTypeRefusal(t.as<std::string>());
        if (!why.empty()) { return why; }
    }
    return "";
}

std::string UniqueRule(const Place&, const YAML::Node& list, const std::string& name) {
    std::set<std::string> seen;
    for (const auto& v : list) {
        if (!seen.insert(v.as<std::string>()).second) {
            return name + " has a duplicate entry '" + v.as<std::string>() + "'";
        }
    }
    return "";
}

/// The rotation into up/north/east is applied by the ASCII and HDF5 writers,
/// and HDF5 records which frame it wrote. SU does neither: it would write
/// x/y/z under a config that asked for z/n/e -- a different frame with nothing
/// in the file to say so -- so that pair is refused rather than half honoured.
bool WritesSU(const Place& p) {
    for (const auto& f : p["formats"]) { if (Word(f) == "su") { return true; } }
    return false;
}

/// Every station is written under its name -- an HDF5 group, an ASCII file --
/// so two of one name are one station: the second's channels could not be
/// written, and its ASCII traces overwrote the first's. A `line` names its
/// points R001, R002, ..., which a `list` entry can name as well.
std::string ReceiverNamesRule(const Place&, const YAML::Node& receivers, const std::string&) {
    std::map<std::string, std::string> where;
    std::string why;
    auto take = [&](const std::string& name, const std::string& from) {
        const auto [it, fresh] = where.emplace(name, from);
        if (!fresh) {
            why = "Duplicate receiver name '" + name + "': " + it->second + " and " + from
                + " both use it. Receiver names must be unique; rename the list entry (a "
                  "receivers.line names its points R001, R002, ...).";
        }
        return fresh;
    };
    const YAML::Node list = At(receivers, "list");
    for (size_t i = 0; list.IsDefined() && i < list.size(); i++) {
        if (!take(ListReceiverName(list[i], i),
                  "receivers.list[" + std::to_string(i) + "]")) { return why; }
    }
    const YAML::Node line = At(receivers, "line");
    const int count = line.IsDefined() ? line["n_points"].as<int>() : 0;
    for (int i = 0; i < count; i++) {
        if (!take(LineReceiverName(i), "receivers.line point " + std::to_string(i + 1)
                  + " (auto-named)")) { return why; }
    }
    return "";
}

/// metis_coupled partitions by the fluid's attributes, so there has to be a
/// fluid, and a partition left to make.
std::string CoupledPartitionRule(const Place& p, const YAML::Node& value,
                                 const std::string& name) {
    if (Word(value) != "metis_coupled") { return ""; }
    if (p.Is("type", {"prepart_mfem"})) {
        return name + ": metis_coupled does not apply to mesh.type=prepart_mfem, which is"
               " partitioned already; use partition_mesh --method metis_coupled";
    }
    return !p.ctx.run || MaterialType(p) == "coupled" ? ""
        : name + ": metis_coupled balances fluid against solid, so it needs material.type:"
          " coupled (got '" + MaterialType(p) + "')";
}

/// The water depth is measured against the model's sea level, so a run without
/// a geographic model has nothing to measure against.
std::string OceanRule(const Place& p, const YAML::Node& ocean, const std::string& name) {
    return !At(ocean, "enabled").as<bool>(false) || p.ctx.has_geo() ? "" : name + " needs to know the mesh's ellipticity, from the"
        " mesh's record or from mesh.ellipticity: the water depth is measured against the 1D"
        " model's sea level, and the model has to match the one the mesh was built from";
}

/// The model parameters a medium has, by the name `born:` gives a perturbation
/// (`d<name>`) or `born.model` a field: BornRun::PerturbationOf and
/// PerturbModel read the same.
std::set<std::string> BornParameters(const YAML::Node& medium, const std::string& type,
                                     int dim) {
    const bool fluid = type == "isotropic_acoustic";
    std::set<std::string> names = {"rho"};
    if (type == "anisotropic_elastic") {
        const auto own = AnisotropicParameterNames(ParamOf(medium), dim);
        names.insert(own.begin(), own.end());
    } else {
        names.insert("vp");
        if (!fluid) { names.insert("vs"); }
    }
    if (At(At(medium, "attenuation"), "enabled").as<bool>(false)) {
        names.insert("qinv_kappa");
        if (!fluid) { names.insert("qinv_mu"); }
    }
    return names;
}

/// `born` gives the model perturbation, or for finite_difference the perturbed
/// model whole: J v = (u(m + epsilon v) - u(m)) / epsilon, any parameter the
/// material reads, with no linearisation of its own.
std::string BornRule(const Place& around, const YAML::Node& node, const std::string& name) {
    const Place born{around.ctx, node, name, &around};
    const std::string mode = Word(At(FromRoot(born, "simulation"), "mode"));
    const bool gn = born.ctx.mode == SimulationMode::GnHvp;
    bool any = false;
    for (const auto& kv : node) { any = any || Word(kv.first)[0] == 'd'; }
    if (!born.Is("method", {"finite_difference"})) {
        if (born.Has("epsilon") || born.Has("model")) {
            return "born.epsilon and born.model belong to born.method: finite_difference";
        }
        if (!any) {
            return "simulation.mode: " + mode + " needs a `born:` section with at least one of"
                   " dvp, dvs, drho, dqinv_kappa, dqinv_mu (or d<parameter> for an anisotropic"
                   " medium), the model perturbation as .bp fields on the (parent) mesh";
        }
    } else {
        if (any) {
            return "born.method: finite_difference takes the perturbed model (born.model) and"
                   " born.epsilon, not dvp/dvs/drho/dqinv_kappa/dqinv_mu";
        }
        if (At(node, "model").size() == 0) {
            return "born.method: finite_difference needs born.model, the perturbed model's .bp"
                   " files by field (vp, vs, rho, qinv_kappa, qinv_mu)";
        }
        if (!gn) {
            return "born.method: finite_difference is implemented for simulation.mode: gn_hvp";
        }
    }

    const std::string type = MaterialType(born);
    const YAML::Node mat = FromRoot(born, "material");
    // gn_hvp takes every medium BornSource linearises; born, the coupled run.
    const MaterialTypeInfo* info = FindMaterialType(type);
    if (!(gn ? info && info->born : type == "coupled")) {
        std::vector<std::string> others;
        int n = 0;
        const MaterialTypeInfo* t = MaterialTypeTable(n);
        for (int i = 0; gn && i < n; ++i) {
            if (t[i].born && t[i].type != SEM::MaterialType::Coupled) {
                others.push_back(t[i].name);
            }
        }
        std::string list = "coupled";
        for (size_t i = 0; i < others.size(); ++i) {
            list += (i + 1 == others.size() ? " or " : ", ") + others[i];
        }
        return "simulation.mode: " + mode + " is implemented for material.type: " + list
             + " only (got '" + type + "')";
    }
    if (type == "isotropic_acoustic" && born.Has("dvs")) {
        return "born.dvs: an acoustic medium has no shear velocity";
    }
    if (type == "isotropic_acoustic" && born.Has("dqinv_mu")) {
        return "born.dqinv_mu: an acoustic medium has no shear attenuation";
    }
    // An anisotropic medium is perturbed in its own parameters: the whole
    // medium, or a coupled run's solid (whose water still takes dvp).
    const YAML::Node medium = type == "coupled" ? At(mat, "solid") : mat;
    const bool aniso = Word(At(medium, "type")) == "anisotropic_elastic";
    for (const std::string k : {"dvp", "dvs"}) {
        if (aniso && born.Has(k) && !(type == "coupled" && k == "dvp")) {
            return "born." + k + ": an anisotropic medium is perturbed in its own parameters,"
                   " d<name>, drho and dqinv_kappa, dqinv_mu";
        }
    }
    const Place at{born.ctx, medium, "", nullptr};
    for (const std::string& k : AllModuli()) {
        if (!born.Has("d" + k) || (aniso && IsOwn(at, k))) { continue; }
        return aniso ? "born.d" + k + " is not a parameter of the "
                       + AnisoParamName(ParamOf(medium)) + " parameterization in "
                       + std::to_string(born.ctx.dim) + "D"
                     : "born.d" + k + " perturbs an anisotropic medium; this one takes dvp,"
                       " dvs, drho";
    }
    // What is left is a field for a parameter no medium of the run has, which
    // would be dropped: 1/Q where nothing attenuates, above all.
    std::set<std::string> known_names;
    if (type == "coupled") {
        known_names = BornParameters(At(mat, "fluid"), "isotropic_acoustic", born.ctx.dim);
    }
    const auto own = BornParameters(medium, aniso ? "anisotropic_elastic"
                                    : type == "coupled" ? "isotropic_elastic" : type,
                                    born.ctx.dim);
    known_names.insert(own.begin(), own.end());
    const bool fd = born.Is("method", {"finite_difference"});
    const YAML::Node given = fd ? At(node, "model") : node;
    for (const auto& kv : given) {
        const std::string key = Word(kv.first);
        if (!fd && key[0] != 'd') { continue; }
        const std::string k = fd ? key : key.substr(1);
        if (known_names.count(k)) { continue; }
        const std::string full = std::string("born.") + (fd ? "model." : "") + key;
        if (k.rfind("qinv_", 0) != 0) {
            return full + ": no medium of this run has that parameter to perturb";
        }
        const std::string why = ": no medium of this run has that 1/Q; attenuation.enabled is"
                                " the switch, and a fluid has no qinv_mu";
        if (!fd) { return full + why; }
        // A 1/Q file with attenuation off, as QinvRule has it.
        if (IsRootRank()) { std::cerr << "WARNING: " << full << why
                                      << "; the file is not read\n"; }
    }
    return "";
}

// =============================================================================
// The sections
// =============================================================================

/// An entry of a `formats:` list, of one of `types`.
std::vector<Key> OutputFormatKeys(const std::vector<std::string>& types) {
    const Condition gmt = Is("type", {"gmt"});
    const Condition circle = Is("type", {"great_circle"});
    auto of = [](const std::vector<std::string>& formats, Key key) {
        std::string names;
        for (const std::string& f : formats) { names += (names.empty() ? "" : " or ") + f; }
        return key.Unread(Not(Is("type", formats)), "it is an option of format " + names);
    };
    const std::string where = "a great_circle has no default: give it latitude, longitude and"
                              " azimuth, as `{type: great_circle, latitude: .., longitude: ..,"
                              " azimuth: ..}`";
    return {
        Key("type", Type::Text).Needed().In(types),
        of({"paraview"}, Key("refinement", Type::Int)),
        of({"paraview"}, Key("data_format", Type::Text).In({"ascii", "binary", "binary32"})),
        of({"paraview"}, Key("compression", Type::Int)),
        // The spacing of an axis with one point is a division by zero.
        of({"gmt"}, Key("resolution", Type::Ints)).Used(gmt).AtLeast(2).Rule(
            [](const Place&, const YAML::Node& v, const std::string& name) {
                return v.size() == 2 ? "" : name + " must be two whole numbers of at least 2,"
                                            " [nx, ny]";
            }),
        of({"gmt"}, Key("cross_sections", Type::Section, {
            Key("yz", Type::Reals), Key("xz", Type::Reals), Key("xy", Type::Reals)})),
        of({"surface", "great_circle"}, Key("name", Type::Text)),
        of({"surface"}, Key("spacing", Type::Double).Positive()),
        of({"surface"}, Key("depth", Type::Double)),
        of({"great_circle"}, Latitude("latitude")).Needed(circle, where),
        of({"great_circle"}, Longitude("longitude")).Needed(circle, where),
        of({"great_circle"}, Key("azimuth", Type::Double)).Needed(circle, where),
        of({"great_circle"}, Key("n_angle", Type::Int)).AtLeast(4),
        of({"great_circle"}, Key("n_radius", Type::Int)).AtLeast(2),
    };
}

/// A `formats:` list: each entry a name, or a mapping that sets the format's
/// own options too. A block that is not `shown` is asked for the grids only.
std::string FormatsRule(const Place& p, const YAML::Node& list, const std::string& name,
                        bool shown, const std::vector<Key>& keys) {
    for (size_t i = 0; i < list.size(); i++) {
        const YAML::Node entry = list[i];
        const std::string where = name + "[" + std::to_string(i) + "]";
        if (!shown) {
            Find(keys, "resolution")->CheckIn(Place{p.ctx, entry, where, &p});
            continue;
        }
        if (entry.IsScalar()) {
            // A name is the mapping that states nothing else, so one whose
            // mapping has to state more is refused.
            YAML::Node named;
            named["type"] = entry;
            CheckKeys(keys, Place{p.ctx, named, where, &p});
            if (Word(entry) != "gmt") { continue; }
            return where + ": format `gmt` requires the mapping form (e.g. `{type: gmt,"
                   " resolution: [200,200], cross_sections: {xy: [0.0]}}`), its defaults being"
                   " a 100x100 magnitude image of the mid-planes";
        }
        if (!entry.IsMap()) {
            return where + " must be either a name (`paraview`) or a mapping"
                   " (`{type: gmt, ...}`)";
        }
        CheckKeys(keys, Place{p.ctx, entry, where, &p});
    }
    return "";
}

/// What a vis block writes, none when it is off or not read: one output for a single-physics run, one
/// for each side of a coupled one that is not off, whose keys are its own or
/// else the block's.
struct VisOutput {
    std::string name;      ///< the block, or the side, whose `fields` it is
    std::string type;      ///< the medium's material type
    YAML::Node fields, formats;
    bool inherits;         ///< its fields are the block's, not a side's own
};

std::vector<VisOutput> VisOutputs(const Place& p) {
    std::vector<VisOutput> outputs;
    if (!p.On("enabled") || Adjoint(p)) { return outputs; }
    const YAML::Node material = At(p.ctx.root, "material");
    auto add = [&](const std::string& name, const YAML::Node& medium, const YAML::Node& own) {
        auto key = [&](const std::string& k) {
            const YAML::Node v = At(own, k);
            return v.IsDefined() ? v : p[k];
        };
        outputs.push_back({name, Word(At(medium, "type")), key("fields"), key("formats"),
                           !At(own, "fields").IsDefined()});
    };
    if (MaterialType(p) != "coupled") {
        add(p.path, material, YAML::Node(YAML::NodeType::Undefined));
        outputs.back().inherits = false;
        return outputs;
    }
    for (const std::string side : {"fluid", "solid"}) {
        const YAML::Node own = p[side];
        if (!At(own, "enabled").as<bool>(true)) { continue; }
        add(p.Name(side), At(material, side), own);
    }
    return outputs;
}

/// Whether a list has any of `words`, an entry being a word or `{type: word}`.
bool Lists(const YAML::Node& list, const std::set<std::string>& words) {
    for (size_t i = 0; list.IsSequence() && i < list.size(); i++) {
        const YAML::Node v = list[i];
        if (words.count(v.IsMap() ? Word(At(v, "type")) : Word(v))) { return true; }
    }
    return false;
}

/// An enabled block whose outputs name no format, and one that names no field.
std::string VisRule(const Place& p, const std::vector<VisOutput>& outputs) {
    bool any = outputs.empty();
    for (const VisOutput& o : outputs) {
        any = any || o.formats.size() > 0;
        if (o.fields.IsSequence() && o.fields.size() == 0 && o.formats.size() > 0) {
            return o.name + ".fields is empty, so nothing would be written";
        }
    }
    return any ? "" : p.path + ".enabled is true and .formats names none, so nothing would be"
                      " written";
}

/// A field no writer of the formats listed makes was left out without a word,
/// and the `PS` of a solid was -- its acceleration with the sign turned.
std::string WavefieldRule(const Place& around, const YAML::Node& node, const std::string& name) {
    const Place p{around.ctx, node, name, &around};
    const std::vector<VisOutput> outputs = VisOutputs(p);
    for (const VisOutput& o : outputs) {
        if (!(o.formats.size() > 0)) { continue; }
        for (const std::string field : {"DIV", "CURL"}) {
            if (Lists(o.fields, {field}) && !Lists(o.formats, {"surface", "great_circle"})) {
                return o.name + ".fields: " + field + " is written by the formats surface and"
                       " great_circle only, and .formats has neither";
            }
        }
        if (o.type != "isotropic_acoustic" && Lists(o.fields, {"PS"})) {
            return o.name + ".fields: PS is a fluid's pressure, and no writer makes a solid's"
                 + (o.inherits ? "; give the solid its own .fields" : "");
        }
        if (o.type == "isotropic_acoustic" && Lists(o.fields, {"CURL"}) && IsRootRank()) {
            std::cerr << "WARNING: " << o.name << ".fields: a fluid has no CURL; it is not"
                         " written\n";
        }
    }
    return VisRule(p, outputs);
}

/// An anisotropic medium's moduli are fields of no other.
std::string MaterialVisRule(const Place& around, const YAML::Node& node,
                            const std::string& name) {
    const Place p{around.ctx, node, name, &around};
    const std::vector<VisOutput> outputs = VisOutputs(p);
    for (const std::string& c : AnisotropicModuliNames(3)) {
        const auto& own = AnisotropicModuliNames(p.ctx.dim);
        const bool here = std::find(own.begin(), own.end(), c) != own.end();
        bool listed = false, made = false;
        for (const VisOutput& o : outputs) {
            listed = listed || Lists(o.fields, {c});
            made = made || (here && Lists(o.fields, {c}) && o.type == "anisotropic_elastic");
        }
        if (listed && !made) {
            return name + ".fields: " + c + " is a modulus of an anisotropic_elastic medium"
                   " in " + (here ? "any dimension" : "3D") + ", and this run writes none";
        }
    }
    return VisRule(p, outputs);
}

/// What a vis block says, a side of one included; its values are read where
/// `shown` holds, and a block that is off may hold a draft.
std::vector<Key> OutputKeys(Condition shown, const std::vector<std::string>& fields,
                            const std::vector<std::string>& types) {
    const std::vector<Key> entry = OutputFormatKeys(types);
    return {
        Key("interval", Type::Int).Used(shown).AtLeast(1),
        Key("fields", Type::Texts).NullIsAbsent().Used(shown).In(fields),
        Key("formats", Type::Any).NullIsAbsent().Rule(
            [shown, entry](const Place& p, const YAML::Node& v, const std::string& name) {
                const bool on = shown(p);
                return v.IsSequence() ? FormatsRule(p, v, name, on, entry)
                    : on ? name + " must be a list of output formats" : std::string();
            }),
    };
}

Key VisKey() {
    const Condition on = On("enabled");
    const Condition around_on = Around(on);
    const Key enabled = Key("enabled", Type::Bool).Default("false");
    const std::string unwritten = "a run that writes kernels or a misfit writes no snapshots;"
                                  " run simulation.mode: forward for them";
    const std::vector<std::string> traces = {"DISP", "VEL", "ACC", "PS", "DIV", "CURL"};
    std::vector<std::string> model = {"vp", "vs", "rho", "qkappa", "qmu"};
    for (const std::string& c : AnisotropicModuliNames(3)) { model.push_back(c); }

    auto wavefield = [&](Condition shown) {
        std::vector<Key> keys = OutputKeys(shown, traces, OutputFormatNames(false));
        keys.push_back(Key("components", Type::Ints).NullIsAbsent().Unread(
            [shown](const Place& p) {
                return shown(p) && p["formats"].size() > 0 && !Lists(p["formats"], {"gmt"});
            }, "it is an option of format gmt, and .formats has none").Used(shown));
        return keys;
    };
    auto material = [&](Condition shown) {
        std::vector<Key> keys = OutputKeys(shown, model, OutputFormatNames(true));
        keys.erase(keys.begin());   // no interval: written once
        return keys;
    };
    auto side = [&](const char* name, std::vector<Key> keys) {
        return Key(name, Type::Section,
                   Joined({Key("enabled", Type::Bool).Used(around_on)}, keys))
            .Unread([](const Place& p) { return MaterialType(p) != "coupled"; },
                    "only a coupled run has two sides");
    };
    std::vector<Key> whole = wavefield(on);
    for (Key& k : whole) {
        if (k.Name() == "interval" || k.Name() == "formats") {
            k.Needed(on, "when wavefield enabled");
        }
    }
    return Key("vis", Type::Section, {
        Key("directory", Type::Text),
        Key("mesh", Type::Section, {enabled}).Rule(
            [](const Place&, const YAML::Node& v, const std::string& name) {
                return v.IsMap() ? std::string() : name + " must be a mapping (`{enabled: true}`)";
            }),
        Key("wavefield", Type::Section, Joined(Joined({enabled}, whole), {
            side("fluid", wavefield(around_on)), side("solid", wavefield(around_on))}))
            .Unread(Adjoint, unwritten).Rule(WavefieldRule),
        Key("material", Type::Section, Joined(Joined({enabled}, material(Always)), {
            side("fluid", material(around_on)), side("solid", material(around_on))}))
            .Unread(Adjoint, unwritten).Rule(MaterialVisRule),
    });
}

/// The switch of a block that can be off. It has to be stated, so that no
/// block is on without saying so.
Key EnabledKey() {
    return Key("enabled", Type::Bool).Needed(nullptr,
        "state `enabled: true` or `enabled: false`; left out it does not mean on");
}

Key SimulationKey() {
    return Key("simulation", Type::Section, {
        // A mesh does not need it -- a cubed sphere is three-dimensional and a
        // box says its own shape -- and then it is 3.
        Key("dimension", Type::Int).Needed(InARun).Default("3")
            .Needed([](const Place& p) { return Word(At(FromRoot(p, "mesh"), "type")) == "box"; },
                    "a box is built in it").Range(
            [](double v) { return v == 2 || v == 3; }, "must be 2 or 3"),
        Key("order", Type::Int).Needed().AtLeast(1),
        Key("mode", Type::Text).In(SimulationModeNames()).Default("forward"),
        Key("dt", Type::Real).Needed(InARun).Positive(),
        // An observation file (sources.file, format 4.x) sets the window
        // itself; a run of a 3.x bundle is refused without steps when the
        // bundle is read (YamlConfig::GetNumSteps).
        Key("steps", Type::Int).Needed(Both(InARun, [](const Place& p) {
            return !At(FromRoot(p, "sources"), "file").IsDefined(); })).AtLeast(1),
        Key("cfl_factor", Type::Real).Positive().Default("0.3"),
        Key("t0", Type::Real).Default("0.0"),
        // Where a run writes; a mesh writes where mesh.file says.
        Key("directory", Type::Text).Needed(InARun),
        Key("log_interval", Type::Int).Default("99999"),
        Key("summary_file", Type::Text).Default(""),
        // Solve in units chosen from the run itself, so a single-precision
        // field sits near 1. On unless turned off: left off, a run's fields
        // span a source term near 1e9 to a Hessian near 1e-50, beyond what a
        // float holds.
        Key("scaling", Type::Text).In({"off", "auto"}).Default("auto"),
        Key("time_scheme", Type::Text).In(TimeSchemeNames()).Default(TimeSchemeNames().front()),
    }).Needed();
}

Key DftKey() {
    return Key("dft", Type::Section, {
        Key("frequencies", Type::Any).Needed().Rule(FrequenciesRule),
        Key("interval", Type::Int).Was("stride").AtLeast(1),
        Key("file", Type::Text),
        Key("displacement", Type::Bool),
        Key("q_memory", Type::Bool),
    }).Unread(Adjoint, "the field's transform is accumulated by a forward run");
}

Key CubedSphereKey() {
    const Condition ball = Is("domain", {"ball"});
    auto chunk = [&](Key key) {
        return key.Unread(ball, "a ball is the whole globe; it places a chunk");
    };
    auto place = [&](Key key) {
        return chunk(key).Unread(Has("box"), "box says where the chunk is and how wide");
    };
    return Key("cubed_sphere", Type::Section, {
        Key("domain", Type::Text).In({"ball", "chunk"}),
        Key("geometry_order", Type::Int).AtLeast(1),
        place(Key("width_along", Type::Double)), place(Key("width_across", Type::Double)),
        place(Latitude("latitude")), place(Longitude("longitude")),
        chunk(Key("azimuth", Type::Double)),
        chunk(Key("depth", Type::Double)).Positive(),
        // Four numbers in a fixed order; one written with three is a typo that
        // would otherwise be read as a smaller box.
        chunk(Key("box", Type::Doubles)).Rule(
            [](const Place&, const YAML::Node& v, const std::string& name) {
                return v.size() == 4
                    ? "" : name + " takes four numbers: lat_min lat_max lon_min lon_max";
            }),
        chunk(Key("box_margin", Type::Double)).Unread(Not(Has("box")), "it is box's"),
        Key("cube_radius", Type::Double).Unread(Not(ball), "a chunk has no central cube"),
        Key("n_along", Type::Int).Range([](double v) { return v >= 0; },
            "must be zero -- let the solver choose -- or positive"),
        Key("n_across", Type::Int).Range([](double v) { return v >= 0; },
            "must be zero -- let the solver choose -- or positive"),
        Key("doubling_margin", Type::Double),
        Key("doubling_radii", Type::Doubles),
        Key("topography", Type::Text),
        // Where the Moho comes from: the crustal model of material.crust1.
        Key("moho", Type::Text).In({"crust1"}),
        Key("taper_depth", Type::Double).Positive(),
        Key("topography_nodes", Type::Double).Positive(),
    });
}

/// The rules about several keys of mesh.box at once, which the mesher applies
/// too (mesher/common/BoxRules.hpp).
std::string BoxRule(const Place& p, const YAML::Node& node, const std::string& name) {
    mesher::box::BoxShape box;
    box.dim = p.ctx.dim;
    box.elements = node["elements"].as<std::vector<int>>();
    const YAML::Node bands = node["bands"];
    for (const auto& b : bands) {
        mesher::box::BandShape band;
        band.name = At(b, "name").IsDefined() ? Word(At(b, "name")) : "";
        band.thickness = b["thickness"].as<double>();
        band.elements = b["elements"].as<int>();
        band.attribute = At(b, "attribute").as<int>(1);
        band.fluid = At(b, "fluid").as<bool>(false);
        band.double_below = At(b, "double_below").as<bool>(false);
        band.dry = At(b, "dry").IsDefined();
        band.dry_attribute = At(At(b, "dry"), "attribute").as<int>(0);
        box.bands.push_back(band);
    }
    std::vector<std::string> at;
    const YAML::Node surfaces = At(node, "surfaces");
    for (size_t i = 0; surfaces.IsDefined() && i < surfaces.size(); i++) {
        at.push_back(surfaces[i]["at"].as<std::string>());
        const std::string why = mesher::box::CheckSurfaceAt(at.back(), box.bands);
        if (!why.empty()) {
            return name + ".surfaces[" + std::to_string(i) + "].at: " + why;
        }
    }
    for (size_t i = 0; i < box.bands.size(); i++) {
        if (!box.bands[i].dry) { continue; }
        const std::string why = mesher::box::CheckDry(
            box.bands[i], bands[i]["dry"]["min_thickness"].as<double>(), at);
        if (!why.empty()) { return name + ".bands[" + std::to_string(i) + "].dry: " + why; }
    }
    const std::string why = mesher::box::CheckBoxShape(box);
    return why.empty() ? why : name + ": " + why;
}

/// A Cartesian box, which box_mesh builds: geometry only.
Key BoxKey() {
    const Check lateral = [](const Place& p, const YAML::Node& v, const std::string& name) {
        return static_cast<int>(v.size()) == p.ctx.dim - 1 ? std::string()
            : name + " must have dimension - 1 entries, the lateral directions";
    };
    return Key("box", Type::Section, {
        Key("origin", Type::Reals).PerDimension(),
        Key("size", Type::Reals).Needed().Rule(lateral).Positive(),
        // At the top, the finest: each doubling halves it going down.
        Key("elements", Type::Ints).Needed().Rule(lateral).AtLeast(1),
        Key("geometry_order", Type::Int).AtLeast(1),
        // Geometry nodes the shortest surviving relief feature spans, as in
        // mesh.cubed_sphere.
        Key("topography_nodes", Type::Real).Was("ppw").Positive(),
        // From the surface downward.
        Key("bands", Type::Sections, {
            Key("name", Type::Text),
            Key("thickness", Type::Real).Needed().Positive(),
            Key("elements", Type::Int).Needed().AtLeast(1),
            Key("attribute", Type::Int).AtLeast(1),
            Key("fluid", Type::Bool),
            Key("double_below", Type::Bool),
            Key("dry", Type::Section, {
                Key("attribute", Type::Int).Needed(nullptr,
                    "the solid band the land columns become"),
                Key("min_thickness", Type::Real).Needed(),
            }),
        }).Needed().NonEmpty(),
        Key("surfaces", Type::Sections, {
            Key("name", Type::Text),
            Key("at", Type::Text).Needed(nullptr, "`top` or the name of a band"),
            Key("file", Type::Text).Needed(),
            Key("taper_depth", Type::Real),
            Key("taper_above", Type::Real),
        }),
    }).Rule(BoxRule);
}

Key MeshKey() {
    const Condition internal = Is("type", {"internal"});
    const Condition sphere = Is("type", {"cubed_sphere"});
    const Condition box = Is("type", {"box"});
    const Condition parts = Is("type", {"prepart_mfem"});
    const Condition building = Both(ForAMesh, sphere);
    auto of = [](const std::string& type, Key key) {
        return key.Unread(Not(Is("type", {type})), "it is mesh.type=" + type + "'s");
    };
    const std::string why = "required by mesh.type=internal";
    return Key("mesh", Type::Section, {
        Key("type", Type::Text).Needed().In(
            {"internal", "external", "prepart_mfem", "cubed_sphere", "box"}),
        // The 1D model the mesh is cut against, and measured against. Built-in
        // names only -- a mesh's discontinuities are its own structure, and
        // moving them is a mesh question rather than something a material file
        // should decide.
        Key("model", Type::Text).In(Geo::BuiltinRadialModelNames())
            .Default(Geo::kDefaultRadialModel),
        Key("file", Type::Text)
            .Unread(internal, "mesh.type=internal makes its mesh")
            .Needed(Is("type", {"external"}), "required by mesh.type=external")
            .Needed(sphere, "required by mesh.type=cubed_sphere: the mesher writes it and the"
                            " run reads it")
            .Needed(box, "required by mesh.type=box: the mesher writes it and the run reads it"),
        of("internal", Key("origin", Type::Reals)).Used(internal).Needed(nullptr, why).PerDimension(),
        of("internal", Key("size", Type::Reals)).Used(internal).Needed(nullptr, why).PerDimension(),
        of("internal", Key("elements", Type::Ints)).Used(internal).Needed(nullptr, why).PerDimension(),
        // The geometry, and what the mesh was cut from. Required to build one
        // and not to read one: a built mesh carries its own record of both, in
        // <mesh>.plan, and the run checks itself against that.
        of("cubed_sphere", CubedSphereKey()).Used(sphere).Needed(ForAMesh,
            "mesh.type=cubed_sphere needs the geometry to build one"),
        // As for the sphere: to build one, and checked when a run states it.
        BoxKey().Refused(Not(box), "is the geometry box_mesh builds, read by mesh.type: box")
            .Needed(Both(ForAMesh, box), "mesh.type=box needs the geometry to build one"),
        Key("ellipticity", Type::Bool).Needed(building,
            "to build a mesh.type=cubed_sphere: a mesh on the sphere and a mesh on the spheroid"
            " put every station up to 14 km apart, and there is no safe default"),
        of("prepart_mfem", Key("prepart_mfem", Type::Section, {
            Key("directory", Type::Text).Needed(),
            Key("n_parts", Type::Int).Was("nparts").Needed().AtLeast(1),
        })).Used(parts).Needed(nullptr, "required by mesh.type=prepart_mfem"),
        // metis_coupled keeps a fluid-solid interface's element pairs together
        // and balances the two phases (util/CoupledPartition.hpp).
        Key("partition_method", Type::Text).In({"metis", "cartesian", "metis_coupled"})
            .Default("metis").Rule(CoupledPartitionRule),
        Key("partition_grid", Type::Ints).Used(
            Both(InARun, Both(Not(parts), Is("partition_method", {"cartesian"}))))
            .Needed(nullptr, "required by partition_method=cartesian").Rule(
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                return static_cast<int>(v.size()) >= p.ctx.dim ? std::string()
                    : name + " needs an entry for each dimension";
            }),
        Key("max_freq", Type::Real).Needed().Positive(),
        Key("ppw", Type::Real).Needed().Positive(),
    }).Needed();
}

Key AttenuationKey() {
    const Condition on = On("enabled");
    const Condition constant = Around(Is("format", {"constant"}));
    const Condition acoustic = Is("type", {"isotropic_acoustic"});
    const std::string renamed = " (the .bp file it names must hold 1/Q rather than Q; re-export"
                                " the model with semsws_export_model, see Q_PARAMETERISATION.md)";
    return Key("attenuation", Type::Section, {
        Key("enabled", Type::Bool).Default("false"),
        Key("f0", Type::Real).Used(on).Needed(nullptr, "when attenuation enabled").Positive(),
        Key("n_units", Type::Int).Used(on).Needed(nullptr, "when attenuation enabled").AtLeast(1),
        // For the other formats the Q values come from the data file, and a
        // scalar beside one is refused rather than silently unused.
        Key("qkappa", Type::Real).Used(on).Positive()
            .Needed(constant, "when attenuation enabled with format=constant")
            .Refused(Not(constant), "may only be set with format=constant; with any other the Q"
                                    " values come from the data file"),
        Key("qmu", Type::Real).Used(on).Positive()
            .Unread(Both(on, Around(acoustic)), "an acoustic medium has no shear")
            .Needed(Both(constant, Around(Is("type", {"isotropic_elastic"}))),
                    "when attenuation enabled with format=constant elastic")
            .Refused(Not(constant), "may only be set with format=constant; with any other the Q"
                                    " values come from the data file"),
        Key("files", Type::Section, {
            Key("qkappa", Type::Text).Refused(Always, "is now qinv_kappa" + renamed),
            Key("qmu", Type::Text).Refused(Always, "is now qinv_mu" + renamed),
            Key("qinv_kappa", Type::Text), Key("qinv_mu", Type::Text),
        }),
    });
}

/// What a material block says, flat or one side of a coupled one, so that a
/// key means the same thing in either place. `type` is the block's own row.
/// `model` serves `radial_1d` and `geographic_grid` both -- one key because
/// both use it to say where their data is, a name in one and a path in the
/// other.
std::vector<Key> MaterialKeys(const Key& type) {
    const Condition coupled = Is("type", {"coupled"});
    const Condition aniso = Is("type", {"anisotropic_elastic"});
    const Condition elastic = Is("type", {"isotropic_elastic"});
    const Condition iso = Is("type", {"isotropic_elastic", "isotropic_acoustic"});
    const Condition constant = Is("format", {"constant"});
    const Condition adios2 = Is("format", {"adios2"});
    const Condition radial = Is("format", {"radial_1d"});
    const Condition geographic = Is("format", {"geographic_grid"});
    const std::string inside = "not allowed at top level when material.type = coupled; put it"
                               " under material.fluid / material.solid";
    // The format selects what is read: a key of another is named, not refused,
    // so that a config switched to another format keeps running.
    const Condition in_place = Not(coupled);
    auto of = [&](Condition read, const std::string& why, Key key) {
        return key.Unread(Both(in_place, Not(read)), why);
    };
    const std::string files = "it is a file of format adios2";
    const std::string values = "it is an anisotropic_elastic medium's, of format constant";
    const std::vector<std::string> tables = {"grid", "by_attribute", "by_attribute_mixed"};
    const Condition no_mesher = [](const Place& p) {
        return Word(At(FromRoot(p, "mesh"), "type")) != "cubed_sphere";
    };
    auto own = [](const std::string& n) {
        return [n](const Place& p) { return IsOwn(p, n); };
    };
    auto required = [](const std::string& n) {
        return [n](const Place& p) { return !AnisotropicParameterOptional(ParamOf(p.node), n); };
    };

    std::vector<Key> keys = {
        type,
        Key("format", Type::Text).Needed(Not(coupled)).Refused(coupled, inside).In(
            {"constant", "grid", "by_attribute", "by_attribute_mixed", "adios2", "radial_1d",
             "geographic_grid"}).Rule(
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                if (p.ctx.dim == 3) { return std::string(); }
                return Word(v) == "geographic_grid"
                    ? name + "=geographic_grid needs simulation.dimension = 3. The model is"
                      " indexed by latitude and longitude, and a two-dimensional run has"
                      " neither."
                    : Word(v) == "radial_1d"
                    ? name + "=radial_1d needs simulation.dimension = 3: it is a spherically"
                      " layered Earth" : std::string();
            }),
        of(Is("format", tables), "it is the table of grid, by_attribute or by_attribute_mixed",
           Key("file", Type::Text)).Refused(coupled, inside)
            .Needed(Is("format", tables), "the format reads its values from it"),
        of(aniso, "it is an anisotropic_elastic medium's", Key("parameterization", Type::Text))
            .Default(kDefaultAnisotropicParameterization).Refused(coupled, inside)
            .Used(Either(coupled, aniso)).In(ParameterizationNames()).Rule(
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                return Word(v) != AnisoParamName(AnisoParam::Azimuthal) || p.ctx.dim == 3
                    ? "" : name + " = azimuthal is 3D only: a vertical section has no azimuth";
            }),
        of(aniso, "it is an anisotropic_elastic medium's", Key("azimuth_reference", Type::Real))
            .Refused(coupled, inside).Used(Either(coupled, aniso)).Refused(
            [](const Place& p) {
                return p.ctx.dim != 3 || ParamOf(p.node) == AnisoParam::Voigt;
            },
            "applies to the thomsen and azimuthal parameterizations in 3D"),
        of(Both(iso, constant), "it is an isotropic medium's, of format constant",
           Key("vp", Type::Real)).Refused(coupled, inside)
            .Used(Either(coupled, Both(iso, constant)))
            .Needed(Both(iso, constant), "constant material").Positive(),
        of(Both(elastic, constant), "it is an isotropic_elastic medium's, of format constant",
           Key("vs", Type::Real)).Refused(coupled, inside)
            .Used(Either(coupled, Both(elastic, constant)))
            .Needed(Both(elastic, constant), "constant elastic material").Positive(),
        of(constant, "it is format constant's", Key("rho", Type::Real)).Refused(coupled, inside)
            .Used(Either(coupled, constant)).Needed(constant, "constant material").Positive(),
        of(Both(iso, adios2), files, Key("vp_file", Type::Text)).Refused(coupled, inside)
            .Needed(Both(iso, adios2), "adios2 material"),
        of(Both(elastic, adios2), files, Key("vs_file", Type::Text)).Refused(coupled, inside)
            .Needed(Both(elastic, adios2), "adios2 elastic material"),
        of(adios2, files, Key("rho_file", Type::Text)).Refused(coupled, inside)
            .Needed(adios2, "adios2 material"),
        Key("qinv_kappa_file", Type::Text).Refused(coupled, inside),
        Key("qinv_mu_file", Type::Text).Refused(coupled, inside),
        of(Either(radial, geographic), "it is radial_1d's or geographic_grid's",
           Key("model", Type::Text)).Refused(coupled, inside).Needed(geographic,
            "the file the geographic model is read from; there is no default: it is the run's"
            " own data, not a reference model that ships with the code").Rule(ModelRule),
        // The mesh's to say; stated here it is for a mesh with no record of it.
        Key("ellipticity", Type::Bool).Refused(coupled, inside).Unread(
            Is("format", {"constant", "grid", "by_attribute", "adios2"}),
            "only radial_1d, geographic_grid and by_attribute_mixed place a model by it").Rule(
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                const YAML::Node mesh = At(FromRoot(p, "mesh"), "ellipticity");
                return !mesh.IsDefined() || mesh.as<bool>(false) == v.as<bool>() ? std::string()
                    : name + " and mesh.ellipticity disagree, and they are one fact about the"
                      " mesh; give mesh.ellipticity";
            }),
        Key("crust1", Type::Section, {
            EnabledKey(),
            Key("directory", Type::Text).Needed(On("enabled"),
                "holding crust1.bnds, crust1.vp, crust1.vs and crust1.rho"),
            Key("stretch", Type::Bool),
            Key("moho_radius", Type::Real), Key("surface_radius", Type::Real),
            Key("min_sediment_thickness", Type::Real),
        }).Unread(Both(Not(radial), no_mesher), "it is the crust of format radial_1d, and of a mesh"
                  " built from this config").Used(radial).Rule(
            // The crust is solid all the way through: in a fluid region it
            // would read the tables, build the coefficients and change nothing.
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                return At(v, "enabled").as<bool>() && p.Is("type", {"isotropic_acoustic"})
                    ? name + " applies to a solid crust, so it needs an elastic material.type"
                    : std::string();
            }),
        AttenuationKey().Refused(coupled, "not allowed at top level when material.type = coupled;"
            " move it into material.fluid.attenuation and/or material.solid.attenuation"),
    };
    for (const std::string& n : AllModuli()) {
        keys.push_back(of(Both(aniso, constant), values, Key(n, Type::Real))
                           .Refused(coupled, inside)
                           .Used(Either(coupled, Both(aniso, Both(constant, own(n)))))
                           .Needed(Both(in_place, required(n)), "constant anisotropic_elastic material"));
        keys.push_back(of(Both(aniso, adios2), files, Key(n + "_file", Type::Text))
                           .Refused(coupled, inside)
                           .Used(Either(coupled, Both(aniso, Both(adios2, own(n)))))
                           .Needed(Both(in_place, required(n)), "adios2 anisotropic_elastic material"));
    }
    return keys;
}

Key MaterialSideKey(const std::string& side, const std::vector<std::string>& types) {
    std::vector<Key> keys = {
        // Exactly one of the two spellings: a config that names two domains is
        // a mistake worth stopping on rather than resolving.
        Key("attribute", Type::Int).Needed(Not(Has("attributes")), "or .attributes")
            .Refused(Has("attributes"), "has both 'attribute' and 'attributes'; use one"),
        Key("attributes", Type::Ints).NonEmpty(),
    };
    return Key(side, Type::Section, Joined(keys, MaterialKeys(
                   Key("type", Type::Text).Needed().In(types))))
        .Used(Is("type", {"coupled"})).Needed(nullptr, "when material.type = coupled")
        .Rule(MaterialRule);
}

Key MaterialKey() {
    const Key type = Key("type", Type::Text).Needed().Rule(
        [](const Place&, const YAML::Node& v, const std::string& name) {
            const std::string why = MaterialTypeRefusal(v.as<std::string>());
            return why.empty() ? why : name + ": " + why;
        });
    return Key("material", Type::Section, Joined(MaterialKeys(type), {
        MaterialSideKey("fluid", {"isotropic_acoustic"}),
        MaterialSideKey("solid", {"isotropic_elastic", "anisotropic_elastic"}),
    })).Needed().Rule(MaterialRule).Rule(DomainsRule);
}

Key BoundaryKey() {
    // Left out or [] means no absorbing layer, and then neither key is read.
    const Condition sides = [](const Place& p) { return p["sides"].size() > 0; };
    const std::string why = "when sides is non-empty";
    // Only emptiness is decidable here: a side may be one of the six the fixed
    // numbering knows, the name of a set the mesh carries, or (dirichlet) a
    // bare attribute, and the mesh has not been read yet. The loaders resolve
    // against it and name what it does carry.
    const Check no_empty = [](const Place&, const YAML::Node& list, const std::string& name) {
        for (const auto& v : list) {
            if (v.as<std::string>().empty()) { return name + " has an empty entry"; }
        }
        return std::string();
    };
    return Key("boundary", Type::Section, {
        Key("ocean_load", Type::Section, {
            EnabledKey(),
            Key("source", Type::Text).In({"mesh", "grid", "constant"}),
            Key("grid", Type::Text).Needed(Is("source", {"grid"}), "the bathymetry file")
                .Unread(Not(Is("source", {"grid"})), "the depth is source: grid's only"),
            Key("thickness", Type::Real)
                .Unread(Not(Is("source", {"constant"})), "the depth is source: constant's only")
                .Rule(
                [](const Place& p, const YAML::Node& v, const std::string& name) {
                    return p.Is("source", {"constant"}) && !(v.as<double>() > 0.0)
                        ? name + " must be positive" : std::string();
                }),
            Key("density", Type::Real),
            Key("min_depth", Type::Real),
            Key("surface_attribute", Type::Int),
        }).Refused([](const Place& p) {
            return At(p["ocean_load"], "enabled").as<bool>(false)
                && (Not3D(p) || MaterialType(p) == "isotropic_acoustic");
        }, "loads the surface of a solid in 3D, and this run has none").Rule(OceanRule),
        Key("absorbing", Type::Section, {
            Key("sides", Type::Texts).Rule(no_empty),
            Key("thickness", Type::Real).Used(sides).Needed(nullptr, why).Positive(),
            Key("alpha", Type::Real).Used(sides).Needed(nullptr, why).NonNegative(),
            Key("geometry", Type::Text).In({"cartesian", "spherical"}).Default("cartesian"),
            Key("allow_points_inside", Type::Bool),
        }),
        // p = 0 on these sides of the fluid: its free surface. Never a solid's,
        // whose sides are traction-free; of a coupled run's sides, the fluid's
        // part (GetDirichletEntries, CoupledSimulationFacade).
        Key("dirichlet", Type::Texts).Default().Refused(
            [](const Place& p) { return p["dirichlet"].IsMap(); },
            "is now a plain string list (`dirichlet: [bottom, left]`). Remove the `attributes:`"
            " wrapper.").Refused(
            [](const Place& p) {
                const std::string type = MaterialType(p);
                return p["dirichlet"].size() > 0
                    && (type == "isotropic_elastic" || type == "anisotropic_elastic");
            },
            "is the pressure condition p = 0 of a fluid and this run has none; a solid's side"
            " is traction-free without it. Remove the key").Rule(no_empty),
    }).Needed();
}

/// The keys a position is given by: geographic, as a catalogue reports one, or
/// Cartesian. Geographic needs both angles; depth defaults to the surface.
std::vector<Key> PositionKeys(std::vector<Key> keys) {
    const std::string both = "a geographic position needs both latitude and longitude";
    const std::string in3d = "is geographic, which only means anything in 3D";
    const Condition geographic = [](const Place& p) {
        return p.Has("latitude") || p.Has("longitude");
    };
    return Joined(std::move(keys), {
        Latitude("latitude").Needed(Has("longitude"), both).Refused(Not3D, in3d),
        Longitude("longitude").Needed(Has("latitude"), both).Refused(Not3D, in3d),
        Key("depth", Type::Double).Refused(Not(geographic), "goes with latitude and longitude; a"
            " Cartesian position is its location alone"),
        Key("geocentric_latitude", Type::Bool).Refused(Not(geographic),
            "says how a latitude is meant, and the position has none"),
        Key("location", Type::Reals).Needed(Not(geographic), "or latitude/longitude")
            .Refused(geographic, "is a second position beside latitude and longitude; give one")
            .PerDimension(),
        Key("relative_to", Type::Text).NullIsAbsent(),
    });
}

/// The components of one convention, not of both: a catalogue tensor is
/// Mrr..Mtp, a Cartesian one Mxx..Myz, and requiring the union would reject
/// both. A tensor written with five is a typo more often than a zero.
std::vector<Key> MomentTensorKeys() {
    const std::vector<std::string> catalogue = {"Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp"};
    const Condition cmt = [catalogue](const Place& p) {
        return std::any_of(catalogue.begin(), catalogue.end(),
                           [&](const std::string& k) { return p.Has(k); });
    };
    const std::string two = "is a Cartesian component beside Mrr, Mtt, ...; give one convention";
    const Condition flat = [](const Place& p) { return p.ctx.dim == 2; };
    std::vector<Key> keys;
    for (const std::string& k : catalogue) {
        keys.push_back(Key(k, Type::Double).Needed(cmt, "a catalogue tensor takes all six"));
    }
    for (const std::string k : {"Mxx", "Myy", "Mxy", "Mzz", "Mxz", "Myz"}) {
        Key key(k, Type::Real);
        key.Refused(cmt, two);
        if (k.find('z') != std::string::npos) {
            key.Refused(flat, "is no component of a 2D moment tensor")
               .Needed(Both(Not(cmt), Not(flat)), "a 3D moment tensor takes all six");
        } else {
            key.Needed(Not(cmt), "a moment tensor takes all its components,"
                                   " or Mrr, Mtt, Mpp, Mrt, Mrp and Mtp");
        }
        keys.push_back(key);
    }
    return keys;
}

Key SourcesKey() {
    std::vector<std::string> kinds, undirected, no_moment;
    int n = 0;
    const SourceConfig::KindInfo* table = SourceConfig::KindTable(n);
    for (int i = 0; i < n; i++) {
        kinds.push_back(table[i].name);
        if (!table[i].has_direction) { undirected.push_back(table[i].name); }
        if (!table[i].has_moment_tensor) { no_moment.push_back(table[i].name); }
    }
    const Condition analytic = Is("type", {"ricker", "gaussian"});
    const Condition external = Is("type", {"external"});
    const std::string why = "required by an analytic wavelet";
    return Key("sources", Type::Section, {
        Key("file", Type::Text).Needed(Adjoint, "the HDF5 bundle with the observed data, which"
                                                " this simulation.mode reads").Rule(BundleRule),
        Key("shot_id", Type::Int).NonNegative().Default("0"),
        Key("phi_integrate", Type::Bool),
        Key("relative_to", Type::Text).NullIsAbsent(),
        Key("list", Type::Sections, PositionKeys({
            Key("id", Type::Int),
            Key("name", Type::Text),
            Key("type", Type::Text).Needed().In(kinds).Rule(
                [](const Place& p, const YAML::Node& v, const std::string& name) {
                    const std::string no = SourceKindRefusal(Word(v), MaterialType(p));
                    return no.empty() ? no : name + ": " + no;
                }),
            Key("direction", Type::Reals)
                .Needed(Not(Is("type", undirected)), "for a force source")
                .Refused(Is("type", undirected), "only a force source has a direction")
                .PerDimension(),
            Key("moment_tensor", Type::Section, MomentTensorKeys())
                .Needed(Not(Is("type", no_moment)), "for a moment_tensor source")
                .Refused(Is("type", no_moment), "only a moment_tensor source has one"),
            Key("wavelet", Type::Section, {
                Key("type", Type::Text).Needed().In({"ricker", "gaussian", "external"}),
                // The PPW check reads it, an external one's too when given.
                Key("frequency", Type::Real).Needed(analytic, why).Rule(
                    [analytic](const Place& p, const YAML::Node& v, const std::string& name) {
                        return !analytic(p) || v.as<double>() > 0.0
                            ? "" : name + " must be positive";
                    }),
                // An external wavelet is its file's samples, as they are.
                Key("amplitude", Type::Real).Needed(analytic, why).Rule(Samples(1.0)),
                Key("delay", Type::Real).Rule(Samples(0.0)),
                Key("file", Type::Text).Needed(external, "required by wavelet.type=external")
                    .Refused(Not(external), "is read by wavelet.type=external only; a ricker or"
                                            " gaussian is made from its frequency")
                    .Rule(WaveletFileRule),
            }).Needed(),
        })),
    }).Needed().Rule(SourcesRule);
}

/// `receivers.das[].path` and `.channels`: two or more points of
/// simulation.dimension coordinates each.
std::string FibrePathRule(const Place& p, const YAML::Node& path, const std::string& name) {
    if (!path.IsSequence() || path.size() < 2) {
        return name + " must be a list of two or more points, [[x, y, z], ...]";
    }
    for (size_t i = 0; i < path.size(); i++) {
        const YAML::Node pt = path[i];
        bool numbers = pt.IsSequence() && static_cast<int>(pt.size()) == p.ctx.dim;
        for (size_t d = 0; numbers && d < pt.size(); d++) {
            try { (void)pt[d].as<double>(); } catch (...) { numbers = false; }
        }
        if (!numbers) {
            return name + "[" + std::to_string(i) + "] must be a point of "
                   + std::to_string(p.ctx.dim) + " numbers";
        }
    }
    return "";
}

/// What a DAS fibre is refused for: the runs and media it cannot be recorded in.
std::string DasRule(const Place& p, const YAML::Node& das, const std::string& name) {
    if (das.size() == 0) { return ""; }
    // A box's only. On a globe a fibre's direction would be east and north and
    // its gauge a curve on the spheroid, and none of that is built or checked.
    if (p.ctx.has_geo() || Word(At(FromRoot(p, "mesh"), "type")) == "cubed_sphere") {
        return name + ": DAS is not supported on a global or regional (geographic)"
               " run; a fibre is laid out in a box's x/y/z only. Record DAS in a box"
               " (mesh.type internal, external, box or prepart_mfem without a"
               " geographic transform).";
    }
    if (MaterialType(p) == "isotropic_acoustic") {
        return name + ": a fibre records the strain of the solid it lies in, and"
               " material.type isotropic_acoustic has none (no shear strain, and the"
               " unknown is a potential, not a displacement). Use a solid, or a coupled"
               " model with the fibre on or below the seafloor.";
    }
    std::set<std::string> seen;
    for (const auto& fibre : das) {
        const std::string n = Word(At(fibre, "name"));
        if (!seen.insert(n).second) {
            return name + " has two fibres named '" + n + "'";
        }
        const int forms = At(fibre, "path").IsDefined() + At(fibre, "channels").IsDefined()
                        + At(fibre, "file").IsDefined();
        if (forms != 1) {
            return name + " '" + n + "' must give exactly one of path (a route, cut"
                   " into channels channel_spacing apart), channels (each channel's"
                   " position, in fibre order) or file (the channels a run wrote)";
        }
    }
    return "";
}

/// Optional: a forward run may want wavefield snapshots only, and an inversion
/// takes its stations from the bundle of sources.file. With that bundle the
/// types may be left out too -- each station's `@types` is their source -- and
/// an inversion writes kernels, never a seismogram, so it needs no `output`.
Key ReceiversKey() {
    const Condition no_bundle = [](const Place& p) {
        return !At(FromRoot(p, "sources"), "file").IsDefined();
    };
    const Condition records = Not(Adjoint);
    const Condition no_das = [](const Place& p) {
        const YAML::Node das = At(p.node, "das");
        return !das.IsDefined() || das.size() == 0;
    };
    const Condition path = Has("path"), channels = Has("channels"), file = Has("file");
    // A depth is below something. A globe has the mesh's surface to measure
    // it from, as a geographic `depth` does; a box has only a coordinate's
    // zero, which is not a boundary, so it has to be told which one.
    const Condition nothing_named = [](const Place& p) {
        const YAML::Node named = At(p.node, "relative_to");
        return (!named.IsDefined() || named.IsNull()) && !p.ctx.has_geo();
    };
    return Key("receivers", Type::Section, {
        Key("type", Type::Texts).Default().Rule(ReceiverTypesRule).Needed(Both(no_bundle, no_das),
            "or set sources.file to inherit types from the HDF5 bundle"),
        Key("relative_to", Type::Text).NullIsAbsent(),
        Key("depth_below", Type::Real).NonNegative().Refused(nothing_named,
            "is a depth below a boundary, and the section names none: give"
            " receivers.relative_to (ground, surface, seafloor or a boundary set)"),
        Key("output", Type::Section, {
            Key("buffer_steps", Type::Int).NonNegative().Default("0"),
            // None without an `output` block, which an inversion need not have.
            Key("formats", Type::Texts).Default().Needed().NonEmpty().In({"ascii", "hdf5", "su"})
                .Rule(UniqueRule),
            // The bundle's name for hdf5 and su; ascii names a file a station.
            Key("filename", Type::Text).Default("shot"),
            Key("frame", Type::Text).Used(records).In({"cartesian", "zne"}).Default("cartesian"),
        }).Needed(records).Rule(
            [](const Place& p, const YAML::Node& v, const std::string& name) {
                return Word(At(v, "frame")) == "zne" && WritesSU(Place{p.ctx, v, name, &p})
                    ? name + ".frame: zne is applied to 'ascii' and 'hdf5' output, and formats"
                      " lists 'su', which would be written in x/y/z. Use frame: cartesian with"
                      " su, or drop su."
                    : std::string();
            }),
        Key("line", Type::Section, {
            Key("start", Type::Reals).Needed(),
            Key("end", Type::Reals).Needed(),
            Key("n_points", Type::Int).Was("count").Needed().AtLeast(1),
        }),
        // DAS fibres (srcrecv/DasFibre.hpp), placed by the section's
        // relative_to and depth_below as its stations are.
        Key("das", Type::Sections, {
            Key("name", Type::Text).Needed().NonEmpty(),
            Key("path", Type::Any).Rule(FibrePathRule),
            Key("channel_spacing", Type::Real).Positive()
                .Needed(path, "a path is cut into channels this far apart along it")
                .Refused(Not(path), "lays out the channels along a path, and this fibre"
                                    " has none"),
            // Where channel 1 is along the placed fibre, and how many there
            // are: as the observation file's Fibre takes them. Without
            // n_channels, as many as fit.
            Key("first_channel_at", Type::Real).NonNegative()
                .Refused(Not(path), "places channel 1 along a path, and this fibre has none"),
            Key("n_channels", Type::Int).AtLeast(1)
                .Refused(Not(path), "counts the channels along a path, and this fibre has"
                                    " none"),
            // Each channel's position, in fibre order: the fibre runs through
            // them, and each channel's direction and gauge follow it there.
            Key("channels", Type::Any).Rule(FibrePathRule),
            Key("file", Type::Text).NonEmpty(),
            Key("gauge_length", Type::Real).Positive()
                .Needed(Either(path, channels), "the arc length each channel averages over")
                .Refused(file, "is recorded with each channel in the file"),
            Key("gauge_anchor", Type::Text).In({"center", "start"}).Default("center")
                .Refused(file, "is recorded with each channel in the file"),
            // What the interrogator adds to the gauge, along the fibre and
            // centred on the channel (DasResponse): the pulse's box, and a
            // moving average over spatial_average channels average_spacing
            // apart (a path's channel_spacing by default).
            Key("pulse_length", Type::Real).NonNegative()
                .Refused(file, "is recorded with each channel in the file"),
            Key("spatial_average", Type::Int).AtLeast(1)
                .Refused(file, "is recorded with each channel in the file"),
            Key("average_spacing", Type::Real).Positive()
                .Refused(file, "is recorded with each channel in the file")
                .Needed([](const Place& p) {
                    return p["spatial_average"].as<int>(1) > 1 && !p.Has("path");
                }, "a fibre given by its channels has no channel_spacing for the moving"
                   " average to step by"),
            Key("quantity", Type::Text).In({"strain_rate", "strain"}).Default("strain_rate"),
        }).Rule(DasRule).Unread(Adjoint, "an inversion, a misfit and a Gauss-Newton product"
            " take their channels from sources.file, DAS channels with the gauges the"
            " bundle carries"),
        Key("list", Type::Sections, PositionKeys({
            Key("name", Type::Text),
            Key("weight", Type::Real).NonNegative().Unread(
                [](const Place& p) {
                    const double w = p["weight"].as<double>(1.0);
                    return w != 0.0 && w != 1.0;
                }, "only a misfit weighs a station, and its weights come with the data; 0 lets"
                   " the station be in the sponge"),
        })),
    }).Rule(ReceiverNamesRule);
}

Key LinearizedKey() {
    return Key("linearized", Type::Section, {
        Key("background", Type::Text).Needed().NonEmpty(),
        Key("perturbation", Type::Text).Needed().NonEmpty(),
        Key("output", Type::Text).Needed().NonEmpty(),
    }).Refused(Not([](const Place& p) {
        return p.ctx.mode == SimulationMode::LinearizedResidual;
    }), "the section needs simulation.mode: linearized_residual")
      .Needed([](const Place& p) { return p.ctx.mode == SimulationMode::LinearizedResidual; },
              "simulation.mode: linearized_residual reads background, perturbation and output")
      .Rule([](const Place& p, const YAML::Node&, const std::string&) {
        return Word(At(FromRoot(p, "inversion"), "misfit_type")) == "cc_pair"
            ? "simulation.mode: linearized_residual is for trace misfits; cc_pair's data term is"
              " applied by the reciprocity product itself (got inversion.misfit_type: cc_pair)"
            : std::string();
    });
}

Key BornKey() {
    const Condition fd = Is("method", {"finite_difference"});
    std::vector<Key> keys = {
        Key("method", Type::Text).In({"exact", "finite_difference"}).Default("exact"),
        Key("epsilon", Type::Real).Default("0").Used(fd).Positive().Needed(nullptr,
            "the step the perturbed model was taken with"),
    };
    std::vector<Key> model;
    for (const char* k : {"vp", "vs", "rho", "qinv_kappa", "qinv_mu"}) {
        keys.push_back(Key(std::string("d") + k, Type::Text).NonEmpty());
        model.push_back(Key(k, Type::Text));
    }
    for (const std::string& k : AllModuli()) {
        keys.push_back(Key("d" + k, Type::Text).NonEmpty());
        model.push_back(Key(k, Type::Text));
    }
    keys.push_back(Key("model", Type::Section, model).Used(fd).Needed(nullptr,
        "the perturbed model's .bp files by field"));
    return Key("born", Type::Section, keys)
        .Refused(Not(BornLike), "the section needs simulation.mode: born or gn_hvp")
        .Needed(BornLike, "simulation.mode: born and gn_hvp read the model perturbation")
        .Rule(BornRule);
}

/// The keys are checked in every mode, the values only where they are used: a
/// forward run that carries the block still has its typos caught before the
/// same config is run as an inversion.
Key InversionKey() {
    const Condition self = Is("vanrossum_normalization", {"self"});
    auto unit = [](double v) { return v >= 0.0 && v < 1.0; };
    auto half = [](double v) { return v >= 0.0 && v < 0.5; };
    auto finite = [](double v) { return v > 0.0 && std::isfinite(v); };
    auto vanrossum = [](Key key) {
        return key.Unread(Not(Is("misfit_type", {"vanrossum"})), "it is misfit_type vanrossum's");
    };
    return Key("inversion", Type::Section, UsedWhen(Adjoint, {
        Key("misfit_type", Type::Text).In(MisfitTypeNames()).Default(MisfitTypeNames().front()),
        Key("kernel_directory", Type::Text).Was("kernel_dir"),
        // On when the block is left out.
        Key("adjoint_taper", Type::Section, {
            EnabledKey().Default("true"),
            // Applied at both ends, so 0.5 would leave nothing untapered.
            Key("fraction", Type::Real).Default("0.05").Range(half, "must be in [0, 0.5)"),
        }),
        Key("data_weighting", Type::Text).In({"none", "observed_energy"}).Default("none"),
        Key("pseudo_hessian", Type::Text).In({"source", "source_receiver", "none"})
            .Default("source").Refused(
                [](const Place& p) {
                    return p.Is("pseudo_hessian", {"source_receiver"})
                        && MaterialType(p) != "coupled";
                }, "source_receiver is implemented for material.type: coupled only"),
        // gn_hvp writes the product alone; this adds what a check of it reads:
        // the pseudo-Hessian, the background traces and J v.
        Key("gn_hvp_diagnostics", Type::Bool).Default("false"),
        // The time constant of vanrossum's exponential kernel, seconds.
        vanrossum(Key("vanrossum_tau", Type::Real)).Default("1.0").Range(finite,
            "must be a positive number of seconds"),
        vanrossum(Key("vanrossum_polarity_split", Type::Bool)).Default("true"),
        // What the synthetic is divided by: the observed norm (its amplitude
        // counts) or its own (shape and timing only).
        vanrossum(Key("vanrossum_normalization", Type::Text)).In({"observed", "self"}).Default("observed"),
        // What one normalisation covers: the trace, or each window (run of
        // positive weight) on its own.
        vanrossum(Key("vanrossum_normalize_unit", Type::Text)).In({"trace", "window"}).Default("trace"),
        // lambda of the ln(|s|/|d|)^2 term, which only the self-normalised
        // misfit has: the observed-normalised one already counts the whole
        // amplitude.
        vanrossum(Key("vanrossum_amplitude_weight", Type::Real)).Default("0").Range(
            [](double v) { return v >= 0.0 && std::isfinite(v); },
            "must be a non-negative number").Rule(
            [self](const Place& p, const YAML::Node& v, const std::string& name) {
                return v.as<double>() > 0.0 && !self(p)
                    ? name + " needs vanrossum_normalization: self" : std::string();
            }),
        // Each pair's correlations divided by their own weighted norms: the
        // shapes are compared, not the amplitudes.
        Key("cc_pair_normalize", Type::Bool).Default("false").Unread(
            Not(Is("misfit_type", {"cc_pair"})), "it is misfit_type cc_pair's"),
        // Traces with less observed energy than this share of the shot's
        // largest are left out of the energy-normalised misfits.
        Key("energy_floor_rel", Type::Real).Range(unit, "must be in [0, 1)").Unread(
            Not(Is("misfit_type", {"vanrossum", "normalized_correlation", "envelope"})),
            "it is misfit_type vanrossum's, normalized_correlation's and envelope's"),
        // Divide each envelope by its weighted norm over the channel's
        // components, as normalized_correlation divides the traces: J then
        // sees no overall amplitude, the source's or a uniform error of Q.
        Key("envelope_normalize", Type::Bool).Default("false").Unread(
            Not(Is("misfit_type", {"envelope"})), "it is misfit_type envelope's"),
        Key("misfit_scale", Type::Double).Default("1.0").Range(finite,
            "must be positive and finite"),
        Key("checkpoints", Type::Section, {
            Key("n_checkpoints", Type::Int).Was("n").AtLeast(1).Default("10"),
            Key("memory_mb", Type::Double).Default("0").Positive().Refused(Has("n_checkpoints"),
                "give n_checkpoints or memory_mb, not both; memory_mb sets the count to what"
                " fits"),
            // Only what the solver does: checkpoints are kept in memory, and
            // `auto` keeps them with the run's fields, `host` in host memory
            // (pinned on a GPU run), which memory_mb then budgets.
            Key("storage", Type::Text).NullIsAbsent().Refused(
                Not(Is("storage", {"memory"})), "only 'memory' is implemented; there is no"
                " on-disk checkpoint backend. Lower inversion.checkpoints.n_checkpoints instead"),
            Key("dir", Type::Text).NullIsAbsent().Refused(Always, "is not used: checkpointing is"
                " in memory, so there is nothing to write to a directory"),
            Key("device", Type::Text).NullIsAbsent().In({"auto", "host"}).Default("auto"),
        }),
        // There is one set of kernels, the hand-written ones; the key chose
        // between them and an AD backend, which was removed.
        Key("sensitivity_backend", Type::Text).Rule(
            [](const Place&, const YAML::Node& v, const std::string& name) {
                if (Word(v) == "ad") {
                    return name + ": the AD backend was removed; the hand-written kernels are"
                                  " the only ones. Remove the key to run with them";
                }
                if (Word(v) != "hand") { return name + " must be hand, or left out"; }
                if (IsRootRank()) {
                    std::cerr << "WARNING: " << name << " has no effect: there is one set of"
                                 " sensitivity kernels. Remove the key\n";
                }
                return std::string();
            }),
        Key("sensitivity_q_kernel", Type::Bool).Default("true"),
    }));
}

Key DeviceKey() {
    return Key("device", Type::Section, {
        // `debug` is MFEM's debug device: a CPU run that keeps a separate
        // "device" copy of every vector and faults on a stale read, so a
        // host/device synchronisation error shows up without a GPU.
        Key("type", Type::Text).Needed().In(
            {"cpu", "omp", "cuda", "hip", "raja-cpu", "raja-omp", "raja-cuda", "raja-hip",
             "debug"}),
    }).Needed();
}

}  // namespace

std::string ListReceiverName(const YAML::Node& rec, size_t i) {
    const YAML::Node name = At(rec, "name");
    return name.IsDefined() ? name.as<std::string>() : "R" + std::to_string(i);
}

std::string LineReceiverName(int i) {
    char buf[32];
    snprintf(buf, sizeof(buf), "R%03d", i + 1);
    return buf;
}

std::vector<int> ReadDomainAttributes(const YAML::Node& side) {
    if (side["attributes"]) { return side["attributes"].as<std::vector<int>>(); }
    return {side["attribute"].as<int>()};
}

std::string SourceKindRefusal(const std::string& kind, const std::string& material_type) {
    const SourceConfig::KindInfo* info = SourceConfig::FindKind(kind);
    const bool fluid = material_type == "isotropic_acoustic";
    if (!info || material_type.empty() || material_type == "coupled" || info->fluid == fluid) {
        return "";
    }
    return "a " + kind + " source is a " + (fluid ? "solid" : "fluid") + "'s, and material.type"
           " is " + material_type + (fluid
               ? ": write type: pressure"
               : ": write an explosion as type: moment_tensor with an equal diagonal (Mxx = Myy,"
                 " and Mzz in 3D), or a vertical push as type: force");
}

std::string ResolveBesideConfig(const std::string& path, const std::string& config_path) {
    if (path.empty() || path[0] == '/') { return path; }
    const size_t slash = config_path.find_last_of("/\\");
    if (slash == std::string::npos) { return path; }
    return config_path.substr(0, slash + 1) + path;
}

bool MpiRunning() {
    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    return initialized && !finalized;
}

bool IsRootRank() {
    if (!MpiRunning()) { return true; }
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    return rank == 0;
}

const std::vector<Key>& ConfigSchema() {
    static const std::vector<Key> schema = [] {
        std::vector<Key> keys = {
            Key("name", Type::Text).Default("Seismic wave simulation"),
            SimulationKey(), VisKey(), DftKey(), MeshKey(),
        };
        // A mesh is built from the sections above and nothing below.
        return Joined(keys, UsedWhen(InARun, {
            MaterialKey(), BoundaryKey(), SourcesKey(), ReceiversKey(), DeviceKey(),
            LinearizedKey(), BornKey(), InversionKey(),
        }));
    }();
    return schema;
}

/// Top-level sections another program reads from the same YAML and semsws
/// does not: `frequency` (the frequency-domain solver built on semsws). They
/// are passed over in silence; any other unknown section is warned about.
const std::vector<std::string>& ForeignRootKeys() {
    static const std::vector<std::string> keys = {"frequency"};
    return keys;
}

void CheckConfig(const Context& context) {
    // External drivers (semsws-driver, semsws-fwi-driver) put top-level blocks
    // of their own in the same YAML (`run`, ...): warned about, not refused.
    std::string known;
    for (const Key& k : ConfigSchema()) { known += (known.empty() ? "" : ", ") + k.Name(); }
    const auto& foreign = ForeignRootKeys();
    if (context.root.IsMap()) {
        for (const auto& kv : context.root) {
            const std::string key = Word(kv.first);
            const bool theirs = std::find(foreign.begin(), foreign.end(), key) != foreign.end();
            if (!theirs && !Find(ConfigSchema(), key) && IsRootRank()) {
                std::cerr << "WARNING: ignoring unknown root key `" << key << "` (allowed: "
                          << known << ")\n";
            }
        }
    }
    const Place root{context, context.root, "", nullptr};
    // In the config itself and everywhere in it, sections this run does not
    // read included, so that a getter asks for one name.
    for (const Key& k : ConfigSchema()) { k.AdoptOldNames(root); }
    CheckKeys(ConfigSchema(), root);
}

}  // namespace SEM
