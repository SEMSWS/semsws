// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file YamlConfig.cpp
 * @brief Reading a validated config: the getters that are more than one value,
 * and the source and receiver lists. What a config may say is ConfigSchema().
 */

#include "config/YamlConfig.hpp"
#include "config/ConfigError.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigSchema.hpp"

#include "geo/GeoTransform.hpp"
#include "geo/MeshProvenance.hpp"
#include "geo/IsotropicSolid.hpp"
#include "geo/RadialModel1D.hpp"
#include "common/Types.hpp"
#include "common/AnisotropicModuli.hpp"
#include "config/HDF5SourceReceiverReader.hpp"
#include "util/MeshPartWriter.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace SEM {

using Schema::At;

namespace {

/// `value` from `node[key]`, left as it is when the key is absent.
template <typename T>
void Read(const YAML::Node& node, const std::string& key, T& value) {
    const YAML::Node given = At(node, key);
    if (given.IsDefined()) { value = given.as<T>(); }
}


/**
 * @brief Read `relative_to`, from an entry or from the section above it.
 *
 * Absent means the coordinate is the coordinate, which is what every config
 * written before this said and still means. `ground`, `surface` and
 * `seafloor` are worked out from the mesh -- the last with `sea_is_a_load`,
 * whether `boundary.ocean_load` carries the water, which the mesh cannot say;
 * anything else is a boundary the config names and is handed to the same
 * resolver as `boundary.absorbing.sides`.
 */
SEM::VerticalReference ReadVerticalReference(const YAML::Node& entry,
                                             const SEM::VerticalReference& fallback,
                                             bool sea_is_a_load) {
    // Null too: read as a string it is the word "null", which then resolves as
    // a boundary name and aborts the run naming a set nobody wrote.
    if (!entry.IsDefined() || entry.IsNull()) { return fallback; }
    const std::string text = entry.as<std::string>();
    SEM::VerticalReference out;
    out.text = text;
    if (text == "ground") { out.datum = SEM::VerticalDatum::Ground; }
    else if (text == "surface") { out.datum = SEM::VerticalDatum::Surface; }
    else if (text == "seafloor") {
        out.datum = SEM::VerticalDatum::Seafloor;
        out.sea_is_a_load = sea_is_a_load;
    }
    else { out.datum = SEM::VerticalDatum::Named; }
    return out;
}

/**
 * @brief A geographic station's depth, kept aside when a datum will place it.
 *
 * `depth:` on a geographic station is measured from the 1D model's surface
 * radius, which `ToCartesian` subtracts for it. A `relative_to:` says to
 * measure it from a boundary of the mesh instead -- which is not known here,
 * where there is no mesh. So the point is placed on the model surface, giving
 * the direction, and the depth is carried separately to where the boundary is.
 *
 * This is the combination a globe actually wants: a radial ray's position is a
 * direction and a radius, and a radius is not an offset, so the offset has to
 * be a number of its own. `latitude`/`longitude` give the one and `depth` the
 * other.
 */
bool TakeDatumDepth(const YAML::Node& node, bool under_datum,
                    mfem::real_t& depth) {
    if (!under_datum || !node["depth"]) { return false; }
    depth = node["depth"].as<mfem::real_t>();
    return true;
}

/**
 * @brief A geographic station's depth is measured from the mesh's free surface.
 *
 * `depth` is depth below the ground, which is what a catalogue and a station
 * inventory both mean by it and what nothing else can mean on a globe. The
 * model's surface radius is not the ground: with topography it is out by the
 * relief, which is kilometres -- a station on a 3.5 km dome written at depth
 * zero lands 3.5 km inside the rock, and one over a trench lands in the air
 * and is dropped -- and without topography it is still out by however far the
 * mesh's own surface, a polynomial through its nodes, wanders from the table.
 *
 * So a geographic entry is placed against the free surface unless it names a
 * boundary of its own. `relative_to` keeps its one meaning, which is naming
 * *which* boundary: a seabed, the Moho, the core-mantle boundary. There is no
 * spelling for the table radius because there is no station it describes.
 *
 * A Cartesian entry is untouched. Its `location` is a coordinate in the mesh's
 * own frame, not a depth from anything, so there is nothing to measure.
 */
void PlaceGeographicOnTheGround(const YAML::Node& node,
                                SEM::VerticalReference& datum) {
    if (datum.IsProjected()) { return; }
    if (!node["latitude"] && !node["longitude"]) { return; }
    datum.datum = SEM::VerticalDatum::Surface;
    datum.text = "surface";
}

bool ReadGeographicPosition(const YAML::Node& node,
                            const SEM::Geo::GeoTransform* transform,
                            const char* what, const std::string& name,
                            bool under_datum,
                            mfem::real_t location[3]) {
    if (!node["latitude"] && !node["longitude"] && !node["depth"]) {
        return false;
    }
    SEM_CONFIG_REQUIRE(transform != nullptr,
                what << " '" << name << "' is given in latitude/longitude, "
                "but there is no `mesh.ellipticity` saying which 1D model "
                "and whether the mesh carries ellipticity");
    SEM_CONFIG_REQUIRE(node["latitude"] && node["longitude"],
                what << " '" << name << "' needs both latitude and longitude");

    const double lat = node["latitude"].as<double>();
    const double lon = node["longitude"].as<double>();
    // Depth below the reference surface, positive downward; a station on a
    // mountain is a negative depth.
    //
    // Zero when a datum will place it. The depth is then measured from a
    // boundary of the mesh rather than from the model's surface radius, and
    // `TakeDatumDepth` has carried it to where that boundary is known; what is
    // wanted here is only the direction, which is the position at depth zero.
    const double depth = (under_datum || !node["depth"])
                             ? 0.0 : node["depth"].as<double>();
    const bool geocentric =
        node["geocentric_latitude"] &&
        node["geocentric_latitude"].as<bool>();

    const SEM::Geo::Point3 p =
        transform->ToCartesian(lat, lon, depth, geocentric);
    location[0] = static_cast<mfem::real_t>(p.x);
    location[1] = static_cast<mfem::real_t>(p.y);
    location[2] = static_cast<mfem::real_t>(p.z);
    return true;
}

/// The first three entries of a list, zero where it is shorter.
std::vector<real_t> ThreeOf(const YAML::Node& list) {
    std::vector<real_t> out = list.as<std::vector<real_t>>();
    out.resize(3, real_t(0));
    return out;
}

/**
 * @brief What the config asked for, recorded rather than read back out of the
 * position later.
 *
 * A vertical coordinate written under a datum *is* the offset; a position read
 * from a bundle is where a run put the station and is not. Nothing in the
 * numbers separates the two, so the one that has an offset states it, and a
 * missing record then means exactly one thing: a bundle that never placed
 * anything, which is refused rather than guessed at.
 */
template <typename Def>
void StateHeight(Def& def, real_t height) {
    if (!def.relative_to.IsProjected()) { return; }
    def.height_above_boundary = height;
    def.has_height_above_boundary = true;
}

/// Where an inline source or receiver is, and what its vertical coordinate is
/// measured from: its own `relative_to`, or the section's.
template <typename Def>
void ReadPosition(const YAML::Node& node, const SEM::VerticalReference& section,
                  bool sea_is_a_load, const SEM::Geo::GeoTransform* transform,
                  const char* what, int dim, Def& def) {
    def.relative_to = ReadVerticalReference(At(node, "relative_to"), section,
                                            sea_is_a_load);
    PlaceGeographicOnTheGround(node, def.relative_to);
    const bool projected = def.relative_to.IsProjected();
    // A geographic entry states its depth separately: a radial position is a
    // direction and a radius, and a radius has no zero in it. Taken here and
    // recorded as the offset, so nothing downstream has to know which spelling
    // the config used.
    real_t depth = 0.0;
    const bool has_depth = TakeDatumDepth(node, projected, depth);
    def.location.assign(3, real_t(0));
    if (!ReadGeographicPosition(node, transform, what, def.name, projected,
                                def.location.data())) {
        def.location = ThreeOf(node["location"]);
    }
    StateHeight(def, has_depth ? -depth : def.location[dim - 1]);
}

/// Read a moment tensor in the r/theta/phi convention every catalogue uses.
bool ReadCmtMomentTensor(const YAML::Node& mt,
                         const SEM::Geo::GeoTransform* transform,
                         const YAML::Node& node, const std::string& name,
                         mfem::real_t M[6]) {
    if (!mt["Mrr"]) { return false; }
    SEM_CONFIG_REQUIRE(transform != nullptr,
                "Source '" << name << "' gives a moment tensor in r/theta/phi "
                "but there is no `mesh.ellipticity`");
    SEM_CONFIG_REQUIRE(node["latitude"] && node["longitude"],
                "Source '" << name << "' gives a moment tensor in r/theta/phi, "
                "which only means anything at a latitude and longitude");

    // Validate() requires all six components of whichever convention `Mrr`
    // selects, so the fallbacks below are unreachable and are kept only so
    // this function is safe to call from somewhere that has not validated. A
    // tensor written with five components is a typo far more often than it is
    // a deliberate zero, and the check names the one that is missing.
    SEM::Geo::MomentTensorRTP m;
    m.rr = mt["Mrr"].as<double>();
    m.tt = mt["Mtt"] ? mt["Mtt"].as<double>() : 0.0;
    m.pp = mt["Mpp"] ? mt["Mpp"].as<double>() : 0.0;
    m.rt = mt["Mrt"] ? mt["Mrt"].as<double>() : 0.0;
    m.rp = mt["Mrp"] ? mt["Mrp"].as<double>() : 0.0;
    m.tp = mt["Mtp"] ? mt["Mtp"].as<double>() : 0.0;

    const bool geocentric =
        node["geocentric_latitude"] && node["geocentric_latitude"].as<bool>();
    const SEM::Geo::SymTensor3 c = transform->MomentTensorToCartesian(
        m, node["latitude"].as<double>(), node["longitude"].as<double>(),
        geocentric);
    M[0] = static_cast<mfem::real_t>(c.xx);
    M[1] = static_cast<mfem::real_t>(c.yy);
    M[2] = static_cast<mfem::real_t>(c.zz);
    M[3] = static_cast<mfem::real_t>(c.xy);
    M[4] = static_cast<mfem::real_t>(c.xz);
    M[5] = static_cast<mfem::real_t>(c.yz);
    return true;
}

/// The settings a `crust1:` block states; an absent block, or one switched
/// off, leaves the directory empty (no crust).
///
/// The three lengths are read at working precision and held in double, as
/// they always have been, so a single-precision build reads the value it
/// always read.
Geo::Crust1Settings Crust1From(const YAML::Node& node) {
    Geo::Crust1Settings config;
    if (!node.IsDefined()) { return config; }
    // Validation asks it of a format that reads the block; a mesh config's and
    // a mixed file's are read here too.
    SEM_CONFIG_REQUIRE(At(node, "enabled").IsDefined(),
                       "material.crust1.enabled is not stated: give `enabled: true` or"
                       " `enabled: false`; left out it does not mean on");
    if (node["enabled"].as<bool>()) { Read(node, "directory", config.directory); }
    Read(node, "stretch", config.stretch);
    auto length = [&](const char* key, double& value) {
        real_t read = value;
        Read(node, key, read);
        if (At(node, key).IsDefined()) { value = read; }
    };
    length("moho_radius", config.moho_radius);
    length("surface_radius", config.surface_radius);
    length("min_sediment_thickness", config.min_sediment_thickness);
    return config;
}

/// The 1/Q file a block names for @a q (`qinv_kappa` or `qinv_mu`): its
/// `<q>_file` key or `attenuation.files.<q>`, read only when attenuation is
/// on -- a file does not switch it on. Validation has refused a block that
/// names both.
std::string QinvFile(const YAML::Node& node, const std::string& q) {
    const YAML::Node atten = At(node, "attenuation");
    std::string file;
    if (At(atten, "enabled").as<bool>(false)) {
        Read(node, q + "_file", file);
        Read(At(atten, "files"), q, file);
    }
    return file;
}

/// The attenuation switch applied to the adios2 bands of a mixed-attribute
/// file, the way QinvRule (ConfigSchema.cpp) applies it to a block's own 1/Q keys:
/// `enabled` is the only switch. With attenuation off a band's 1/Q file is
/// dropped with a warning naming the band and key; with it on, a band
/// missing a Q the material has is refused by name. The bands are read when
/// the material is parsed, not validated, so this refuses by aborting, as
/// LoadAttributeMixedFromYaml does.
void ApplyAttenuationToMixedBands(MaterialConfig& mc, const std::string& label) {
    const bool shear =
        StringToMaterialType(mc.material_type) != MaterialType::IsotropicAcoustic;
    for (AttributeMaterialEntry& e : mc.attribute_entries) {
        if (e.mode != "adios2") { continue; }
        for (const std::string q : {"qinv_kappa", "qinv_mu"}) {
            std::string& path = q == "qinv_kappa" ? e.adios2_qinv_kappa_file
                                                  : e.adios2_qinv_mu_file;
            const std::string key = q + "_file";
            if (!mc.attenuation.enabled) {
                if (!path.empty() && IsRootRank()) {
                    std::cerr << "WARNING: " << mc.by_attribute_file
                              << ", attribute " << e.attribute << ": " << key
                              << " names a 1/Q file, but " << label
                              << ".attenuation.enabled is not true, so"
                              << " attenuation is off and the file is not read\n";
                }
                path.clear();
                e.adios2_files.erase(q);
            } else if (path.empty() && (shear || q == "qinv_kappa")) {
                SEM_CONFIG_REFUSE(mc.by_attribute_file << ", attribute " << e.attribute
                           << ": " << label << ".attenuation.enabled is true,"
                           << " and this adios2 band names no " << key);
            }
        }
    }
}

/// Every parameter a mixed file gives a band of this medium -- of these
/// attributes, or of any when it names none -- is one the medium has.
void CheckMixedParameters(const MaterialConfig& mc, const std::vector<int>& attributes,
                          int dim) {
    const MaterialType type = StringToMaterialType(mc.material_type);
    std::set<std::string> known = {"vp", "vs", "rho"};
    if (type == MaterialType::AnisotropicElastic) {
        const auto own = AnisotropicParameterNames(mc.aniso_parameterization, dim);
        known = {own.begin(), own.end()};
    }
    for (const AttributeMaterialEntry& e : mc.attribute_entries) {
        if (!attributes.empty()
            && std::find(attributes.begin(), attributes.end(), e.attribute)
                   == attributes.end()) { continue; }
        auto check = [&](const std::string& name, const std::string& key,
                         const std::set<std::string>& q) {
            const std::string where = mc.by_attribute_file + ", attribute "
                + std::to_string(e.attribute) + ": `" + key + "`";
            SEM_CONFIG_REQUIRE(known.count(name) || q.count(name), where
                << " is not a parameter of " << mc.material_type
                << (type == MaterialType::AnisotropicElastic
                    ? " in the " + mc.aniso_parameterization + " parameterization" : "")
                << " (" << [&] { std::string all;
                                 for (const auto& k : known) { all += k + ", "; }
                                 for (const auto& k : q) { all += k + ", "; }
                                 return all.substr(0, all.size() - 2); }() << ")");
            if (type == MaterialType::IsotropicAcoustic && IsRootRank()
                && (name == "vs" || name == "qmu" || name == "qinv_mu")) {
                std::cerr << "WARNING: " << where << " is not read: an acoustic medium has no"
                             " shear\n";
            }
        };
        // As a table's row and a block's own are; zero is refused with the rest
        // where the band is built.
        const auto vp = e.params.find("vp"), vs = e.params.find("vs");
        const std::string no = type != MaterialType::IsotropicElastic || vp == e.params.end()
            || vs == e.params.end() ? "" : Geo::SolidRefusal(vp->second, vs->second, dim);
        SEM_CONFIG_REQUIRE(no.empty(), mc.by_attribute_file << ", attribute " << e.attribute
                                                             << ": " << no);
        for (const auto& kv : e.params) { check(kv.first, kv.first, {"qkappa", "qmu"}); }
        for (const auto& kv : e.adios2_files) {
            check(kv.first, kv.first + "_file", {"qinv_kappa", "qinv_mu"});
        }
    }
}

/// Parse a material block, flat or one side of a coupled one, that
/// validation has accepted. What the record of the mesh adds -- the
/// ellipticity, the layer of each attribute -- is applied afterwards by
/// LoadMaterialConfig / LoadCoupledMaterialConfig, which know where the mesh
/// is.
///
/// `config_path` is the run YAML's own path, carried in because a block can
/// name a file and a file is resolved against the config that names it.
MaterialConfig ParseMaterialNode(const YAML::Node& node,
                                 const std::string& label,
                                 const std::string& config_path,
                                 int dim)
{
    MaterialConfig mc;
    mc.material_type = node["type"].as<std::string>();
    mc.format = node["format"].as<std::string>();
    const std::string& fmt = mc.format;
    const auto mat_type = StringToMaterialType(mc.material_type);
    const bool aniso = mat_type == MaterialType::AnisotropicElastic;

    if (aniso) {
        // Every parameter of the parameterization in this dimension; an
        // optional one left out is zero, or has no file.
        Read(node, "parameterization", mc.aniso_parameterization);
        Read(node, "azimuth_reference", mc.aniso_azimuth_reference);
        for (const std::string& key :
                 AnisotropicParameterNames(mc.aniso_parameterization, dim)) {
            if (fmt == "constant") { Read(node, key, mc.params[key]); }
            if (fmt == "adios2" && key != "rho") {   // adios2_rho_file
                Read(node, key + "_file", mc.adios2_moduli_files[key]);
            }
        }
    }

    if (fmt == "grid") {
        Read(node, "file", mc.material_file);
    } else if (fmt == "by_attribute" || fmt == "by_attribute_mixed") {
        Read(node, "file", mc.by_attribute_file);
        if (fmt == "by_attribute_mixed") {
            LoadAttributeMixedFromYaml(mc.by_attribute_file, mc.attribute_entries);
            const bool side = At(node, "attribute").IsDefined()
                           || At(node, "attributes").IsDefined();
            CheckMixedParameters(mc, side ? ReadDomainAttributes(node) : std::vector<int>(),
                                 dim);
        }
    } else if (fmt == "constant" && !aniso) {
        mc.params["vp"] = node["vp"].as<real_t>();
        if (mat_type == MaterialType::IsotropicElastic) {
            mc.params["vs"] = node["vs"].as<real_t>();
        }
        mc.params["rho"] = node["rho"].as<real_t>();
    } else if (fmt == "radial_1d") {
        // A reference model for the whole domain, read where the solver asks
        // rather than collapsed to one value per layer, with a laterally
        // varying crust over the same mantle when asked for.
        Read(node, "model", mc.radial_model);
        mc.radial_crust1 = Crust1From(At(node, "crust1"));
    } else if (fmt == "geographic_grid") {
        // `model` is a file here where `radial_1d` reads it as a name, so it
        // is resolved against the config's own directory on the way in.
        // `radial_model` keeps its default: the 1D model behind a geographic
        // one supplies no value, only the frame -- surface radius, the
        // ellipticity spline, the layer table -- and there is no key left to
        // name it with, `model` being the file.
        mc.material_file = ResolveBesideConfig(node["model"].as<std::string>(), config_path);
    } else if (fmt == "adios2") {
        // GLL fields from a previous export or model update. On a coupled
        // side the files may be on the side's submesh or on the parent mesh;
        // CoupledSimulationFacade takes this side's elements out of the latter.
        Read(node, "rho_file", mc.adios2_rho_file);
        Read(node, "vp_file", mc.adios2_vp_file);
        Read(node, "vs_file", mc.adios2_vs_file);
        mc.adios2_qinv_kappa_file = QinvFile(node, "qinv_kappa");
        mc.adios2_qinv_mu_file = QinvFile(node, "qinv_mu");
    }
    // What the block says of the mesh, for a mesh that does not say it itself.
    Read(node, "ellipticity", mc.radial_ellipticity);

    // enabled, f0 and n_units apply to every format; the Q values are read
    // here for `constant` only, and come from the data file otherwise.
    const YAML::Node atten = At(node, "attenuation");
    Read(atten, "enabled", mc.attenuation.enabled);
    if (mc.attenuation.enabled) {
        Read(atten, "f0", mc.attenuation.f0);
        Read(atten, "n_units", mc.attenuation.n_units);
        if (fmt == "constant") {
            Read(atten, "qkappa", mc.attenuation.qkappa);
            // Qmu means nothing to an acoustic material.
            if (mat_type != MaterialType::IsotropicAcoustic) {
                Read(atten, "qmu", mc.attenuation.qmu);
            }
        }
    }
    if (fmt == "by_attribute_mixed") { ApplyAttenuationToMixedBands(mc, label); }
    return mc;
}

}  // namespace

// =============================================================================
// Constructor
// =============================================================================

YamlConfig::YamlConfig()
    : valid_(false), sources_parsed_(false), receivers_parsed_(false) {
    error_msg_ = "No configuration file loaded";
}

YamlConfig::YamlConfig(const std::string& filepath, Scope scope)
    : filepath_(filepath), valid_(false), sources_parsed_(false),
      receivers_parsed_(false) {
    scope_ = scope;
    try {
        root_ = YAML::LoadFile(filepath);
        Validate();
    } catch (const YAML::Exception& e) {
        valid_ = false;
        // Enhance error message: if yaml-cpp reports a mark (line/col),
        // re-open the file and dump a ±2-line context window with a caret
        // pointing at the offending column. Dramatically shortens the
        // debug loop for typos / wrong indentation.
        std::ostringstream oss;
        oss << "YAML parsing error: " << e.msg;
        if (e.mark.line >= 0) {
            oss << " (line " << (e.mark.line + 1)
                << ", col " << (e.mark.column + 1) << ")";
            std::ifstream ifs(filepath);
            if (ifs) {
                std::vector<std::string> lines;
                std::string ln;
                while (std::getline(ifs, ln)) lines.push_back(ln);
                const int err = e.mark.line;
                const int beg = std::max(0, err - 2);
                const int end = std::min(static_cast<int>(lines.size()),
                                         err + 3);
                oss << "\n";
                for (int i = beg; i < end; ++i) {
                    oss << (i == err ? "--> " : "    ")
                        << std::setw(4) << (i + 1) << " | "
                        << lines[i] << "\n";
                    if (i == err) {
                        oss << "         " << std::string(e.mark.column, ' ')
                            << "^\n";
                    }
                }
            }
        }
        error_msg_ = oss.str();
    } catch (const std::exception& e) {
        valid_ = false;
        error_msg_ = "Error loading config: " + std::string(e.what());
    }
}

// =============================================================================
// Validation
// =============================================================================

void YamlConfig::Validate() {
    valid_ = true;
    error_msg_.clear();
    const auto& modes = SimulationModeNames();
    const auto word = std::find(modes.begin(), modes.end(),
                                Schema::Word(At(At(root_, "simulation"), "mode")));
    mode_ = word == modes.end() ? SimulationMode::Forward
                                : static_cast<SimulationMode>(word - modes.begin());

    Schema::Context context;
    context.root = root_;
    context.file = filepath_;
    context.run = scope_ == Scope::Run;
    context.mode = mode_;
    context.adjoint = RunsAdjoint();
    context.dim = At(At(root_, "simulation"), "dimension").as<int>(3);
    context.has_geo = [this] { return GeoTransformOrNull() != nullptr; };
    try {
        CheckConfig(context);
    } catch (const std::invalid_argument& refusal) {
        valid_ = false;
        error_msg_ = refusal.what();
    }
}

namespace {

/// The node `path` ("inversion.checkpoints.n_checkpoints") names below `node`, undefined
/// when it is not there, and in `key` its row below `keys`, null without one.
YAML::Node Descend(const YAML::Node& node, const std::vector<Schema::Key>& keys,
                   const std::string& path, const Schema::Key*& key) {
    const size_t dot = path.find('.');
    const std::string name = path.substr(0, dot);
    key = Schema::Find(keys, name);
    const YAML::Node value = At(node, name);
    if (dot == std::string::npos) { return value; }
    static const std::vector<Schema::Key> none;
    return Descend(value, key ? key->Keys() : none, path.substr(dot + 1), key);
}

}  // namespace

YAML::Node YamlConfig::Lookup(const std::string& path, const std::string* fallback) const {
    const Schema::Key* key = nullptr;
    const YAML::Node node = Descend(root_, ConfigSchema(), path, key);
    if (key ? !key->IsAbsent(node) : node.IsDefined()) { return node; }
    if (fallback) { return YAML::Node(*fallback); }
    SEM_CONFIG_REQUIRE(key && key->HasDefault(), path << " is not stated");
    return key->DefaultNode();
}

bool YamlConfig::Has(const std::string& path) const {
    const Schema::Key* key = nullptr;
    return Descend(root_, ConfigSchema(), path, key).IsDefined();
}

// =============================================================================
// Visualization
// =============================================================================

namespace {

/// One entry of a `formats:` list: a name, every option at its default, or a
/// mapping that sets the format's own options.
OutputFormatConfig ParseOutputFormat(const YAML::Node& node) {
    OutputFormatConfig fmt;
    if (node.IsScalar()) {
        fmt.type = node.as<std::string>();
        return fmt;
    }
    Read(node, "type", fmt.type);
    Read(node, "refinement", fmt.refinement);
    Read(node, "data_format", fmt.data_format);
    Read(node, "compression", fmt.compression);
    const YAML::Node res = At(node, "resolution");
    if (res.IsSequence() && res.size() == 2) {
        fmt.resolution = {res[0].as<int>(), res[1].as<int>()};
    }
    const YAML::Node cuts = At(node, "cross_sections");
    Read(cuts, "yz", fmt.cross_sections.yz);
    Read(cuts, "xz", fmt.cross_sections.xz);
    Read(cuts, "xy", fmt.cross_sections.xy);
    Read(node, "name", fmt.name);
    Read(node, "spacing", fmt.spacing);
    Read(node, "depth", fmt.depth);
    Read(node, "latitude", fmt.latitude);
    Read(node, "longitude", fmt.longitude);
    Read(node, "azimuth", fmt.azimuth);
    Read(node, "n_angle", fmt.n_angle);
    Read(node, "n_radius", fmt.n_radius);
    fmt.has_latitude = fmt.type == "great_circle";
    return fmt;
}

/// The list at `node[key]`, replacing `list` whole when the key is there: a
/// side's list is not added to the one it inherits. Null is an empty list.
template <typename T, typename ReadEntry>
void ReadList(const YAML::Node& node, const std::string& key, std::vector<T>& list,
              ReadEntry read) {
    const YAML::Node given = At(node, key);
    if (!given.IsDefined()) { return; }
    list.clear();
    for (const auto& entry : given) { list.push_back(read(entry)); }
}

/// A vis block's keys, or one side's of it, over what @a config holds.
void Apply(const YAML::Node& node, WavefieldOutputConfig& config) {
    Read(node, "enabled", config.enabled);
    Read(node, "interval", config.interval);
    ReadList(node, "fields", config.fields, [](const YAML::Node& f) { return f.as<std::string>(); });
    ReadList(node, "formats", config.formats, ParseOutputFormat);
    // Stated once for the block, and read by GMT alone.
    std::vector<int> components;
    ReadList(node, "components", components, [](const YAML::Node& c) { return c.as<int>(); });
    if (At(node, "components").IsDefined()) {
        for (OutputFormatConfig& fmt : config.formats) { fmt.components = components; }
    }
}

void Apply(const YAML::Node& node, MaterialOutputConfig& config) {
    Read(node, "enabled", config.enabled);
    ReadList(node, "fields", config.fields, [](const YAML::Node& f) { return f.as<std::string>(); });
    ReadList(node, "formats", config.formats, ParseOutputFormat);
}

/// The block, then -- for a coupled run -- the keys one side of it states over
/// what it inherits. A block or a side that is off writes nothing.
template <typename ConfigT>
ConfigT OutputConfigFrom(const YAML::Node& block, const std::string& side) {
    ConfigT config;
    Apply(block, config);
    if (config.enabled && !side.empty()) { Apply(At(block, side), config); }
    if (!config.enabled && block.IsDefined()) {
        config.formats.clear();
        config.fields.clear();
    }
    return config;
}

}  // namespace

WavefieldOutputConfig YamlConfig::GetWavefieldOutputConfig(const std::string& side) const {
    return OutputConfigFrom<WavefieldOutputConfig>(At(At(root_, "vis"), "wavefield"), side);
}

MaterialOutputConfig YamlConfig::GetMaterialOutputConfig(const std::string& side) const {
    const YAML::Node block = At(At(root_, "vis"), "material");
    MaterialOutputConfig config = OutputConfigFrom<MaterialOutputConfig>(block, side);
    const YAML::Node material = At(root_, "material");
    const YAML::Node type = At(side.empty() ? material : At(material, side), "type");
    if (config.enabled && !At(block, "fields").IsDefined()
        && !At(At(block, side), "fields").IsDefined()
        && type.as<std::string>("") == "anisotropic_elastic") {
        config.fields = AnisotropicModuliNames(GetDimension());
        config.fields.push_back("rho");
    }
    return config;
}

StrainDftConfig YamlConfig::GetStrainDftConfig() const {
    StrainDftConfig config;
    const YAML::Node dft = At(root_, "dft");
    config.enabled = dft.IsDefined();
    if (!config.enabled) { return config; }
    const YAML::Node fr = dft["frequencies"];
    if (fr.IsMap()) {
        const double fmin = fr["min"].as<double>();
        const double fmax = fr["max"].as<double>();
        const double step = fr["step"].as<double>();
        // Count rather than accumulate, so the last frequency is not lost to
        // round-off in min + k*step.
        const int n = static_cast<int>(std::floor((fmax - fmin) / step + 1e-9)) + 1;
        for (int k = 0; k < n; ++k) { config.frequencies.push_back(fmin + k * step); }
    } else {
        config.frequencies = fr.as<std::vector<double>>();
    }
    Read(dft, "interval", config.stride);
    Read(dft, "file", config.file);
    Read(dft, "q_memory", config.q_memory);
    Read(dft, "displacement", config.displacement);
    return config;
}

// =============================================================================
// Mesh Section
// =============================================================================

namespace {

/// The first `dim` entries of a list into `out`.
template <typename T>
void CopyFirst(const YAML::Node& list, int dim, T* out) {
    for (int i = 0; i < dim; i++) { out[i] = list[i].as<T>(); }
}

}  // namespace

void YamlConfig::GetMeshOrigin(real_t* origin) const {
    CopyFirst(Lookup("mesh.origin"), GetDimension(), origin);
}

void YamlConfig::GetMeshSize(real_t* size) const {
    CopyFirst(Lookup("mesh.size"), GetDimension(), size);
}

void YamlConfig::GetMeshElements(int* nel) const {
    CopyFirst(Lookup("mesh.elements"), GetDimension(), nel);
}

std::set<int> YamlConfig::GetFluidAttributes() const {
    const std::vector<int> attributes = ReadDomainAttributes(At(At(root_, "material"), "fluid"));
    return std::set<int>(attributes.begin(), attributes.end());
}

void YamlConfig::GetPartitionGrid(int* nxyz) const {
    CopyFirst(Lookup("mesh.partition_grid"), GetDimension(), nxyz);
}

bool YamlConfig::GetMeshEllipticity() const {
    SEM_CONFIG_REQUIRE(HasMeshEllipticity(),
                "mesh.ellipticity must be stated explicitly; it has to "
                "match how the mesh was built, and a mesh file does not say");
    return Get<bool>("mesh.ellipticity");
}

CubedSphereConfig YamlConfig::GetCubedSphereConfig() const {
    CubedSphereConfig config;
    const YAML::Node node = At(At(root_, "mesh"), "cubed_sphere");
    Read(node, "domain", config.domain);
    Read(node, "geometry_order", config.geometry_order);
    Read(node, "width_along", config.width_along_deg);
    Read(node, "width_across", config.width_across_deg);
    Read(node, "latitude", config.center_lat_deg);
    Read(node, "longitude", config.center_lon_deg);
    Read(node, "azimuth", config.azimuth_deg);
    Read(node, "depth", config.depth);
    Read(node, "box", config.box_deg);
    Read(node, "box_margin", config.box_margin_deg);
    Read(node, "cube_radius", config.cube_radius);
    Read(node, "n_along", config.n_along);
    Read(node, "n_across", config.n_across);
    Read(node, "doubling_margin", config.doubling_margin);
    Read(node, "doubling_radii", config.doubling_radii);
    Read(node, "topography", config.topography);
    Read(node, "moho", config.moho);
    Read(node, "taper_depth", config.taper_depth);
    Read(node, "topography_nodes", config.topography_nodes);
    return config;
}

std::string YamlConfig::MeshRecordPath() const {
    // A mesh made here has none, and a partition's directory is another type's.
    const std::string type = GetMeshType();
    if (type != "internal" && Has("mesh.file")) { return GetMeshFile(); }
    return type == "prepart_mfem" ? MeshPartStem(GetPartitionDirectory()) : std::string();
}

// =============================================================================
// Material Section
// =============================================================================

Geo::Crust1Settings YamlConfig::GetCrust1Config() const {
    return Crust1From(At(At(root_, "material"), "crust1"));
}

std::string YamlConfig::GetGeographicModelFile() const {
    return ResolveBesideConfig(Get<std::string>("material.model", ""), filepath_);
}

CoupledMaterialConfig YamlConfig::GetCoupledMaterialConfig() const {
    SEM_CONFIG_REQUIRE(IsCoupledMaterial(),
                "GetCoupledMaterialConfig called on a non-coupled material "
                "(material.type must be 'coupled')");
    CoupledMaterialConfig cc;
    YAML::Node mat = root_["material"];
    cc.fluid_attributes = ReadDomainAttributes(mat["fluid"]);
    cc.solid_attributes = ReadDomainAttributes(mat["solid"]);
    cc.fluid = ParseMaterialNode(mat["fluid"], "material.fluid", filepath_, GetDimension());
    cc.solid = ParseMaterialNode(mat["solid"], "material.solid", filepath_, GetDimension());
    cc.solid.aniso_local_frame = GeoTransformOrNull() != nullptr;
    return cc;
}

MaterialConfig YamlConfig::GetMaterialConfig() const {
    SEM_CONFIG_REQUIRE(!IsCoupledMaterial(),
                "GetMaterialConfig called on a coupled material; use "
                "GetCoupledMaterialConfig");
    MaterialConfig mc = ParseMaterialNode(root_["material"], "material", filepath_, GetDimension());
    // Asked only of an anisotropic material: it is the one that reads it, and
    // the transform is built from the mesh section on first use.
    if (StringToMaterialType(mc.material_type) == MaterialType::AnisotropicElastic) {
        mc.aniso_local_frame = GeoTransformOrNull() != nullptr;
    }
    return mc;
}


// =============================================================================
// Boundary Section
// =============================================================================


const Geo::GeoTransform* YamlConfig::GeoTransformOrNull() const {
    if (geo_transform_built_) { return geo_transform_.get(); }
    geo_transform_built_ = true;

    YAML::Node geo = root_["mesh"];
    if (!geo) { return nullptr; }

    // The mesh's own record first. Which 1D model the shells were cut against
    // and whether they were stretched onto the spheroid are facts about the
    // mesh, and the mesh carries them; a station is placed on the same
    // spheroid the elements are on or it is kilometres from where it belongs.
    //
    // Stating either in the config is still allowed -- it is checked against
    // the record before the run starts -- but a run that says only where the
    // mesh is gets the right answer rather than no answer.
    std::string model = Geo::kDefaultRadialModel;
    bool ellipticity = false;
    bool known = false;
    if (const auto& built = MeshRecord(); built && built->recorded) {
        model = built->model;
        ellipticity = built->ellipticity;
        known = true;
    }
    if (geo["model"]) { model = geo["model"].as<std::string>(); }
    if (geo["ellipticity"]) {
        ellipticity = geo["ellipticity"].as<bool>();
        known = true;
    }
    if (!known) { return nullptr; }

    geo_transform_.reset(new Geo::GeoTransform(model, ellipticity));
    return geo_transform_.get();
}


bool YamlConfig::RunsAdjoint() const {
    return mode_ == SimulationMode::Inversion || mode_ == SimulationMode::MisfitOnly
        || mode_ == SimulationMode::GnHvp || mode_ == SimulationMode::LinearizedResidual;
}

const std::optional<MeshProvenance>& YamlConfig::MeshRecord() const {
    if (!mesh_record_) {
        mesh_record_.emplace();
        const std::string record = MeshRecordPath();
        if (!record.empty()) {
            try {
                *mesh_record_ = ReadMeshProvenance(PlanPathForMesh(record));
            } catch (const std::runtime_error&) {
                // No plan beside it. A Cartesian run has none and wants none.
            }
        }
    }
    return *mesh_record_;
}

void YamlConfig::VerifyStatedEllipticity(const MeshProvenance& record) const {
    // Nothing to check against. The struct's default says spheroid, which is a
    // convenience for the fields that are only read when `recorded` is set --
    // not a claim about a mesh nobody recorded.
    if (!record.recorded) { return; }
    const bool built = record.ellipticity;
    auto Check = [built](const YAML::Node& node, const char* key) {
        if (!node) { return; }
        if (node.as<bool>() == built) { return; }
        std::ostringstream oss;
        oss << key << " says " << (node.as<bool>() ? "true" : "false")
            << ", but the mesh was built " << (built ? "on the spheroid"
                                                     : "on the sphere")
            << ". Whether the mesh carries the stretch is the mesh's to say; "
               "leave the key out, or put it back to what the mesh is";
        throw std::invalid_argument(oss.str());
    };
    if (root_["mesh"]) { Check(root_["mesh"]["ellipticity"], "mesh.ellipticity"); }
    if (root_["material"]) {
        Check(root_["material"]["ellipticity"], "material.ellipticity");
        for (const char* side : {"fluid", "solid"}) {
            if (root_["material"][side]) {
                Check(root_["material"][side]["ellipticity"],
                      std::string(std::string("material.") + side +
                                  ".ellipticity").c_str());
            }
        }
    }
}

OceanLoadConfig YamlConfig::GetOceanLoadConfig() const {
    OceanLoadConfig config;
    const YAML::Node node = At(At(root_, "boundary"), "ocean_load");
    Read(node, "enabled", config.enabled);
    Read(node, "source", config.source);
    Read(node, "grid", config.grid_file);
    Read(node, "thickness", config.thickness);
    Read(node, "density", config.density);
    Read(node, "min_depth", config.min_depth);
    Read(node, "surface_attribute", config.surface_attribute);
    return config;
}

ABCConfig YamlConfig::GetABCConfig() const {
    ABCConfig config;
    const YAML::Node abc = At(At(root_, "boundary"), "absorbing");
    Read(abc, "sides", config.sides);
    if (!config.sides.empty()) {
        config.thickness = Get<real_t>("boundary.absorbing.thickness");
        config.alpha = Get<real_t>("boundary.absorbing.alpha");
    }
    Read(abc, "allow_points_inside", config.allow_points_inside);
    config.spherical_chunk =
        Get<std::string>("boundary.absorbing.geometry") == "spherical";
    return config;
}

std::vector<std::string> YamlConfig::GetDirichletAttributes() const {
    return Get<std::vector<std::string>>("boundary.dirichlet");
}

void YamlConfig::RefuseDatumBesideObservationFile(const char* section,
                                                  const std::string& file) const {
    if (!HDF5SourceReceiverReader::IsObservationFile(file)) { return; }
    const YAML::Node node = At(root_, section);
    for (const char* key : {"relative_to", "depth_below"}) {
        if (At(node, key).IsDefined() && !At(node, key).IsNull()) {
            throw std::invalid_argument(std::string(section) + "." + key + ": the observation "
                "file " + file + " holds positions make_observation placed already; state "
                "the datum there, in the description it was built from");
        }
    }
}

Placed YamlConfig::GeographicPoint(double latitude, double longitude, double depth,
                                   bool geocentric, const std::string& datum) const {
    YAML::Node node;
    node["latitude"] = latitude;
    node["longitude"] = longitude;
    node["depth"] = depth;
    node["geocentric_latitude"] = geocentric;
    if (datum != "surface") { node["relative_to"] = datum; }
    ReceiverDef def;
    def.name = "point";
    ReadPosition(node, VerticalReference{}, GetOceanLoadConfig().enabled, GeoTransformOrNull(),
                 "Point", 3, def);
    return def;
}

// =============================================================================
// Time window
// =============================================================================

const YamlConfig::Window& YamlConfig::ObservationWindow() const {
    if (window_.read) { return window_; }
    window_.read = true;
    const std::string file = GetSourceFile();
    if (file.empty() || !HDF5SourceReceiverReader::IsObservationFile(file)) { return window_; }
    const YAML::Node sim = At(root_, "simulation");
    for (const char* key : {"steps", "t0"}) {
        if (At(sim, key).IsDefined()) {
            throw std::invalid_argument(std::string("simulation.") + key + ": the observation "
                "file " + file + " sets the window the run computes and compares (its t0 "
                "and record length); give only simulation.dt");
        }
    }
    HDF5SourceCatalog cat = HDF5SourceReceiverReader::ReadSources(file, GetSourceShotId(),
                                                                  GetDimension());
    const double length = static_cast<double>(cat.dt) * (cat.n_samples - 1);
    window_.from_file = true;
    window_.t0 = cat.t0;
    window_.steps = static_cast<int>(std::floor(length / GetDt() * (1.0 + 1e-12))) + 1;
    return window_;
}

int YamlConfig::GetNumSteps() const {
    const Window& w = ObservationWindow();
    if (w.from_file) { return w.steps; }
    if (!At(At(root_, "simulation"), "steps").IsDefined()) {
        throw std::invalid_argument("simulation.steps is needed: only an observation file "
                                    "(format 4.x, built by make_observation) sets the window");
    }
    return Get<int>("simulation.steps");
}

real_t YamlConfig::GetT0() const {
    const Window& w = ObservationWindow();
    return w.from_file ? w.t0 : Get<real_t>("simulation.t0");
}

// =============================================================================
// Sources Section
// =============================================================================

void YamlConfig::WarnCutSTF(const std::string& path, const HDF5SourceCatalog& cat) const {
    // Sample k of a bundle's STF is at @t0 + k @dt; outside the samples the
    // wavelet is zero (SourceTimeFunction::OnGrid). That is the wavelet only
    // when it has died away at an end the run reaches past, so say so when it
    // has not. The slack is a sample's rounding. The samples are on rank 0.
    if (!IsRootRank()) { return; }
    const real_t sim_t0 = GetT0();
    const real_t sim_end = sim_t0 + GetDt() * static_cast<real_t>(GetNumSteps() - 1);
    const real_t slack = real_t(1e-3) * GetDt();
    for (const auto& s : cat.sources) {
        if (s.stf.empty()) { continue; }
        // A source's own grid (an observation file's), or the bundle's.
        const real_t s_t0 = s.stf_dt > 0 ? s.stf_t0 : cat.t0;
        const real_t s_dt = s.stf_dt > 0 ? s.stf_dt : cat.dt;
        const real_t end = s_t0 + s_dt * static_cast<real_t>(s.stf.size() - 1);
        const bool head = s_t0 > sim_t0 + slack, tail = end + slack < sim_end;
        if (!head && !tail) { continue; }
        real_t peak = 0.0;
        for (real_t x : s.stf) { peak = std::max(peak, std::abs(x)); }
        const real_t cut = real_t(1e-3) * peak;
        if (!(head && std::abs(s.stf.front()) > cut) && !(tail && std::abs(s.stf.back()) > cut)) {
            continue;
        }
        std::cerr << "WARNING: " << path << ", source " << s.id << ": the STF t-window ["
                  << s_t0 << ", " << end << "] (@t0 " << s_t0 << ") does not cover the "
                  << "simulation's [" << sim_t0 << ", " << sim_end << "] (simulation.t0 "
                  << sim_t0 << "), and the wavelet is not zero at the "
                  << (head && std::abs(s.stf.front()) > cut ? "start" : "end")
                  << " it is cut at; it is taken as zero outside its samples.\n";
    }
}

void YamlConfig::ParseSources() const {
    sources_cache_.clear();

    // The section's own answer, which each entry may override. Stated once for
    // a list of stations that are all on the ground, which is the common case.
    const bool sea_is_a_load = GetOceanLoadConfig().enabled;
    const VerticalReference section_relative_to = ReadVerticalReference(
        At(At(root_, "sources"), "relative_to"), VerticalReference{},
        sea_is_a_load);

    // HDF5 input branch: delegate to HDF5SourceReceiverReader and translate
    // each HDF5SourceEntry back into SourceDef so downstream
    // (LoadSourceConfig{2D,3D}) is unchanged.
    // HDF5 mode is signaled by `sources.file:` (inline list takes the
    // alternative path below).
    const std::string h5_path_top = GetSourceFile();
    if (!h5_path_top.empty()) {
        const int shot_id = GetSourceShotId();
        const int dim = GetDimension();
        // Read on rank 0 only; see ReadSourcesOnRoot for what the others get.
        HDF5SourceCatalog cat = MpiRunning()
            ? HDF5SourceReceiverReader::ReadSourcesOnRoot(h5_path_top, shot_id,
                                                          dim, MPI_COMM_WORLD)
            : HDF5SourceReceiverReader::ReadSources(h5_path_top, shot_id, dim);
        WarnCutSTF(h5_path_top, cat);
        // An observation file's sources are placed already: a datum stated
        // beside it would have nothing to apply to.
        RefuseDatumBesideObservationFile("sources", h5_path_top);
        if (IsRootRank()) {
            // A run applies no forcing at its first two samples (the
            // integrator's first step only zeroes the fields): a source still
            // live there is cut, and moving the start moves the result.
            const real_t start = GetT0(), dt = GetDt();
            for (const auto& s : cat.sources) {
                if (s.stf.empty() || s.stf_dt <= 0) { continue; }
                real_t peak = 0.0, head = 0.0;
                for (real_t x : s.stf) { peak = std::max(peak, std::abs(x)); }
                for (int k = 0; k < 2; ++k) {
                    const long i = std::lround((start + k * dt - s.stf_t0) / s.stf_dt);
                    if (i >= 0 && i < static_cast<long>(s.stf.size())) {
                        head = std::max(head, std::abs(s.stf[static_cast<size_t>(i)]));
                    }
                }
                if (peak > 0 && head > real_t(1e-6) * peak) {
                    std::cerr << "WARNING: " << h5_path_top << ", source " << s.id
                              << ": the STF is " << head / peak << " of its peak at the run's "
                              << "first two samples (t = " << start << " s), where no forcing "
                              << "is applied; start the record earlier or the wavelet later.\n";
                }
            }
        }
        for (const auto& s : cat.sources) {
            SourceDef def;
            def.id = s.id;
            def.name = s.label.empty()
                ? "source_" + std::to_string(s.id)
                : s.label;
            def.type = s.type;
            def.location = s.position;
            def.direction = s.direction;
            def.location.resize(3, real_t(0));
            def.direction.resize(3, real_t(0));
            // Canonical order from the reader: Mxx, Myy, Mzz, Mxy, Mxz, Myz in
            // 3D and Mxx, Myy, Mxy in 2D, whose slots the others' are too.
            if (s.moment_tensor.size() == 6) {
                std::copy(s.moment_tensor.begin(), s.moment_tensor.end(), def.M);
            } else if (s.moment_tensor.size() == 3) {
                def.M[0] = s.moment_tensor[0];
                def.M[1] = s.moment_tensor[1];
                def.M[3] = s.moment_tensor[2];
            }
            // The samples, which SourceTimeFunction takes over the analytic
            // wavelet, at the bundle's own sampling.
            def.wavelet.stf_samples = s.stf;
            def.wavelet.stf_on_root = s.stf_on_root;
            def.wavelet.stf_dt = s.stf_dt > 0 ? s.stf_dt : cat.dt;
            def.wavelet.stf_t0 = s.stf_dt > 0 ? s.stf_t0 : cat.t0;
            def.height_above_boundary = s.height_above_boundary;
            def.has_height_above_boundary = s.has_height_above_boundary;
            sources_cache_.push_back(std::move(def));
        }
        return;
    }

    const YAML::Node list = At(At(root_, "sources"), "list");
    const int dim = GetDimension();
    for (size_t i = 0; list.IsDefined() && i < list.size(); i++) {
        const YAML::Node src = list[i];
        SourceDef def;
        def.id = static_cast<int>(i + 1);
        Read(src, "id", def.id);
        def.name = "source_" + std::to_string(def.id);
        Read(src, "name", def.name);
        def.type = src["type"].as<std::string>();
        ReadPosition(src, section_relative_to, sea_is_a_load, GeoTransformOrNull(),
                     "Source", dim, def);

        // A force's; vertical for the kinds that have none.
        def.direction.assign(3, real_t(0));
        def.direction[dim - 1] = 1.0;
        if (At(src, "direction").IsDefined()) { def.direction = ThreeOf(src["direction"]); }

        const YAML::Node wv = src["wavelet"];
        def.wavelet.type = wv["type"].as<std::string>();
        // An external STF's file says both; a frequency beside it is only a
        // hint for the PPW check, which is skipped without one.
        Read(wv, "frequency", def.wavelet.frequency);
        if (def.wavelet.type == "external") {
            def.wavelet.external_file = wv["file"].as<std::string>();
        } else {
            def.wavelet.amplitude = wv["amplitude"].as<real_t>();
        }
        Read(wv, "delay", def.wavelet.delay);

        const YAML::Node mt = At(src, "moment_tensor");
        if (mt.IsDefined() && !ReadCmtMomentTensor(mt, GeoTransformOrNull(), src, def.name,
                                                   def.M)) {
            const char* components[] = {"Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz"};
            for (int k = 0; k < 6; k++) { Read(mt, components[k], def.M[k]); }
        }
        sources_cache_.push_back(def);
    }
}

const std::vector<SourceDef>& YamlConfig::GetAllSources() const {
    if (!sources_parsed_) { ParseSources(); sources_parsed_ = true; }
    return sources_cache_;
}

int YamlConfig::GetSourceShotId() const {
    if (source_shot_id_ < 0) { source_shot_id_ = Get<int>("sources.shot_id"); }
    return source_shot_id_;
}

int YamlConfig::GetSourcePhiIntegrate() const {
    return At(At(root_, "sources"), "phi_integrate").IsDefined()
        ? (Get<bool>("sources.phi_integrate") ? 1 : 0) : -1;
}

bool YamlConfig::PhiIntegratesPressureSources() const {
    const int given = GetSourcePhiIntegrate();
    return given >= 0 ? given == 1 : RunsAdjoint();
}

// =============================================================================
// Receivers Section
// =============================================================================

void YamlConfig::ParseReceivers() const {
    receivers_cache_.clear();

    // `receivers:` is optional: a forward run may want wavefield snapshots
    // only.
    if (!HasReceivers()) { return; }
    const YAML::Node section = root_["receivers"];
    const VerticalReference section_relative_to = GetReceiverDatum();
    const bool sea_is_a_load = GetOceanLoadConfig().enabled;
    // Every inline station takes the section's list. A coupled run's loader
    // filters it by domain (PS to the fluid, DISP/VEL/ACC to the solid).
    const auto types = Get<std::vector<std::string>>("receivers.type");
    const int dim = GetDimension();

    // With neither a list nor a line the stations come from the bundle, whose
    // `@types` may stand in for the section's (validated downstream).
    const std::string src_file = GetSourceFile();
    if (!At(section, "list").IsDefined() && !At(section, "line").IsDefined()
        && !src_file.empty()) {
        const int shot = GetSourceShotId();
        ReceiverConfig::Config rc = MpiRunning()
            ? HDF5SourceReceiverReader::ReadReceiversOnRoot(src_file, shot, types, dim,
                                                            MPI_COMM_WORLD)
            : HDF5SourceReceiverReader::ReadReceivers(src_file, shot, types, dim);
        // An observation file's stations are placed already.
        RefuseDatumBesideObservationFile("receivers", src_file);
        for (ReceiverDef& r : rc.receivers) { r.location.resize(3, real_t(0)); }
        receivers_cache_ = std::move(rc.receivers);
        return;
    }

    const YAML::Node list = At(section, "list");
    for (size_t i = 0; list.IsDefined() && i < list.size(); i++) {
        ReceiverDef def;
        def.name = ListReceiverName(list[i], i);
        ReadPosition(list[i], section_relative_to, sea_is_a_load,
                     GeoTransformOrNull(), "Receiver", dim, def);
        def.types = types;
        Read(list[i], "weight", def.weight);
        receivers_cache_.push_back(def);
    }

    const YAML::Node line = At(section, "line");
    // All three are there where validation looked; a mesh config's is not.
    if (!At(line, "start").IsDefined() || !At(line, "end").IsDefined()
        || !At(line, "n_points").IsDefined()) { return; }
    const std::vector<real_t> start = ThreeOf(line["start"]), end = ThreeOf(line["end"]);
    const int count = line["n_points"].as<int>();
    for (int i = 0; i < count; i++) {
        ReceiverDef def;
        def.relative_to = section_relative_to;
        def.name = LineReceiverName(i);
        def.types = types;
        def.location.assign(3, real_t(0));
        const real_t t = (count > 1) ? static_cast<real_t>(i) / (count - 1) : 0.0;
        for (int d = 0; d < dim; d++) {
            def.location[d] = start[d] + t * (end[d] - start[d]);
        }
        StateHeight(def, def.location[dim - 1]);
        receivers_cache_.push_back(def);
    }
}

const std::vector<ReceiverDef>& YamlConfig::GetAllReceivers() const {
    if (receivers_parsed_) { return receivers_cache_; }
    ParseReceivers();
    receivers_parsed_ = true;

    // `receivers.depth_below` is one depth for every station, from whichever
    // route it came: the list, the line, or the bundle.
    const std::optional<real_t> depth = GetReceiverDepthBelow();
    if (!depth) { return receivers_cache_; }
    int other = 0;
    const int last = GetDimension() - 1;
    for (ReceiverDef& r : receivers_cache_) {
        // A box entry carries its offset as its vertical coordinate; keep it
        // so, or the placement reads a coordinate and an offset that disagree.
        const bool in_coordinate = r.has_height_above_boundary &&
                                   r.location[last] == r.height_above_boundary;
        other += TakeDepthBelow(*depth, r.height_above_boundary,
                                r.has_height_above_boundary);
        if (in_coordinate) { r.location[last] = r.height_above_boundary; }
    }
    if (other > 0 && IsRootRank()) {
        std::cerr << "WARNING: receivers.depth_below places every station "
                  << *depth << " m below '" << GetReceiverDatum().text << "'; "
                  << other << " of " << receivers_cache_.size()
                  << " stated an offset of their own, which it overrides\n";
    }
    return receivers_cache_;
}

std::vector<ReceiverConfig::DasFibreDef> YamlConfig::GetDasFibres() const {
    std::vector<ReceiverConfig::DasFibreDef> out;
    const YAML::Node das = At(At(root_, "receivers"), "das");
    if (!das.IsDefined()) { return out; }
    const VerticalReference datum = GetReceiverDatum();
    const std::optional<real_t> depth = GetReceiverDepthBelow();
    const int dim = GetDimension();
    // A vertex or a channel is placed as a station is: its vertical
    // coordinate is its height above the datum, or depth_below overrides it.
    auto place = [&](Placed& p, const YAML::Node& location) {
        p.relative_to = datum;
        p.location = ThreeOf(location);
        StateHeight(p, p.location[dim - 1]);
        if (depth) {
            TakeDepthBelow(*depth, p.height_above_boundary, p.has_height_above_boundary);
        }
    };
    for (const auto& node : das) {
        ReceiverConfig::DasFibreDef f;
        f.name = node["name"].as<std::string>();
        Read(node, "channel_spacing", f.channel_spacing);
        Read(node, "first_channel_at", f.first_channel_at);
        Read(node, "n_channels", f.n_channels);
        Read(node, "gauge_length", f.gauge_length);
        Read(node, "gauge_anchor", f.gauge_anchor);
        Read(node, "pulse_length", f.pulse_length);
        Read(node, "spatial_average", f.spatial_average);
        Read(node, "average_spacing", f.average_spacing);
        Read(node, "quantity", f.quantity);
        Read(node, "file", f.file);
        for (const auto& [key, points] : {std::pair{"path", &f.path},
                                          std::pair{"channels", &f.channels}}) {
            const YAML::Node list = At(node, key);
            for (size_t i = 0; list.IsDefined() && i < list.size(); i++) {
                Placed v;
                place(v, list[i]);
                points->push_back(v);
            }
        }
        out.push_back(std::move(f));
    }
    return out;
}

VerticalReference YamlConfig::GetReceiverDatum() const {
    const VerticalReference stated = ReadVerticalReference(
        At(At(root_, "receivers"), "relative_to"), VerticalReference{},
        GetOceanLoadConfig().enabled);
    // A depth with no boundary named is, on a globe, a depth below the mesh's
    // surface, as a geographic station's own `depth` is. A box has no such
    // default, and the schema refuses the key there without `relative_to`.
    if (stated.IsProjected() || !GetReceiverDepthBelow() || !GeoTransformOrNull()) {
        return stated;
    }
    return VerticalReference{VerticalDatum::Surface, "surface"};
}

std::optional<real_t> YamlConfig::GetReceiverDepthBelow() const {
    const YAML::Node depth = At(At(root_, "receivers"), "depth_below");
    if (!depth.IsDefined()) { return std::nullopt; }
    return depth.as<real_t>();
}

int YamlConfig::GetReceiverBufferSteps() const {
    if (receiver_buffer_steps_ < 0) {
        receiver_buffer_steps_ = Get<int>("receivers.output.buffer_steps");
    }
    return receiver_buffer_steps_;
}

// =============================================================================
// Inversion
// =============================================================================

real_t YamlConfig::GetEnergyFloorRel() const {
    // vanrossum divides each component by its own observed
    // energy, so a component that is round-off -- a horizontal component
    // level with a vertical source, a station in a node of the radiation --
    // weighs as much as the strongest and its gradient is noise blown up
    // (an elastic FD check read 0.60 for it without a floor).
    // It defaults to 1e-4 (an amplitude ratio of 1e-2); `0` turns it off.
    // normalized_correlation keeps 0: it divides the components jointly.
    return Get<real_t>("inversion.energy_floor_rel",
                       GetMisfitType() == "vanrossum" ? "1.0e-4" : "0");
}

}  // namespace SEM
