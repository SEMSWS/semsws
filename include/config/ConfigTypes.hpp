// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigTypes.hpp
 * @brief Simple data structures for configuration values
 *
 * These structures hold values read from YAML configuration.
 * They are pure data containers with no logic - the actual object
 * creation is done by the respective classes (Material, Source, etc.)
 * via their FromConfig() methods.
 */

#ifndef SEM_CONFIG_TYPES_HPP
#define SEM_CONFIG_TYPES_HPP

#include "common/AnisotropicModuli.hpp"
#include "geo/Crust1Model.hpp"
#include "geo/GeoConstants.hpp"
#include <mfem.hpp>
#include <string>
#include <vector>
#include <array>
#include <map>
#include <utility>

namespace SEM {

using mfem::real_t;

/// `simulation.time_scheme` values, the first the default. The one list:
/// the config validates against it and timeinteg's factory builds from it.
inline const std::vector<std::string>& TimeSchemeNames() {
    static const std::vector<std::string> names = {"newmark"};
    return names;
}

/// `inversion.misfit_type` values, the first the default. The one list: the
/// config validates against it and CreateMisfit (srcrecv/Misfit.hpp) builds
/// from it.
inline const std::vector<std::string>& MisfitTypeNames() {
    static const std::vector<std::string> names = {
        "l2_waveform", "normalized_correlation", "cc_pair", "vanrossum", "envelope"};
    return names;
}

// =============================================================================
// Material Configuration
// =============================================================================

/**
 * @brief Material configuration from YAML
 *
 * Holds the raw values from YAML. File parsing and Lame parameter
 * conversion are done by Material::FromConfig().
 *
 * The material_type determines how the data is interpreted:
 * - "isotropic": vp, vs, rho (optionally Qkappa, Qmu)
 * - "acoustic": vp, rho only
 * - "anisotropic_elastic": Voigt moduli c11 c13 c15 c33 c35 c55 and rho (2D)
 *
 * The format determines where the data comes from:
 * - "constant": Values directly in YAML
 * - "grid": Values from structured grid ASCII file
 * - "by_attribute": Per-region values (from YAML or file)
 * - "by_attribute_mixed": Per-region values from external mix YAML
 * - "radial_1d": A spherically symmetric reference model, at every point
 * - "geographic_grid": The user's own model on latitude, longitude and depth
 * - "adios2": Pre-computed GLL data from .bp files
 */
/**
 * @brief Attenuation configuration from YAML
 *
 * Used by both isotropic (Qkappa + Qmu) and acoustic (Qkappa only) materials.
 */
struct AttenuationConfig {
    bool enabled = false;         ///< Whether attenuation is enabled
    real_t f0 = 1.0;              ///< Reference frequency (Hz) for Q fitting
    int n_units = 3;              ///< Number of SLS units (N_SLS)
    real_t qkappa = 0.0;          ///< Q factor for bulk modulus (0 = unset: from file)
    real_t qmu = 0.0;             ///< Q factor for shear modulus (0 = unset: from file, acoustic ignores)
};

struct MaterialConfig {
    /// Material type: "isotropic_elastic", "isotropic_acoustic", "vti_elastic" (future), etc.
    /// Determines how parameters are interpreted
    std::string material_type = "isotropic_elastic";

    /// Format: "constant", "grid", "by_attribute", "by_attribute_mixed",
    /// "radial_1d", "geographic_grid", "adios2"
    /// Determines where parameters come from
    std::string format;

    // ===== format="constant" =====
    /// Generic parameter map for material properties (material_type specific)
    /// - isotropic_elastic: vp, vs, rho
    /// - isotropic_acoustic: vp, rho
    /// - anisotropic_elastic: the parameterization's parameters
    ///   (AnisotropicParameterNames), rho last
    std::map<std::string, real_t> params;

    // ===== Attenuation (optional, applies to all formats) =====
    AttenuationConfig attenuation;

    // ===== format="grid" and format="geographic_grid" =====
    /// Path to material file (contains all properties for material_type)
    /// File format interpretation depends on material_type
    ///
    /// One field for both formats, because it is one kind of thing: a table of
    /// values on a lattice, read from disk at load. What differs is which
    /// reader opens it and what its columns are called, and `format` already
    /// says that.
    ///
    /// The YAML keys differ: `file` for a grid, `model` for a geographic one.
    /// `geographic_grid` resolves it against the run YAML's own directory,
    /// which `grid` does
    /// not; see YamlConfig::GetGeographicModelFile.
    std::string material_file;

    // ===== format="by_attribute" =====
    /// File containing attribute-material mapping
    /// File is read by Material::FromConfig() based on material_type
    std::string by_attribute_file;

    // ===== format="by_attribute_mixed" =====
    /// Entries loaded from external YAML file (by_attribute_file)
    /// Each entry can be constant or grid (heterogeneous)
    std::vector<struct AttributeMaterialEntry> attribute_entries;

    // ===== format="radial_1d" =====
    /// Spherically symmetric reference model, evaluated at every quadrature
    /// point: "prem", "prem_one_crust".
    std::string radial_model = Geo::kDefaultRadialModel;
    /// Whether the mesh carries the stretch onto the reference spheroid. No
    /// default is safe -- it must match how the mesh was built, a mesh file
    /// does not record it, and being wrong puts points on the wrong side of a
    /// discontinuity by up to 14 km.
    bool radial_ellipticity = false;
    /// CRUST1.0 over the 1D model's mantle. An empty directory leaves the 1D
    /// model's own crust in place; set, it replaces everything above the Moho
    /// with CRUST1.0 and leaves the mantle below untouched.
    Geo::Crust1Settings radial_crust1;

    /// Which of the model's layers each element attribute is, by name, read
    /// from the mesh's plan. Empty when the mesh carries no such record, and
    /// then the layer is worked out from a radius instead. See
    /// geo/MeshProvenance.hpp.
    std::vector<std::string> layer_of_attribute;

    // ===== format="geographic_grid" =====
    /// The model file is `material_file` above; there is no field of its own.
    ///
    /// What is worth writing down is that `radial_model`, `radial_ellipticity`
    /// and `layer_of_attribute` are read for this format too, and that none of
    /// them is a fallback. There is no fallback: a point outside the grid is
    /// refused, laterally and below, which is the whole reason the format can
    /// be trusted. What the 1D model supplies is the frame the file is read in
    /// -- the surface radius `depth` is measured down from, the ellipticity
    /// spline the quadrature point is un-stretched with, and the layer table
    /// that says how deep the band being filled reaches, which is what turns
    /// "the model stops above this band" from a refusal at some quadrature
    /// point into one at load. Defaulting the model to `prem` is therefore
    /// safe in a way that defaulting a velocity would not be: being wrong
    /// about it moves the datum, and the load report prints the datum.

    // ===== format="adios2" =====
    /// ADIOS2 .bp file paths for pre-computed GLL data (FWI iterations)
    std::string adios2_vp_file;      ///< Path to Vp .bp file
    std::string adios2_vs_file;      ///< Path to Vs .bp file (elastic only)
    std::string adios2_rho_file;     ///< Path to rho .bp file
    /// Paths to the 1/Q .bp files (visco). These hold 1/Q, not Q -- see
    /// Q_PARAMETERISATION.md; the loader converts on read.
    std::string adios2_qinv_kappa_file;
    std::string adios2_qinv_mu_file;  ///< visco-elastic only
    /// anisotropic_elastic: parameter name (AnisotropicParameterNames) -> its
    /// .bp file, from the `<name>_file` keys; empty for an optional term left
    /// out. rho comes from adios2_rho_file.
    std::map<std::string, std::string> adios2_moduli_files;

    /// anisotropic_elastic: material.parameterization (voigt, thomsen,
    /// azimuthal) and material.azimuth_reference in degrees.
    std::string aniso_parameterization = kDefaultAnisotropicParameterization;
    real_t aniso_azimuth_reference = 0;
    /// anisotropic_elastic on a globe (the mesh has a geographic frame,
    /// YamlConfig::GeoTransformOrNull): every parameter is in the local frame
    /// of its point, x = east, y = north, z = up, whatever the format.
    bool aniso_local_frame = false;
};

/**
 * @brief Fluid-solid coupled material configuration (YAML `material.type: coupled`).
 *
 * Holds two nested MaterialConfigs (one per submesh) plus the parent-mesh
 * element attributes that identify each domain. The interface boundary
 * attribute is NOT stored here: FluidSolidInterface::Setup detects it at
 * run time via set-difference on ParSubMesh bdr_attributes.
 *
 * A domain is a list rather than a single attribute because a mesh whose bands
 * each carry their own attribute -- which is what lets element boundaries sit on
 * material interfaces -- would otherwise be unusable in a coupled run. The list
 * need not be contiguous, and the elements it names need not be connected: an
 * ocean layer and a deeper fluid layer are one fluid domain in two pieces, and
 * ParSubMesh exposes their newly cut faces under a single boundary attribute
 * either way.
 *
 * `attribute: N` and `attributes: [N, ...]` both parse; the scalar form yields a
 * one-element list, so existing configs are unchanged.
 */
struct CoupledMaterialConfig {
    std::vector<int> fluid_attributes{1};  ///< parent-mesh element attrs, fluid domain
    std::vector<int> solid_attributes{2};  ///< parent-mesh element attrs, solid domain
    MaterialConfig fluid;          ///< nested config; must resolve to an acoustic material
    MaterialConfig solid;          ///< nested config; must resolve to an elastic material
};

/**
 * @brief Entry for mixed attribute material configuration
 *
 * Each entry defines material properties for one mesh attribute.
 * mode="constant": properties specified directly in params map
 * mode="grid": properties loaded from ascii grid file
 *
 * The params map is material_type agnostic:
 * - isotropic_elastic: vp, vs, rho, qkappa, qmu
 * - isotropic_acoustic: vp, rho, qkappa
 * - vti_elastic: vp0, vs0, rho, epsilon, delta, gamma (future)
 */
struct AttributeMaterialEntry {
    int attribute = 0;           ///< Mesh element attribute number
    /// "constant" | "grid" | "radial_1d" | "crust1" | "geographic_grid" |
    /// "adios2".
    ///
    /// Every mode but `constant` names its data in one key, `model`: a
    /// built-in model name, a grid file, a CRUST1.0 directory, a directory of
    /// .bp files. `constant` has no data to name -- its values are written
    /// where the model would be.
    ///
    /// `model` is the only key `geographic_grid` takes. What the columns are,
    /// what units they are in and which latitude convention they are drawn on
    /// are properties of the file and are declared in it, so a config that
    /// names one file from two bands cannot then describe it two ways. That
    /// this map is not key-checked at all makes the rule load-bearing rather
    /// than tidy: a mode with one key has one key to mistype, and mistyping it
    /// leaves the path empty, which is refused by name.
    std::string mode;

    // mode="constant" parameters (generic key-value)
    std::map<std::string, real_t> params;

    // mode="radial_1d" parameters, read by the other two Earth modes as well.
    // `crust1` needs the 1D model because CRUST1.0 stops at the Moho; a
    // `geographic_grid` band needs it for no value at all, only for the frame
    // -- the surface radius its depths are measured from, the spheroid its
    // points are un-stretched onto, and the layer table that says how deep the
    // band reaches. Neither mode assigns `radial_model`, so both run on the
    // default, and `radial_ellipticity` is overwritten from the mesh's own
    // record for every entry by ApplyMeshRecord.
    std::string radial_model = Geo::kDefaultRadialModel;
    bool radial_ellipticity = false;

    // mode="grid" and mode="geographic_grid" parameters
    /// Path to the table the mode names, resolved against the mixed YAML's
    /// directory. One field for two modes for the same reason
    /// MaterialConfig::material_file serves two formats: it is one kind of
    /// thing, and `mode` already says which reader opens it. The YAML keys
    /// stay as each mode spells them, `file` for a grid and `model` for a
    /// geographic one.
    std::string grid_file;

    // mode="crust1" parameters
    /// Its directory is set on the attributes that are crust, which is how
    /// the run learns which bands those are rather than inferring "everything
    /// above the Moho"; the rest keep their defaults.
    Geo::Crust1Settings crust1;

    /// mode="adios2": every `<name>_file` of the entry by `<name>`, resolved
    /// -- what an anisotropic band reads its parameters from.
    std::map<std::string, std::string> adios2_files;

    // mode="adios2" parameters (paths to .bp files)
    /// Per-field ADIOS2 .bp file paths (resolved against the mixed YAML's dir)
    std::string adios2_vp_file;
    std::string adios2_vs_file;       ///< Optional (acoustic ignores)
    std::string adios2_rho_file;
    std::string adios2_qinv_kappa_file;  ///< Optional (visco), holds 1/Q
    std::string adios2_qinv_mu_file;     ///< Optional (visco-elastic only), 1/Q
};

// =============================================================================
// Source Configuration (Namespace-based design)
// =============================================================================

/**
 * @brief Source configuration namespace
 *
 * Contains pure data structures for source definition.
 * Object creation is done by PointSourceCollection::FromConfig().
 */
/**
 * @brief What the vertical coordinate of a station is measured from.
 *
 * The default: the coordinate is the coordinate.
 * The other two are the mesh's own surfaces, and they differ only where there
 * is water -- `Ground` is the top of the solid, which is the seabed under an
 * ocean and the land surface everywhere else, and `Surface` is the top of the
 * mesh, which is the sea surface where there is one.
 *
 * `Named` carries a boundary the config named instead: a set the mesh carries,
 * one of the six side words, or an attribute number. That is for a mesh from
 * gmsh or Cubit, which name nothing and where neither abstract word can be
 * worked out.
 *
 * `Seafloor` is the bottom of the sea, wherever the run keeps its water: the
 * fluid-solid interface of a mesh with an ocean in it, or the free surface of
 * one that carries the ocean as `boundary.ocean_load`. A mesh with neither has
 * no seafloor, and saying so beats resolving the word to the ground.
 *
 * Only where the origin sits changes; the direction does not. A coordinate
 * that counted upward still counts upward, from the surface instead of from
 * zero.
 */
enum class VerticalDatum { Model, Ground, Surface, Seafloor, Named };

/// `relative_to` as written, and what it resolved to. The text is kept because
/// `Named` needs it and because a message that quotes the config is worth more
/// than one that quotes an enum.
struct VerticalReference {
    VerticalDatum datum = VerticalDatum::Model;
    std::string text;
    /// `Seafloor` only: the ocean is `boundary.ocean_load`, a weight on the
    /// free surface, so the free surface is the seafloor. The mesh cannot say
    /// this; the config does, and it is read with the word.
    bool sea_is_a_load = false;

    bool IsProjected() const { return datum != VerticalDatum::Model; }
};

/**
 * @brief Where a source or a receiver is.
 *
 * The height is what the entry was asked to sit above `relative_to`, when it
 * named a boundary: a config's vertical coordinate, a geographic depth, or a
 * bundle's `@height_above_boundary`. Carried rather than read back out of the
 * position: a radial ray has no height in its position at all, and a placed
 * position no longer holds the offset it was placed with.
 */
struct Placed {
    std::vector<real_t> location;   ///< [x, y] or [x, y, z]
    real_t height_above_boundary = 0.0;
    bool   has_height_above_boundary = false;
    VerticalReference relative_to;  ///< what the vertical coordinate is measured from
};

namespace SourceConfig {

/// Common wavelet/STF parameters
struct WaveletConfig {
    std::string type = "ricker";   ///< "ricker", "gaussian", "external"
    real_t frequency = 0.0;        ///< Dominant frequency [Hz]
    real_t amplitude = 1.0;        ///< Amplitude scaling
    real_t delay = 0.0;            ///< Time delay [s]
    std::string external_file;     ///< Path to external STF file
    std::vector<real_t> stf_samples; ///< Pre-loaded samples (HDF5 bundle); non-empty overrides `type`
    /// The samples are held on rank 0 only, where the bundle was read, and
    /// reach the source's owner once it is located (SourceFactory); empty on
    /// every other rank.
    bool stf_on_root = false;
    real_t stf_dt = 0.0;           ///< Sampling interval [s] of stf_samples (HDF5 bundle dt); 0 = unknown
    real_t stf_t0 = 0.0;           ///< Time [s] of stf_samples[0] (HDF5 bundle @t0)
};

/// What every kind of source has.
struct PointSource : Placed {
    int id = 0;                     ///< Source identifier from config
    WaveletConfig wavelet;
};

/// Force source (elastic media)
struct ForceSource : PointSource {
    std::vector<real_t> direction;  ///< Force direction [dim]
};

/// Pressure source (acoustic media)
struct PressureSource : PointSource {
};

/// 2D moment tensor source (3 independent components)
struct MomentTensorSource2D : PointSource {
    real_t Mxx = 0.0;
    real_t Myy = 0.0;
    real_t Mxy = 0.0;
};

/// 3D moment tensor source (6 independent components)
struct MomentTensorSource3D : PointSource {
    real_t Mxx = 0.0;  //MΘΘ (harvard CMT)　//Mpp
    real_t Myy = 0.0;  //MΦΦ                //Mtt
    real_t Mzz = 0.0;  //Mrr                //Mrr
    real_t Mxy = 0.0;  //-MΘΦ               //-Mtp
    real_t Mxz = 0.0;  //MΘr                //Mrp
    real_t Myz = 0.0;  //-MΦr               //-Mrt
};

/// 2D simulation source configuration
struct Config2D {
    std::vector<ForceSource> forces;
    std::vector<PressureSource> pressures;
    std::vector<MomentTensorSource2D> moment_tensors;
};

/// 3D simulation source configuration
struct Config3D {
    std::vector<ForceSource> forces;
    std::vector<PressureSource> pressures;
    std::vector<MomentTensorSource3D> moment_tensors;
};

/// The kinds of point source, and what depends on the kind alone. Adding a
/// kind is a struct above, a container in Config2D/3D, a row here and a line
/// in ForEachInOrder; its name, the attributes it carries, which side of a
/// coupled run takes it and the order it is registered in are then the same
/// for the loader, the HDF5 reader and writer and the source factory.
enum class Kind { Force, Pressure, MomentTensor };

struct KindInfo {
    Kind kind;
    /// The YAML `type` and the HDF5 `@type`.
    const char* name;
    /// Carries a `direction`.
    bool has_direction;
    /// Carries a `moment_tensor`.
    bool has_moment_tensor;
    /// Injected on the fluid side of a coupled run; its wavelet is a pressure,
    /// phi-integrated where the acoustic formulation asks for it.
    bool fluid;
};

inline const KindInfo* KindTable(int& n) {
    static const KindInfo kTable[] = {
        {Kind::Force,        "force",                           true,  false, false},
        {Kind::Pressure,     "pressure",                        false, false, true},
        {Kind::MomentTensor, "moment_tensor",                   false, true,  false},
    };
    n = static_cast<int>(sizeof(kTable) / sizeof(kTable[0]));
    return kTable;
}

inline const KindInfo& InfoOf(Kind kind) {
    int n = 0;
    const KindInfo* t = KindTable(n);
    for (int i = 0; i < n; ++i) {
        if (t[i].kind == kind) { return t[i]; }
    }
    MFEM_ABORT("Unknown source kind " << static_cast<int>(kind));
}

/// The row named @a name, or null.
inline const KindInfo* FindKind(const std::string& name) {
    int n = 0;
    const KindInfo* t = KindTable(n);
    for (int i = 0; i < n; ++i) {
        if (name == t[i].name) { return &t[i]; }
    }
    return nullptr;
}

/// "'force', 'pressure', 'moment_tensor'": the names, for a message.
inline std::string KindNames() {
    int n = 0;
    const KindInfo* t = KindTable(n);
    std::string s;
    for (int i = 0; i < n; ++i) {
        s += (i ? ", '" : "'") + std::string(t[i].name) + "'";
    }
    return s;
}

inline Kind KindOf(const ForceSource&) { return Kind::Force; }
inline Kind KindOf(const PressureSource&) { return Kind::Pressure; }
inline Kind KindOf(const MomentTensorSource2D&) { return Kind::MomentTensor; }
inline Kind KindOf(const MomentTensorSource3D&) { return Kind::MomentTensor; }

inline void Append(Config2D& c, const ForceSource& s) { c.forces.push_back(s); }
inline void Append(Config2D& c, const PressureSource& s) { c.pressures.push_back(s); }
inline void Append(Config2D& c, const MomentTensorSource2D& s) { c.moment_tensors.push_back(s); }
inline void Append(Config3D& c, const ForceSource& s) { c.forces.push_back(s); }
inline void Append(Config3D& c, const PressureSource& s) { c.pressures.push_back(s); }
inline void Append(Config3D& c, const MomentTensorSource3D& s) { c.moment_tensors.push_back(s); }

/**
 * @brief Walk a source config in the one order sources are registered in.
 *
 * Every walk has to agree and only this one states the order. The source
 * factory sets each STF by advancing an index through the collection, the HDF5
 * writer's entries are paired with the collection by index to write where each
 * source ended up, and a coupled run splits by side keeping each side's order.
 *
 * Anything that walks these containers goes through here, so every walker
 * sees the same order.
 */
template <typename ConfigT, typename OnForce, typename OnPressure, typename OnMoment>
void ForEachInOrder(const ConfigT& config, OnForce on_force,
                    OnPressure on_pressure, OnMoment on_moment) {
    for (const auto& src : config.forces)         { on_force(src); }
    for (const auto& src : config.pressures)      { on_pressure(src); }
    for (const auto& src : config.moment_tensors) { on_moment(src); }
}

/// The same walk with one visitor for every kind.
template <typename ConfigT, typename Visit>
void ForEachInOrder(const ConfigT& config, Visit visit) {
    ForEachInOrder(config, visit, visit, visit);
}

/// The sources of @a config that go to the fluid side of a coupled run and
/// those that go to the solid side, each in registration order.
template <typename ConfigT>
std::pair<ConfigT, ConfigT> SplitByDomain(const ConfigT& config) {
    ConfigT fluid, solid;
    ForEachInOrder(config, [&](const auto& src) {
        Append(InfoOf(KindOf(src)).fluid ? fluid : solid, src);
    });
    return {fluid, solid};
}

}  // namespace SourceConfig

// =============================================================================
// Receiver Configuration (Namespace-based design)
// =============================================================================

/**
 * @brief Receiver configuration namespace
 *
 * Contains pure data structures for receiver definition.
 * Object creation is done by ReceiverArray::FromConfig().
 * A `receivers.line` is expanded into receivers in YamlConfig::ParseReceivers().
 */
namespace ReceiverConfig {

/// Single receiver definition (types as string list for ConfigTypes independence)
struct SingleReceiver : Placed {
    std::string name;
    std::vector<std::string> types;     ///< ["velocity", "displacement", ...] multiple types
    real_t weight = 1.0;
};

/// One DAS fibre (`receivers.das[]`), in one of three forms: a path cut into
/// channels channel_spacing apart along it; its channels' positions, in fibre
/// order, which the fibre runs through; or the channels a run wrote to a file.
/// Path vertices and channel positions are placed as stations are.
struct DasFibreDef {
    std::string name;
    std::vector<Placed> path;          ///< its vertices
    real_t channel_spacing = 0.0;
    real_t first_channel_at = 0.0;     ///< a path's channel 1, along the placed fibre
    int n_channels = -1;               ///< a path's; -1: as many as fit
    std::vector<Placed> channels;      ///< its channels' positions
    std::string file;
    real_t gauge_length = 0.0;
    std::string gauge_anchor = "center";
    real_t pulse_length = 0.0;         ///< the interrogator's pulse, a box along the fibre
    int spatial_average = 1;           ///< channels in its moving average
    real_t average_spacing = 0.0;      ///< between them; a path's channel_spacing if 0
    std::string quantity = "strain_rate"; ///< strain_rate or strain
};

/// Configuration (a `line` already expanded to receivers by YamlConfig)
struct Config {
    std::vector<SingleReceiver> receivers;  ///< All receivers (a `line` expanded)
    std::string output_format = "hdf5";     ///< "hdf5", "ascii", or "su"
};

}  // namespace ReceiverConfig

// =============================================================================
// Visualization Output Configuration
// =============================================================================

/**
 * @brief GMT cross-section positions for 3D simulations
 *
 * Each vector contains positions where orthogonal slices are taken.
 * Slice extents are automatically determined from mesh bounding box.
 * Points outside the mesh are written as NaN.
 */
struct GMTCrossSections {
    std::vector<real_t> yz;   ///< yz-plane slice positions (x coordinates)
    std::vector<real_t> xz;   ///< xz-plane slice positions (y coordinates)
    std::vector<real_t> xy;   ///< xy-plane slice positions (z coordinates)

    bool Empty() const { return yz.empty() && xz.empty() && xy.empty(); }
};

/// The visualisation formats, and what depends on the format alone. Adding one
/// is an enumerator and a row; the config's format lists, the wavefield writer
/// factory, the scalar-field writer (material output and sem_viz) and sem_viz's
/// `all` read this table.
enum class OutputFormat { GLVis, ParaView, GMT, Surface, GreatCircle };

struct OutputFormatInfo {
    OutputFormat format;
    /// The `type` of a `formats:` entry, and sem_viz's --format word.
    const char* name;
    /// Writes scalar fields as well as wavefields: material output and sem_viz.
    bool fields;
};

inline const OutputFormatInfo* OutputFormatTable(int& n) {
    static const OutputFormatInfo kTable[] = {
        {OutputFormat::GLVis,       "glvis",        true},
        {OutputFormat::ParaView,    "paraview",     true},
        {OutputFormat::GMT,         "gmt",          true},
        // Whole-Earth samples, wavefields only; they need a geographic mesh.
        {OutputFormat::Surface,     "surface",      false},
        {OutputFormat::GreatCircle, "great_circle", false},
    };
    n = static_cast<int>(sizeof(kTable) / sizeof(kTable[0]));
    return kTable;
}

/// The row named @a name, or null.
inline const OutputFormatInfo* FindOutputFormat(const std::string& name) {
    int n = 0;
    const OutputFormatInfo* t = OutputFormatTable(n);
    for (int i = 0; i < n; ++i) {
        if (name == t[i].name) { return &t[i]; }
    }
    return nullptr;
}

/// The format names in table order: every one, or with @a fields_only those
/// that write scalar fields.
inline std::vector<std::string> OutputFormatNames(bool fields_only) {
    int n = 0;
    const OutputFormatInfo* t = OutputFormatTable(n);
    std::vector<std::string> names;
    for (int i = 0; i < n; ++i) {
        if (!fields_only || t[i].fields) { names.push_back(t[i].name); }
    }
    return names;
}

/**
 * @brief Configuration for a single output format
 *
 * Used in wavefield and material output format lists.
 * Only fields relevant to the specified type are used.
 */
struct OutputFormatConfig {
    std::string type;                ///< a name of OutputFormatTable

    // ParaView options (type="paraview" only)
    int refinement = 1;              ///< Element subdivision level (default: 1)
    std::string data_format = "binary32"; ///< "ascii", "binary"(64bit), "binary32"(32bit)
    int compression = -1;            ///< zlib compression level (-1=default, 0-9)

    // GMT options (type="gmt" only)
    std::array<int,2> resolution = {100, 100}; ///< Interpolation grid size [nx, ny]
    std::vector<int> components = {-1}; ///< Vector components (-1=mag, 0=x, 1=y, 2=z)
    GMTCrossSections cross_sections; ///< 3D cross-section positions

    // Whole-Earth samples (type="surface" / "great_circle"; need a geographic mesh)
    std::string name;                ///< output subdirectory (default: the type)
    double spacing = 1.0;            ///< surface: lat/lon grid step [deg]
    double depth = 0.0;              ///< surface: first depth tried [m]
    double latitude = 0.0;           ///< great_circle: a point on the circle [deg]
    double longitude = 0.0;          ///< great_circle
    double azimuth = 0.0;            ///< great_circle: direction it leaves that point [deg]
    int n_angle = 720;               ///< great_circle: samples around the circle
    int n_radius = 300;              ///< great_circle: samples centre to surface
    bool has_latitude = false;       ///< great_circle: latitude/longitude were given
};

/**
 * @brief Wavefield snapshot output configuration
 *
 * Supports multiple output formats simultaneously.
 * Fields use ReceiverType naming: DISP, VEL, ACC, PS.
 */
struct WavefieldOutputConfig {
    bool enabled = false;
    int interval = 100;
    std::vector<std::string> fields = {"DISP"};  ///< DISP, VEL, ACC, PS
    std::vector<OutputFormatConfig> formats;
};

/**
 * @brief Material field output configuration
 *
 * Written once at simulation startup. Fields: vp, vs, rho.
 */
struct MaterialOutputConfig {
    bool enabled = false;
    /// vp, vs, rho, qkappa, qmu, or an anisotropic medium's moduli; left out,
    /// vp, or for an anisotropic medium all its moduli and rho.
    std::vector<std::string> fields = {"vp"};
    std::vector<OutputFormatConfig> formats;
};

/**
 * @brief The geometry of a cubed-sphere mesh (`mesh.type: cubed_sphere`).
 *
 * The mesher is a separate program and will stay one -- a whole-Earth mesh
 * costs minutes and hundreds of megabytes, is reused across every shot and
 * every FWI iteration, and is pre-partitioned before large runs, none of which
 * belongs inside a job that has already been allocated. What it stops being is
 * a separate *parameter surface*: sphere_mesh reads this section and the solver
 * reads the same file, so the values that both of them need are written once.
 *
 * Which is why the fields that already live elsewhere are not repeated here:
 *
 *     the SEM order          simulation.order
 *     the 1D model           mesh.model
 *     ellipticity            mesh.ellipticity
 *     the frequency and ppw  mesh.max_freq, mesh.ppw
 *     CRUST1.0               material.crust1.directory
 *
 * Ellipticity matters most: a mesh built on the sphere and a run that thinks
 * it is a spheroid put every station up to 14 km from where it belongs.
 *
 * Only the geometry is left, and only the geometry is here. Angles are in
 * degrees, as they are everywhere a user writes a latitude; lengths are in
 * metres, as they are everywhere else in a semsws config.
 */
struct CubedSphereConfig {
    /// "ball" -- six faces and the central block -- or "chunk", one face
    /// rotated onto a centre.
    std::string domain = "chunk";

    /// Degree the element shape is written in, which is not the SEM order.
    /// Two is enough for a sphere; relief is the case that pays for more.
    int geometry_order = 2;

    // ===== chunk placement; ignored for a ball =====
    double width_along_deg = 20.0;   ///< angular width along the azimuth axis
    double width_across_deg = 20.0;  ///< and across it
    double center_lat_deg = 0.0;
    double center_lon_deg = 0.0;
    /// Rotation about the centre. This is the axis `width_along` and
    /// `n_along` refer to, so pointing it down a trench renames nothing.
    double azimuth_deg = 0.0;
    double depth = 500000.0;         ///< [m]

    /// Cover a geographic box instead of naming a centre: four entries,
    /// lat_min lat_max lon_min lon_max. A chunk is bounded by great circles
    /// and a box by parallels, so a box can only be covered, never matched.
    std::vector<double> box_deg;
    double box_margin_deg = 0.0;

    /// Ball only: radius [m] the central block's corners sit on. Zero picks
    /// half the inner core boundary.
    double cube_radius = 0.0;

    // ===== element counts =====
    /// Lateral elements along one edge at the free surface, and across. Zero
    /// lets the doubling solver choose from the model. Giving one lets the
    /// other follow from the width ratio, so the elements come out square.
    int n_along = 0;
    int n_across = 0;
    /// Plan for a model this fraction slower than the one given.
    double doubling_margin = 1.0;
    /// Radii [m] at which the lateral resolution doubles going outward.
    /// Overrides the solver.
    std::vector<double> doubling_radii;

    // ===== relief =====
    /// A netCDF-classic elevation grid (ETOPO1, GEBCO). Empty leaves the
    /// surface a sphere.
    std::string topography;

    /**
     * @brief Put the Moho on a real surface rather than on a sphere.
     *
     * `crust1` means the crustal model named in `material.crust1.directory`.
     * Empty leaves the Moho where the 1D model has it.
     *
     * It is a declaration and not a path, because the path is already written
     * in the material section and writing it twice is the thing this config
     * exists to stop. And it is a declaration rather than a side effect of
     * naming a crust at all: a crustal model changes what the elements are
     * sized against whether or not the interface moves, and those are
     * different questions -- one is resolution, the other is where a band
     * boundary lies.
     *
     * The Moho is the only interface that can be a surface. CRUST1.0 has eight
     * boundaries but ice exists only at the poles, sediment vanishes at the
     * ridges and water at the coast, and a conforming mesh carries the same
     * number of radial bands everywhere: a boundary that is nowhere in places
     * cannot be an element boundary anywhere.
     */
    std::string moho;
    /// Spread the surface relief over this depth [m]. The radial strain is
    /// relief over this, so widening it is the only free way to make a
    /// deformation fit.
    double taper_depth = 220000.0;
    /// Geometry nodes the shortest surviving relief feature must span. The
    /// nodes carry the surface, so this is the whole of what the filter needs
    /// to know. What "removed" means is not a second setting, and neither is
    /// any element count -- see mesh/GmtGrid.hpp.
    double topography_nodes = 5.0;
};

/**
 * @brief Running DFT of the strain field (top-level `dft:` block)
 *
 * Present = enabled. Forward runs of a 2D isotropic elastic medium only; see
 * fwi/StrainDFT2D.hpp. `frequencies` is a list in Hz or `{min, max, step}`.
 * `file` is relative to simulation.directory unless absolute.
 */
struct StrainDftConfig {
    bool enabled = false;
    std::vector<double> frequencies;
    int stride = 1;
    std::string file = "strain_dft.h5";
    /// Also transform the displacement at every GLL point (the density
    /// kernel's factor); written as `disp_re` / `disp_im`.
    bool displacement = false;
    /// Also transform the shot run's 1/Q-weighted memory sums (a 1/Q
    /// target's Jacobian); written as `qmem_re` / `qmem_im`. Attenuating
    /// isotropic elastic media only.
    bool q_memory = false;
};

}  // namespace SEM

#endif  // SEM_CONFIG_TYPES_HPP
