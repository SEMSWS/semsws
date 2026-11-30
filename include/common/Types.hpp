// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Types.hpp
 * @brief Common type definitions for SEMSWS
 *
 * Consolidated enum types and their conversion functions.
 * Previously scattered across Config.hpp, OperatorFactory.hpp, Receiver.hpp, Material.hpp.
 */

#ifndef SEM_COMMON_TYPES_HPP
#define SEM_COMMON_TYPES_HPP

#include <string>
#include <vector>
#include <mfem.hpp>

namespace SEM {

// =============================================================================
// Simulation Mode: `simulation.mode`, parsed once when the config is validated
// (YamlConfig::Mode). The text stays available for messages
// (YamlConfig::GetSimulationMode); decisions are taken on this.
// =============================================================================
enum class SimulationMode {
    Forward,             ///< forward (the default)
    Inversion,           ///< inversion: misfit, adjoint, kernels
    MisfitOnly,          ///< misfit_only: forward and misfit
    Born,                ///< born: the background and its Born traces
    GnHvp,               ///< gn_hvp: Gauss-Newton Hessian-vector product
    LinearizedResidual,  ///< linearized_residual: H_d of given traces, no solve
};

/// simulation.mode's words, in SimulationMode's order.
inline const std::vector<std::string>& SimulationModeNames() {
    static const std::vector<std::string> names = {
        "forward", "inversion", "misfit_only", "born", "gn_hvp", "linearized_residual"};
    return names;
}

// =============================================================================
// Domain Type (moved from Receiver.hpp)
// =============================================================================
enum class DomainType {
    Solid = 0,
    Fluid = 1
};

// =============================================================================
// Material Type (moved from Material.hpp)
// Integer values are fixed for backward compatibility (HDF5 files, etc.)
// =============================================================================
enum class MaterialType {
    IsotropicElastic = 1,
    IsotropicAcoustic = 2,
    AnisotropicElastic = 4,
    // Visco_IsotropicElastic = 5,
    // Visco_IsotropicAcoustic = 6
    Coupled = 22          // meta-type: fluid-solid coupled, see CoupledMaterialConfig
};

/// Get DomainType from MaterialType
/// Solid: IsotropicElastic, AnisotropicElastic (elastic materials)
/// Fluid: IsotropicAcoustic
/// Coupled is a meta-type that holds a fluid and a solid sub-material; callers
/// must query the nested sub-material's type instead of asking for a single
/// DomainType. Calling this with Coupled is a programming error.
inline DomainType GetDomainFromMaterial(MaterialType mat_type) {
    switch (mat_type) {
        case MaterialType::IsotropicElastic:
        case MaterialType::AnisotropicElastic:
            return DomainType::Solid;
        case MaterialType::IsotropicAcoustic:
            return DomainType::Fluid;
        case MaterialType::Coupled:
            MFEM_ABORT("GetDomainFromMaterial(Coupled) is invalid: Coupled holds "
                       "per-submesh materials. Dispatch on the nested fluid/solid "
                       "sub-material type instead.");
    }
    MFEM_ABORT("Unknown MaterialType enum value");
}

/// Everything that depends on the material type alone, one row per type.
/// Adding a type is an enumerator and a row; its name, and whether a Born run
/// takes it, are then the same for every caller.
struct MaterialTypeInfo {
    MaterialType type;
    /// `material.type`.
    const char* name;
    /// A gn_hvp run linearises it (BornSource): the config takes the type
    /// for simulation.mode: gn_hvp.
    bool born;
};

inline const MaterialTypeInfo* MaterialTypeTable(int& n) {
    static const MaterialTypeInfo kTable[] = {
        {MaterialType::IsotropicElastic,   "isotropic_elastic",   true},
        {MaterialType::IsotropicAcoustic,  "isotropic_acoustic",  true},
        {MaterialType::AnisotropicElastic, "anisotropic_elastic", true},
        {MaterialType::Coupled,            "coupled",             true},
    };
    n = static_cast<int>(sizeof(kTable) / sizeof(kTable[0]));
    return kTable;
}

/// The row named @a name, or null.
inline const MaterialTypeInfo* FindMaterialType(const std::string& name) {
    int n = 0;
    const MaterialTypeInfo* t = MaterialTypeTable(n);
    for (int i = 0; i < n; ++i) {
        if (name == t[i].name) { return &t[i]; }
    }
    return nullptr;
}

inline std::string MaterialTypeToString(MaterialType type) {
    int n = 0;
    const MaterialTypeInfo* t = MaterialTypeTable(n);
    for (int i = 0; i < n; ++i) {
        if (t[i].type == type) { return t[i].name; }
    }
    MFEM_ABORT("Unknown MaterialType enum value");
}

/// Why @a s is not a material type, or empty when it is. For a caller that
/// refuses in its own way -- validation fails with it -- with the same words
/// StringToMaterialType aborts with.
inline std::string MaterialTypeRefusal(const std::string& s) {
    return FindMaterialType(s) ? "" : "Unknown material type string: " + s;
}

inline MaterialType StringToMaterialType(const std::string& s) {
    const MaterialTypeInfo* info = FindMaterialType(s);
    if (!info) { MFEM_ABORT(MaterialTypeRefusal(s)); }
    return info->type;
}

// =============================================================================
// Receiver Type (moved from Receiver.hpp)
// Integer values are fixed for backward compatibility (HDF5 files, etc.)
// =============================================================================
enum class ReceiverType {
    Displacement = 1,  // DISP
    Velocity = 2,      // VEL
    Acceleration = 3,  // ACC
    Gradient = 4,      // GRAD (strain)
    DasStrain = 5,     // DAS_STRAIN (a fibre channel's axial strain)
    DasStrainRate = 6, // DAS_RATE (its time derivative)
    Pressure = 10      // PS (acoustic) - value fixed for backward compatibility
};

/// Which state vector a receiver type samples.
enum class ReceiverField {
    None = -1,         ///< nothing is sampled (the type is not recorded)
    U = 0,             ///< u
    Udot = 1,          ///< du/dt
    Udot2 = 2,         ///< d2u/dt2
};

/// How many components a receiver type has in a run of dimension d.
enum class ReceiverComponents {
    Scalar,            ///< 1
    Vector,            ///< d, along the axes (or Z, N, E)
    Tensor,            ///< d*d, the pairs of axes, row first
};

/// Everything that depends on the receiver type, one row per type. Adding a
/// type is an enumerator and a row; every name, file suffix, component count,
/// sampled field and time operator below and in srcrecv reads this table.
struct ReceiverTypeInfo {
    ReceiverType type;
    /// The one short form everywhere: YAML, the HDF5 channel, the SU file name.
    const char* name;
    /// The ASCII trace file's extension.
    const char* ascii_suffix;
    /// The state vector sampled, and with it the unit it is scaled by back to
    /// SI (field_unit / time_unit^n for Udot^n).
    ReceiverField field;
    /// The sample is `sign` times the interpolated field: pressure is -phi_tt.
    int sign;
    /// How many times the channel differentiates u in time, which is the time
    /// operator the adjoint source applies: 0 none, 1 -d/dt, 2 d2/dt2.
    int derivative;
    ReceiverComponents components;
    /// Measured in a fluid domain, rather than in a solid one.
    bool acoustic;
    /// The run records it, and the HDF5 output has a channel for it.
    bool recorded;
    /// A channel of a fibre (`receivers.das`), never a station type: it is a
    /// gauge along a fibre rather than a point. Observed data and the misfits
    /// read it with its gauge, which the bundle carries.
    bool fibre;
};

inline const ReceiverTypeInfo* ReceiverTypeTable(int& n) {
    using F = ReceiverField;
    using C = ReceiverComponents;
    static const ReceiverTypeInfo kTable[] = {
        {ReceiverType::Displacement,  "DISP",       "d",    F::U,     1, 0, C::Vector, false, true,  false},
        {ReceiverType::Velocity,      "VEL",        "v",    F::Udot,  1, 1, C::Vector, false, true,  false},
        {ReceiverType::Acceleration,  "ACC",        "a",    F::Udot2, 1, 2, C::Vector, false, true,  false},
        // Declared, never computed: nothing samples a gradient, so it is not
        // recorded, and the observed schema has no channel for it.
        {ReceiverType::Gradient,      "GRAD",       "g",    F::None,  1, 0, C::Tensor, false, false, false},
        // A fibre channel samples the displacement (or the velocity) at the
        // ends of the straight pieces of its gauge: srcrecv/DasFibre.hpp.
        {ReceiverType::DasStrain,     "DAS_STRAIN", "dase", F::U,     1, 0, C::Scalar, false, true,  true},
        {ReceiverType::DasStrainRate, "DAS_RATE",   "dasr", F::Udot,  1, 1, C::Scalar, false, true,  true},
        {ReceiverType::Pressure,      "PS",         "p",    F::Udot2, -1, 2, C::Scalar, true, true,  false},
    };
    n = static_cast<int>(sizeof(kTable) / sizeof(kTable[0]));
    return kTable;
}

/// The row of @a type.
inline const ReceiverTypeInfo& ReceiverTypeInfoOf(ReceiverType type) {
    int n = 0;
    const ReceiverTypeInfo* t = ReceiverTypeTable(n);
    for (int i = 0; i < n; ++i) {
        if (t[i].type == type) { return t[i]; }
    }
    MFEM_ABORT("Unknown ReceiverType enum value " << static_cast<int>(type));
}

/// The row named @a name, or null.
inline const ReceiverTypeInfo* FindReceiverType(const std::string& name) {
    int n = 0;
    const ReceiverTypeInfo* t = ReceiverTypeTable(n);
    for (int i = 0; i < n; ++i) {
        if (name == t[i].name) { return &t[i]; }
    }
    return nullptr;
}

/// The channels a run records, in table order, of one domain (acoustic or
/// not): what observed data and the misfits read, a station's channels and a
/// fibre's alike.
inline std::vector<ReceiverType> RecordedReceiverTypes(bool acoustic) {
    int n = 0;
    const ReceiverTypeInfo* t = ReceiverTypeTable(n);
    std::vector<ReceiverType> out;
    for (int i = 0; i < n; ++i) {
        if (t[i].recorded && t[i].acoustic == acoustic) { out.push_back(t[i].type); }
    }
    return out;
}

/// A channel of a fibre (receivers.das) rather than of a station.
inline bool IsFibreReceiverType(ReceiverType type) {
    return ReceiverTypeInfoOf(type).fibre;
}

/// Components of @a type in a run of dimension @a dim.
inline int ReceiverNumComponents(ReceiverType type, int dim) {
    switch (ReceiverTypeInfoOf(type).components) {
        case ReceiverComponents::Scalar: return 1;
        case ReceiverComponents::Vector: return dim;
        case ReceiverComponents::Tensor: return dim * dim;
    }
    return 1;
}

/// True for types measurable in an acoustic (fluid) domain.
inline bool IsAcousticReceiverType(ReceiverType type) {
    return ReceiverTypeInfoOf(type).acoustic;
}

inline std::string ReceiverTypeToString(ReceiverType type) {
    return ReceiverTypeInfoOf(type).name;
}

/// Dataset name used by the HDF5 schema for this receiver type: the same
/// short form as ReceiverTypeToString(), or empty for a type that is not
/// recorded (Gradient) -- writers must skip those.
inline std::string ReceiverTypeToObservedChannel(ReceiverType type) {
    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(type);
    return info.recorded ? info.name : "";
}

/// "DISP, VEL, ACC" + `last` + "PS": the recorded station types, for a
/// message; with @a fibres, the fibre channels too.
inline std::string RecordedReceiverTypeList(const char* last, bool fibres = false) {
    int n = 0;
    const ReceiverTypeInfo* t = ReceiverTypeTable(n);
    std::vector<const char*> names;
    for (int i = 0; i < n; ++i) {
        if (t[i].recorded && (fibres || !t[i].fibre)) { names.push_back(t[i].name); }
    }
    std::string s;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) { s += (i + 1 == names.size()) ? last : ", "; }
        s += names[i];
    }
    return s;
}

/// Why @a s is not a receiver type the solver records, or empty when it is.
/// For a caller that refuses in its own way -- the config layer throws --
/// with the same words StringToReceiverType aborts with.
inline std::string ReceiverTypeRefusal(const std::string& s) {
    const ReceiverTypeInfo* info = FindReceiverType(s);
    if (info && info->recorded && !info->fibre) { return ""; }
    // A fibre channel averages the strain along a gauge, which a station --
    // a point -- does not have.
    if (info && info->fibre) {
        return std::string("receiver type '") + s + "' is a fibre channel, not a "
               "station type: give the fibre under receivers.das (a path or "
               "channels, with a gauge_length) and its quantity there.";
    }
    // GRAD parses to an enumerator that nothing records, so it is refused,
    // as the cross-correlation reader refuses it.
    if (info) {
        return std::string("receiver type '") + s + "' is not recorded: the "
               "strain channel is declared but never computed, so a run asking "
               "for it writes zeros. Use " + RecordedReceiverTypeList(" or ") + ".";
    }
    return "Unknown receiver type string: " + s + " \n(Valid: " +
           RecordedReceiverTypeList(", ") + ")";
}

inline ReceiverType StringToReceiverType(const std::string& s) {
    const ReceiverTypeInfo* info = FindReceiverType(s);
    if (info && info->recorded && !info->fibre) { return info->type; }
    MFEM_ABORT(ReceiverTypeRefusal(s));
}

}  // namespace SEM

#endif  // SEM_COMMON_TYPES_HPP
