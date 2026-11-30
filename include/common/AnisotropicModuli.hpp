// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AnisotropicModuli.hpp
 * @brief The names of the anisotropic solid's Voigt moduli, for every layer
 *
 * Header-only so that the config layer, which does not link the materials,
 * validates the same keys the materials read.
 *
 *   2D  c11 c13 c15 c33 c35 c55         (1 = xx, 3 = yy vertical, 5 = xy)
 *   3D  c11 c12 c13 ... c56 c66         (1 = xx, 2 = yy, 3 = zz, 4 = yz,
 *                                        5 = xz, 6 = xy)
 *
 * each the upper triangle of the Voigt matrix row by row.
 */

#ifndef SEM_COMMON_ANISOTROPIC_MODULI_HPP
#define SEM_COMMON_ANISOTROPIC_MODULI_HPP

#include <string>
#include <utility>
#include <vector>

namespace SEM {

/// Number of independent Voigt moduli: 6 in 2D, 21 in 3D.
constexpr int AnisotropicModuliCount(int dim) { return dim == 2 ? 6 : 21; }

/// The moduli's names, in the order every list of them uses.
inline const std::vector<std::string>& AnisotropicModuliNames(int dim) {
    static const std::vector<std::string> two = {"c11", "c13", "c15", "c33", "c35", "c55"};
    static const std::vector<std::string> three = [] {
        std::vector<std::string> v;
        for (int i = 1; i <= 6; i++) {
            for (int j = i; j <= 6; j++) { v.push_back("c" + std::to_string(10 * i + j)); }
        }
        return v;
    }();
    return dim == 2 ? two : three;
}

/// The ways a user can give the anisotropic solid (material.parameterization):
///   voigt      the moduli above
///   thomsen    a transversely isotropic medium in Thomsen's parameters, its
///              symmetry axis tilted (2D: in the plane; 3D: tilted from the
///              vertical towards an azimuth)
///   azimuthal  Montagner & Nataf (1986)'s 13 terms about the vertical and
///              the 8 that couple the vertical to the horizontal: 21 in
///              all, the moduli rewritten (3D only; Parameterization.hpp)
enum class AnisoParam { Voigt, Thomsen, Azimuthal };

/// The one list of them: the enum, parsed once from its config name so that
/// code branches on it rather than compares strings, and the name.
inline const std::vector<std::pair<AnisoParam, std::string>>& AnisoParams() {
    static const std::vector<std::pair<AnisoParam, std::string>> table = {
        {AnisoParam::Voigt, "voigt"},
        {AnisoParam::Thomsen, "thomsen"},
        {AnisoParam::Azimuthal, "azimuthal"},
    };
    return table;
}

inline const std::string& AnisoParamName(AnisoParam param) {
    return AnisoParams()[static_cast<int>(param)].second;
}

/// Voigt for a name that is none; the config refuses one first.
inline AnisoParam ParseAnisoParam(const std::string& name) {
    for (const auto& p : AnisoParams()) {
        if (p.second == name) { return p.first; }
    }
    return AnisoParam::Voigt;
}

/// The parameterization an anisotropic material takes when it names none.
inline constexpr const char* kDefaultAnisotropicParameterization = "voigt";

/// The parameters of a parameterization, rho always last. Angles are in
/// degrees; azimuths are measured from +y (north) towards +x (east).
inline std::vector<std::string> AnisotropicParameterNames(AnisoParam param, int dim) {
    std::vector<std::string> v;
    if (param == AnisoParam::Thomsen) {
        v = dim == 2 ? std::vector<std::string>{"vp0", "vs0", "epsilon", "delta", "tilt"}
                     : std::vector<std::string>{"vp0", "vs0", "epsilon", "delta", "gamma",
                                                "tilt", "azimuth"};
    } else if (param == AnisoParam::Azimuthal) {
        v = {"a", "c", "f", "l", "n",
             "bc", "bs", "gc", "gs", "hc", "hs", "ec", "es",
             "p1c", "p1s", "p3c", "p3s", "t1c", "t1s", "v1c", "v1s"};
    } else {
        v = AnisotropicModuliNames(dim);
    }
    v.push_back("rho");
    return v;
}
inline std::vector<std::string> AnisotropicParameterNames(const std::string& param, int dim) {
    return AnisotropicParameterNames(ParseAnisoParam(param), dim);
}

/// How many parameters `param` takes in `dim`, rho included: the size of
/// AnisotropicParameterNames without building it, for the per-point paths.
inline int AnisotropicParameterCount(AnisoParam param, int dim) {
    if (param == AnisoParam::Thomsen) { return dim == 2 ? 6 : 8; }
    if (param == AnisoParam::Azimuthal) { return 22; }
    return AnisotropicModuliCount(dim) + 1;
}
inline int AnisotropicParameterCount(const std::string& param, int dim) {
    return AnisotropicParameterCount(ParseAnisoParam(param), dim);
}

/// Parameters that may be left out (taken as zero): the azimuthal terms of
/// Montagner & Nataf beyond the transversely isotropic A, C, F, L, N.
inline bool AnisotropicParameterOptional(AnisoParam param, const std::string& name) {
    if (param != AnisoParam::Azimuthal) { return false; }
    return !(name == "a" || name == "c" || name == "f" || name == "l" || name == "n"
             || name == "rho");
}
inline bool AnisotropicParameterOptional(const std::string& param, const std::string& name) {
    return AnisotropicParameterOptional(ParseAnisoParam(param), name);
}

}  // namespace SEM

#endif  // SEM_COMMON_ANISOTROPIC_MODULI_HPP
