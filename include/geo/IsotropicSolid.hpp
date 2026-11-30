// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicSolid.hpp
 * @brief Whether a vp and a vs make an isotropic solid, for every reader of them
 */

#ifndef SEM_GEO_ISOTROPIC_SOLID_HPP
#define SEM_GEO_ISOTROPIC_SOLID_HPP

#include <cmath>
#include <sstream>
#include <string>

namespace SEM {
namespace Geo {

/// vp / vs at which the bulk modulus of an isotropic solid is zero:
/// K = rho (vp^2 - 4/3 vs^2) in 3D and rho (vp^2 - vs^2) in 2D, plane strain.
/// (lambda is negative well above it, from vp < sqrt(2) vs on, and may be.)
inline double SmallestVpOverVs(int dim) { return dim == 2 ? 1.0 : std::sqrt(4.0 / 3.0); }

/// Whether the bulk modulus is positive, which at vs = 0 -- water -- it is.
/// One that is zero is not, and the slack keeps a ratio written at the limit
/// there in either precision.
inline bool HasPositiveBulkModulus(double vp, double vs, int dim) {
    return vs <= 0.0 || vp > SmallestVpOverVs(dim) * vs * (1.0 + 1e-6);
}

/// Why this vp and vs are not a solid, or "" if they are; the names are what
/// the reader calls the two.
inline std::string SolidRefusal(double vp, double vs, int dim,
                                const std::string& vp_name = "`vp`",
                                const std::string& vs_name = "`vs`") {
    if (HasPositiveBulkModulus(vp, vs, dim)) { return ""; }
    std::ostringstream oss;
    oss << vp_name << " " << vp << " and " << vs_name << " " << vs
        << " are a negative bulk modulus and not a solid: in " << dim
        << "D vp must be above " << SmallestVpOverVs(dim) << " vs";
    return oss.str();
}

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_ISOTROPIC_SOLID_HPP
