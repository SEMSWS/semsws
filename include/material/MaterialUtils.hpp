// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialUtils.hpp
 * @brief Common utility functions and types for material creation
 */

#ifndef SEM_MATERIAL_UTILS_HPP
#define SEM_MATERIAL_UTILS_HPP

#include "config/ConfigError.hpp"
#include "geo/IsotropicSolid.hpp"

#include <mfem.hpp>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SEM {

using mfem::real_t;

// =============================================================================
// What a material file's numbers may be
// =============================================================================

/**
 * @brief Why a velocity and a density are not a material, or "" if they are.
 *
 * The same physics `CartesianGrid` and `GeographicGrid` refuse, as a free
 * function so that the readers which are not tables can ask it too. Coupling
 * "one validation" to "one reader" was an assumption, not a constraint of the
 * code.
 *
 * Units are deliberately not decided here. A `vp` written in km/s is warned
 * about where a warning has somewhere to go and is never a refusal: a guess
 * about what the author meant may not reject a file, and unconsolidated
 * sediment really does shear at 50 to 150 m/s.
 */
inline std::string CheckVelocityDensity(real_t vp, real_t rho) {
    std::ostringstream oss;
    if (!(vp > 0)) {
        oss << "`vp` is " << vp << ", and a material has a speed everywhere";
    } else if (!(rho > 0)) {
        oss << "`rho` is " << rho << ", and a material has a density everywhere";
    }
    return oss.str();
}

/// Why a shear velocity is not one, given the `vp` beside it, or "" if it is.
/// Zero is water and is allowed; whether a band may be fluid is the band's
/// question and is asked where the band is known.
inline std::string CheckShearVelocity(real_t vs, real_t vp, int dim) {
    std::ostringstream oss;
    if (vs < 0) {
        oss << "`vs` is " << vs;
        return oss.str();
    }
    return Geo::SolidRefusal(vp, vs, dim);
}

/// Why a quality factor is not one, or "" if it is. Not zero either: a Q of
/// zero is a wave that has lost all of its energy before it has travelled
/// anywhere, and a model saying there is no attenuation here says so with 9999.
inline std::string CheckQualityFactor(const char* name, real_t q) {
    std::ostringstream oss;
    if (!(q > 0)) {
        oss << "`" << name << "` is " << q
            << ", and a quality factor is positive; a model with no "
               "attenuation writes 9999";
    }
    return oss.str();
}

// =============================================================================
// Q <-> 1/Q
// =============================================================================

/**
 * @brief Convert between Q and 1/Q at the model-file boundary
 *
 * The map is its own inverse, which is why one function serves both
 * directions: the material holds Q, a `qinv_*.bp` holds 1/Q, and nothing in
 * between needs a second convention. See `Q_PARAMETERISATION.md`.
 *
 * Zero maps to zero, and is not "no attenuation". A MaterialField is
 * zero-initialised and the builders write Q only where the model actually
 * specifies it, so an unspecified point holds exactly 0 while
 * HasAttenuation() -- a pointer check -- still reports true. Dividing there
 * would put an inf in the model file. Sending 0 to 0 instead keeps the round
 * trip exact and leaves the unspecified point to be reported where it already
 * is, by FitConstantQ, which refuses a Q that is not positive.
 */
inline real_t ReciprocalQ(real_t q) {
    return q > 0 ? static_cast<real_t>(1.0) / q : static_cast<real_t>(0.0);
}

// =============================================================================
// Velocity Conversion Utilities
// =============================================================================

/**
 * @brief Convert P-wave and S-wave velocities to Lame parameters
 *
 * @param vp P-wave velocity (m/s)
 * @param vs S-wave velocity (m/s)
 * @param rho Density (kg/m^3)
 * @return {lambda, mu} Lame parameters (Pa)
 */
inline std::pair<real_t, real_t> VelocityToLame(real_t vp, real_t vs, real_t rho) {
    real_t mu = rho * vs * vs;
    real_t lambda = rho * vp * vp - 2.0 * mu;
    return {lambda, mu};
}

/**
 * @brief Compute bulk modulus from P-wave velocity
 *
 * @param vp P-wave velocity (m/s)
 * @param rho Density (kg/m^3)
 * @return kappa Bulk modulus (Pa)
 *
 * Note: For acoustic media, kappa = rho * vp^2
 */
inline real_t VelocityToKappa(real_t vp, real_t rho) {
    return rho * vp * vp;
}

// =============================================================================
// Per-attribute lookup
// =============================================================================

/**
 * @brief What each element attribute maps to, resolved once.
 *
 * A builder's element loop reads its attribute's entry by index, rather than
 * by a map search and a string comparison at every element. Null where
 * nothing names the attribute. One named twice is refused: nothing decides
 * which of the two is the material.
 */
template <class T>
class AttributeTable {
public:
    void Set(int attribute, const T* value) {
        if (attribute < 0) { return; }
        if (attribute >= static_cast<int>(table_.size())) {
            table_.resize(attribute + 1, nullptr);
        }
        if (table_[attribute]) {
            throw std::invalid_argument("material: attribute "
                + std::to_string(attribute) + " is given more than once, and "
                "nothing decides which one is the material");
        }
        table_[attribute] = value;
    }

    const T* operator[](int attribute) const {
        return attribute >= 0 && attribute < static_cast<int>(table_.size())
                   ? table_[attribute] : nullptr;
    }

private:
    std::vector<const T*> table_;
};

// =============================================================================
// Integration rule
// =============================================================================

/// Points per direction of the tensor-product rule of a square or a cube.
inline int TensorRuleSize(const mfem::IntegrationRule& ir, int dim) {
    const int n = static_cast<int>(std::lround(
        std::pow(double(ir.GetNPoints()), 1.0 / dim)));
    SEM_CONFIG_REQUIRE((dim == 2 ? n * n : n * n * n) == ir.GetNPoints(),
                       "Integration rule must be a tensor product");
    return n;
}

// =============================================================================
// ADIOS2 field extent
// =============================================================================

/**
 * @brief Refuse a .bp field that was not written for this mesh.
 *
 * A field holds one value per GLL point and is read as `e * ngll^dim + ip`,
 * with `e` running over the whole mesh. Nothing in the file says which mesh
 * it came from, and the reader sizes its vector from the file, so a field
 * written at a coarser resolution -- or for a different partition of the same
 * rank count, which is all the reader checks -- is indexed past its end.
 * That reads whatever follows it in memory and returns it as a velocity.
 *
 * @param name  the field, for the message
 * @param size  values the file gave this rank
 * @param ne    local elements
 * @param ngll  GLL points per direction, i.e. order + 1
 * @param dim   2 or 3
 */
inline void VerifyFieldSpansMesh(const char* name, int size, int ne, int ngll,
                                 int dim) {
    int per_element = ngll * ngll;
    if (dim == 3) { per_element *= ngll; }
    const long long want = static_cast<long long>(ne) * per_element;
    SEM_CONFIG_REQUIRE(size == want,
        "material: the " << name << " field holds " << size
        << " values, but this mesh has " << ne << " elements of "
        << per_element << " points each, so it wants " << want
        << ". The .bp file was written for a different mesh or a different "
           "order");
}

}  // namespace SEM

#endif  // SEM_MATERIAL_UTILS_HPP
