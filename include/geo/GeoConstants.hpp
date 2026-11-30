// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoConstants.hpp
 * @brief Planetary constants and reference-model discontinuity radii
 *
 * All radii are in metres and measured from the centre of the planet.
 * Everything in geo/ is computed in `double` regardless of how MFEM was
 * built: Earth-scale coordinates (~6.4e6 m) leave only ~0.8 m of resolution
 * in float, which is not enough to place a Moho or to invert an ellipticity
 * stretch. Conversion to `real_t` happens where mesh nodes are written.
 */

#ifndef SEM_GEO_CONSTANTS_HPP
#define SEM_GEO_CONSTANTS_HPP

namespace SEM {
namespace Geo {

// =============================================================================
// Angles
// =============================================================================

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kPiOverTwo = 0.5 * kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;

// =============================================================================
// Physical constants
// =============================================================================

/// Gravitational constant [m^3 kg^-1 s^-2] (CODATA 2018).
constexpr double kGravitationalConstant = 6.67430e-11;

// =============================================================================
// Earth
// =============================================================================

/// Mean radius of the Earth [m]. The reference sphere all radii are relative to.
constexpr double kEarthRadius = 6371000.0;

/// Mean density of the Earth [kg m^-3]; the non-dimensionalisation used by PREM.
constexpr double kEarthMeanDensity = 5514.3;

/**
 * @brief Rotation period of the Earth [s] — one *sidereal* day.
 *
 * It has to be the sidereal day (86164.0905 s), not the 86400 s solar day:
 * what flattens the planet is its rotation with respect to the inertial frame.
 * The difference is only 0.27%, but the ellipticity goes as the square of the
 * rotation rate and the resulting eps(R) lands on 1/299.9 with this value
 * against 1/301.6 with 86400 — i.e. the solar day misses the accepted
 * hydrostatic flattening below by more than half a percent.
 */
constexpr double kEarthRotationPeriod = 86164.0905;

/**
 * @brief Flattening of the reference ellipsoid, f = 1/299.8.
 *
 * This is the *hydrostatic* flattening that spherically-symmetric Earth models
 * share (Dahlen & Tromp 1998, eq. 14.23), not the observed best-fitting value
 * 1/298.3. It is the value the geographic/geocentric latitude conversion has to
 * use to stay consistent with an ellipticity field derived from PREM's density.
 */
constexpr double kEarthFlattening = 1.0 / 299.8;

/// (1 - f)^2 = 1 - e^2. The factor relating geocentric and geographic latitude.
constexpr double kEarthOneMinusFSquared =
    (1.0 - kEarthFlattening) * (1.0 - kEarthFlattening);

// =============================================================================
// PREM discontinuity radii [m] (Dziewonski & Anderson 1981)
// =============================================================================

/// CRUST1.0's thinnest sediment layer, in metres, when a config says nothing
/// (Crust1Model::Options::min_sediment_thickness).
inline constexpr double kDefaultCrust1MinSediment = 2000.0;

/// The 1D model a config means when it names none.
inline constexpr const char* kDefaultRadialModel = "prem";

constexpr double kPremRSurface = 6371000.0;
constexpr double kPremRMiddleCrust = 6356000.0;    ///<            15 km depth
constexpr double kPremRMoho = 6346600.0;           ///<          24.4 km depth
constexpr double kPremR80 = 6291000.0;             ///<            80 km depth
constexpr double kPremR220 = 6151000.0;            ///<           220 km depth
constexpr double kPremR400 = 5971000.0;            ///<           400 km depth
constexpr double kPremR600 = 5771000.0;            ///<           600 km depth
constexpr double kPremR670 = 5701000.0;            ///<           670 km depth
constexpr double kPremR771 = 5600000.0;            ///<           771 km depth
constexpr double kPremRTopDDoublePrime = 3630000.0;///< top of D", 2741 km depth
constexpr double kPremRCMB = 3480000.0;            ///< core-mantle boundary
constexpr double kPremRICB = 1221500.0;            ///< inner-core boundary

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_CONSTANTS_HPP
