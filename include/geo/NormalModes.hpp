// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file NormalModes.hpp
 * @brief Free oscillation periods of a 1D model
 *
 * These are what a whole-Earth mesh can actually be checked against. Travel
 * times cannot: at the resolution a global run affords, the source is a
 * several-hundred-second wavelet and the differences worth measuring are tens
 * of seconds, so the answer moves with the measurement window rather than with
 * the physics. A mode frequency is measured from the whole record and does not
 * move.
 *
 * Toroidal modes are the tractable family. They involve no volume change, so
 * they do not exist in the fluid outer core, and the problem lives entirely in
 * the mantle between the core-mantle boundary and the surface. That leaves one
 * second-order system,
 *
 *     dW/dr = W / r + T / mu
 *     dT/dr = [ (l - 1)(l + 2) mu / r^2 - omega^2 rho ] W - 3 T / r
 *
 * with W the tangential displacement and T the traction, free at both ends.
 *
 * Solved here from the project's own 1D model rather than read from a
 * published table, so that a comparison cannot be against a slightly different
 * model by accident — that would appear as a systematic offset and be
 * indistinguishable from a real error in the solver.
 */

#ifndef SEM_GEO_NORMAL_MODES_HPP
#define SEM_GEO_NORMAL_MODES_HPP

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"

#include <vector>

namespace SEM {
namespace Geo {

struct ToroidalMode {
    int degree = 0;        ///< angular order l
    int overtone = 0;      ///< radial nodes in W; 0 is the fundamental
    double frequency = 0;  ///< [Hz]
    double period = 0;     ///< [s]
};

struct ToroidalModeOptions {
    /// Lowest radius the modes live above; the core-mantle boundary.
    double r_bottom = kPremRCMB;

    /// Band to search [Hz].
    double f_min = 1.0e-4;
    double f_max = 2.0e-3;

    /// Frequencies sampled while hunting for sign changes in the surface
    /// traction. Too few and neighbouring modes are missed together.
    int scan_steps = 400;

    /// Runge-Kutta steps across the mantle, per shot.
    int integration_steps = 2000;
};

/**
 * @brief Toroidal modes of @a model at angular order @a degree.
 *
 * Found by shooting: integrate from the core-mantle boundary with the traction
 * zero, and look for the frequencies where it comes out zero at the surface
 * too. The number of sign changes in the displacement identifies the overtone,
 * so the fundamental branch can be picked out without guessing which root is
 * which.
 *
 * Ordered by frequency.
 */
std::vector<ToroidalMode> ToroidalModes(const RadialModel1D& model, int degree,
                                        const ToroidalModeOptions& options =
                                            ToroidalModeOptions());

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_NORMAL_MODES_HPP
