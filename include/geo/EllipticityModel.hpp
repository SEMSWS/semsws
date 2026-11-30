// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file EllipticityModel.hpp
 * @brief The hydrostatic flattening profile of a rotating planet
 *
 * A rotating self-gravitating planet in hydrostatic equilibrium is not a
 * sphere: every equipotential surface is an oblate spheroid, flattened by an
 * amount eps(r) that has to be computed from the planet's own density profile.
 * The mesh is built on spheres and then stretched radially by
 *
 *     r -> r * (1 - (2/3) eps(r) P2(cos theta))
 *
 * (Dahlen & Tromp 1998, eq. 14.4). At the surface eps comes out at 1/299.8 for
 * the Earth, which is where the flattening constant in GeoConstants.hpp comes
 * from — the two are not independent, and a model whose eps(R) disagrees with
 * that constant would put sources and receivers in the wrong place.
 *
 * eps(r) follows from Radau's approximation to Clairaut's equation
 * (Jeffreys 1953; Dahlen & Tromp 1998, section 14.1.2):
 *
 *     z(r)   = (2/3) * Integral[rho r^4] / (Integral[rho r^2] * r^2)
 *     eta(r) = (25/4) (1 - (3/2) z)^2 - 1
 *     eps(r) = eps(R) exp(-Integral_r^R eta/r' dr')
 *     eps(R) = (5/2) (omega^2 R / g(R)) / (eta(R) + 2)
 *
 * The two density moments are integrated exactly, layer by layer: a 1D model
 * is piecewise cubic in r, so rho r^2 and rho r^4 are just polynomials.
 */

#ifndef SEM_GEO_ELLIPTICITY_MODEL_HPP
#define SEM_GEO_ELLIPTICITY_MODEL_HPP

#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/RadialModel1D.hpp"

#include <vector>

namespace SEM {
namespace Geo {

class EllipticityModel {
public:
    /**
     * @brief Integrate the flattening profile of @a model.
     *
     * There is deliberately no mean-density argument: eps depends on the
     * *shape* of the density profile and on the rotation rate, but not on the
     * overall density scale, which cancels between the Radau integrand and
     * the surface gravity. Doubling every density everywhere leaves eps
     * unchanged, and the class must not suggest otherwise.
     *
     * @param model             density profile to integrate
     * @param rotation_period   [s]; one sidereal day for the Earth
     * @param samples_per_layer sampling density of the eps(r) table
     */
    explicit EllipticityModel(const RadialModel1D& model,
                              double rotation_period = kEarthRotationPeriod,
                              int samples_per_layer = 400);

    /// eps at radius @a r [m]; constant above the surface.
    double EpsilonAt(double r) const;

    /// eps at the surface. For the Earth with PREM this is 1/299.8.
    double SurfaceEpsilon() const { return epsilon_.back(); }

    /// The flattening f = eps(R) implied by the model.
    double Flattening() const { return SurfaceEpsilon(); }

    /**
     * @brief Stretch a point from the reference sphere onto the spheroid.
     *
     * Purely radial, so the colatitude of @a p is preserved exactly.
     */
    Point3 Apply(const Point3& p) const;

    /**
     * @brief Inverse of Apply — map a physical point back to the sphere.
     *
     * Solved by fixed-point iteration. The stretch is only a few parts in a
     * thousand, so the iteration contracts by that factor per step and three
     * of them are already at round-off.
     */
    Point3 Remove(const Point3& p) const;

    /// The radial stretch factor at radius @a r and colatitude @a theta.
    double StretchFactor(double r, double theta) const;

private:
    /// Cumulative Integral[rho x^2 dx] and Integral[rho x^4 dx] from 0 to x,
    /// evaluated exactly against the model's piecewise-cubic layer table.
    /// Both carry a factor of the density scale, which cancels downstream.
    void Moments(double x, double& m2, double& m4) const;

    const RadialModel1D& model_;
    double surface_radius_ = 0.0;

    /// eps sampled on radii_, ascending, with a knot at every discontinuity.
    std::vector<double> radii_;
    std::vector<double> epsilon_;
};

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_ELLIPTICITY_MODEL_HPP
