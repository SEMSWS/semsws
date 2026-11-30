// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file EllipticityModel.cpp
 * @brief Radau integration of the hydrostatic flattening profile
 */

#include "geo/EllipticityModel.hpp"

#include <algorithm>
#include <cmath>

namespace SEM {
namespace Geo {

namespace {

/// Legendre polynomial of degree two.
double LegendreP2(double c) {
    return 0.5 * (3.0 * c * c - 1.0);
}

/// Integral of the cubic c[0..3] times x^power, from a to b, exactly.
double MomentOfCubic(const double c[4], double a, double b, int power) {
    double sum = 0.0;
    for (int k = 0; k < 4; k++) {
        const int e = k + power + 1;
        sum += c[k] * (std::pow(b, e) - std::pow(a, e)) / e;
    }
    return sum;
}

}  // namespace

EllipticityModel::EllipticityModel(const RadialModel1D& model,
                                   double rotation_period,
                                   int samples_per_layer)
    : model_(model),
      surface_radius_(model.SurfaceRadius()) {
    if (samples_per_layer < 4) { samples_per_layer = 4; }

    // ---- sample grid: uniform within each layer, knots on every interface --
    // Putting knots exactly on the discontinuities keeps the density moments
    // exact and stops any sample interval from straddling a jump in rho.
    const std::vector<RadialLayer>& layers = model_.Layers();
    radii_.push_back(0.0);
    for (std::size_t i = 0; i < layers.size(); i++) {
        const double a = layers[i].r_bottom;
        const double b = layers[i].r_top;
        for (int j = 1; j <= samples_per_layer; j++) {
            radii_.push_back(a + (b - a) * static_cast<double>(j) /
                                     samples_per_layer);
        }
    }

    const int n = static_cast<int>(radii_.size());

    // ---- eta(r) from Radau's approximation ---------------------------------
    std::vector<double> eta(n, 0.0);
    for (int i = 1; i < n; i++) {
        const double x = radii_[i] / surface_radius_;
        double m2 = 0.0, m4 = 0.0;
        Moments(x, m2, m4);
        if (m2 <= 0.0) { continue; }

        const double z = (2.0 / 3.0) * m4 / (m2 * x * x);
        const double t = 1.0 - 1.5 * z;
        eta[i] = 6.25 * t * t - 1.0;
    }
    // eta -> 0 as r -> 0 (a uniform sphere has z = 2/5, hence eta = 0), which
    // is what the zero initialisation of eta[0] already encodes.

    // ---- eps at the surface ------------------------------------------------
    double m2_surface = 0.0, m4_surface = 0.0;
    Moments(1.0, m2_surface, m4_surface);

    const double omega = kTwoPi / rotation_period;
    // g(R) = 4 pi G R * Integral[rho x^2 dx]. The density scale that would
    // non-dimensionalise the moments appears here too and cancels, which is
    // why eps depends on the shape of the density profile but not its level.
    const double g_surface =
        4.0 * kPi * kGravitationalConstant * surface_radius_ * m2_surface;
    const double omega2_r_over_g =
        omega * omega * surface_radius_ / g_surface;

    const double eps_surface =
        2.5 * omega2_r_over_g / (eta[n - 1] + 2.0);

    // ---- integrate inward: eps(r) = eps(R) exp(-Integral_r^R eta/r' dr') ---
    // Accumulated with the trapezoid rule from the surface down. The
    // integrand eta/r vanishes at the centre (eta ~ r^2 there), so the
    // apparent singularity at r = 0 never bites.
    epsilon_.assign(n, 0.0);
    epsilon_[n - 1] = eps_surface;

    double integral = 0.0;
    for (int i = n - 2; i >= 0; i--) {
        const double r_hi = radii_[i + 1];
        const double r_lo = radii_[i];
        const double f_hi = eta[i + 1] / r_hi;
        const double f_lo = (r_lo > 0.0) ? eta[i] / r_lo : 0.0;
        integral += 0.5 * (f_hi + f_lo) * (r_hi - r_lo);
        epsilon_[i] = eps_surface * std::exp(-integral);
    }
}

void EllipticityModel::Moments(double x, double& m2, double& m4) const {
    m2 = 0.0;
    m4 = 0.0;

    const std::vector<RadialLayer>& layers = model_.Layers();
    for (std::size_t i = 0; i < layers.size(); i++) {
        const double a = layers[i].r_bottom / surface_radius_;
        const double b = std::min(layers[i].r_top / surface_radius_, x);
        if (b <= a) { break; }

        m2 += MomentOfCubic(layers[i].rho, a, b, 2);
        m4 += MomentOfCubic(layers[i].rho, a, b, 4);

        if (b >= x) { break; }
    }
}

double EllipticityModel::EpsilonAt(double r) const {
    if (r <= radii_.front()) { return epsilon_.front(); }
    if (r >= radii_.back()) { return epsilon_.back(); }

    const std::vector<double>::const_iterator it =
        std::upper_bound(radii_.begin(), radii_.end(), r);
    const int hi = static_cast<int>(it - radii_.begin());
    const int lo = hi - 1;

    const double dr = radii_[hi] - radii_[lo];
    if (dr <= 0.0) { return epsilon_[lo]; }
    const double t = (r - radii_[lo]) / dr;
    return epsilon_[lo] + t * (epsilon_[hi] - epsilon_[lo]);
}

double EllipticityModel::StretchFactor(double r, double theta) const {
    return 1.0 - (2.0 / 3.0) * EpsilonAt(r) * LegendreP2(std::cos(theta));
}

Point3 EllipticityModel::Apply(const Point3& p) const {
    const double r = Norm(p);
    if (r <= 0.0) { return p; }

    const double cos_theta = p.z / r;
    const double factor =
        1.0 - (2.0 / 3.0) * EpsilonAt(r) * LegendreP2(cos_theta);
    return Point3{p.x * factor, p.y * factor, p.z * factor};
}

Point3 EllipticityModel::Remove(const Point3& p) const {
    const double r_physical = Norm(p);
    if (r_physical <= 0.0) { return p; }

    // The stretch is radial, so the colatitude is already the right one.
    const double p2 = LegendreP2(p.z / r_physical);

    // The map contracts by the size of the stretch itself, a few parts in a
    // thousand, so each iteration buys about three digits and the loop is at
    // round-off well before its cap. The tolerance is relative for that
    // reason: an absolute one would have to be tighter than a micron to be
    // meaningful at the surface and looser than that near the centre.
    double r_sphere = r_physical;
    for (int iter = 0; iter < 8; iter++) {
        const double factor = 1.0 - (2.0 / 3.0) * EpsilonAt(r_sphere) * p2;
        const double next = r_physical / factor;
        const bool converged =
            std::fabs(next - r_sphere) < 1.0e-15 * r_physical;
        r_sphere = next;
        if (converged) { break; }
    }

    const double scale = r_sphere / r_physical;
    return Point3{p.x * scale, p.y * scale, p.z * scale};
}

}  // namespace Geo
}  // namespace SEM
