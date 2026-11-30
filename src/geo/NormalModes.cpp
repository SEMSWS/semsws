// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file NormalModes.cpp
 * @brief Toroidal free oscillations by shooting
 */

#include "geo/NormalModes.hpp"

#include "geo/GeoConstants.hpp"

#include <algorithm>
#include <cmath>

namespace SEM {
namespace Geo {

namespace {

struct State {
    double W;  ///< tangential displacement
    double T;  ///< traction
};

struct Medium {
    const RadialModel1D* model;
    double omega;
    int degree;

    void Derivatives(double r, const State& s, State& d) const {
        const RadialProperties p = model->At(r);
        const double mu = p.rho * p.vs * p.vs;
        if (mu <= 0.0 || r <= 0.0) {
            d.W = 0.0;
            d.T = 0.0;
            return;
        }
        const double l = static_cast<double>(degree);
        d.W = s.W / r + s.T / mu;
        d.T = ((l - 1.0) * (l + 2.0) * mu / (r * r) -
               omega * omega * p.rho) * s.W - 3.0 * s.T / r;
    }
};

/// Integrate the system to the surface; report the traction there and how many
/// times the displacement changed sign on the way.
double Shoot(const Medium& medium, double r_bottom, double r_top, int steps,
             int& nodes) {
    const double dr = (r_top - r_bottom) / steps;
    State s{1.0, 0.0};
    double r = r_bottom;
    double previous = s.W;
    nodes = 0;

    for (int i = 0; i < steps; i++) {
        State k1, k2, k3, k4, tmp;
        medium.Derivatives(r, s, k1);
        tmp.W = s.W + 0.5 * dr * k1.W;
        tmp.T = s.T + 0.5 * dr * k1.T;
        medium.Derivatives(r + 0.5 * dr, tmp, k2);
        tmp.W = s.W + 0.5 * dr * k2.W;
        tmp.T = s.T + 0.5 * dr * k2.T;
        medium.Derivatives(r + 0.5 * dr, tmp, k3);
        tmp.W = s.W + dr * k3.W;
        tmp.T = s.T + dr * k3.T;
        medium.Derivatives(r + dr, tmp, k4);

        s.W += dr / 6.0 * (k1.W + 2.0 * k2.W + 2.0 * k3.W + k4.W);
        s.T += dr / 6.0 * (k1.T + 2.0 * k2.T + 2.0 * k3.T + k4.T);
        r += dr;

        if (s.W * previous < 0.0) { nodes++; }
        previous = s.W;

        // An evanescent branch grows without bound; only the sign of the
        // traction at the surface matters, so rescale rather than overflow.
        const double magnitude = std::max(std::fabs(s.W),
                                          std::fabs(s.T) * 1.0e-11);
        if (magnitude > 1.0e6) {
            s.W /= magnitude;
            s.T /= magnitude;
            previous /= magnitude;
        }
    }
    return s.T;
}

}  // namespace

std::vector<ToroidalMode> ToroidalModes(const RadialModel1D& model, int degree,
                                        const ToroidalModeOptions& options) {
    std::vector<ToroidalMode> modes;
    if (degree < 2) { return modes; }

    const double r_top = model.SurfaceRadius();
    Medium medium{&model, 0.0, degree};

    auto traction = [&](double frequency, int& nodes) {
        medium.omega = 2.0 * kPi * frequency;
        return Shoot(medium, options.r_bottom, r_top,
                     options.integration_steps, nodes);
    };

    int nodes = 0;
    double f_previous = options.f_min;
    double t_previous = traction(f_previous, nodes);

    for (int k = 1; k <= options.scan_steps; k++) {
        const double f = options.f_min +
                         (options.f_max - options.f_min) * k / options.scan_steps;
        const double t = traction(f, nodes);

        if (t_previous * t < 0.0) {
            // Bisect between the bracketing frequencies.
            double lo = f_previous, hi = f;
            double t_lo = t_previous;
            for (int b = 0; b < 60; b++) {
                const double mid = 0.5 * (lo + hi);
                int ignored = 0;
                const double t_mid = traction(mid, ignored);
                if (t_mid * t_lo < 0.0) {
                    hi = mid;
                } else {
                    lo = mid;
                    t_lo = t_mid;
                }
            }
            const double root = 0.5 * (lo + hi);
            int root_nodes = 0;
            traction(root, root_nodes);

            ToroidalMode mode;
            mode.degree = degree;
            mode.overtone = root_nodes;
            mode.frequency = root;
            mode.period = 1.0 / root;
            modes.push_back(mode);
        }

        f_previous = f;
        t_previous = t;
    }

    std::sort(modes.begin(), modes.end(),
              [](const ToroidalMode& a, const ToroidalMode& b) {
                  return a.frequency < b.frequency;
              });
    return modes;
}

}  // namespace Geo
}  // namespace SEM
