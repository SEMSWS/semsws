// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCUnitCorrelation.cpp
 * @brief The normalised cc_pair residual: see CCUnitCorrelation.hpp.
 */

#include "srcrecv/CCUnitCorrelation.hpp"

#include <cmath>

namespace SEM {

double CCWeightedNorm(const real_t* x, const real_t* w, int n, real_t dt_lag) {
    double s = 0.0;
    for (int k = 0; k < n; ++k) {
        const double v = x[k];
        s += static_cast<double>(w[k]) * v * v;
    }
    return std::sqrt(s * static_cast<double>(dt_lag));
}

bool CCUnitCorrelation::Set(const real_t* c, const real_t* w, int n_lag, real_t dt_lag,
                            double floor) {
    unit_.clear();
    dt_lag_ = dt_lag;
    norm_ = CCWeightedNorm(c, w, n_lag, dt_lag);
    if (!(norm_ > floor) || !std::isfinite(norm_)) {
        norm_ = 0.0;
        return false;
    }
    unit_.resize(static_cast<size_t>(n_lag));
    for (int k = 0; k < n_lag; ++k) {
        unit_[k] = static_cast<real_t>(static_cast<double>(c[k]) / norm_);
    }
    return true;
}

std::vector<double> CCUnitCorrelation::Project(const real_t* x, const real_t* w) const {
    const int n = static_cast<int>(unit_.size());
    double nx = 0.0;
    for (int k = 0; k < n; ++k) {
        nx += static_cast<double>(w[k]) * unit_[k] * static_cast<double>(x[k]);
    }
    nx *= static_cast<double>(dt_lag_);
    std::vector<double> p(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) p[k] = static_cast<double>(x[k]) - unit_[k] * nx;
    return p;
}

double CCUnitCorrelation::Residual(const real_t* obs, double obs_norm, const real_t* w,
                                   real_t* r) const {
    const int n = static_cast<int>(unit_.size());
    double J = 0.0;
    for (int k = 0; k < n; ++k) {
        const double v = static_cast<double>(unit_[k]) - static_cast<double>(obs[k]) / obs_norm;
        r[k] = static_cast<real_t>(v);
        J += static_cast<double>(w[k]) * v * v;
    }
    return 0.5 * J * static_cast<double>(dt_lag_);
}

double CCUnitCorrelation::Linearize(const real_t* dc, const real_t* w, real_t* dr) const {
    const std::vector<double> p = Project(dc, w);
    double J = 0.0;
    for (size_t k = 0; k < p.size(); ++k) {
        const double v = p[k] / norm_;
        dr[k] = static_cast<real_t>(v);
        J += static_cast<double>(w[k]) * v * v;
    }
    return 0.5 * J * static_cast<double>(dt_lag_);
}

void CCUnitCorrelation::Adjoint(const real_t* x, const real_t* w, real_t* g) const {
    const std::vector<double> p = Project(x, w);
    for (size_t k = 0; k < p.size(); ++k) {
        g[k] = static_cast<real_t>(static_cast<double>(w[k]) * p[k] / norm_);
    }
}

}  // namespace SEM
