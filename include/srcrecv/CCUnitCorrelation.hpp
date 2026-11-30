// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCUnitCorrelation.hpp
 * @brief The normalised cc_pair residual (`inversion.cc_pair_normalize`):
 *        one pair's synthetic correlation divided by its own norm.
 *
 * With the lag axis' weighted inner product and norm
 *
 *     <x, y> = sum_k w[k] x[k] y[k] dt_lag,     |x| = sqrt(<x, x>),
 *
 * and n = C_syn / |C_syn|, the residual and the pair's term are
 *
 *     r = n - C_obs / |C_obs|,      J = 1/2 |r|^2 = 1 - <n, C_obs> / |C_obs|,
 *
 * so neither correlation's amplitude counts, only its shape. With the
 * projector P x = x - n <n, x>, which is self-adjoint under <,> and
 * idempotent, the first-order change of r along dC is
 *
 *     dr = P dC / |C_syn|,
 *
 * so dJ = <r, P dC> / |C_syn| = <P r, dC> / |C_syn|, and what enters the
 * adjoint source in place of the plain misfit's w * dC -- dJ/dC per unit
 * dt_lag -- is
 *
 *     g = w * P r / |C_syn|.
 *
 * The Gauss-Newton term is 1/2 |dr|^2, whose gradient in dC is the same map
 * applied to dr: w * P dr / |C_syn| = w * P dC / |C_syn|^2, the W J of J^T W J.
 * normalized_correlation is the same algebra on a trace.
 *
 * The sums are in double whatever real_t is and n, r and dr are stored of
 * order one: a correlation of two strains is 1e-13 and its squared norm
 * underflows a float.
 */

#ifndef SEM_CC_UNIT_CORRELATION_HPP
#define SEM_CC_UNIT_CORRELATION_HPP

#include <mfem.hpp>

#include <vector>

namespace SEM {

using mfem::real_t;

/// |x| = sqrt(sum_k w[k] x[k]^2 dt_lag), summed in double.
double CCWeightedNorm(const real_t* x, const real_t* w, int n, real_t dt_lag);

class CCUnitCorrelation {
public:
    /// n = c / |c|. False, and nothing stored, when |c| is not above `floor`:
    /// a correlation at the rounding level of its transform has no direction.
    bool Set(const real_t* c, const real_t* w, int n_lag, real_t dt_lag, double floor);
    bool Empty() const { return unit_.empty(); }
    double Norm() const { return norm_; }

    /// The calls below take the weight `w` that Set() was given.
    /// r = n - obs / obs_norm into `r`; returns 1/2 |r|^2.
    double Residual(const real_t* obs, double obs_norm, const real_t* w, real_t* r) const;
    /// dr = P dc / |c| into `dr`; returns 1/2 |dr|^2.
    double Linearize(const real_t* dc, const real_t* w, real_t* dr) const;
    /// g = w P x / |c|: with x = r the gradient dJ/dC / dt_lag, with x = dr
    /// the Gauss-Newton product's.
    void Adjoint(const real_t* x, const real_t* w, real_t* g) const;

private:
    /// x - n <n, x>, in double.
    std::vector<double> Project(const real_t* x, const real_t* w) const;

    std::vector<real_t> unit_;
    real_t dt_lag_ = 0;
    double norm_ = 0.0;
};

}  // namespace SEM

#endif  // SEM_CC_UNIT_CORRELATION_HPP
