// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file NormalizedCorrelationMisfit.cpp
 * @brief misfit_type normalized_correlation, joint over a receiver's
 *        components.
 *
 *   ‖a‖² = <a, a>,  <a, b> = Σ_t a^T W b dt
 *   J = 1/2 ‖s/‖s‖ − d/‖d‖‖²  =  1 − <s, d> / (‖s‖‖d‖)
 *
 * so every component's adjoint source depends on the full vector's norm:
 * −dJ/ds / dt = W (d/‖d‖ − (s/‖s‖) ρ) / ‖s‖, ρ = <s, d>/(‖s‖‖d‖). One scalar
 * component is the ordinary NCC. The Gauss-Newton term of the residual
 * s/‖s‖ − d/‖d‖ is 1/2 <dd, (I − ŝ ŝ^T W) dd> / ‖s‖².
 *
 * The norms and the factors are in double whatever real_t is, and grouped so
 * that every intermediate stays of order one: a trace far from the source can
 * carry 1e-16 of the peak amplitude, its weighted energy 1e-27, and
 * s <s,d> / (‖s‖²‖d‖) formed in float then divides by an underflowed 1e-41 --
 * inf, then NaN in the adjoint field. On the jpower line that made every
 * kernel of 20 shots NaN in a single-precision build. s/‖s‖, d/‖d‖ and ρ are
 * bounded by the Cauchy-Schwarz inequality; only the overall W/‖s‖ scales.
 */

#include "TraceMisfit.hpp"

#include <cmath>

namespace SEM {
namespace {

class NormalizedCorrelationMisfit : public TraceMisfit {
public:
    using TraceMisfit::TraceMisfit;

protected:
    void Begin() override { floor_.Ensure(Observed(), opt_, comm_); }

    void EvaluateChannel(const Channel& ch, const DenseMatrix& syn, double& J, double& l2,
                         DenseMatrix& density) override {
        if (ch.obs.weight_in_zne) {
            FillDensityZne(ch, syn, density);
            AddZne(ch, syn, J, l2);
            return;
        }
        FillDensity(ch, syn, density);
        Add(ch, syn, J, l2);
    }

    void LinearizeChannel(const Channel& ch, const DenseMatrix& S, const DenseMatrix& D,
                          double& J, double&, DenseMatrix& density) override {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        const int ncomp = obs.ncomp;
        density.SetSize(nt, ncomp);
        density = 0.0;
        real_t a[3], b[3];
        double ss = 0.0, sd = 0.0, dd = 0.0, oo = 0.0;
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                a[c] = S(t, c); b[c] = D(t, c);
            }
            ss += WeightedDot(obs, t, ch.taper[t], a, a) * obs.dt;
            sd += WeightedDot(obs, t, ch.taper[t], a, b) * obs.dt;
            dd += WeightedDot(obs, t, ch.taper[t], b, b) * obs.dt;
            for (int c = 0; c < ncomp; ++c) a[c] = obs.data(t, c);
            oo += WeightedDot(obs, t, ch.taper[t], a, a) * obs.dt;
        }
        if (Skip(ch, oo, ss)) return;
        J += 0.5 * (dd - sd * sd / ss) / ss;
        // The gradient density W (dd - s <s, dd>/|s|^2) / |s|^2.
        real_t v[3], wv[3];
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                v[c] = static_cast<real_t>((D(t, c) - S(t, c) * sd / ss) / ss);
            }
            ApplyWeight(obs, t, ch.taper[t], v, wv);
            for (int c = 0; c < ncomp; ++c) density(t, c) = -wv[c];
        }
    }

private:
    bool Skip(const Channel& ch, double norm_d_sq, double norm_s_sq) const {
        return !(norm_d_sq > 0.0) || !(norm_s_sq > 0.0) || floor_.SkipReceiver(ch.index);
    }

    // J and its density form the norms in loops of their own: shared between
    // them, the compiler contracts the sums differently and the adjoint source
    // moves in its last bit.
    void Add(const Channel& ch, const DenseMatrix& syn, double& J, double& l2) const {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        double norm_d_sq = 0.0, norm_s_sq = 0.0;
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                const double d_t = obs.data(t, c);
                const double s_t = syn(t, c);
                const double w_t = static_cast<double>(obs.weight(t, c)) * ch.taper[t];
                const double r_t = d_t - s_t;
                norm_d_sq += d_t * d_t * w_t * obs.dt;
                norm_s_sq += s_t * s_t * w_t * obs.dt;
                l2 += 0.5 * w_t * r_t * r_t * obs.dt;
            }
        }
        if (Skip(ch, norm_d_sq, norm_s_sq)) return;
        const double norm_d = std::sqrt(norm_d_sq);
        const double norm_s = std::sqrt(norm_s_sq);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                const double d_t = obs.data(t, c);
                const double s_t = syn(t, c);
                const double w_t = static_cast<double>(obs.weight(t, c)) * ch.taper[t];
                const double r_t = s_t / norm_s - d_t / norm_d;
                J += 0.5 * r_t * r_t * w_t * obs.dt;
            }
        }
    }

    void FillDensity(const Channel& ch, const DenseMatrix& syn, DenseMatrix& density) const {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        double norm_d_sq = 0.0, norm_s_sq = 0.0, cc = 0.0;
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                const double d_t = obs.data(t, c);
                const double s_t = syn(t, c);
                const double w_t = static_cast<double>(obs.weight(t, c)) * ch.taper[t];
                norm_d_sq += d_t * d_t * w_t * obs.dt;
                norm_s_sq += s_t * s_t * w_t * obs.dt;
                cc += s_t * d_t * w_t * obs.dt;
            }
        }
        if (Skip(ch, norm_d_sq, norm_s_sq)) return;
        const double norm_d = std::sqrt(norm_d_sq);
        const double norm_s = std::sqrt(norm_s_sq);
        const double rho = cc / (norm_s * norm_d);
        density.SetSize(nt, obs.ncomp);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                const double d_t = obs.data(t, c);
                const double s_t = syn(t, c);
                const double w_t = static_cast<double>(obs.weight(t, c)) * ch.taper[t];
                density(t, c) = static_cast<real_t>(
                    w_t / norm_s * (d_t / norm_d - (s_t / norm_s) * rho));
            }
        }
    }

    // The same with W(t) in place of w: the weights act in Z/N/E.
    void AddZne(const Channel& ch, const DenseMatrix& syn, double& J, double& l2) const {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        const int ncomp = obs.ncomp;
        real_t d[3], sv[3], r[3];
        double norm_d_sq = 0.0, norm_s_sq = 0.0;
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                d[c] = obs.data(t, c);
                sv[c] = syn(t, c);
                r[c] = d[c] - sv[c];
            }
            norm_d_sq += WeightedDot(obs, t, ch.taper[t], d, d) * obs.dt;
            norm_s_sq += WeightedDot(obs, t, ch.taper[t], sv, sv) * obs.dt;
            l2 += 0.5 * WeightedDot(obs, t, ch.taper[t], r, r) * obs.dt;
        }
        if (Skip(ch, norm_d_sq, norm_s_sq)) return;
        const double norm_d = std::sqrt(norm_d_sq);
        const double norm_s = std::sqrt(norm_s_sq);
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                r[c] = static_cast<real_t>(syn(t, c) / norm_s - obs.data(t, c) / norm_d);
            }
            J += 0.5 * WeightedDot(obs, t, ch.taper[t], r, r) * obs.dt;
        }
    }

    void FillDensityZne(const Channel& ch, const DenseMatrix& syn, DenseMatrix& density) const {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        const int ncomp = obs.ncomp;
        real_t d[3], sv[3], v[3], wv[3];
        double norm_d_sq = 0.0, norm_s_sq = 0.0, cc = 0.0;
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                d[c] = obs.data(t, c);
                sv[c] = syn(t, c);
            }
            norm_d_sq += WeightedDot(obs, t, ch.taper[t], d, d) * obs.dt;
            norm_s_sq += WeightedDot(obs, t, ch.taper[t], sv, sv) * obs.dt;
            cc += WeightedDot(obs, t, ch.taper[t], sv, d) * obs.dt;
        }
        if (Skip(ch, norm_d_sq, norm_s_sq)) return;
        const double norm_d = std::sqrt(norm_d_sq);
        const double norm_s = std::sqrt(norm_s_sq);
        density.SetSize(nt, ncomp);
        for (int t = 0; t < nt; ++t) {
            for (int c = 0; c < ncomp; ++c) {
                v[c] = static_cast<real_t>(
                    (obs.data(t, c) / norm_d
                     - (syn(t, c) / norm_s) * (cc / (norm_s * norm_d)))
                    / norm_s);
            }
            ApplyWeight(obs, t, ch.taper[t], v, wv);
            for (int c = 0; c < ncomp; ++c) { density(t, c) = wv[c]; }
        }
    }

    EnergyFloor floor_;
};

}  // namespace

std::unique_ptr<Misfit> MakeNormalizedCorrelationMisfit(const MisfitOptions& opt,
                                                        MPI_Comm comm) {
    return std::make_unique<NormalizedCorrelationMisfit>(opt, comm);
}

}  // namespace SEM
