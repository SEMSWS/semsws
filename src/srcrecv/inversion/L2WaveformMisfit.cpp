// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file L2WaveformMisfit.cpp
 * @brief misfit_type l2_waveform: J = 1/2 Σ_t r(t)^T W(t) r(t) dt, r = d − s.
 *
 * W is the data weight with the end taper (ApplyWeight), times the channel
 * type's weight. Its Gauss-Newton Hessian is W, so the Gauss-Newton term is
 * the misfit of the residual −dd.
 */

#include "TraceMisfit.hpp"

namespace SEM {
namespace {

class L2WaveformMisfit : public TraceMisfit {
public:
    using TraceMisfit::TraceMisfit;
    bool TakesTypeScale() const override { return true; }

protected:
    void EvaluateChannel(const Channel& ch, const DenseMatrix& syn, double& J, double& l2,
                         DenseMatrix& density) override {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        const real_t type_scale = opt_.TypeScale(obs.type);
        DenseMatrix res(nt, obs.ncomp);
        if (obs.weight_in_zne) {
            real_t r[3];
            for (int t = 0; t < nt; ++t) {
                for (int c = 0; c < obs.ncomp; ++c) {
                    r[c] = obs.data(t, c) - syn(t, c);
                    res(t, c) = r[c];
                }
                const double contrib = 0.5 * type_scale
                                     * WeightedDot(obs, t, ch.taper[t], r, r) * obs.dt;
                J += contrib;
                l2 += contrib;
            }
        } else {
            for (int c = 0; c < obs.ncomp; ++c) {
                for (int t = 0; t < nt; ++t) {
                    const real_t r_t = obs.data(t, c) - syn(t, c);
                    // In double whatever real_t is: a float squares a residual
                    // of 1e-20 to nothing (a far station's displacement).
                    const double w_t = static_cast<double>(type_scale) * obs.weight(t, c)
                                       * ch.taper[t];
                    res(t, c) = r_t;
                    const double contrib = 0.5 * w_t * r_t * r_t * obs.dt;
                    J += contrib;
                    l2 += contrib;   // identical for this misfit
                }
            }
        }
        Weigh(ch, res, density);
    }

    void LinearizeChannel(const Channel& ch, const DenseMatrix&, const DenseMatrix& born,
                          double& J, double& l2, DenseMatrix& density) override {
        const ObservedReceiver& obs = ch.obs;
        const double type_scale = opt_.TypeScale(obs.type);
        DenseMatrix res(obs.num_samples, obs.ncomp);
        real_t r[3];
        for (int t = 0; t < obs.num_samples; ++t) {
            for (int c = 0; c < obs.ncomp; ++c) {
                r[c] = -born(t, c);
                res(t, c) = r[c];
            }
            const double contrib = 0.5 * type_scale
                                 * WeightedDot(obs, t, ch.taper[t], r, r) * obs.dt;
            J += contrib;
            l2 += contrib;
        }
        Weigh(ch, res, density);
    }

private:
    /// density = W res: dJ/ds(t) = −W (d − s) dt, the type weight aside.
    static void Weigh(const Channel& ch, const DenseMatrix& res, DenseMatrix& density) {
        const int ncomp = ch.obs.ncomp;
        density.SetSize(res.Height(), ncomp);
        real_t r[3], wr[3];
        for (int t = 0; t < res.Height(); ++t) {
            for (int c = 0; c < ncomp; ++c) r[c] = res(t, c);
            ApplyWeight(ch.obs, t, ch.taper[t], r, wr);
            for (int c = 0; c < ncomp; ++c) density(t, c) = wr[c];
        }
    }
};

}  // namespace

std::unique_ptr<Misfit> MakeL2WaveformMisfit(const MisfitOptions& opt, MPI_Comm comm) {
    return std::make_unique<L2WaveformMisfit>(opt, comm);
}

}  // namespace SEM
