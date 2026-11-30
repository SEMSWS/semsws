// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file VanRossumTraceMisfit.cpp
 * @brief misfit_type vanrossum: the van Rossum distance (VanRossumMisfit.hpp)
 *        of every component, in the frame its weights are written in.
 */

#include "TraceMisfit.hpp"
#include "srcrecv/VanRossumMisfit.hpp"

#include <iostream>

namespace SEM {
namespace {

class VanRossumTraceMisfit : public TraceMisfit {
public:
    using TraceMisfit::TraceMisfit;

protected:
    void Begin() override {
        floor_.Ensure(Observed(), opt_, comm_);
        skipped_units_ = 0;
    }

    void End() override {
        if (!(UnitFloor() > 0.0)) return;
        long long n = skipped_units_, tot = 0;
        MPI_Allreduce(&n, &tot, 1, MPI_LONG_LONG, MPI_SUM, comm_);
        int rank = 0;
        MPI_Comm_rank(comm_, &rank);
        if (rank == 0 && tot > 0) {
            std::cout << "  vanrossum: " << tot
                      << (opt_.vanrossum_per_window ? " window(s)" : " trace component(s)")
                      << " below the energy floor left out of J" << std::endl;
        }
    }

    void EvaluateChannel(const Channel& ch, const DenseMatrix& syn, double& J, double& l2,
                         DenseMatrix& density) override {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        density.SetSize(nt, obs.ncomp);
        density = 0.0;
        std::vector<real_t> dv(nt), sv(nt), wv(nt), g(nt);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                dv[t] = InWeightFrame(obs, obs.data, t, c);
                sv[t] = InWeightFrame(obs, syn, t, c);
                wv[t] = obs.weight(t, c) * ch.taper[t];
                const real_t r_t = dv[t] - sv[t];
                l2 += 0.5 * wv[t] * r_t * r_t * obs.dt;
            }
            if (floor_.SkipComponent(ch.index, c)) continue;
            J += VanRossumMisfit(dv.data(), sv.data(), wv.data(), nt, obs.dt,
                                 opt_.vanrossum_tau, opt_.vanrossum_split, g.data(),
                                 opt_.vanrossum_self, opt_.vanrossum_amp_weight,
                                 opt_.vanrossum_per_window, UnitFloor(),
                                 &skipped_units_);
            AddDensity(obs, g, nt, c, density);
        }
    }

    void LinearizeChannel(const Channel& ch, const DenseMatrix& S, const DenseMatrix& D,
                          double& J, double&, DenseMatrix& density) override {
        const ObservedReceiver& obs = ch.obs;
        const int nt = obs.num_samples;
        density.SetSize(nt, obs.ncomp);
        density = 0.0;
        std::vector<real_t> dv(nt), sv(nt), dsv(nt), wv(nt), g(nt);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < nt; ++t) {
                dv[t] = InWeightFrame(obs, obs.data, t, c);
                sv[t] = InWeightFrame(obs, S, t, c);
                dsv[t] = InWeightFrame(obs, D, t, c);
                wv[t] = obs.weight(t, c) * ch.taper[t];
            }
            if (floor_.SkipComponent(ch.index, c)) continue;
            J += VanRossumGaussNewton(dv.data(), sv.data(), dsv.data(), wv.data(), nt,
                                      obs.dt, opt_.vanrossum_tau, opt_.vanrossum_split,
                                      g.data(), opt_.vanrossum_self,
                                      opt_.vanrossum_amp_weight,
                                      opt_.vanrossum_per_window, UnitFloor());
            AddDensity(obs, g, nt, c, density);
        }
    }

private:
    /// The per-sample gradient g into `density` as -dJ/ds / dt: J's derivative
    /// with respect to sample t carries a factor dt that the injection
    /// supplies. Takes g as scratch.
    static void AddDensity(const ObservedReceiver& obs, std::vector<real_t>& g, int nt,
                           int c, DenseMatrix& density) {
        for (int t = 0; t < nt; ++t) { g[t] = -g[t] / obs.dt; }
        AddFromWeightFrame(obs, g, nt, c, density);
    }

    /// The floor each normalisation unit is held to: the component floor for
    /// the self and per-window normalisations, 0 for the observed-per-trace
    /// one, whose whole components SkipComponent already holds to it.
    double UnitFloor() const {
        return (opt_.vanrossum_self || opt_.vanrossum_per_window)
                   ? floor_.ComponentFloor() : 0.0;
    }

    EnergyFloor floor_;
    int skipped_units_ = 0;
};

}  // namespace

std::unique_ptr<Misfit> MakeVanRossumMisfit(const MisfitOptions& opt, MPI_Comm comm) {
    return std::make_unique<VanRossumTraceMisfit>(opt, comm);
}

}  // namespace SEM
