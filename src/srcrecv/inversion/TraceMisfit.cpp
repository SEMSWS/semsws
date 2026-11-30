// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TraceMisfit.cpp
 * @brief The channel loop every trace misfit shares, its data weight and
 *        energy floor; see TraceMisfit.hpp.
 */

#include "TraceMisfit.hpp"

#include <algorithm>
#include <iostream>

namespace SEM {

namespace {
// (name,type) -> ReceiverData* lookup so obs can find its synthetic
// counterpart without relying on iteration-order coincidences.
class TraceLookup {
public:
    TraceLookup(const ReceiverArray& receivers, const char* which) : which_(which) {
        for (const auto& entry : receivers.GetAllReceivers()) {
            for (const auto& rd : entry.second) map_[{rd.Name(), entry.first}] = &rd;
        }
    }
    /// The recorded traces of an observed channel, checked to cover it.
    const DenseMatrix& Of(const ObservedReceiver& obs) const {
        auto it = map_.find({obs.source_receiver, obs.type});
        MFEM_VERIFY(it != map_.end(), "misfit: no " << which_ << " receiver matching "
                    << obs.source_receiver);
        const DenseMatrix& d = it->second->Data();
        MFEM_VERIFY(d.Height() >= obs.num_samples && d.Width() == obs.ncomp,
            "misfit: the " << which_ << " trace is " << d.Height() << " x " << d.Width()
            << ", the observed one " << obs.num_samples << " x " << obs.ncomp
            << " (samples x components), at " << obs.Describe());
        return d;
    }
private:
    const char* which_;
    std::map<std::pair<std::string, ReceiverType>, const ReceiverData*> map_;
};
}  // namespace

const ObservedData& TraceMisfit::Observed() const {
    MFEM_VERIFY(observed_, "misfit: ObservedData not set");
    return *observed_;
}

std::vector<AdjointPoint> TraceMisfit::Points() const {
    std::vector<AdjointPoint> out;
    for (const auto& obs : Observed().GetReceivers()) {
        out.push_back({obs.source_receiver, obs.type, obs.position, obs.ncomp, obs.das});
    }
    return out;
}

double TraceMisfit::Evaluate(const ReceiverArray& syn, double& l2) {
    const auto& obs_list = Observed().GetReceivers();
    Begin();
    const TraceLookup traces(syn, "synthetic");
    double J = 0.0;
    density_.assign(obs_list.size(), DenseMatrix());
    for (size_t i = 0; i < obs_list.size(); ++i) {
        const auto& obs = obs_list[i];
        if (!obs.is_local) continue;
        const std::vector<real_t> taper = opt_.TaperWindow(obs.num_samples);
        EvaluateChannel({static_cast<int>(i), obs, taper}, traces.Of(obs), J, l2,
                        density_[i]);
    }
    End();
    return J;
}

double TraceMisfit::Linearize(const ReceiverArray& background,
                              const ReceiverArray& born, double& l2) {
    const auto& obs_list = Observed().GetReceivers();
    Begin();
    const TraceLookup traces(background, "background"), born_traces(born, "Born");
    double J = 0.0;
    density_.assign(obs_list.size(), DenseMatrix());
    for (size_t i = 0; i < obs_list.size(); ++i) {
        const auto& obs = obs_list[i];
        if (!obs.is_local) continue;
        const std::vector<real_t> taper = opt_.TaperWindow(obs.num_samples);
        LinearizeChannel({static_cast<int>(i), obs, taper}, traces.Of(obs),
                         born_traces.Of(obs), J, l2, density_[i]);
    }
    return J;
}

void TraceMisfit::PrepareAdjoint(int, real_t) {
    MFEM_VERIFY(density_.size() == Observed().GetReceivers().size(),
        "ComputeResidual() must be called before BuildAdjointSources()");
}

AdjointDensity TraceMisfit::Density(int i) const {
    const auto& obs = Observed().GetReceivers()[i];
    MFEM_VERIFY(obs.is_local, "misfit: this rank holds the adjoint source of "
                << obs.Describe() << " and not its traces");
    return {density_[i], obs.dt, opt_.TypeScale(obs.type), opt_.scale};
}

// =============================================================================
// The data weight
// =============================================================================

void ApplyWeight(const ObservedReceiver& obs, int t, real_t taper_t,
                 const real_t* in, real_t* out) {
    const int ncomp = obs.ncomp;
    if (!obs.weight_in_zne) {
        for (int c = 0; c < ncomp; ++c) {
            out[c] = obs.weight(t, c) * taper_t * in[c];
        }
        return;
    }
    double zne[3];
    for (int r = 0; r < 3; ++r) {
        double v = 0.0;
        for (int q = 0; q < 3; ++q) { v += obs.zne_frame[r][q] * in[q]; }
        zne[r] = v * static_cast<double>(obs.weight(t, r)) * taper_t;
    }
    for (int q = 0; q < 3; ++q) {
        double v = 0.0;
        for (int r = 0; r < 3; ++r) { v += obs.zne_frame[r][q] * zne[r]; }
        out[q] = static_cast<real_t>(v);
    }
}

real_t InWeightFrame(const ObservedReceiver& obs, const DenseMatrix& X, int t, int c) {
    if (!obs.weight_in_zne) { return X(t, c); }
    double v = 0.0;
    for (int q = 0; q < 3; ++q) { v += obs.zne_frame[c][q] * X(t, q); }
    return static_cast<real_t>(v);
}

void AddFromWeightFrame(const ObservedReceiver& obs, const std::vector<real_t>& g,
                        int nt, int c, DenseMatrix& out) {
    if (!obs.weight_in_zne) {
        for (int t = 0; t < nt; ++t) { out(t, c) += g[t]; }
        return;
    }
    for (int q = 0; q < 3; ++q) {
        const real_t r = static_cast<real_t>(obs.zne_frame[c][q]);
        for (int t = 0; t < nt; ++t) { out(t, q) += r * g[t]; }
    }
}

double WeightedDot(const ObservedReceiver& obs, int t, real_t taper_t,
                   const real_t* a, const real_t* b) {
    real_t wb[3];
    ApplyWeight(obs, t, taper_t, b, wb);
    double v = 0.0;
    for (int c = 0; c < obs.ncomp; ++c) { v += static_cast<double>(a[c]) * wb[c]; }
    return v;
}

// =============================================================================
// Energy floor
// =============================================================================

void EnergyFloor::Ensure(const ObservedData& observed, const MisfitOptions& opt,
                         MPI_Comm comm) {
    if (rel_ == opt.energy_floor_rel) return;
    rel_ = opt.energy_floor_rel;
    comp_abs_ = 0.0;
    if (!(rel_ > 0)) return;
    const auto& obs_list = observed.GetReceivers();
    const int nobs = static_cast<int>(obs_list.size());
    std::vector<std::vector<double>> e_comp(nobs);
    std::vector<double> e_joint(nobs, 0.0);
    double max_comp = 0.0, max_joint = 0.0;
    for (int i = 0; i < nobs; ++i) {
        const auto& obs = obs_list[i];
        if (!obs.is_local) continue;
        const std::vector<real_t> taper = opt.TaperWindow(obs.num_samples);
        e_comp[i].assign(obs.ncomp, 0.0);
        for (int c = 0; c < obs.ncomp; ++c) {
            // In the weights' frame: a zne channel's weights are Z/N/E rows
            // and its data x/y/z.
            double e = 0.0;
            for (int t = 0; t < obs.num_samples; ++t) {
                double d = 0.0;
                if (!obs.weight_in_zne) {
                    d = obs.data(t, c);
                } else {
                    for (int q = 0; q < obs.ncomp; ++q) {
                        d += obs.zne_frame[c][q] * obs.data(t, q);
                    }
                }
                e += static_cast<double>(obs.weight(t, c)) * taper[t] * d * d * obs.dt;
            }
            e_comp[i][c] = e;
            e_joint[i] += e;
            max_comp = std::max(max_comp, e);
        }
        max_joint = std::max(max_joint, e_joint[i]);
    }
    double g[2] = {max_comp, max_joint}, gmax[2] = {0.0, 0.0};
    MPI_Allreduce(g, gmax, 2, MPI_DOUBLE, MPI_MAX, comm);
    skip_comp_.assign(nobs, {});
    skip_joint_.assign(nobs, 0);
    long long cnt[2] = {0, 0}, tot[2] = {0, 0};   // components skipped, all
    for (int i = 0; i < nobs; ++i) {
        if (!obs_list[i].is_local) continue;
        skip_comp_[i].assign(obs_list[i].ncomp, 0);
        for (int c = 0; c < obs_list[i].ncomp; ++c) {
            skip_comp_[i][c] = e_comp[i][c] < rel_ * gmax[0];
            cnt[0] += skip_comp_[i][c];
        }
        cnt[1] += obs_list[i].ncomp;
        skip_joint_[i] = e_joint[i] < rel_ * gmax[1];
    }
    comp_abs_ = rel_ * gmax[0];
    MPI_Allreduce(cnt, tot, 2, MPI_LONG_LONG, MPI_SUM, comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        std::cout << "  energy_floor_rel " << rel_ << ": " << tot[0]
                  << " of " << tot[1] << " trace components ("
                  << (tot[1] > 0 ? 100.0 * tot[0] / tot[1] : 0.0)
                  << "%) below the floor are left out of J" << std::endl;
    }
}

bool EnergyFloor::SkipComponent(int i, int c) const {
    return rel_ > 0 && skip_comp_[i][c];
}

}  // namespace SEM
