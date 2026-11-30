// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCPairMisfit.cpp
 * @brief cc_pair: see CCPairMisfit.hpp.
 */

#include "CCPairMisfit.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>

namespace SEM {

namespace {
// What makes two endpoints the same station and channel.
using StationKey = std::pair<std::string, int>;
StationKey KeyOf(const CCEndpoint& e) {
    return {e.receiver, static_cast<int>(e.channel)};
}

bool Weighted(const CCPair& p) {
    return std::any_of(p.weight.begin(), p.weight.end(),
                       [](real_t x) { return x != real_t(0); });
}

/// sum_n u[n]^2 per endpoint, in double; 0 where no trace is held.
std::vector<double> Energies(const std::vector<const real_t*>& traces, int nt) {
    std::vector<double> e(traces.size(), 0.0);
    for (size_t i = 0; i < traces.size(); ++i) {
        if (!traces[i]) continue;
        for (int n = 0; n < nt; ++n) {
            e[i] += static_cast<double>(traces[i][n]) * traces[i][n];
        }
    }
    return e;
}
}  // namespace

void CCPairMisfit::CheckObserved() const {
    if (!opt_.cc_normalize) return;
    const CCObservedData& cc = Data();
    MFEM_VERIFY(!cc.HasNoiseModel(),
        "inversion.cc_pair_normalize: the observation file carries noise_psd_CC, a "
        "noise model of the correlations' absolute values, and the normalised "
        "misfit compares their shapes alone; there is no likelihood of both. "
        "Remove cc_pair_normalize, or use a file without noise_psd_CC");
    auto name = [&](int i) {
        const CCEndpoint& e = cc.Endpoints()[i];
        return e.receiver + "/" + ObservedChannelName(e.channel) + " component "
             + std::to_string(e.component);
    };
    for (const CCPair& p : cc.Pairs()) {
        if (!p.is_local || !Weighted(p)) continue;
        const double norm = CCWeightedNorm(p.cc.data(), p.weight.data(), cc.NumLags(),
                                           cc.DtLag());
        MFEM_VERIFY(norm > 0.0 && std::isfinite(norm),
            "inversion.cc_pair_normalize: the observed correlation of pair " << name(p.a)
            << " -- " << name(p.b) << " is zero (or not finite) wherever weight_CC is "
            "not, so it has no shape to normalise. Weight the pair zero throughout, or "
            "leave it out of the file");
    }
}

// The floor is set by what the transform can resolve, not by the other pairs:
// |C_AB[k]| <= dt |u_A| |u_B| (Cauchy-Schwarz), so |C_syn| <= dt |u_A| |u_B|
// sqrt(sum_k w[k] dt_lag), and a correlation within a hundred epsilons of that
// bound is the transform's rounding, whose direction is noise. A floor
// relative to the largest pair would need a reduction over every rank's pairs
// and would leave out the distant pairs a shot rightly holds at 1e-6 of its
// nearest.
//
// Such a pair is left out of J and of the adjoint, not given a term: its
// direction, and so 1 - cos, is undefined and has no gradient, and a constant
// in its place would not make J continuous where the synthetic comes back
// either. normalized_correlation leaves out a silent trace the same way.
// Unlike that one it is warned about (WarnSkipped): a pair that is in the
// file and in no J is something the user should know of.
void CCPairMisfit::SetUnit(size_t m, const std::vector<real_t>& c_syn,
                           const std::vector<double>& energy, int& skipped) {
    const CCPair& p = Data().Pairs()[m];
    const int n_lag = Data().NumLags();
    const real_t dt_lag = Data().DtLag();
    unit_[m] = CCUnitCorrelation();
    if (!Weighted(p)) return;   // in no J, as in the plain misfit
    double wsum = 0.0;
    for (int k = 0; k < n_lag; ++k) wsum += p.weight[k];
    const double bound = static_cast<double>(Data().Dt())
                       * std::sqrt(energy[p.a] * energy[p.b])
                       * std::sqrt(wsum * static_cast<double>(dt_lag));
    const double floor =
        100.0 * static_cast<double>(std::numeric_limits<real_t>::epsilon()) * bound;
    if (!unit_[m].Set(c_syn.data(), p.weight.data(), n_lag, dt_lag, floor) && own_[p.a]) {
        ++skipped;
    }
}

void CCPairMisfit::WarnSkipped(int skipped) {
    int total = 0;
    MPI_Allreduce(&skipped, &total, 1, MPI_INT, MPI_SUM, comm_);
    if (total == 0 || warned_) return;
    warned_ = true;
    int rank = 0;
    MPI_Comm_rank(comm_, &rank);
    if (rank == 0) {
        std::cerr << "WARNING: inversion.cc_pair_normalize: " << total << " pair(s) of "
                  << Data().NumPairs() << " have a synthetic correlation at the rounding "
                  "level of its transform (their traces are silent, or their weight_CC "
                  "window misses them), so it has no shape; they are left out of the "
                  "misfit and the adjoint sources.\n";
    }
}

bool CCPairMisfit::OnThisSide(const CCEndpoint& e) const {
    return !split_ || RecordsIn(e, domain_);
}

std::vector<AdjointPoint> CCPairMisfit::Points() const {
    std::vector<AdjointPoint> out;
    std::set<StationKey> seen;
    for (const auto& e : Data().Endpoints()) {
        if (!OnThisSide(e) || !seen.insert(KeyOf(e)).second) continue;
        out.push_back({e.receiver, e.channel, e.position,
                       IsVectorObservedType(e.channel) ? e.position.Size() : 1, e.das});
    }
    return out;
}

// Traces come from ExchangeTraces, never from rec.Data(): a pair's two
// stations may live on different ranks, and a non-local receiver holds no
// samples. See CC_FWI_PLAN.md trap 6.
std::vector<const real_t*> CCPairMisfit::Traces(
        const std::vector<const ReceiverArray*>& arrays,
        std::vector<TraceBundle>& keep, const char* which) {
    const auto& endpoints = Data().Endpoints();

    // (array, channel, name) -> receiver id, and which endpoints this rank
    // records on this side (arrays[0] is this side's own).
    std::vector<std::map<StationKey, int>> id_of(arrays.size());
    std::set<StationKey> own_local;
    for (size_t k = 0; k < arrays.size(); ++k) {
        if (!arrays[k]) continue;
        for (const auto& entry : arrays[k]->GetAllReceivers()) {
            for (const auto& rec : entry.second) {
                const StationKey key{rec.Name(), static_cast<int>(entry.first)};
                id_of[k][key] = rec.Id();
                if (k == 0 && rec.IsLocal()) own_local.insert(key);
            }
        }
    }
    own_.assign(endpoints.size(), 0);
    for (size_t i = 0; i < endpoints.size(); ++i) {
        own_[i] = OnThisSide(endpoints[i]) && own_local.count(KeyOf(endpoints[i]));
    }
    std::vector<char> need(endpoints.size(), 0);
    for (const auto& p : Data().Pairs()) {
        if (Held(p)) need[p.a] = need[p.b] = 1;
    }

    // One exchange per (array, channel), every rank in the same order, each
    // asking only for what it needs.
    std::vector<const real_t*> out(endpoints.size(), nullptr);
    for (size_t k = 0; k < arrays.size(); ++k) {
        if (!arrays[k]) continue;
        std::set<int> channels;
        for (const auto& rc : Data().RecordingList()) {
            channels.insert(static_cast<int>(rc.second));
        }
        for (int ch : channels) {
            const auto type = static_cast<ReceiverType>(ch);
            std::vector<int> want;
            std::vector<size_t> who;
            for (size_t i = 0; i < endpoints.size(); ++i) {
                if (!need[i] || static_cast<int>(endpoints[i].channel) != ch) continue;
                const auto it = id_of[k].find(KeyOf(endpoints[i]));
                if (it == id_of[k].end()) continue;
                want.push_back(it->second);
                who.push_back(i);
            }
            keep.push_back(arrays[k]->ExchangeTraces(type, want));
            for (size_t j = 0; j < who.size(); ++j) {
                out[who[j]] = keep.back().Trace(want[j], endpoints[who[j]].component);
            }
        }
    }
    for (size_t i = 0; i < endpoints.size(); ++i) {
        if (!need[i]) continue;
        const auto& e = endpoints[i];
        MFEM_VERIFY(out[i] != nullptr,
            "cc_pair: no " << which << " trace for CC endpoint "
            << e.receiver << "/" << ObservedChannelName(e.channel)
            << " component " << e.component
            << " (no matching receiver, or owned by no rank)");
    }
    return out;
}

// Sized for the lag window, not the whole axis: the pairs' correlations and the
// kernels' both fit in nt + max_lag.
std::unique_ptr<CrossCorrelation> CCPairMisfit::MakeTransform() const {
    const int nt = Data().NumSamples();
    const int start = Data().LagStart();
    const int max_lag = std::max(std::abs(start), std::abs(start + Data().NumLags() - 1));
    return std::make_unique<CrossCorrelation>(
        nt, CrossCorrelation::RequiredTransformLength(nt, max_lag));
}

double CCPairMisfit::AddPair(const CCPair& p, const std::vector<real_t>& dC,
                             double J) const {
    // A pair straddling two ranks (or sides) is held by both; only a's
    // recorder adds to J so the reduction cannot count it twice.
    if (!own_[p.a]) return J;
    if (p.noise) return J + p.noise->Misfit(dC.data(), nullptr);
    const real_t dt_lag = Data().DtLag();
    const int n_lag = Data().NumLags();
    for (int k = 0; k < n_lag; ++k) {
        J += 0.5 * p.weight[k] * dC[k] * dC[k] * dt_lag;
    }
    return J;
}

double CCPairMisfit::Evaluate(const ReceiverArray& receivers, double&) {
    const auto& pairs = Data().Pairs();
    const int n_lag = Data().NumLags();
    const int nt = Data().NumSamples();

    // Only the traces this rank's pairs touch, from their owners. A station
    // used by several pairs is transformed once, which is the point of
    // caching spectra.
    std::vector<TraceBundle> keep;
    const auto traces = Traces({&receivers, peer_}, keep, "forward");
    transform_ = MakeTransform();
    trace_handle_.assign(traces.size(), -1);
    for (size_t i = 0; i < traces.size(); ++i) {
        if (traces[i]) trace_handle_[i] = transform_->AddSignal(traces[i], nt);
    }

    residuals_.assign(pairs.size(), {});
    const bool normalize = opt_.cc_normalize;
    std::vector<double> energy;
    if (normalize) {
        CheckObserved();
        energy = Energies(traces, nt);
    }
    unit_.assign(normalize ? pairs.size() : 0, {});
    unit_residual_.assign(unit_.size(), {});
    int skipped = 0;
    double J = 0.0;
    for (size_t m = 0; m < pairs.size(); ++m) {
        const auto& p = pairs[m];
        if (!Held(p)) continue;
        std::vector<real_t> c_syn(static_cast<size_t>(n_lag), 0.0);
        transform_->Correlate(trace_handle_[p.a], trace_handle_[p.b], Data().LagStart(),
                              n_lag, Data().Dt(), c_syn.data());
        auto& dC = residuals_[m];
        dC.resize(static_cast<size_t>(n_lag));
        for (int k = 0; k < n_lag; ++k) dC[k] = c_syn[k] - p.cc[k];
        if (!normalize) {
            J = AddPair(p, dC, J);
            continue;
        }
        SetUnit(m, c_syn, energy, skipped);
        if (unit_[m].Empty()) continue;
        const double obs_norm = CCWeightedNorm(p.cc.data(), p.weight.data(), n_lag,
                                               Data().DtLag());
        auto& r = unit_residual_[m];
        r.resize(static_cast<size_t>(n_lag));
        const double term =
            unit_[m].Residual(p.cc.data(), obs_norm, p.weight.data(), r.data());
        if (own_[p.a]) J += term;
    }
    if (normalize) WarnSkipped(skipped);
    return J;
}

// dC' = du_A * u_B + u_A * du_B, first order in du. Its adjoint source is the
// ordinary cc_pair one of a residual dC', taken against the background traces
// u -- the partner trace in g_A and g_B is u, never du. Correlating Born
// against Born would give the second-order term du_A * du_B instead. With a
// noise model the term is quadratic in the residual too (whitening and the
// low-rank jitter term are both linear maps), so it is dC'^T H_d dC' / 2.
// Normalised, the residual's change is dr = P dC' / |C| about the background
// correlation C, the term 1/2 |dr|^2, and the adjoint that of dr
// (CCUnitCorrelation.hpp) -- the plain misfit's convention with r in place of
// dC: J_lin is the Gauss-Newton quadratic alone, with no residual in it.
double CCPairMisfit::Linearize(const ReceiverArray& background,
                               const ReceiverArray& born, double&) {
    const auto& pairs = Data().Pairs();
    const int n_lag = Data().NumLags();
    const int lag_start = Data().LagStart();
    const real_t dt = Data().Dt();
    const int nt = Data().NumSamples();

    std::vector<TraceBundle> keep;
    const auto u = Traces({&background, peer_}, keep, "background");
    const auto du = Traces({&born, peer_born_}, keep, "Born");

    // The background traces are registered under the handles PrepareAdjoint
    // reads, so the adjoint correlates against u.
    transform_ = MakeTransform();
    trace_handle_.assign(u.size(), -1);
    std::vector<int> born_handle(du.size(), -1);
    for (size_t i = 0; i < u.size(); ++i) {
        if (u[i]) trace_handle_[i] = transform_->AddSignal(u[i], nt);
        if (du[i]) born_handle[i] = transform_->AddSignal(du[i], nt);
    }

    residuals_.assign(pairs.size(), {});
    const bool normalize = opt_.cc_normalize;
    std::vector<double> energy;
    if (normalize) {
        CheckObserved();
        energy = Energies(u, nt);
    }
    unit_.assign(normalize ? pairs.size() : 0, {});
    unit_residual_.assign(unit_.size(), {});
    int skipped = 0;
    std::vector<real_t> part(static_cast<size_t>(n_lag));
    double J = 0.0;
    for (size_t m = 0; m < pairs.size(); ++m) {
        const auto& p = pairs[m];
        if (!Held(p)) continue;
        auto& dC = residuals_[m];
        dC.assign(static_cast<size_t>(n_lag), real_t{0});
        transform_->Correlate(born_handle[p.a], trace_handle_[p.b], lag_start, n_lag,
                              dt, dC.data());
        transform_->Correlate(trace_handle_[p.a], born_handle[p.b], lag_start, n_lag,
                              dt, part.data());
        for (int k = 0; k < n_lag; ++k) dC[k] += part[k];
        if (!normalize) {
            J = AddPair(p, dC, J);
            continue;
        }
        // The background's own correlation, whose norm and direction the
        // linearised residual dr = P dC / |C| is taken about.
        transform_->Correlate(trace_handle_[p.a], trace_handle_[p.b], lag_start, n_lag,
                              dt, part.data());
        SetUnit(m, part, energy, skipped);
        if (unit_[m].Empty()) continue;
        auto& dr = unit_residual_[m];
        dr.resize(static_cast<size_t>(n_lag));
        const double term = unit_[m].Linearize(dC.data(), p.weight.data(), dr.data());
        if (own_[p.a]) J += term;
    }
    if (normalize) WarnSkipped(skipped);
    return J;
}

// =============================================================================
// Adjoint density
//
//   g_A[n] = dt_lag * sum_j w[j] dC[j] u_B[n + (lag_start + j)]
//   g_B[n] = dt_lag * sum_j w[j] dC[j] u_A[n - (lag_start + j)]
//
// g_A is a correlation of the weighted residual against the *partner* trace,
// evaluated at lag n + lag_start. g_B is a convolution, so the residual is
// time-reversed to turn it into a correlation, which shifts the lag origin to
// -(lag_start + n_lag - 1).
//
// Both are then restricted to [0, T]: the bare kernel has support [-T, 2T]
// (notes, Remark 2/4) and only its [0,T] part multiplies a non-zero du.
//
// A station takes ONE multi-column source, one column per component. Every
// endpoint at that station contributes -- from different pairs, and from both
// ends of an autocorrelation (C12) -- so contributions accumulate before the
// pipeline runs, not after. Only stations this rank records are kept: a pair
// split across ranks is held by both owners, each adding its own end.
// =============================================================================

void CCPairMisfit::PrepareAdjoint(int nt, real_t dt) {
    MFEM_VERIFY(transform_,
        "cc_pair: ComputeResidual() must run before BuildAdjointSources()");
    const auto& endpoints = Data().Endpoints();
    const auto& pairs = Data().Pairs();
    const int n_lag = Data().NumLags();
    const int lag_start = Data().LagStart();
    const real_t dt_lag = Data().DtLag();
    dt_ = dt;

    const std::vector<AdjointPoint> points = Points();
    std::map<StationKey, int> point_of;
    for (size_t i = 0; i < points.size(); ++i) {
        point_of[{points[i].name, static_cast<int>(points[i].channel)}] =
            static_cast<int>(i);
    }
    density_.clear();
    for (size_t i = 0; i < endpoints.size(); ++i) {
        if (!own_[i]) continue;
        const int k = point_of.at(KeyOf(endpoints[i]));
        density_[k].SetSize(nt, points[k].ncomp);
        density_[k] = 0.0;
    }

    CrossCorrelation& cc = *transform_;
    std::vector<real_t> scratch(static_cast<size_t>(nt));

    // Correlate the residual against the partner's trace at lags
    // `n + lag_offset`, n = 0..nt, and add that to the endpoint's column. The
    // part of the range outside the pair's support is zero: the bound is
    // real, not a formality -- a narrow lag window puts most of [0,T] outside
    // it, and CrossCorrelation refuses out-of-support requests rather than
    // quietly returning zeros.
    auto add = [&](const CCEndpoint& e, int h_res, int h_trace, int lag_offset) {
        std::fill(scratch.begin(), scratch.end(), real_t{0});
        const int lo = std::max(0, -lag_offset - n_lag + 1);
        const int hi = std::min(nt, nt - lag_offset);
        if (lo < hi) {
            cc.Correlate(h_res, h_trace, lo + lag_offset, hi - lo, dt_lag,
                         scratch.data() + lo);
        }
        DenseMatrix& g = density_[point_of.at(KeyOf(e))];
        for (int n = 0; n < nt; ++n) g(n, e.component) += scratch[n];
    };

    // The residual's spectrum, one at a time: it is read for its pair's end
    // alone, and a shot has as many pairs as stations squared.
    const std::vector<real_t> none(1);
    const int h_res = cc.AddSignal(none.data(), 1);

    for (size_t m = 0; m < pairs.size(); ++m) {
        const auto& dC = residuals_[m];
        if (dC.empty()) continue;          // this rank does not hold the pair
        const auto& p = pairs[m];
        // Normalised, a pair with no unit correlation is in no J.
        if (opt_.cc_normalize && unit_residual_[m].empty()) continue;

        // dJ/d(dC) / dt_lag is what enters both kernels: w * dC for the
        // plain misfit, since J carries the weight and a dt_lag the kernels
        // put back; the noise model's gradient, which has no dt_lag of its
        // own, divided by it, for the likelihood; and w P r / |C_syn|, r the
        // normalised residual (or dr), for the normalised misfit.
        std::vector<real_t> wres(static_cast<size_t>(n_lag));
        if (opt_.cc_normalize) {
            unit_[m].Adjoint(unit_residual_[m].data(), p.weight.data(), wres.data());
        } else if (p.noise) {
            p.noise->Misfit(dC.data(), wres.data());
            for (int k = 0; k < n_lag; ++k) wres[k] /= dt_lag;
        } else {
            for (int k = 0; k < n_lag; ++k) wres[k] = p.weight[k] * dC[k];
        }
        // misfit_scale goes in here, before the correlations, not at the end
        // of the pipeline: dC times a trace times dt_lag / n_fft is a product
        // of small numbers, and a Gauss-Newton dC of a small J v (1e-15 m/s
        // against a 1e-9 background) put it near 1e-38, where a single
        // build's floats are subnormal and lose their digits -- 1.6% to 3.7%
        // on every kernel of an attenuating cc_pair gn_hvp.
        for (int k = 0; k < n_lag; ++k) {
            wres[k] = static_cast<real_t>(static_cast<double>(wres[k]) * opt_.scale);
        }

        // g_A at station A, from the trace at B, and g_B from the one at A.
        if (own_[p.a]) {
            cc.SetSignal(h_res, wres.data(), n_lag);
            add(endpoints[p.a], h_res, trace_handle_[p.b], lag_start);
        }
        if (own_[p.b]) {
            const std::vector<real_t> wrev(wres.rbegin(), wres.rend());
            cc.SetSignal(h_res, wrev.data(), n_lag);
            add(endpoints[p.b], h_res, trace_handle_[p.a], -lag_start - n_lag + 1);
        }
    }

    // Negated: `dC` is syn - obs (the notes' sign, and what J and the QC dump
    // report), so g is +dJ/d(syn), and the density is -dJ/d(syn) as the
    // trace misfits' is. And tapered here: cc_pair's J is built on the lag
    // axis, so there is no trace-domain data weight to fold the taper into.
    const std::vector<real_t> taper = opt_.TaperWindow(nt);
    for (auto& entry : density_) {
        DenseMatrix& g = entry.second;
        for (int c = 0; c < g.Width(); ++c) {
            for (int n = 0; n < nt; ++n) g(n, c) = -g(n, c) * taper[n];
        }
    }
}

AdjointDensity CCPairMisfit::Density(int i) const {
    const auto it = density_.find(i);
    MFEM_VERIFY(it != density_.end(), "cc_pair: no adjoint density at point " << i
                << ", whose source this rank holds and whose station it does not");
    return {it->second, dt_, real_t(1), 1.0};   // misfit_scale is in it already
}

}  // namespace SEM
