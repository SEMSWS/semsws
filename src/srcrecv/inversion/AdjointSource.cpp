// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSource.cpp
 * @brief Adjoint source construction for FWI
 */

#include "srcrecv/AdjointSource.hpp"
#include "CCPairMisfit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

AdjointSource::AdjointSource(ParFiniteElementSpace* fes, MPI_Comm comm,
                             DomainType domain,
                             const std::string& misfit_type)
    : fes_(fes), comm_(comm), misfit_type_(misfit_type),
      misfit_(CreateMisfit(misfit_type, options_, comm, domain)) {}

AdjointSource::~AdjointSource() = default;

void AdjointSource::SetAdjointTaper(bool enabled, real_t fraction) {
    MFEM_VERIFY(fraction >= real_t(0) && fraction < real_t(0.5),
                "AdjointSource: adjoint taper fraction must be in [0, 0.5), got "
                << fraction);
    options_.taper_enabled = enabled;
    options_.taper_fraction = fraction;
}

void AdjointSource::SetMisfitScale(double scale) {
    MFEM_VERIFY(std::isfinite(scale) && scale > 0,
        "AdjointSource: misfit_scale must be positive and finite, got " << scale);
    options_.scale = scale;
}

void AdjointSource::SetEnergyFloor(real_t rel) {
    MFEM_VERIFY(rel >= real_t(0) && rel < real_t(1),
                "energy_floor_rel must be in [0, 1), got " << rel);
    options_.energy_floor_rel = rel;
}

void AdjointSource::SetVanRossum(real_t tau, bool polarity_split, bool self_normalize,
                                 real_t amplitude_weight, bool per_window) {
    MFEM_VERIFY(tau > real_t(0), "vanrossum_tau must be positive");
    MFEM_VERIFY(amplitude_weight >= real_t(0),
                "vanrossum_amplitude_weight must be non-negative");
    options_.vanrossum_tau = tau;
    options_.vanrossum_split = polarity_split;
    options_.vanrossum_self = self_normalize;
    options_.vanrossum_amp_weight = amplitude_weight;
    options_.vanrossum_per_window = per_window;
}

void AdjointSource::SetCCPairNormalize(bool on) {
    MFEM_VERIFY(!on || misfit_type_ == "cc_pair",
        "AdjointSource: cc_pair_normalize is cc_pair's, not '" << misfit_type_ << "'s");
    options_.cc_normalize = on;
}

void AdjointSource::SetTypeScale(ReceiverType type, real_t scale) {
    MFEM_VERIFY(misfit_->TakesTypeScale() || scale == real_t(1),
        "AdjointSource: a per-type data weight is defined for l2_waveform "
        "only, not for '" << misfit_type_ << "'");
    MFEM_VERIFY(std::isfinite(scale) && scale > 0,
        "AdjointSource: a data-type weight must be positive and finite, got "
        << scale);
    options_.type_scale[type] = scale;
}

void AdjointSource::SetObservedData(const ObservedData& observed) {
    observed_ = &observed;
    misfit_->SetObserved(observed);
}

void AdjointSource::SetCCObservedData(const CCObservedData& cc, bool split_by_domain) {
    misfit_->SetCCObserved(cc, split_by_domain);
}

CCPairMisfit& AdjointSource::CC() const {
    auto* cc = dynamic_cast<CCPairMisfit*>(misfit_.get());
    MFEM_VERIFY(cc, "AdjointSource: misfit_type '" << misfit_type_ << "' has no pairs");
    return *cc;
}

void AdjointSource::SetCCPeer(const ReceiverArray* background,
                              const ReceiverArray* born) {
    CC().SetPeer(background, born);
}

void AdjointSource::CheckCCObserved() const { CC().CheckObserved(); }

const std::vector<std::vector<real_t>>& AdjointSource::CCResiduals() const {
    return CC().Residuals();
}

bool AdjointSource::CCCounted(int m) const { return CC().Counted(m); }

// =============================================================================
// Forward receivers at the misfit's points
// =============================================================================

std::unique_ptr<ReceiverArray> AdjointSource::CreateForwardReceivers(
    const ParFiniteElementSpace& fes, MPI_Comm comm,
    DomainType domain, int nt, real_t dt) {
    auto receivers = std::make_unique<ReceiverArray>(fes, comm, domain);
    for (const auto& p : misfit_->Points()) {
        if (p.das) {
            receivers->AddDasChannel(p.das, p.channel);
        } else {
            receivers->AddReceiver(p.name, p.position, p.channel);
        }
    }
    receivers->Setup(nt, dt);
    return receivers;
}

// =============================================================================
// Residuals
// =============================================================================

double AdjointSource::Reduce(double local, double local_l2) {
    MPI_Allreduce(&local, &misfit_value_, 1, MPI_DOUBLE, MPI_SUM, comm_);
    MPI_Allreduce(&local_l2, &l2_misfit_value_, 1, MPI_DOUBLE, MPI_SUM, comm_);
    misfit_value_ *= options_.scale;   // the L2 sidecar stays in the data's units
    return misfit_value_;
}

double AdjointSource::ComputeResidual(const ReceiverArray& receivers) {
    double l2 = 0.0;
    const double J = misfit_->Evaluate(receivers, l2);
    return Reduce(J, l2);
}

double AdjointSource::ComputeLinearizedResidual(const ReceiverArray& background,
                                                const ReceiverArray& born) {
    double l2 = 0.0;
    const double J = misfit_->Linearize(background, born, l2);
    return Reduce(J, l2);
}

DenseMatrix AdjointSource::LinearizedDataGradient(int i) const {
    MFEM_VERIFY(observed_, "LinearizedDataGradient is for the trace misfits");
    const auto& obs = observed_->GetReceivers()[i];
    DenseMatrix g;
    if (!obs.is_local) return g;
    g.SetSize(obs.num_samples, obs.ncomp);
    g = 0.0;
    const AdjointDensity d = misfit_->Density(i);   // -dJ/d(dd)
    const double s = d.type_weight * d.scale;
    for (int c = 0; c < d.w.Width(); ++c) {
        for (int t = 0; t < d.w.Height(); ++t) {
            g(t, c) = static_cast<real_t>(-s * d.w(t, c));
        }
    }
    return g;
}

// =============================================================================
// Adjoint sources: the misfit's density through the adjoint pipeline
// =============================================================================

void AdjointSource::BuildAdjointSources(int nt, real_t dt,
                                        const ReceiverArray& receivers) {
    misfit_->PrepareAdjoint(nt, dt);

    std::map<std::pair<std::string, ReceiverType>, const ReceiverData*> stations;
    for (const auto& entry : receivers.GetAllReceivers()) {
        for (const auto& rd : entry.second) stations[{rd.Name(), entry.first}] = &rd;
    }

    // One adjoint source per point, the transpose of what it records. A
    // station's SingleForceSource injects each column of a multi-component
    // STF as a separate spatial-direction force, so a vector channel produces
    // a proper vector adjoint force; a DAS channel's GaugeForceSource injects
    // its scalar STF as the point forces of its gauge.
    const auto points = misfit_->Points();
    std::vector<const ReceiverData*> recorded(points.size());
    sources_ = std::make_unique<PointSourceCollection>(fes_, comm_);
    for (size_t i = 0; i < points.size(); ++i) {
        const auto it = stations.find({points[i].name, points[i].channel});
        MFEM_VERIFY(it != stations.end(), "adjoint source: no station "
                    << points[i].name << " among the receivers");
        recorded[i] = it->second;
        if (it->second->Das()) {
            sources_->AddChannelForce(static_cast<int>(i), *it->second);
        } else {
            sources_->AddStationForce(static_cast<int>(i), *it->second);
        }
    }
    sources_->Setup();

    // The density is the owner's; the ranks that hold the rest of a gauge are
    // sent its STF, point to point, in the order every rank knows.
    constexpr int kTag = 7402;
    std::vector<MPI_Request> requests;
    std::vector<std::pair<int, std::unique_ptr<DenseMatrix>>> incoming;
    for (size_t i = 0; i < points.size(); ++i) {
        const ReceiverData& rec = *recorded[i];
        if (!rec.IsLocal()) {
            if (rec.Das() && !rec.LocalPoints().empty()) {
                auto stf = std::make_unique<DenseMatrix>(nt + 1, points[i].ncomp);
                requests.emplace_back();
                MPI_Irecv(stf->GetData(), stf->Height() * stf->Width(),
                          MPITypeMap<real_t>::mpi_type, rec.OwnerRank(), kTag, comm_,
                          &requests.back());
                incoming.emplace_back(static_cast<int>(i), std::move(stf));
            }
            continue;
        }
        const AdjointDensity d = misfit_->Density(static_cast<int>(i));
        auto stf = std::make_unique<DenseMatrix>(nt + 1, points[i].ncomp);
        *stf = 0.0;
        for (int c = 0; c < d.w.Width(); ++c) {
            ApplyAdjointPipeline(d, c, points[i].channel, *stf);
        }
        for (int r : rec.PartRanks()) {
            requests.emplace_back();
            MPI_Isend(stf->GetData(), stf->Height() * stf->Width(),
                      MPITypeMap<real_t>::mpi_type, r, kTag, comm_, &requests.back());
        }
        incoming.emplace_back(static_cast<int>(i), std::move(stf));
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    for (auto& [i, stf] : incoming) {
        sources_->SetSTF(i, SourceTimeFunction(*stf, dt));
    }
}

double AdjointSource::ObservedEnergy(ReceiverType type) const {
    MFEM_VERIFY(observed_, "ObservedData not set before ObservedEnergy()");
    // Under the end taper J is weighed with (MisfitOptions::TaperWindow), so
    // that the type weight is the inverse of the energy J measures.
    double local = 0.0;
    for (const auto& obs : observed_->GetReceivers()) {
        if (!obs.is_local || obs.type != type) continue;
        const std::vector<real_t> taper = options_.TaperWindow(obs.num_samples);
        for (int c = 0; c < obs.ncomp; ++c) {
            for (int t = 0; t < obs.num_samples; ++t) {
                const double d = obs.data(t, c);
                local += 0.5 * taper[t] * d * d * obs.dt;
            }
        }
    }
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return total;
}

// =============================================================================
// Adjoint pipeline: time operator -> time-reverse -> negate
// =============================================================================

void AdjointSource::ApplyAdjointPipeline(const AdjointDensity& d, int c,
                                         ReceiverType recv_type, DenseMatrix& stf) const {
    // No taper here — see MisfitOptions::TaperWindow. The density already
    // carries whatever weighting J was computed with, which is what keeps the
    // result the exact gradient of the reported misfit.

    // Apply the time-operator dual to (δm/δu) for each receiver-measurement type.
    // See ApplyTimeOperator's comment for the full table.
    //
    // Sign contract, and it is easy to get backwards: the density is
    // **-δJ/δm**, not +δJ/δm. The negation below is what converts it into the
    // forcing the adjoint sweep needs.
    //
    // One sample longer than the record. A VEL or ACC sample at the record's
    // last index nt-1 reads the state of index nt, the one the step after the
    // record would start from (u + dt v + dt^2/2 a: v and a at nt-1 are
    // (u[nt] - u[nt-2]) / 2dt and (u[nt] - 2u[nt-1] + u[nt-2]) / dt^2
    // exactly). That state depends on the model like any other, so the
    // derivative operators are transposed onto it too: the density is
    // zero-extended to index nt and the time operator writes its output
    // there, which the backward sweep injects first (AdjointSimulation).
    const int obs_nt = d.w.Height();
    std::vector<real_t> processed(static_cast<size_t>(obs_nt) + 1, real_t(0));
    for (int t = 0; t < obs_nt; ++t) processed[t] = d.type_weight * d.w(t, c);
    if (!(pressure_identity_ && recv_type == ReceiverType::Pressure)) {
        ApplyTimeOperator(processed, d.dt, recv_type);
    }

    // Time-reverse and negate
    for (int t = 0; t < std::min(stf.Height(), obs_nt + 1); t++) {
        stf(t, c) = static_cast<real_t>(
            -static_cast<double>(processed[obs_nt - t]) * d.scale);
    }
}

// =============================================================================
// ApplyTimeOperator (public static helper, unit-testable in isolation)
// =============================================================================
//
// Math:
//   Forward wave eq. is for displacement u. Measured quantity m relates to u
//   by m = O[u] where O is the observation operator. The misfit J[m] pulls
//   back to δJ/δu = O^*[δJ/δm] where O^* is the L² adjoint of O (integration
//   by parts on the time axis).
//
//     m            O         δm/δu     O^* on w_adj = δJ/δm
//     ---------    -------   -------   ---------------------
//     DISP u       I         I         identity
//     VEL  u̇       d/dt      d/dt      -d/dt    (one IBP)
//     ACC  ü       d²/dt²    d²/dt²    +d²/dt²  (two IBPs)
//     PS   -φ̈      -d²/dt²   -d²/dt²   +d²/dt²  (two IBPs, sign from p=-φ̈)
//
// Boundary handling. O^* must be the *transpose* of O, not merely the same
// stencil. For the second derivative that means zero-extending the input
// (x[-1] = x[N] = 0) and writing an output at every index; D2 is symmetric, so
// that is its own transpose. Writing no output at t=0 and t=N-1, as this did,
// is the transpose of a different operator.
//
// The first derivative is the same: central and zero-extended, which is
// antisymmetric, so -D1 is its transpose. It used one-sided differences at the
// two ends, twice the transpose's value at the last sample. That sample
// reaches the kernel since the backward sweep injects the record's last two
// (CoupledAdjointSimulation::AdjointStep), and VEL then read O(dt^2) off.
//
// ApplyAdjointPipeline hands it the density one sample longer than the
// record, so that the output at index nt is the transpose's too.

void AdjointSource::ApplyTimeOperator(std::vector<real_t>& x, real_t dt,
                                       ReceiverType recv_type) {
    const int n = static_cast<int>(x.size());
    if (n < 2) return;

    const int derivative = ReceiverTypeInfoOf(recv_type).derivative;
    if (derivative == 2) {
        const real_t inv_dt2 = 1.0 / (dt * dt);
        std::vector<real_t> out(n, 0.0);
        for (int t = 0; t < n; ++t) {
            const real_t prev = (t > 0)     ? x[t - 1] : real_t(0);
            const real_t next = (t < n - 1) ? x[t + 1] : real_t(0);
            out[t] = (next - 2.0 * x[t] + prev) * inv_dt2;
        }
        x.swap(out);
    } else if (derivative == 1) {
        const real_t inv_2dt = 0.5 / dt;
        std::vector<real_t> out(n, 0.0);
        for (int t = 0; t < n; ++t) {
            const real_t prev = (t > 0)     ? x[t - 1] : real_t(0);
            const real_t next = (t < n - 1) ? x[t + 1] : real_t(0);
            out[t] = -(next - prev) * inv_2dt;
        }
        x.swap(out);
    }
    // Derivative 0 (displacement): identity -- no-op
}

}  // namespace SEM
