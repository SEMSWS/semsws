// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CCPairMisfit.hpp
 * @brief misfit_type cc_pair: correlations between stations. Private to
 *        srcrecv/inversion.
 *
 *   C_AB[k] = dt * sum_n u_A[n] u_B[n+k]        (the dt factor is part of C)
 *   dC      = C_syn - C_obs                     (syn - obs, as in the L2 case)
 *   J       = 1/2 sum_pairs sum_k w[k] dC[k]^2 dt_lag
 *
 * or, when the bundle carries `noise_psd_CC`, each pair's term is its noise
 * model's Gaussian likelihood instead (CCNoiseModel.hpp): the residual
 * whitened by the background spectrum, with the jitter correction. That J is
 * chi^2/2 and has no dt_lag.
 *
 * or, with `inversion.cc_pair_normalize`, each pair's correlations divided by
 * their own weighted norms, so that only their shapes count:
 *
 *   r = C_syn/|C_syn| - C_obs/|C_obs|,  J = 1/2 sum_pairs |r|^2
 *
 * (CCUnitCorrelation.hpp). A pair weighted zero throughout is left out, as it
 * contributes nothing to the plain misfit either; one with weight and a zero
 * observed norm is refused (CheckObserved); one whose synthetic has no norm
 * above the rounding of its transform is left out with a warning (Evaluate).
 */

#ifndef SEM_CC_PAIR_MISFIT_HPP
#define SEM_CC_PAIR_MISFIT_HPP

#include "srcrecv/CCUnitCorrelation.hpp"
#include "srcrecv/CrossCorrelation.hpp"
#include "srcrecv/Misfit.hpp"
#include "srcrecv/TraceBundle.hpp"

#include <utility>

namespace SEM {

class CCPairMisfit : public Misfit {
public:
    CCPairMisfit(const MisfitOptions& options, MPI_Comm comm, DomainType domain)
        : Misfit(options, comm), domain_(domain) {}

    /// Keep only the endpoints `domain` records when `split_by_domain`: the
    /// coupled run's two sides.
    void SetCCObserved(const CCObservedData& cc, bool split_by_domain) override {
        cc_observed_ = &cc;
        split_ = split_by_domain;
    }
    /// The other side's stations (AdjointSource::SetCCPeer).
    void SetPeer(const ReceiverArray* background, const ReceiverArray* born) {
        peer_ = background;
        peer_born_ = born;
    }

    /// Distinct (station, channel) in first-seen endpoint order: a station
    /// correlated on several components yields several endpoints but one
    /// receiver and one multi-column source.
    std::vector<AdjointPoint> Points() const override;
    double Evaluate(const ReceiverArray& syn, double& l2) override;
    double Linearize(const ReceiverArray& background, const ReceiverArray& born,
                     double& l2) override;
    void PrepareAdjoint(int nt, real_t dt) override;
    AdjointDensity Density(int i) const override;

    /// With cc_pair_normalize: refuse a noise model, and a pair with weight
    /// whose observed correlation has no norm. Call once the rows are read
    /// (CCObservedData::FetchOwnedRows); a no-op otherwise.
    void CheckObserved() const;

    /// dC = C_syn - C_obs per pair (or, linearised, the change of C_syn),
    /// whichever misfit J is of.
    const std::vector<std::vector<real_t>>& Residuals() const { return residuals_; }
    bool Counted(int m) const { return own_[Data().Pairs()[m].a] != 0; }

private:
    const CCObservedData& Data() const {
        MFEM_VERIFY(cc_observed_, "cc_pair: CCObservedData not set");
        return *cc_observed_;
    }
    bool OnThisSide(const CCEndpoint& e) const;
    /// Whether this rank needs pair `p`: it records one of its endpoints.
    bool Held(const CCPair& p) const { return own_[p.a] || own_[p.b]; }
    /// Fill own_ from arrays[0] and return the traces this rank's held pairs
    /// need, per endpoint (null where none is), each fetched point to point
    /// from whichever of `arrays` records it. `keep` owns the fetched traces.
    std::vector<const real_t*> Traces(const std::vector<const ReceiverArray*>& arrays,
                                      std::vector<TraceBundle>& keep, const char* which);
    std::unique_ptr<CrossCorrelation> MakeTransform() const;
    /// J with this rank's share of one pair's residual `dC` added.
    double AddPair(const CCPair& p, const std::vector<real_t>& dC, double J) const;
    /// cc_pair_normalize: set pair m's unit synthetic from `c_syn`, the
    /// correlation of traces of energies `energy` (sum u^2, per endpoint),
    /// leaving it empty when `c_syn` has no norm above their rounding
    /// (counted in `skipped` where the pair is counted in J), or the pair is
    /// weighted zero throughout.
    void SetUnit(size_t m, const std::vector<real_t>& c_syn,
                 const std::vector<double>& energy, int& skipped);
    /// Warn once, on the root, of the pairs left out by SetUnit. Collective.
    void WarnSkipped(int skipped);

    DomainType domain_;
    const CCObservedData* cc_observed_ = nullptr;
    bool split_ = false;
    const ReceiverArray* peer_ = nullptr;
    const ReceiverArray* peer_born_ = nullptr;

    // Which endpoints this rank records on this side, rebuilt with each
    // residual. A pair is held by every rank that records one of its
    // endpoints and counted in J where the first one is, so a pair split
    // across ranks or sides is counted once.
    std::vector<char> own_;

    // Residual correlation per pair, [n_lag], empty unless this rank holds
    // the pair.
    std::vector<std::vector<real_t>> residuals_;

    // cc_pair_normalize: per pair, the synthetic's unit correlation, and the
    // residual the adjoint is taken of -- r, or dr when linearised. Empty
    // where this rank does not hold the pair or the pair is left out.
    std::vector<CCUnitCorrelation> unit_;
    std::vector<std::vector<real_t>> unit_residual_;
    bool warned_ = false;

    // Retained so the adjoint sources can reuse the cached trace spectra: g_A
    // correlates the residual against the *partner* trace.
    std::unique_ptr<CrossCorrelation> transform_;
    std::vector<int> trace_handle_;   // per endpoint, -1 where not needed

    std::map<int, DenseMatrix> density_;   // per point this rank records
    real_t dt_ = 0;
};

}  // namespace SEM

#endif  // SEM_CC_PAIR_MISFIT_HPP
