// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Misfit.hpp
 * @brief One misfit functional: its J, its adjoint density and its
 *        Gauss-Newton term.
 *
 * AdjointSource owns the receivers' and the adjoint sources' side of an
 * inversion -- where they sit, the time operator, the time reversal, the MPI
 * reductions -- and asks a Misfit for the rest. A new misfit is one
 * implementation, one line in CreateMisfit and one name in MisfitTypeNames().
 *
 * Two kinds of data exist. A misfit of the traces derives from TraceMisfit
 * (src/srcrecv/inversion/TraceMisfit.hpp) and says what one channel
 * contributes; cc_pair compares correlations between stations instead and
 * implements this interface directly (CCPairMisfit).
 */

#ifndef SEM_MISFIT_HPP
#define SEM_MISFIT_HPP

#include <mfem.hpp>
#include <mpi.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/Types.hpp"
#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"

namespace SEM {

using mfem::real_t;
using mfem::Vector;
using mfem::DenseMatrix;

/// What the config sets about a misfit; AdjointSource's setters document and
/// check each. Read by the misfit as it stands when J is computed.
struct MisfitOptions {
    bool taper_enabled = true;
    real_t taper_fraction = real_t(0.05);
    double scale = 1.0;
    real_t energy_floor_rel = real_t(0);
    real_t vanrossum_tau = real_t(1.0);
    bool vanrossum_split = true;
    bool vanrossum_self = false;
    real_t vanrossum_amp_weight = real_t(0);
    bool vanrossum_per_window = false;
    bool envelope_normalize = false;
    /// cc_pair: each pair's correlations divided by their own norms
    /// (CCUnitCorrelation.hpp).
    bool cc_normalize = false;
    std::map<ReceiverType, real_t> type_scale;

    /// The end taper as a per-sample data weight, all ones when disabled.
    std::vector<real_t> TaperWindow(int nt) const;
    real_t TypeScale(ReceiverType type) const {
        auto it = type_scale.find(type);
        return it == type_scale.end() ? real_t(1) : it->second;
    }
};

/// One station and channel: where the misfit's data are recorded and, in the
/// same order, where its adjoint sources are injected.
struct AdjointPoint {
    std::string name;
    ReceiverType channel = ReceiverType::Pressure;
    Vector position;
    int ncomp = 1;
    /// A DAS channel's gauge: recorded through it, and its adjoint source is
    /// its transpose, point forces at the gauge points. Null for a station.
    std::shared_ptr<const DasChannel> das;
};

/// The adjoint density at one point this rank owns: -dJ/dm(t) / dt, m the
/// recorded quantity, times `type_weight` and `scale`.
struct AdjointDensity {
    const DenseMatrix& w;     ///< [nt x ncomp]; empty: the point is left out
    real_t dt;                ///< sample interval of w
    real_t type_weight;       ///< the channel type's data weight
    double scale;             ///< what the pipeline still has to multiply by
};

class Misfit {
public:
    Misfit(const MisfitOptions& options, MPI_Comm comm) : opt_(options), comm_(comm) {}
    virtual ~Misfit() = default;

    /// The observed data; each misfit takes one of the two.
    virtual void SetObserved(const ObservedData&) {
        MFEM_ABORT("this misfit reads cross-correlations, not traces");
    }
    virtual void SetCCObserved(const CCObservedData&, bool /*split_by_domain*/) {
        MFEM_ABORT("this misfit reads traces, not cross-correlations");
    }

    virtual std::vector<AdjointPoint> Points() const = 0;

    /// This rank's share of J for the recorded `syn`; `l2` receives its share
    /// of the diagnostic L2 misfit. Collective.
    virtual double Evaluate(const ReceiverArray& syn, double& l2) = 0;

    /// This rank's share of 1/2 dd^T H_d dd, dd the Born traces and H_d the
    /// misfit's Gauss-Newton Hessian at `background`
    /// (AdjointSource::ComputeLinearizedResidual). Collective.
    virtual double Linearize(const ReceiverArray& background,
                             const ReceiverArray& born, double& l2) = 0;

    /// Called once before Density(), after either of the two above, whose
    /// adjoint density it makes ready; the run has `nt` steps of `dt`.
    virtual void PrepareAdjoint(int nt, real_t dt) = 0;
    /// The density at Points()[i], on the rank that records it.
    virtual AdjointDensity Density(int i) const = 0;

    /// Whether a per-type data weight is defined for this misfit.
    virtual bool TakesTypeScale() const { return false; }

protected:
    const MisfitOptions& opt_;
    MPI_Comm comm_;
};

/// The misfit `inversion.misfit_type` names (MisfitTypeNames()), holding on to
/// `options`; `domain` is the one its stations record. Refuses an unknown name.
std::unique_ptr<Misfit> CreateMisfit(const std::string& type, const MisfitOptions& options,
                                     MPI_Comm comm, DomainType domain);

}  // namespace SEM

#endif  // SEM_MISFIT_HPP
