// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file TraceMisfit.hpp
 * @brief A misfit between observed and synthetic traces, channel by channel.
 *
 * Private to srcrecv/inversion. Each ObservedReceiver holds one physical
 * receiver x channel with ncomp components as columns of `data`/`weight`, and
 * is paired with the synthetic of the same (name, type), whose Data() has the
 * same shape.
 */

#ifndef SEM_TRACE_MISFIT_HPP
#define SEM_TRACE_MISFIT_HPP

#include "srcrecv/Misfit.hpp"

namespace SEM {

class TraceMisfit : public Misfit {
public:
    using Misfit::Misfit;

    void SetObserved(const ObservedData& observed) override { observed_ = &observed; }
    std::vector<AdjointPoint> Points() const override;
    double Evaluate(const ReceiverArray& syn, double& l2) override;
    double Linearize(const ReceiverArray& background, const ReceiverArray& born,
                     double& l2) override;
    void PrepareAdjoint(int nt, real_t dt) override;
    AdjointDensity Density(int i) const override;

protected:
    /// One local channel. `taper` is the end taper, part of the data weight.
    struct Channel {
        int index;
        const ObservedReceiver& obs;
        const std::vector<real_t>& taper;
    };
    /// Around the channel loop of Evaluate / Linearize; collective.
    virtual void Begin() {}
    virtual void End() {}
    /// Add the channel's J and diagnostic L2, and set `density` ([nt x ncomp]
    /// -dJ/ds / dt without the type weight and misfit_scale; left empty, the
    /// channel injects nothing).
    virtual void EvaluateChannel(const Channel& ch, const DenseMatrix& syn, double& J,
                                 double& l2, DenseMatrix& density) = 0;
    /// The same for the Gauss-Newton term along `born` at `syn`.
    virtual void LinearizeChannel(const Channel& ch, const DenseMatrix& syn,
                                  const DenseMatrix& born, double& J, double& l2,
                                  DenseMatrix& density) = 0;

    const ObservedData& Observed() const;

private:
    const ObservedData* observed_ = nullptr;
    std::vector<DenseMatrix> density_;   // per channel, empty where not local
};

// The data weight W(t) -------------------------------------------------------

/// out = W(t) in, the data weight at sample t applied to one sample of a
/// vector (a residual, or a trace) in x/y/z. W(t) is diag(w_c(t)) * taper(t)
/// for an ordinary channel. For a zne channel whose weight differs between Z, N
/// and E it is R^T diag(w(t)) R * taper(t), R the station's rows up, north,
/// east: the vector is rotated into Z/N/E, weighted there and rotated back, so
/// that a^T W b = sum_c w_c (R a)_c (R b)_c, the weighted inner product in the
/// frame the weights were written in. Symmetric, so the adjoint of a misfit
/// built on it is W applied to the same vector.
void ApplyWeight(const ObservedReceiver& obs, int t, real_t taper_t,
                 const real_t* in, real_t* out);

/// Component c of row t of an x/y/z block, in the frame the channel's weights
/// are written in: x/y/z itself, or Z/N/E (R x) for a channel whose weight
/// differs between Z, N and E, so each weight column meets its own component.
real_t InWeightFrame(const ObservedReceiver& obs, const DenseMatrix& X, int t, int c);

/// Add g (length nt), a derivative with respect to component c in the weight
/// frame, into the x/y/z columns of `out`: R^T e_c g for a Z/N/E channel.
void AddFromWeightFrame(const ObservedReceiver& obs, const std::vector<real_t>& g,
                        int nt, int c, DenseMatrix& out);

/// a^T W(t) b for one sample, accumulated in double.
double WeightedDot(const ObservedReceiver& obs, int t, real_t taper_t,
                   const real_t* a, const real_t* b);

// inversion.energy_floor_rel -------------------------------------------------

/// Which channels an energy-normalised misfit leaves out, from the observed
/// data alone; see AdjointSource::SetEnergyFloor.
class EnergyFloor {
public:
    /// Computed once, on the first call after the floor was set; reports on
    /// rank 0 what it leaves out. Collective.
    void Ensure(const ObservedData& observed, const MisfitOptions& opt, MPI_Comm comm);

    bool SkipReceiver(int i) const { return rel_ > 0 && skip_joint_[i]; }
    /// Component c of channel i in the weights' frame: x/y/z itself, or Z, N
    /// and E for a channel weighted per Z, N and E -- the frame its energy, and
    /// the shot's largest, are taken in.
    bool SkipComponent(int i, int c) const;
    /// The floor times the shot's largest component energy; 0 without one.
    double ComponentFloor() const { return comp_abs_; }

private:
    real_t rel_ = real_t(0);
    double comp_abs_ = 0.0;
    std::vector<std::vector<char>> skip_comp_;
    std::vector<char> skip_joint_;
};

// Implementations, one file each; see CreateMisfit ---------------------------
std::unique_ptr<Misfit> MakeL2WaveformMisfit(const MisfitOptions&, MPI_Comm);
std::unique_ptr<Misfit> MakeNormalizedCorrelationMisfit(const MisfitOptions&, MPI_Comm);
std::unique_ptr<Misfit> MakeVanRossumMisfit(const MisfitOptions&, MPI_Comm);
std::unique_ptr<Misfit> MakeEnvelopeMisfit(const MisfitOptions&, MPI_Comm);

}  // namespace SEM

#endif  // SEM_TRACE_MISFIT_HPP
