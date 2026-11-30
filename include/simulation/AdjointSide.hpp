// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSide.hpp
 * @brief One wave field's part of an adjoint run
 *
 * The single-domain adjoint has one side; the coupled one has two, the fluid
 * and the solid, stepped together. What a side does alone is here once: its
 * stations and misfit, its checkpoints, its adjoint state and attenuation
 * memory, and the accumulation of its kernel. How the sides' states advance,
 * and which kernels are written where, is each simulation's own.
 */

#ifndef SEM_ADJOINT_SIDE_HPP
#define SEM_ADJOINT_SIDE_HPP

#include "config/YamlConfig.hpp"
#include "fwi/CheckpointStorage.hpp"
#include "fwi/SensitivityKernel.hpp"
#include "operator/Operator.hpp"
#include "simulation/Scales.hpp"
#include "srcrecv/AdjointSource.hpp"

#include <memory>
#include <string>
#include <vector>

namespace SEM {

struct AdjointSide;

/// What the sides of one shot's adjoint run share.
struct AdjointRun {
    const YamlConfig& cfg;
    MPI_Comm comm;
    int dim;
    int nt;
    real_t dt;
    real_t t0;
    const Scales& scales;
    mfem::ParMesh& station_mesh;  ///< what the stations are placed against
    std::string kernel_dir;
    std::string report_dir;       ///< where stations outside the mesh are listed
    std::vector<AdjointSide*> sides;

    /// The sides as each channel belongs to one: several share one bundle.
    bool Split() const { return sides.size() > 1; }

    /// cc_pair: the one correlation table every side reads.
    std::unique_ptr<CCObservedData> cc = nullptr;

    double misfit = 0.0;
    double l2_misfit = 0.0;       ///< diagnostic (AdjointSource::L2MisfitValue)
    double synthetic_write_s = 0.0;
    int    synthetic_writes = 0;

    /// Load the observed data of every side and build its stations. `record`:
    /// they record a time loop, on the device when there is one.
    void SetupData(bool record);

    /// inversion.data_weighting: observed_energy -- each data type divided by
    /// the energy of its own observed traces (eq. 13 of Cao et al. 2022, one
    /// weight per type), so that pressure and particle motion, orders of
    /// magnitude apart, enter J on equal terms. After SetupData.
    void ApplyDataWeights();

    /// Record step `step` of every side, the Born traces too.
    void Record(int step);

    /// Write each side's traces (not a bare Gauss-Newton product's,
    /// YamlConfig::GnHvpProductOnly) and set misfit and l2_misfit: the misfit, or
    /// with Born stations (gn_hvp) the misfit linearised along their traces,
    /// 1/2 (J v)^T H_d (J v).
    void EvaluateMisfit();
    /// cc_pair: the synthetic correlations of every pair, written into each
    /// side's synthetic file as the observation file holds its observed ones
    /// (same references, same lags). Collective.
    void WriteSyntheticCC(int shot_id);

    /// simulation.mode: linearized_residual -- the Gauss-Newton data term of
    /// the `linearized:` traces without a time loop, and its gradient in J v.
    void LinearizedResidual();

    /// The adjoint sources of every side from the misfit just evaluated. In a
    /// scaled run the adjoint field gets an amplitude unit of its own -- one
    /// for all sides, since the interface ties them through the units -- and
    /// each side's sources are divided by its load unit. Returns the adjoint's
    /// units, for the kernels.
    Scales BuildAdjointSources();

    /// The number of checkpoints: inversion.checkpoints.n, or what
    /// checkpoints.memory_mb holds per rank, up to one per step -- at which
    /// the sweep replays nothing: the forward replay was a third of a run's time
    /// at 40 checkpoints for 3600 steps. Allocates every side's storage.
    int AllocateCheckpoints();

    /// Free everything but the kernels, before they are written.
    void Release();

    /// Stop a shot whose misfit is not a number, and write it otherwise:
    /// misfit_shot<id>.txt and the diagnostic misfit_l2_shot<id>.txt.
    void RefuseNonFiniteMisfit() const;
    void WriteMisfit() const;     ///< root only
};

struct AdjointSide {
    AdjointSide(DomainType d, std::string n) : domain(d), name(std::move(n)) {}

    DomainType domain;
    std::string name;             ///< "" for the only side, "fluid" or "solid"

    // The forward field, its operator and its sources (null for none), the
    // simulation's own.
    ParFiniteElementSpace* fes = nullptr;
    WaveOperator* op = nullptr;
    ParGridFunction* u = nullptr;
    ParGridFunction* v = nullptr;
    ParGridFunction* a = nullptr;
    PointSourceCollection* sources = nullptr;

    // The misfit's side. No adjoint source: no channel of the bundle is this
    // side's. AdjointSource points into the observed data.
    std::unique_ptr<ObservedData> observed;
    std::unique_ptr<AdjointSource> adjoint_source;
    std::unique_ptr<ReceiverArray> receivers;
    /// gn_hvp: the same stations reading the scattered state, J v.
    std::unique_ptr<ReceiverArray> born_receivers;
    bool HasData() const { return adjoint_source != nullptr; }
    bool Solid() const { return domain == DomainType::Solid; }
    /// `stem` of a file name, told apart by the side when there are several.
    std::string Tagged(const std::string& stem) const {
        return name.empty() ? stem : stem + "_" + name;
    }

    /// The stations of J v, at the side's own: they read `bu`, `bv`, `ba`, or
    /// nothing when null (their traces are then filled in).
    void MakeBornReceivers(const AdjointRun& run, ParGridFunction* bu,
                           ParGridFunction* bv, ParGridFunction* ba);

    void SaveCheckpoint(int slot, int step);
    int RestoreCheckpoint(int slot);

    /// Zero adjoint state and adjoint memory, on the device when there is one.
    void AllocateAdjoint();

    /// Which forward fields the kernel contracts against at this adjoint step:
    /// the live ones, which nothing moves until the step is done, except the
    /// acceleration when a modulus-scaled source has to come out of it.
    void TakeForward(const AdjointRun& run, int forward_step);

    /// Accumulate the kernel of the forward fields taken and `adj`, with the
    /// memory term under attenuation. The operator then holds the adjoint
    /// memory, for the adjoint step, until ReturnMemory(). `contract` false
    /// does all of it but the contraction: the level past the record's end,
    /// whose adjoint state is zero and whose forward state was never taken.
    void Accumulate(const Vector& adj, real_t dt, bool contract = true);
    void ReturnMemory();

    std::unique_ptr<SensitivityKernelBase> kernel;
    std::unique_ptr<CheckpointStorage> storage;

    std::unique_ptr<ParGridFunction> adj_u, adj_v, adj_a;

    const Vector* fwd_a = nullptr;
    Vector fwd_a_corrected;

    /// The adjoint's attenuation memory. One operator steps the forward and
    /// the adjoint, so the two trade buffers around each adjoint step: between
    /// Accumulate and ReturnMemory the operator holds the adjoint's and this
    /// the forward's, which is what the memory term contracts against.
    Vector adj_att;


private:
    friend struct AdjointRun;
    void SetupData(const AdjointRun& run, bool record);
    void SetUnits(const AdjointRun& run, ReceiverArray& r) const;
    /// CheckPointsOutsideSponge on the stations, once their weights are in.
    void CheckSponge(const AdjointRun& run) const;

    /// What a checkpoint is given for the attenuation state of a side without
    /// one; a side with one saves and restores the operator's live state.
    Vector no_att_;
};

}  // namespace SEM

#endif  // SEM_ADJOINT_SIDE_HPP
