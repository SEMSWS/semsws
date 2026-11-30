// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BornRun.hpp
 * @brief The scattered (Born) state carried next to a background run
 *
 * simulation.mode: born and gn_hvp step the linearised field along the
 * `born:` perturbation beside the background: the same step, with the point
 * sources off and -(dK u0 + dM a0) on the right-hand side (BornSource), or,
 * with born.method: finite_difference, the perturbed model m + epsilon v
 * stepped whole and differenced against the background. One wave field is one
 * BornSide, as it is one AdjointSide: a single medium has one, a coupled run
 * the fluid and the solid. What a side does alone is here -- which of the
 * perturbation fields its medium takes, the scattered state, its sources and
 * memory -- and how the sides' states advance together is the simulation's.
 */

#ifndef SEM_SIMULATION_BORN_RUN_HPP
#define SEM_SIMULATION_BORN_RUN_HPP

#include "config/ConfigTypes.hpp"
#include "config/YamlConfig.hpp"
#include "material/MaterialBase.hpp"
#include "operator/Operator.hpp"
#include "simulation/BornSource.hpp"
#include "simulation/Scales.hpp"
#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

/// A field a Born step advances, and what goes on its right-hand side before
/// the mass: the secondary source, empty for none.
struct BornField {
    WaveOperator& op;
    ParGridFunction& u;
    ParGridFunction& v;
    ParGridFunction& a;
    std::function<void(ParGridFunction&)> secondary;
};

template <int Dim>
struct BornSide {
    // The medium, its operator and the background state, the simulation's own.
    const MaterialBase* material = nullptr;
    ParFiniteElementSpace* fes = nullptr;
    WaveOperator* op = nullptr;
    const ParGridFunction* u0 = nullptr;
    const ParGridFunction* v0 = nullptr;
    const ParGridFunction* a0 = nullptr;
    PointSourceCollection* sources = nullptr;   ///< the background's; null for none
    /// For a submesh, its element -> parent element map and the parent's
    /// element count: the perturbation fields are then on the parent mesh.
    const Array<int>* parent_elements = nullptr;
    int parent_ne = -1;

    // The scattered state. Its stations read it, where the run has its own
    // (mode: born); gn_hvp's are the AdjointSide's.
    std::unique_ptr<ParGridFunction> u, v, a;
    std::unique_ptr<ReceiverArray> receivers;

    /// born.method: finite_difference: m + epsilon v, built by the simulation
    /// before Setup().
    std::unique_ptr<MaterialBase> perturbed_material;
    std::unique_ptr<WaveOperator> perturbed_op;

private:
    template <int D> friend class BornRun;
    bool Solid() const { return material->GetDomainType() == DomainType::Solid; }

    std::unique_ptr<PointSourceCollection> no_sources;
    PointSourceCollection& ForwardSources() const {
        return sources && sources->NumSources() > 0 ? *sources : *no_sources;
    }
    std::unique_ptr<BornSource<Dim>> src;   ///< null: nothing here is perturbed
    /// The scattered field's attenuation memory, swapped into the operator
    /// for its step (the operator's own belongs to the background). Empty
    /// without attenuation.
    Vector att;
    Vector a_int;                           ///< scratch of InternalAcceleration
    Vector a_force;                         ///< scratch of BornSource::ForceAcceleration
    std::unique_ptr<ParGridFunction> eu, ev, ea;   ///< the perturbed model's state
};

template <int Dim>
class BornRun {
public:
    BornRun(const YamlConfig& cfg, const Scales& scales, MPI_Comm comm, real_t dt)
        : cfg_(cfg), scales_(scales), comm_(comm), dt_(dt),
          fd_(cfg.GetBornMethod() == "finite_difference") {}

    BornSide<Dim>& AddSide() {
        sides_.push_back(std::make_unique<BornSide<Dim>>());
        return *sides_.back();
    }
    BornSide<Dim>& Side(size_t i) { return *sides_[i]; }
    const std::vector<std::unique_ptr<BornSide<Dim>>>& Sides() const { return sides_; }

    bool FiniteDifference() const { return fd_; }

    /// `born.model` into a medium's description: each field the medium reads
    /// in place of its own, for the finite difference's m + epsilon v.
    void PerturbModel(MaterialConfig& mc) const;

    /// Every side's scattered state, zero, and what drives it.
    void Setup();

    /// One step of every side, the background having just reached `t_next`.
    /// `advance` steps the fields handed to it, one per side in order.
    void Step(real_t t_next,
              const std::function<void(const std::vector<BornField>&)>& advance);

    /// Whether the scattered state is stepped. gn_hvp turns it off after the
    /// first forward sweep: J v is recorded by then, and the replays the
    /// adjoint needs are of the background alone.
    bool active = true;

private:
    /// The `born:` fields a medium takes: an anisotropic one its own
    /// parameters, a fluid no shear, and 1/Q the attenuating media alone -- of
    /// a coupled run one side can attenuate and the other not.
    BornPerturbation PerturbationOf(const BornSide<Dim>& side) const;

    const YamlConfig& cfg_;
    const Scales& scales_;
    MPI_Comm comm_;
    real_t dt_;
    bool fd_;
    std::vector<std::unique_ptr<BornSide<Dim>>> sides_;
};

}  // namespace SEM

#endif  // SEM_SIMULATION_BORN_RUN_HPP
