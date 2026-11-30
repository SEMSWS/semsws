// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ForwardSide.hpp
 * @brief One wave field's part of a forward run
 *
 * The single-domain run has one side; the coupled run has two, the fluid and
 * the solid, on submeshes of one parent mesh. What a side is and how it is
 * built is here once: its mesh and spaces, material, operator, integrator,
 * runner, sources and receivers. What spans the sides -- the units, the
 * amplitude, the sponge's attributes, the Dirichlet sides a coupled run
 * refuses, the interface -- is each simulation's own, as AdjointSide leaves
 * the stepping of the sides to its simulation.
 */

#ifndef SEM_FORWARD_SIDE_HPP
#define SEM_FORWARD_SIDE_HPP

#include "config/YamlConfig.hpp"
#include "material/MaterialBase.hpp"
#include "operator/Operator.hpp"
#include "operator/OperatorFactory.hpp"
#include "simulation/Scales.hpp"
#include "simulation/SimulationComponents.hpp"
#include "simulation/SimulationRunner.hpp"
#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"
#include "timeinteg/TimeIntegrator.hpp"

#include <memory>
#include <string>
#include <type_traits>

namespace SEM {

/// The forward state of one wave field and what steps it.
template <int Dim>
struct ForwardSide {
    using SourceConfigT = std::conditional_t<Dim == 2, SourceConfig::Config2D,
                                             SourceConfig::Config3D>;

    explicit ForwardSide(MPI_Comm comm, std::string n = "")
        : name(std::move(n)), comp(comm), runner(comm) {}

    std::string name;             ///< "" for the only side, "fluid" or "solid"

    SimulationComponents<Dim> comp;
    SimulationRunner<Dim> runner;
    std::unique_ptr<MaterialBase> material;
    OperatorConfig op_cfg;        ///< what `op` was built with
    std::unique_ptr<WaveOperator> op;
    std::unique_ptr<ExplicitTimeIntegrator> integrator;
    std::unique_ptr<PointSourceCollection> sources;
    std::unique_ptr<ReceiverArray> receivers;

    bool Solid() const { return material->GetDomainType() == DomainType::Solid; }

    /// `stem` of a file name, told apart by the side when there are several.
    std::string Tagged(const std::string& stem) const {
        return name.empty() ? stem : stem + "_" + name;
    }

    /// The material `cfg` describes, on this side's mesh and GLL rule: the
    /// run's own, or a finite-difference Born run's perturbed one.
    std::unique_ptr<MaterialBase> BuildMaterial(const MaterialConfig& cfg);

    /// The operator configuration of @a m on this side: the time step and the
    /// units, the sponge given, the ocean on a 3D solid, and on a fluid the
    /// Dirichlet sides `held` as held DOFs. `named_on` is the mesh the
    /// config's boundary names belong to -- the side's own, or a coupled
    /// run's parent.
    OperatorConfig OperatorConfigFor(const MaterialBase& m, const YamlConfig& cfg,
                                     real_t dt, const Scales& scales,
                                     const DampingConfig& damping,
                                     const mfem::Array<int>& held,
                                     mfem::ParMesh& named_on);

    /// The operator of @a m built with `c`: elastic on a solid, acoustic on a
    /// fluid.
    std::unique_ptr<WaveOperator> BuildOperator(const MaterialBase& m,
                                                const OperatorConfig& c);

    /// Build the run's operator from `c`, release what the material keeps
    /// for it (unless a material output still reads the moduli), say what the
    /// ocean came to, and make the time integrator.
    void SetupOperator(const YamlConfig& cfg, const Scales& scales,
                       OperatorConfig c);

    /// The config's sources, in the form of the run's dimension.
    static SourceConfigT LoadSourceConfig(const YamlConfig& cfg);

    /// The sources of `src` that this side carries, with the vertical a datum
    /// drops along and, on a fluid, the pressure sources integrated as the
    /// config says. `parent`: the mesh the stations are placed against when
    /// it is not the side's own. Not yet divided by any unit.
    void LoadSources(const YamlConfig& cfg, const SourceConfigT& src, int nt,
                     real_t dt, MPI_Comm comm, const mfem::ParMesh* parent);

    /// The largest nodal source term, 0 without sources.
    double PeakLoad() const { return sources ? double(sources->PeakLoad()) : 0.0; }

    /// Divide the sources by the side's load unit (a scaled run).
    void ScaleSources(const Scales& scales);

    /// The config's stations of this side's quantities, reading its fields,
    /// recording in its units and written as `filename`. The stations left
    /// out are logged as Tagged("filtered_receivers").txt; returns that
    /// path, or "" when none were left out.
    std::string LoadReceivers(const YamlConfig& cfg, int nt, real_t dt,
                              const Scales& scales, MPI_Comm comm,
                              const mfem::ParMesh* parent,
                              const std::string& filename);

    /// In a single-precision build, say when a DAS gauge is shorter than a
    /// thousandth of the shortest wavelength: its channel is a difference of
    /// displacements that cancels to fewer than four digits.
    void NoteShortGauges(const YamlConfig& cfg, MPI_Comm comm) const;

    /// State, operator, sources and receiver buffers on the device.
    void DeviceInit(int buffer_steps);

    /// The state back to t0 and the records empty.
    void Reset();

    /// u, v and a in SI (`to_si`) or back in the units of the time loop; a
    /// no-op for an unscaled run. Exact: the units are powers of two.
    void ConvertState(const Scales& scales, bool to_si);
};

/// What every receiver array of a run is given: the fields it reads, the
/// units it records in and where and how it is written.
void ConfigureReceivers(ReceiverArray& r, mfem::ParGridFunction* u,
                        mfem::ParGridFunction* v, mfem::ParGridFunction* a,
                        const Scales& scales, bool solid, const YamlConfig& cfg,
                        const std::string& filename);

}  // namespace SEM

#endif  // SEM_FORWARD_SIDE_HPP
