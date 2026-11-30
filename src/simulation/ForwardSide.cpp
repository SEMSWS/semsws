// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ForwardSide.cpp
 * @brief One wave field's part of a forward run
 */

#include "simulation/ForwardSide.hpp"

#include "config/ConfigLoaders.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/MaterialFactory.hpp"
#include "operator/WaveOperatorBase.hpp"
#include "simulation/OceanLoadSetup.hpp"
#include "srcrecv/SrcRecvLoaders.hpp"

#include <iostream>
#include <limits>

namespace SEM {

template <int Dim>
std::unique_ptr<MaterialBase> ForwardSide<Dim>::BuildMaterial(const MaterialConfig& cfg) {
    // Dispatch (MaterialType -> concrete class) is centralized in MaterialFactory,
    // on the tensor-product GLL rule of the side's order. The unrelaxed moduli
    // of an attenuating material are in place already.
    return material::CreateMaterial(cfg, comp.FESScalar(), GllTensorRule(Dim, comp.Order()),
                                    Dim);
}

template <int Dim>
OperatorConfig ForwardSide<Dim>::OperatorConfigFor(
    const MaterialBase& m, const YamlConfig& cfg, real_t dt, const Scales& scales,
    const DampingConfig& damping, const mfem::Array<int>& held,
    mfem::ParMesh& named_on) {
    const bool solid = m.GetDomainType() == DomainType::Solid;
    OperatorConfig c;
    c.dt = dt;
    // In scaled units a side divides its mass and moduli by its own units;
    // T^2 = mass / stiffness on either, so one time step serves both.
    if (scales.enabled) {
        c.mass_unit = solid ? scales.SolidMass() : scales.FluidMass();
        c.stiffness_unit = solid ? scales.SolidStiffness() : scales.FluidStiffness();
    }
    c.damping = damping;
    // The ocean, only in 3D and only on a solid: a water column has no
    // meaning on a two-dimensional section, and the fluid region of a coupled
    // run is the outer core, which has no free surface.
    if constexpr (Dim == 3) {
        if (solid) { c.ocean_load = MakeOceanLoadForConfig(cfg, comp.FES(), named_on); }
    }
    // boundary.dirichlet: p = 0 (a solid naming one is refused at validation).
    if (!solid) { c.held_dofs = GetBoundaryVDofs(comp.FES(), held); }
    return c;
}

template <int Dim>
std::unique_ptr<WaveOperator> ForwardSide<Dim>::BuildOperator(const MaterialBase& m,
                                                              const OperatorConfig& c) {
    // Dispatched by domain (Solid -> Elastic, Fluid -> Acoustic), so that a
    // new solid medium routes to the elastic operator factory by itself.
    if (m.GetDomainType() == DomainType::Solid) {
        return CreateElasticOperator<Dim>(
            comp.FES(), comp.Order(), static_cast<const ElasticMaterialBaseT<Dim>&>(m), c);
    }
    return CreateAcousticOperator<Dim>(
        comp.FES(), comp.Order(), static_cast<const AcousticMaterialBaseT<Dim>&>(m), c);
}

template <int Dim>
void ForwardSide<Dim>::SetupOperator(const YamlConfig& cfg, const Scales& scales,
                                     OperatorConfig c) {
    op_cfg = std::move(c);
    op = BuildOperator(*material, op_cfg);
    // The operator has the moduli now; a material output still reads them.
    if (!cfg.GetMaterialOutputConfig(name).enabled) {
        material->ReleaseAfterSetup(MaterialUse::Gradient);
    }
    // What the ocean came to, if there was one: a load that reached one wet
    // point looks exactly like one that reached the right number. The report
    // lives on the elastic operator.
    if constexpr (Dim == 3) {
        if (const auto* elastic = dynamic_cast<const WaveOperatorBase*>(op.get())) {
            ReportOceanLoad(elastic->OceanLoad());
        }
    }
    integrator = CreateTimeScheme(cfg.GetTimeScheme(),
                                  scales.enabled ? real_t(scales.time) : real_t(1));
}

template <int Dim>
typename ForwardSide<Dim>::SourceConfigT
ForwardSide<Dim>::LoadSourceConfig(const YamlConfig& cfg) {
    if constexpr (Dim == 2) {
        return LoadSourceConfig2D(cfg);
    } else {
        return LoadSourceConfig3D(cfg);
    }
}

template <int Dim>
void ForwardSide<Dim>::LoadSources(const YamlConfig& cfg, const SourceConfigT& src,
                                   int nt, real_t dt, MPI_Comm comm,
                                   const mfem::ParMesh* parent) {
    // Which line a source drops along. A globe's vertical is radial and points
    // a different way at every source, so it cannot be an axis; the geographic
    // transform is what distinguishes the two.
    const Ray ray = cfg.GeoTransformOrNull() ? Ray::Radial : Ray::LastAxis;
    if (Solid()) {
        sources = PointSourceCollection::FromConfig(src, &comp.FES(), nt, dt, comm,
                                                    parent, ray);
        return;
    }
    // phi-u_s formulation (recorded pressure P = -d^2 phi/dt^2): in inversion,
    // misfit_only and gn_hvp the STF comes from the FWI driver as a plain
    // pressure wavelet, so it is converted to the phi-source here
    // (\int\int (-stf) dt dt). Pure forward runs inject the STF as given.
    // gn_hvp linearises the inversion's own forward problem, so its
    // background has to be that one. `sources.phi_integrate` overrides the
    // mode: a forward run that has to reproduce an inversion's background
    // (the reciprocity Jacobian's shot runs) asks for it. The kappa of a
    // viscoacoustic medium is the unrelaxed one already.
    const auto& acoustic = static_cast<const AcousticMaterialBaseT<Dim>&>(*material);
    sources = PointSourceCollection::FromConfigAcoustic(
        src, &comp.FES(), acoustic.Kappa(), nt, dt, comm,
        cfg.PhiIntegratesPressureSources(), parent, ray);
}

template <int Dim>
void ForwardSide<Dim>::ScaleSources(const Scales& scales) {
    if (sources) { sources->ScaleAmplitude(real_t(1.0 / scales.LoadUnit(Solid()))); }
}

void ConfigureReceivers(ReceiverArray& r, mfem::ParGridFunction* u,
                        mfem::ParGridFunction* v, mfem::ParGridFunction* a,
                        const Scales& scales, bool solid, const YamlConfig& cfg,
                        const std::string& filename) {
    r.SetFields(u, v, a);
    if (scales.enabled) {
        r.SetUnits(real_t(scales.FieldUnit(solid)), real_t(scales.time));
    }
    r.SetOutputConfig(cfg.GetReceiverOutputFormats(), cfg.GetOutputDirectory(), filename);
    r.SetOutputFrameZNE(cfg.GetReceiverOutputZNE());
}

template <int Dim>
std::string ForwardSide<Dim>::LoadReceivers(const YamlConfig& cfg, int nt, real_t dt,
                                            const Scales& scales, MPI_Comm comm,
                                            const mfem::ParMesh* parent,
                                            const std::string& filename) {
    // The stations of this side's quantities only: a coupled run loads the
    // list once per side, PS on the fluid and the motion on the solid.
    receivers.reset(SEM::LoadReceivers(cfg, comp.FES(), comm,
                                       material->GetDomainType(), nt, dt, parent));
    if (!receivers) { return ""; }
    NoteShortGauges(cfg, comm);
    ConfigureReceivers(*receivers, &comp.U(), &comp.V(), &comp.A(), scales, Solid(),
                       cfg, filename);
    if (!receivers->HasFilteredReceivers()) { return ""; }
    const std::string path =
        cfg.GetOutputDirectory() + "/" + Tagged("filtered_receivers") + ".txt";
    receivers->SaveFilteredLog(path);
    receivers->ReportFilteredReceivers(path);
    return path;
}

template <int Dim>
void ForwardSide<Dim>::NoteShortGauges(const YamlConfig& cfg, MPI_Comm comm) const {
    // A channel is a difference of displacements a gauge apart, divided by
    // the gauge: u varies by about 2 pi l / lambda of itself across it, and
    // the rest of each sample cancels. In single precision a gauge shorter
    // than lambda / 1000 keeps fewer than four of the seven digits.
    if (sizeof(real_t) >= sizeof(double)) { return; }
    double l = std::numeric_limits<double>::max();
    for (const auto& kv : receivers->GetAllReceivers()) {
        for (const ReceiverData& r : kv.second) {
            if (r.Das()) { l = std::min(l, r.Das()->gauge_length); }
        }
    }
    if (l == std::numeric_limits<double>::max()) { return; }
    double v = std::numeric_limits<double>::max();
    for (int e = 0; e < comp.Mesh().GetNE(); e++) {
        v = std::min(v, static_cast<double>(material->GetElementMinVelocity(e)));
    }
    double v_all = v;
    MPI_Allreduce(&v, &v_all, 1, MPI_DOUBLE, MPI_MIN, comm);
    const double lambda = v_all / cfg.GetMaxFreq();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (l / lambda < 1e-3 && rank == 0) {
        std::cout << "  NOTE: the shortest DAS gauge is " << l << " m, "
                  << l / lambda << " of the shortest wavelength (" << lambda
                  << " m). A channel is a difference of displacements across its "
                     "gauge, and this single-precision build keeps fewer than "
                     "four digits of it; use a double build for gauges this short."
                  << std::endl;
    }
}

template <int Dim>
void ForwardSide<Dim>::DeviceInit(int buffer_steps) {
    comp.U().UseDevice(true);
    comp.V().UseDevice(true);
    comp.A().UseDevice(true);
    // Integrators, geometry, DOFs, mass and damping, rhs.
    if (op) { op->DeviceInit(); }
    if (sources) {
        sources->EnableDevice();
        sources->SyncToDevice();
    }
    if (receivers) { receivers->DeviceInit(buffer_steps); }
}

template <int Dim>
void ForwardSide<Dim>::Reset() {
    runner.Reset(comp.U(), comp.V(), comp.A(), op.get());
    if (receivers) { receivers->ResetData(); }
}

template <int Dim>
void ForwardSide<Dim>::ConvertState(const Scales& scales, bool to_si) {
    if (!scales.enabled) { return; }
    const double field = scales.FieldUnit(Solid());
    const double time = scales.time;
    const double units[3] = {field, field / time, field / (time * time)};
    ParGridFunction* state[3] = {&comp.U(), &comp.V(), &comp.A()};
    for (int i = 0; i < 3; i++) {
        *state[i] *= real_t(to_si ? units[i] : 1.0 / units[i]);
    }
}

template struct ForwardSide<2>;
template struct ForwardSide<3>;

}  // namespace SEM
