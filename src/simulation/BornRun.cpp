// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BornRun.cpp
 * @brief See BornRun.hpp.
 */

#include "simulation/BornRun.hpp"

#include "common/AnisotropicModuli.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"

#include <cmath>

namespace SEM {

namespace {

std::unique_ptr<ParGridFunction> ZeroField(ParFiniteElementSpace& fes) {
    auto gf = std::make_unique<ParGridFunction>(&fes);
    *gf = 0.0;
    // Left on the host, a GPU run would step it through host pointers.
    if (Device::Allows(Backend::DEVICE_MASK)) {
        gf->UseDevice(true);
        gf->Read();
    }
    return gf;
}

}  // namespace

template <int Dim>
BornPerturbation BornRun<Dim>::PerturbationOf(const BornSide<Dim>& side) const {
    const MaterialBase& m = *side.material;
    BornPerturbation p;
    p.drho = cfg_.GetBornPerturbation("drho");
    if (m.GetType() == MaterialType::AnisotropicElastic) {
        const auto names = static_cast<const AnisotropicElasticMaterialT<Dim>&>(m)
                               .ParameterNames();
        for (size_t k = 0; k < names.size(); k++) {
            if (names[k] != "rho") { p.dc[k] = cfg_.GetBornPerturbation("d" + names[k]); }
        }
    } else {
        p.dvp = cfg_.GetBornPerturbation("dvp");
        if (side.Solid()) { p.dvs = cfg_.GetBornPerturbation("dvs"); }
    }
    if (m.HasAttenuation()) {
        p.dqinv_kappa = cfg_.GetBornPerturbation("dqinv_kappa");
        if (side.Solid()) { p.dqinv_mu = cfg_.GetBornPerturbation("dqinv_mu"); }
    }
    return p;
}

template <int Dim>
void BornRun<Dim>::PerturbModel(MaterialConfig& mc) const {
    MFEM_VERIFY(mc.format == "adios2",
        "born.method: finite_difference needs material.format: adios2, the "
        "model as .bp files (got '" << mc.format << "')");
    auto take = [&](const std::string& field, std::string& path) {
        const std::string p = cfg_.GetBornModel(field);
        if (!p.empty()) { path = p; }
    };
    const MaterialType type = StringToMaterialType(mc.material_type);
    const bool fluid = type == MaterialType::IsotropicAcoustic;
    take("rho", mc.adios2_rho_file);
    if (type == MaterialType::AnisotropicElastic) {
        for (const std::string& name :
                 AnisotropicParameterNames(mc.aniso_parameterization, Dim)) {
            if (name != "rho" && !cfg_.GetBornModel(name).empty()) {
                take(name, mc.adios2_moduli_files[name]);
            }
        }
    } else {
        take("vp", mc.adios2_vp_file);
        if (!fluid) { take("vs", mc.adios2_vs_file); }
    }
    if (mc.attenuation.enabled) {
        take("qinv_kappa", mc.adios2_qinv_kappa_file);
        if (!fluid) { take("qinv_mu", mc.adios2_qinv_mu_file); }
    }
}

template <int Dim>
void BornRun<Dim>::Setup() {
    for (auto& s : sides_) {
        // In a scaled run the background and the scattered state are both in
        // the run's units: dK and dM go in divided by the stiffness and mass
        // units, as the operator's own K and M are, and the scattered field
        // is recorded through the same units as the background's.
        if (fd_) {
            MFEM_VERIFY(s->perturbed_op, "born.method: finite_difference: a side "
                        "has no perturbed operator");
            if (Device::Allows(Backend::DEVICE_MASK)) { s->perturbed_op->DeviceInit(); }
            s->eu = ZeroField(*s->fes);
            s->ev = ZeroField(*s->fes);
            s->ea = ZeroField(*s->fes);
        } else {
            const BornPerturbation p = PerturbationOf(*s);
            if (!p.Empty()) {
                const bool solid = s->Solid();
                const real_t kscale = scales_.enabled
                    ? real_t(1.0 / (solid ? scales_.SolidStiffness()
                                          : scales_.FluidStiffness())) : real_t(1);
                const real_t mscale = scales_.enabled
                    ? real_t(1.0 / (solid ? scales_.SolidMass()
                                          : scales_.FluidMass())) : real_t(1);
                s->src = std::make_unique<BornSource<Dim>>(
                    *s->material, *s->fes, p, comm_, dt_, s->parent_elements,
                    s->parent_ne, kscale, mscale);
            }
            const int na = s->op->AttenuationStateSize();
            if (na > 0) {
                s->att.SetSize(na);
                s->att.UseDevice(true);
                s->att = 0.0;
            }
        }
        s->u = ZeroField(*s->fes);
        s->v = ZeroField(*s->fes);
        s->a = ZeroField(*s->fes);
        s->no_sources = std::make_unique<PointSourceCollection>(s->fes, comm_);
        s->no_sources->Setup();
        if (Device::Allows(Backend::DEVICE_MASK)) {
            s->no_sources->EnableDevice();
            s->no_sources->SyncToDevice();
        }
    }
}

template <int Dim>
void BornRun<Dim>::Step(real_t t_next,
                        const std::function<void(const std::vector<BornField>&)>& advance) {
    std::vector<BornField> fields;
    fields.reserve(sides_.size());
    if (fd_) {
        // m + epsilon v with the run's own sources and its own operators, the
        // Born state the difference from the background over epsilon.
        for (auto& s : sides_) {
            s->perturbed_op->SetupSource(s->ForwardSources());
            fields.push_back({*s->perturbed_op, *s->eu, *s->ev, *s->ea, {}});
        }
        advance(fields);
        const real_t inv = real_t(1) / cfg_.GetBornEpsilon();
        struct Pair { const ParGridFunction* e; const ParGridFunction* b; ParGridFunction* o; };
        for (auto& s : sides_) {
            for (const Pair& q : {Pair{s->eu.get(), s->u0, s->u.get()},
                                  Pair{s->ev.get(), s->v0, s->v.get()},
                                  Pair{s->ea.get(), s->a0, s->a.get()}}) {
                const real_t* e = q.e->Read();
                const real_t* b = q.b->Read();
                real_t* o = q.o->Write();
                mfem::forall(q.o->Size(), [=] MFEM_HOST_DEVICE (int i) {
                    o[i] = (e[i] - b[i]) * inv;
                });
            }
        }
        return;
    }
    // The linearised step is the step itself on (du, du_t, du_tt), with the
    // point sources off, the scattered field's memory in the operator and
    // -(dK u0 + dM a0) added to the right-hand side; u0 and a0 are the
    // background's at t_next.
    const int src_step = static_cast<int>(std::lround(t_next / dt_));
    for (auto& s : sides_) {
        s->op->SetupSource(*s->no_sources);
        std::function<void(ParGridFunction&)> secondary;
        if (s->src) {
            // dM multiplies the acceleration of the internal force,
            // a0 - M^-1 F: an acoustic source is divided by kappa, so F moves
            // with the model as M does, and d(M a - F) = dM (a - M^-1 F), as
            // AdjointSide::TakeForward has it for the gradient.
            // An attenuating fluid's a0 is relaxed, and dM perturbs the
            // unrelaxed system: M^-1 R0 then (BornSource::ForceAcceleration),
            // read off the background's memory, still the operator's here.
            // R0 holds no point source, so there is nothing to take out.
            const Vector* m_inv = s->op->InverseMassDiagonalPtr();
            const Vector& a0 = s->src->RelaxesFluid()
                ? s->src->ForceAcceleration(*s->op->AttenuationState(), *m_inv, *s->a0,
                                            s->a_force)
                : s->sources
                ? s->sources->InternalAcceleration(src_step, m_inv, *s->a0, s->a_int)
                : *s->a0;
            const BornSide<Dim>* side = s.get();
            secondary = [side, &a0](ParGridFunction& rhs) {
                side->src->AddTo(*side->u0, a0, rhs);
            };
            // After the swap below `att` holds the background's memory.
            if (s->src->HasUnrelaxed()) {
                s->op->SetUnrelaxedTerm([side](Vector& rhs) {
                    side->src->AddUnrelaxed(side->att, rhs);
                });
            }
        }
        s->op->SwapAttenuationState(s->att);
        fields.push_back({*s->op, *s->u, *s->v, *s->a, std::move(secondary)});
    }
    advance(fields);
    for (auto& s : sides_) {
        s->op->SwapAttenuationState(s->att);
        s->op->SetUnrelaxedTerm({});
        s->op->SetupSource(s->ForwardSources());
    }
}

template class BornRun<2>;
template class BornRun<3>;

}  // namespace SEM
