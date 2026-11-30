// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WaveOperatorBase.cpp
 * @brief Implementation of the wave operator base class
 */

#include "operator/WaveOperatorBase.hpp"

#include <algorithm>
#include <vector>
#include "operator/damping/CerjanABC.hpp"
#include "material/AttributeMask.hpp"
#include "srcrecv/Source.hpp"
#include <mfem.hpp>
#include "util/Profiler.hpp"

namespace SEM {

WaveOperatorBase::WaveOperatorBase(ParFiniteElementSpace& fes, int order)
    : WaveOperator(fes), order_(order)
{
    rhs_ = std::make_unique<ParGridFunction>(&fes_);
    rhs_->UseDevice(true);
}

WaveOperator& WaveOperatorBase::SetupSource(PointSourceCollection& source) {
    source_ = &source;
    return *this;
}

void WaveOperatorBase::AssemblePreCouplingRHS(
    const ParGridFunction& u, real_t dt)
{
    PROFILE_REGION("AssemblePreCouplingRHS");

    current_step_ = static_cast<int>(std::round(this->GetTime() / dt));

    // Step 1: Assemble domain RHS (currently stiffness only): rhs_ = -K*u
    {
        PROFILE_REGION_GPU("AssembleDomainRHS");
        AssembleDomainRHS(u);
    }

    // Step 2: Add external source. A fluid's relaxation acts on the
    // medium's response and not on the source, so while one relaxes the
    // assembled RHS the source goes apart and in after it.
    source_apart_ = false;
    if (source_) {
        PROFILE_REGION("SourceAssemble");
        const SEMIntegrator* integ = Attenuating();
        if (integ && integ->RelaxesAssembledRHS()) {
            // Zero once here; the relaxation pass that adds it clears it.
            if (!source_rhs_) {
                source_rhs_ = std::make_unique<ParGridFunction>(&fes_);
                source_rhs_->UseDevice(true);
                *source_rhs_ = 0.0;
            }
            source_->Assemble(current_step_, *source_rhs_);
            source_apart_ = true;
        } else {
            source_->Assemble(current_step_, *rhs_);
        }
    }
    // rhs_ now holds LDOF-level raw RHS. Callers may add surface-integral
    // contributions (coupling, traction BCs, …) before FinalizeAndApplyMass.
}

void WaveOperatorBase::FinalizeAndApplyMass(
    const ParGridFunction& /*dudt*/, ParGridFunction& dudt2)
{
    PROFILE_REGION("FinalizeAndApplyMass");

    {
        PROFILE_REGION("ParallelAssemble");
        shared_sum_.Apply(*rhs_);
    }

    // A fluid's attenuation acts on the assembled right-hand side
    // (SEMIntegrator::RelaxAssembledRHS); no-op otherwise. The point
    // sources kept apart go in, unrelaxed, in the same pass.
    if (source_apart_) { shared_sum_.Apply(*source_rhs_); }
    if (SEMIntegrator* integ = Attenuating()) {
        PROFILE_REGION_GPU("RelaxAssembledRHS");
        integ->RelaxAssembledRHS(*rhs_, source_apart_ ? source_rhs_.get() : nullptr);
    }
    source_apart_ = false;
    if (unrelaxed_term_) { unrelaxed_term_(*rhs_); }

    {
        PROFILE_REGION_GPU("ApplyInverseMass");
        ApplyInverseMass(dudt2);
    }
}

void WaveOperatorBase::ExplicitSolve(
    const ParGridFunction& u,
    const ParGridFunction& dudt,
    ParGridFunction& dudt2,
    real_t dt)
{
    // The single-call form. Non-coupled callers (ForwardSimulation, FWI,
    // pure elastic/acoustic tests) use it; only the coupled facade bypasses
    // this wrapper to insert iface_.Apply*RHS between the
    // two stages (see CoupledSimulationFacade::Step).
    PROFILE_REGION("ExplicitSolve");
    AssemblePreCouplingRHS(u, dt);
    FinalizeAndApplyMass(dudt, dudt2);
}

// =============================================================================
// Protected helper methods
// =============================================================================

void WaveOperatorBase::AssembleDiagonalMass(const Vector& coef) {
    PROFILE_REGION("Setup:AssembleDiagonalMass");

    // Allocate and assemble diagonal mass
    M_inv_ = std::make_unique<ParGridFunction>(&fes_);
    // Zero on GPU (not host!) to maintain GPU-resident data
    {
        const int N = M_inv_->Size();
        M_inv_->UseDevice(true);
        auto M_data = M_inv_->Write();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            M_data[i] = 0.0;
        });
    }

    {
        PROFILE_REGION_GPU("Setup:MassAssembleDiagonal");
        AddDiagonalMass(fes_, coef, *M_inv_);
    }

    {
        PROFILE_REGION("Setup:MassParallelAssemble");
        shared_sum_.Apply(*M_inv_);
    }

    // The ocean. Its water acts on the normal component of the motion only --
    // inviscid water presses along the normal and lets the seafloor slide
    // under it -- so on a vector field the diagonal keeps the solid's mass and
    // ApplyInverseMass rescales the normal acceleration at the wet nodes,
    // which is SPECFEM3D_GLOBE's compute_coupling_ocean. Adding the water to
    // all three components instead made the horizontal motion under the
    // oceans too heavy.
    //
    // A scalar field has no normal and keeps the water on its diagonal,
    // added before the reciprocal is taken.
    ocean_nodes_ = 0;
    if (ocean_load_ != nullptr) {
        Vector surface(M_inv_->Size());
        surface = 0.0;
        Vector normal(M_inv_->Size());
        normal = 0.0;
        ocean_report_ = ocean_load_(surface, normal);
        const real_t* w = surface.HostRead();
        real_t* M_data = M_inv_->HostReadWrite();
        if (fes_.GetVDim() == 1) {
            for (int i = 0; i < M_inv_->Size(); i++) { M_data[i] += w[i]; }
        } else {
            MFEM_VERIFY(fes_.GetVDim() == 3,
                "the ocean load needs a three-component field, this one has "
                << fes_.GetVDim());
            const int nd = fes_.GetNDofs();
            const real_t* n = normal.HostRead();
            std::vector<int> vd;
            std::vector<real_t> coef;
            for (int d = 0; d < nd; d++) {
                const int v0 = fes_.DofToVDof(d, 0);
                if (w[v0] <= 0.0) { continue; }
                const int v1 = fes_.DofToVDof(d, 1);
                const int v2 = fes_.DofToVDof(d, 2);
                const real_t m = M_data[v0];
                if (m <= 0.0) { continue; }
                vd.push_back(v0); vd.push_back(v1); vd.push_back(v2);
                coef.push_back(m / (m + w[v0]) - 1.0);
                coef.push_back(n[v0]);
                coef.push_back(n[v1]);
                coef.push_back(n[v2]);
            }
            ocean_nodes_ = static_cast<int>(vd.size() / 3);
            ocean_vdofs_.SetSize(static_cast<int>(vd.size()));
            for (std::size_t k = 0; k < vd.size(); k++) {
                ocean_vdofs_[static_cast<int>(k)] = vd[k];
            }
            ocean_coef_.SetSize(static_cast<int>(coef.size()));
            for (std::size_t k = 0; k < coef.size(); k++) {
                ocean_coef_(static_cast<int>(k)) = coef[k];
            }
            ocean_vdofs_.Read();
            ocean_coef_.UseDevice(true);
            ocean_coef_.Read();
        }
    }

    // Invert it, in the units of a scaled run (the ocean's water, added above,
    // is mass like the rest), where it is.
    {
        const int N = M_inv_->Size();
        const real_t inv_unit = inv_mass_unit_;
        auto M_data = M_inv_->ReadWrite();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            const real_t m = M_data[i] * inv_unit;
            M_data[i] = (m != real_t(0)) ? real_t(1) / m : m;
        });
    }
    MFEM_DEVICE_SYNC;   // the caller's coefficient goes with its scope
}

void WaveOperatorBase::AssembleDomainRHS(const ParGridFunction& u) {
    // Assemble domain RHS by summing all registered domain integrators.
    // Currently only the stiffness integrator is registered, and it outputs
    // -K*u directly (no separate negate step needed).
    // Zero on GPU (not host!) to maintain GPU-resident data
    {
        const int N = rhs_->Size();
        auto rhs_data = rhs_->Write();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            rhs_data[i] = 0.0;
        });
    }
    for (const auto& integ : domain_integs_) { integ->AddMultPA(u, *rhs_); }
}

void WaveOperatorBase::ApplyInverseMass(ParGridFunction& dudt2)
{
    // Under the oceans the normal component carries the water as well:
    // a_n <- a_n M/(M + M_w), the tangential components untouched. It
    // changes a after the inversion, so the inversion takes the end of the
    // step along everywhere (CarryStepEnd), and the wet nodes, a surface's
    // worth, form theirs again from the rescaled a: one pass over the field
    // where the scheme's corrector and taper made two more.
    ParGridFunction* v = CarriedVelocity();
    if (ocean_nodes_ == 0 || v == nullptr) {
        InvertMass(*rhs_, *M_inv_, cerjan_taper_.get(), dudt2, /*carry=*/ocean_nodes_ == 0);
        if (ocean_nodes_ > 0) { RescaleOceanNormal(dudt2); }
        return;
    }
    const real_t weight = CarriedWeight();
    SaveOceanVelocity(*v);
    InvertMass(*rhs_, *M_inv_, cerjan_taper_.get(), dudt2, /*carry=*/true);
    OceanStepEnd(*v, weight, dudt2);
}

void WaveOperatorBase::RescaleOceanNormal(ParGridFunction& dudt2)
{
    const auto vd = ocean_vdofs_.Read();
    const auto oc = ocean_coef_.Read();
    auto dudt2_data = dudt2.ReadWrite();
    mfem::forall(ocean_nodes_, [=] MFEM_HOST_DEVICE (int k) {
        const int i0 = vd[3 * k], i1 = vd[3 * k + 1], i2 = vd[3 * k + 2];
        const real_t c = oc[4 * k];
        const real_t nx = oc[4 * k + 1], ny = oc[4 * k + 2],
                     nz = oc[4 * k + 3];
        const real_t an = dudt2_data[i0] * nx + dudt2_data[i1] * ny +
                          dudt2_data[i2] * nz;
        dudt2_data[i0] += c * an * nx;
        dudt2_data[i1] += c * an * ny;
        dudt2_data[i2] += c * an * nz;
    });
}

void WaveOperatorBase::SaveOceanVelocity(const ParGridFunction& v)
{
    const int n = 3 * ocean_nodes_;
    ocean_v_.UseDevice(true);
    ocean_v_.SetSize(n);
    const auto vd = ocean_vdofs_.Read();
    const auto v_d = v.Read();
    auto saved = ocean_v_.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int j) { saved[j] = v_d[vd[j]]; });
}

void WaveOperatorBase::OceanStepEnd(ParGridFunction& v, real_t weight,
                                    ParGridFunction& dudt2)
{
    // The same arithmetic, in the same order, as the inversion that carries
    // nothing, the rescaling, the scheme's corrector and the taper one after
    // the other: a = rhs m, rescaled; v += weight a; u, v, a times the taper,
    // where a factor of 1 is exact.
    const auto vd = ocean_vdofs_.Read();
    const auto oc = ocean_coef_.Read();
    const auto r_d = rhs_->Read();
    const auto m_d = M_inv_->Read();
    const auto saved = ocean_v_.Read();
    const real_t* t_d = cerjan_taper_ ? cerjan_taper_->Read() : nullptr;
    const real_t w = weight;
    auto a_d = dudt2.ReadWrite();
    auto v_d = v.ReadWrite();
    mfem::forall(ocean_nodes_, [=] MFEM_HOST_DEVICE (int k) {
        const int i[3] = {vd[3 * k], vd[3 * k + 1], vd[3 * k + 2]};
        const real_t c = oc[4 * k];
        const real_t n[3] = {oc[4 * k + 1], oc[4 * k + 2], oc[4 * k + 3]};
        real_t a[3];
        for (int d = 0; d < 3; d++) { a[d] = r_d[i[d]] * m_d[i[d]]; }
        const real_t an = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
        for (int d = 0; d < 3; d++) {
            a[d] += c * an * n[d];
            const real_t vn = saved[3 * k + d] + w * a[d];
            const real_t t = t_d ? t_d[i[d]] : real_t(1);
            a_d[i[d]] = a[d] * t;
            v_d[i[d]] = vn * t;
        }
    });
}

void WaveOperatorBase::SetupCerjanTaper(const DampingConfig& config) {
    PROFILE_REGION("Setup:CerjanTaper");

    int ngll = order_ + 1;

    // Store damping config for PrintInfo/summary
    damping_config_ = config;

    // Compute Cerjan taper at GLL-point level
    Vector gll_taper;
    damping::ComputeCerjanTaper(fes_, config, ngll, gll_taper);

    // Print statistics
    damping::PrintCerjanStats(gll_taper, fes_.GetComm());

    // Project taper into DOF space
    cerjan_taper_ = std::make_unique<ParGridFunction>(&fes_);
    *cerjan_taper_ = 1.0;
    // **The fold below writes the host copy, so make the host copy the valid
    // one first.** `GridFunction(FiniteElementSpace*)` turns UseDevice on at
    // construction, so the `= 1.0` above lands on the device, and
    // `operator()` hands back a raw `h_ptr[i]` the memory manager never hears
    // about. Two things then went wrong in order: the taper values were
    // written to a host buffer nothing considered valid, and
    // `KeepMinOnSharedDofs` -- which starts with `HostReadWrite()` -- copied
    // the device's 1.0s back over them. `Read()` handed the kernel a taper of
    // 1.0 everywhere: a sponge that costs a multiply per step and damps
    // nothing. Same idiom as the mass inverse above.
    //
    // It is invisible on the CPU, where UseDevice is inert and every access
    // is the same buffer, and it does not fail loudly on the GPU either. It
    // shows up as energy that never leaves the box: on the ES benchmark the
    // last quarter of the record held 1.0e-5 flat on the GPU against the
    // CPU's decay from 6.1e-7 to 7.9e-9, and observed data generated there
    // carried reflections no model update could remove.
    cerjan_taper_->HostReadWrite();

    const int vdim = fes_.GetVDim();
    const int ne = fes_.GetMesh()->GetNE();
    const int ndof_per_comp = NumPoints() / std::max(ne, 1);

    for (int ie = 0; ie < ne; ie++) {
        Array<int> dofs;
        fes_.GetElementVDofs(ie, dofs);

        for (int j = 0; j < ndof_per_comp; j++) {
            real_t tval = gll_taper(ie * ndof_per_comp + j);

            for (int c = 0; c < vdim; c++) {
                int dof_idx = dofs[c * ndof_per_comp + j];
                int abs_dof = (dof_idx >= 0) ? dof_idx : -1 - dof_idx;
                (*cerjan_taper_)(abs_dof) = std::min((*cerjan_taper_)(abs_dof), tval);
            }
        }
    }

    // The fold above runs over this rank's elements. An element outside the
    // sponge band is skipped entirely and leaves 1.0 at its nodes, so a DOF on
    // the seam between a flagged element and an unflagged one was damped only
    // on the rank holding the flagged one. The taper multiplies u, du/dt and
    // d2u/dt2 -- all L-vectors -- every step, and the kernels gather u straight
    // out of the L-vector, so the two copies of that DOF drift apart from the
    // first step and the waveform depends on the rank count.
    KeepMinOnSharedDofs(fes_, *cerjan_taper_);

    // Sync to device for GPU kernels
    cerjan_taper_->UseDevice(true);
    cerjan_taper_->Read();
    SetTaperList(*cerjan_taper_);

    has_cerjan_taper_ = true;
}

void WaveOperatorBase::ApplyCerjanTaper(
    ParGridFunction& u, ParGridFunction& dudt, ParGridFunction& dudt2)
{
    if (!has_cerjan_taper_) return;
    PROFILE_REGION_GPU("ApplyCerjanTaper");
    ApplyTaperList(u, dudt, dudt2);
}

void WaveOperatorBase::UntaperBoundary(const std::set<int>& bdr_attrs)
{
    if (!has_cerjan_taper_ || bdr_attrs.empty()) return;
    // A marker over this rank's boundary faces, then the largest any rank
    // holds: a DOF on the faces and on a partition seam is marked on every
    // rank that has it, so its copies stay one value.
    ParGridFunction mark(&fes_);
    mark = 0.0;
    mark.HostReadWrite();
    auto* mesh = fes_.GetMesh();
    Array<int> dofs;
    for (int b = 0; b < fes_.GetNBE(); ++b) {
        if (!bdr_attrs.count(mesh->GetBdrAttribute(b))) continue;
        fes_.GetBdrElementVDofs(b, dofs);
        for (int d : dofs) mark(d >= 0 ? d : -1 - d) = 1.0;
    }
    KeepMaxOnSharedDofs(fes_, mark);
    real_t* t = cerjan_taper_->HostReadWrite();
    const real_t* m = mark.HostRead();
    for (int i = 0; i < mark.Size(); ++i) {
        if (m[i] > 0.0) t[i] = 1.0;
    }
    cerjan_taper_->Read();
    SetTaperList(*cerjan_taper_);
}

void WaveOperatorBase::DeviceInit() {
    // Initialize device memory for all domain integrators
    for (auto& integ : domain_integs_) { integ->DeviceInit(); }

    // Sync mass matrix to device
    if (M_inv_) {
        M_inv_->UseDevice(true);
        M_inv_->Read();
    }

    // Sync Cerjan taper to device
    if (cerjan_taper_) {
        cerjan_taper_->UseDevice(true);
        cerjan_taper_->Read();
        SetTaperList(*cerjan_taper_);
    }

    // Sync RHS workspace
    if (rhs_) {
        rhs_->UseDevice(true);
    }
}

int WaveOperatorBase::NumPoints() const
{
    const Mesh* mesh = fes_.GetMesh();
    int64_t points = mesh->GetNE();
    for (int d = 0; d < mesh->Dimension(); d++) { points *= order_ + 1; }
    MFEM_VERIFY(points <= INT_MAX, "wave operator: " << points << " GLL points exceed the "
                "int32 limit of one vector; use fewer elements per rank ("
                << mesh->GetNE() << " here)");
    return static_cast<int>(points);
}

void WaveOperatorBase::PrintSponge(std::ostream& os) const
{
    os << "  Cerjan taper: " << (has_cerjan_taper_ ? "enabled" : "disabled") << "\n";
}

}  // namespace SEM
