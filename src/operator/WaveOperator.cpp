// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WaveOperator.cpp
 * @brief Base class implementation for wave operators
 */

#include "operator/WaveOperator.hpp"

namespace SEM {

WaveOperator::WaveOperator(ParFiniteElementSpace& fes)
    : SecondOrderTimeDependentOperator(fes.GetTrueVSize(), real_t(0.0)),
      fes_(fes), shared_sum_(fes) {}

void WaveOperator::PrintInfo(std::ostream& os) const {
    os << "WaveOperator:\n";
    os << "Local  DOFs: " << fes_.GetTrueVSize() << "\n";
    os << "Local  Elements: " << fes_.GetParMesh()->GetNE() << "\n";
}

void WaveOperator::ResetState()
{
    current_step_ = 0;
    for (auto& integ : domain_integs_) { integ->ResetAttenuationState(); }
}

SEMIntegrator* WaveOperator::Attenuating() const
{
    for (const auto& integ : domain_integs_) {
        if (integ->AttenuationState()) { return integ.get(); }
    }
    return nullptr;
}

Vector* WaveOperator::AttenuationMemory() const
{
    SEMIntegrator* integ = Attenuating();
    return integ ? integ->AttenuationState() : nullptr;
}

int WaveOperator::AttenuationStateSize() const
{
    const Vector* memory = AttenuationMemory();
    return memory ? memory->Size() : 0;
}

void WaveOperator::GetAttenuationState(Vector& state) const
{
    if (const Vector* memory = AttenuationMemory()) {
        state.UseDevice(true);
        state = *memory;
    }
}

void WaveOperator::SetAttenuationState(const Vector& state)
{
    if (Vector* memory = AttenuationMemory()) {
        MFEM_VERIFY(state.Size() == memory->Size(),
            "Attenuation state size mismatch: got " << state.Size()
            << ", expected " << memory->Size());
        *memory = state;
    }
}

void WaveOperator::SwapAttenuationState(Vector& state)
{
    if (SEMIntegrator* integ = Attenuating()) { integ->SwapAttenuationState(state); }
}

void WaveOperator::SetTransposedAttenuation(bool on)
{
    if (SEMIntegrator* integ = Attenuating()) { integ->SetTransposed(on); }
}

void WaveOperator::StepAttenuationFrom(const Vector* old)
{
    if (SEMIntegrator* integ = Attenuating()) { integ->StepAttenuationFrom(old); }
}

void WaveOperator::InvertMass(const ParGridFunction& rhs, const ParGridFunction& m_inv,
                              const ParGridFunction* taper, ParGridFunction& a, bool carry)
{
    const int N = a.Size();
    const auto r_d = rhs.Read();
    const auto m_d = m_inv.Read();
    auto a_d = a.Write();
    ParGridFunction* v = carry ? std::exchange(step_end_v_, nullptr) : nullptr;
    if (!v) {
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) { a_d[i] = r_d[i] * m_d[i]; });
        return;
    }
    const real_t w = step_end_weight_;
    auto v_d = v->ReadWrite();
    if (taper_idx_.Size() == 0) {
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            const real_t ai = r_d[i] * m_d[i];
            a_d[i] = ai;
            v_d[i] += w * ai;
        });
        return;
    }
    // A factor of 1 is exact, so a and v, in hand here anyway, take it
    // everywhere, in a loop without a branch that the compiler vectorizes; u,
    // which the rest of this does not touch, only where it is less.
    const auto t_d = taper->Read();
    mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
        const real_t ai = r_d[i] * m_d[i];
        a_d[i] = ai * t_d[i];
        v_d[i] = (v_d[i] + w * ai) * t_d[i];
    });
    ApplyTaperList(*step_end_u_);
}

void WaveOperator::SetTaperList(const Vector& taper)
{
    const real_t* t = taper.HostRead();
    int k = 0;
    for (int i = 0; i < taper.Size(); ++i) { if (t[i] != real_t(1)) ++k; }
    taper_idx_.SetSize(k);
    taper_val_.SetSize(k);
    int* idx = taper_idx_.HostWrite();
    real_t* val = taper_val_.HostWrite();
    k = 0;
    for (int i = 0; i < taper.Size(); ++i) {
        if (t[i] != real_t(1)) { idx[k] = i; val[k] = t[i]; ++k; }
    }
    taper_idx_.Read();
    taper_val_.UseDevice(true);
    taper_val_.Read();
}

void WaveOperator::ApplyTaperList(ParGridFunction& u, ParGridFunction& v,
                                  ParGridFunction& a) const
{
    const int K = taper_idx_.Size();
    if (K == 0) return;
    auto u_d = u.ReadWrite();
    auto v_d = v.ReadWrite();
    auto a_d = a.ReadWrite();
    const int* idx = taper_idx_.Read();
    const real_t* t = taper_val_.Read();
    mfem::forall(K, [=] MFEM_HOST_DEVICE (int k) {
        const int i = idx[k];
        u_d[i] *= t[k];
        v_d[i] *= t[k];
        a_d[i] *= t[k];
    });
}

void WaveOperator::ApplyTaperList(ParGridFunction& u) const
{
    auto u_d = u.ReadWrite();
    const int* idx = taper_idx_.Read();
    const real_t* t = taper_val_.Read();
    mfem::forall(taper_idx_.Size(), [=] MFEM_HOST_DEVICE (int k) { u_d[idx[k]] *= t[k]; });
}

}  // namespace SEM
