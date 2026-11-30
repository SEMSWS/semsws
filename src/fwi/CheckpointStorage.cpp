// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CheckpointStorage.cpp
 * @brief Checkpoint storage implementations
 */

#include "fwi/CheckpointStorage.hpp"

namespace SEM {

// =============================================================================
// InMemoryStorage
// =============================================================================

InMemoryStorage::InMemoryStorage(int num_slots, bool on_host)
    : slots_(num_slots), on_host_(on_host)
{
}

namespace {

/// A host slot for `n` values: pinned on a CUDA or HIP run, so the copies run
/// at the link's full rate; otherwise the host memory type the run's memory
/// manager uses (MFEM's debug device has its own, and refuses pinned).
void SizeHostSlot(Vector& slot, int n) {
    if (slot.Size() == n) { return; }
    const mfem::MemoryType mt =
        mfem::Device::Allows(mfem::Backend::CUDA_MASK | mfem::Backend::HIP_MASK)
        ? mfem::MemoryType::HOST_PINNED : mfem::Device::GetHostMemoryType();
    slot.SetSize(n, mt);
    slot.UseDevice(false);
}

/// Copy `src`, wherever its valid copy is, into the host slot `dst`.
void SaveToHost(Vector& dst, const Vector& src) {
    SizeHostSlot(dst, src.Size());
    if (src.Size() > 0) {
        src.GetMemory().CopyToHost(dst.HostWrite(), src.Size());
    }
}

/// Copy the host slot `src` into `dst` where `dst` is used: on the device
/// when it lives there. Write() first marks that copy as the only valid one,
/// so the host copy cannot be read stale afterwards.
void LoadFromHost(Vector& dst, const Vector& src) {
    if (dst.Size() != src.Size()) { dst.SetSize(src.Size()); }
    if (src.Size() == 0) { return; }
    dst.Write();
    dst.GetMemory().CopyFromHost(src.HostRead(), src.Size());
}

}  // namespace

void InMemoryStorage::Save(int slot, const Vector& u, const Vector& v,
                              const Vector& a, const Vector& attenuation_state,
                              int step)
{
    MFEM_VERIFY(slot >= 0 && slot < static_cast<int>(slots_.size()),
        "Checkpoint slot " << slot << " out of range [0, " << slots_.size() << ")");

    Checkpoint& cp = slots_[slot];

    if (on_host_) {
        SaveToHost(cp.u, u);
        SaveToHost(cp.v, v);
        SaveToHost(cp.a, a);
        SaveToHost(cp.attenuation_state, attenuation_state);
        cp.step = step;
        cp.valid = true;
        return;
    }

    cp.u = u;
    cp.v = v;
    cp.a = a;

    if (attenuation_state.Size() > 0) {
        cp.attenuation_state = attenuation_state;
    } else {
        cp.attenuation_state.SetSize(0);
    }

    cp.step = step;
    cp.valid = true;
}

void InMemoryStorage::Load(int slot, Vector& u, Vector& v, Vector& a,
                              Vector& attenuation_state, int& step)
{
    MFEM_VERIFY(slot >= 0 && slot < static_cast<int>(slots_.size()),
        "Checkpoint slot " << slot << " out of range [0, " << slots_.size() << ")");
    MFEM_VERIFY(slots_[slot].valid,
        "Checkpoint slot " << slot << " is not valid (not saved yet)");

    const Checkpoint& cp = slots_[slot];

    if (on_host_) {
        LoadFromHost(u, cp.u);
        LoadFromHost(v, cp.v);
        LoadFromHost(a, cp.a);
        LoadFromHost(attenuation_state, cp.attenuation_state);
        step = cp.step;
        return;
    }

    u = cp.u;
    v = cp.v;
    a = cp.a;

    if (cp.attenuation_state.Size() > 0) {
        attenuation_state = cp.attenuation_state;
    } else {
        attenuation_state.SetSize(0);
    }

    step = cp.step;
}

bool InMemoryStorage::IsValid(int slot) const {
    if (slot < 0 || slot >= static_cast<int>(slots_.size())) return false;
    return slots_[slot].valid;
}

size_t InMemoryStorage::MemoryUsage() const {
    size_t total = 0;
    for (const auto& cp : slots_) {
        total += cp.u.Size() * sizeof(real_t);
        total += cp.v.Size() * sizeof(real_t);
        total += cp.a.Size() * sizeof(real_t);
        total += cp.attenuation_state.Size() * sizeof(real_t);
    }
    return total;
}

}  // namespace SEM
