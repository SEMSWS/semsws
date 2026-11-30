// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PerSpace.hpp
 * @brief One object per finite element space, shared by whoever holds it
 *
 * A geometry (10 values per GLL point in 3D, about six wavefields' worth for
 * an elastic run) and a gather map are the space's, however many integrators
 * stand on it: the stepping operator's, and a Born run's dK, whose integrators
 * are up to three more. They own one together, so it lives while one of them
 * does. What only looks -- the FWI sensitivity kernels, the DFT accumulators
 * -- takes it without owning it.
 *
 * T computes itself from a space, `T::Compute(fes)`, and says whether it is
 * the one a space needs, `T::Fits(fes)`.
 */

#ifndef SEM_PER_SPACE_HPP
#define SEM_PER_SPACE_HPP

#include <mfem.hpp>
#include <map>
#include <memory>

namespace SEM {

template <class T>
std::map<const mfem::FiniteElementSpace*, std::weak_ptr<T>>& PerSpaceRegistry()
{
    static std::map<const mfem::FiniteElementSpace*, std::weak_ptr<T>> registry;
    return registry;
}

/// The T some integrator holds for `fes`, or null.
template <class T>
std::shared_ptr<T> LiveOnSpace(const mfem::FiniteElementSpace& fes)
{
    auto& registry = PerSpaceRegistry<T>();
    auto it = registry.find(&fes);
    if (it == registry.end()) { return nullptr; }
    std::shared_ptr<T> live = it->second.lock();
    if (!live) { registry.erase(it); return nullptr; }
    return live->Fits(fes) ? live : nullptr;
}

/// The T of `fes` to hold: the live one, else computed here.
template <class T>
std::shared_ptr<T> HoldOnSpace(const mfem::FiniteElementSpace& fes)
{
    std::shared_ptr<T> held = LiveOnSpace<T>(fes);
    if (!held) {
        held = std::make_shared<T>();
        held->Compute(fes);
        PerSpaceRegistry<T>()[&fes] = held;
    }
    return held;
}

/// The T an integrator holds for `fes`, else `own`, computed for it. The
/// caller keeps `own` alive as long as the returned pointer.
template <class T>
const T* SharedOnSpace(const mfem::FiniteElementSpace& fes, T& own)
{
    if (const std::shared_ptr<T> live = LiveOnSpace<T>(fes)) { return live.get(); }
    own.Compute(fes);
    return &own;
}

}  // namespace SEM

#endif  // SEM_PER_SPACE_HPP
