// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AttributeMask.hpp
 * @brief Element-attribute-based DOF masking helpers shared by FWI tools
 *
 * Used by mask, smooth_kernel, precondition_gradient, clip_field,
 * lbfgs_direction and update_model, which all take one attribute option,
 * `--freeze-attr ID1,ID2,...`, with one meaning: the elements of those
 * attributes are zero in the output, take no part in any statistic the tool
 * computes, are not crossed by smoothing, and are never updated.
 *
 * Freezing is per element, not per DOF. A field here is element-local, and a
 * node on the boundary of a frozen region carries a value in the frozen
 * element and another in its neighbour. Going through a grid function writes
 * one of them over the other, so a jump across the boundary -- the seafloor's
 * Vs, 0 on one side and 1700 m/s on the other -- came back smeared into both
 * elements. FrozenEntries marks values, not nodes, and KeptFieldToParGridFunction
 * builds a grid function from the unfrozen values alone.
 */
#pragma once

#include "config/ConfigError.hpp"
#include "material/MaterialField.hpp"
#include "util/FESOrder.hpp"

#include <mfem.hpp>
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace SEM {

/// Make an L-vector agree on the DOFs that several ranks hold a copy of.
///
/// An L-vector duplicates every DOF on a partition seam, one copy per rank
/// that touches it, so a decision taken from this rank's elements alone
/// answers a question about "every containing element" over a proper subset of
/// them -- and the two copies of one physical DOF then disagree. The group
/// communicator is what makes them one value again.
/// The element type is mfem::real_t, not double: MFEM fixes it at configure
/// time, and a single-precision build makes it float. Naming double here
/// compiled only against a double MFEM -- `mfem::Vector::HostReadWrite()`
/// hands back a `real_t*`, which is not a `double*` to convert from.
inline void ReduceSharedDofs(
    mfem::ParFiniteElementSpace& fes, mfem::Vector& v,
    void (*op)(mfem::GroupCommunicator::OpData<mfem::real_t>)) {
    SEM_CONFIG_REQUIRE(v.Size() == fes.GetVSize(),
        "ReduceSharedDofs: the vector has " << v.Size()
        << " entries and the space's local layout has " << fes.GetVSize());
    mfem::GroupCommunicator& gc = fes.GroupComm();
    mfem::real_t* data = v.HostReadWrite();
    gc.Reduce<mfem::real_t>(data, op);
    gc.Bcast<mfem::real_t>(data);
}

/// The largest value any rank holds for a shared DOF. For a 0/1 marker this is
/// "any rank says yes".
inline void KeepMaxOnSharedDofs(mfem::ParFiniteElementSpace& fes,
                                mfem::Vector& v) {
    ReduceSharedDofs(fes, v, &mfem::GroupCommunicator::Max<mfem::real_t>);
}

/// The smallest value any rank holds for a shared DOF.
inline void KeepMinOnSharedDofs(mfem::ParFiniteElementSpace& fes,
                                mfem::Vector& v) {
    ReduceSharedDofs(fes, v, &mfem::GroupCommunicator::Min<mfem::real_t>);
}

/// Build a per-DOF kept mask (size = fes.GetVSize()): 1 = keep, 0 = zero.
/// Empty keep_attrs => all kept.
inline std::vector<unsigned char> BuildKeptDofMask(
    mfem::ParFiniteElementSpace& fes,
    mfem::ParMesh& pmesh,
    const std::vector<int>& keep_attrs)
{
    std::vector<unsigned char> kept(fes.GetVSize(), 0);
    if (keep_attrs.empty()) {
        std::fill(kept.begin(), kept.end(), 1);
        return kept;
    }
    std::set<int> keep_set(keep_attrs.begin(), keep_attrs.end());
    for (int ie = 0; ie < fes.GetNE(); ie++) {
        int attr = pmesh.GetAttribute(ie);
        if (!keep_set.count(attr)) continue;
        mfem::Array<int> dofs;
        fes.GetElementDofs(ie, dofs);
        for (int j = 0; j < dofs.Size(); j++) {
            int d = dofs[j];
            if (d < 0) d = -1 - d;
            kept[d] = 1;
        }
    }

    // "ANY containing element" is a statement about the mesh, and the loop
    // above sees only this rank's part of it; without agreeing across ranks a
    // DOF on both an attribute and a partition boundary would depend on the
    // rank count.
    mfem::Vector shared(fes.GetVSize());
    for (int i = 0; i < shared.Size(); i++) {
        shared(i) = kept[static_cast<std::size_t>(i)] ? 1.0 : 0.0;
    }
    KeepMaxOnSharedDofs(fes, shared);
    for (int i = 0; i < shared.Size(); i++) {
        kept[static_cast<std::size_t>(i)] = (shared(i) > 0.5) ? 1 : 0;
    }
    return kept;
}

/// GLL points per direction on this space.
///
/// Not `GetFE(0)`: a rank can hold no elements -- five elements over eight
/// ranks leaves three empty -- and there MFEM reads element 0 out of the face
/// neighbours and dereferences null. Every tool that converts a field went
/// through here, so `mask`, `update_model` and the rest segfaulted at that
/// rank count while the same run at np=2 passed.
inline int GllPerDirection(mfem::ParFiniteElementSpace& fes) {
    return SafeFESOrder(fes) + 1;
}

/// Element-local values as a grid function, in whichever dimension the mesh is.
///
/// `MaterialField` is the two-dimensional shape and `MaterialField3D` the
/// three-dimensional one, and their conversions are not interchangeable: a 3D
/// element holds (N+1)^3 values and the 2D pair reads and writes (N+1)^2. Going
/// out, `ToParGridFunction` catches the mismatch and aborts, so the attribute options
/// simply did not work in 3D; coming back, the 2D factory fills a shorter buffer
/// and the caller reads past the end of it. Both directions ask the mesh here
/// instead of assuming.
inline void FieldToParGridFunction(const mfem::Vector& element_local,
                                   mfem::ParFiniteElementSpace& fes,
                                   mfem::ParGridFunction& gf) {
    const int ne = fes.GetNE();
    const int ngll = GllPerDirection(fes);
    auto convert = [&](auto field) {
        SEM_CONFIG_REQUIRE(field.Size() == element_local.Size(),
            "FieldToParGridFunction: the space holds " << field.Size()
            << " element-local values and the field has "
            << element_local.Size());
        field.Data() = element_local;
        field.ToParGridFunction(fes, gf);
    };
    if (fes.GetParMesh()->Dimension() == 3) { convert(MaterialField3D(ne, ngll)); }
    else { convert(MaterialField(ne, ngll)); }
}

/// The inverse, likewise dimension-aware. Returns the element-local values.
inline mfem::Vector FieldFromParGridFunction(mfem::ParFiniteElementSpace& fes,
                                             const mfem::ParGridFunction& gf) {
    if (fes.GetParMesh()->Dimension() == 3) {
        return MaterialField3D::FromParGridFunction(fes, gf).Data();
    }
    return MaterialField::FromParGridFunction(fes, gf).Data();
}

/// Every element attribute present anywhere on the parallel mesh.
///
/// `ParMesh::attributes` is what each rank happens to hold, and a partition of
/// a layered model routinely contains a subset of the layers. Any caller
/// turning "freeze these" into "keep the rest" needs the whole set or it
/// freezes regions nobody asked it to.
inline std::vector<int> AllMeshAttributes(mfem::ParMesh& pmesh) {
    int local_max = 0;
    for (int e = 0; e < pmesh.GetNE(); e++) {
        local_max = std::max(local_max, pmesh.GetAttribute(e));
    }
    int global_max = 0;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_INT, MPI_MAX,
                  pmesh.GetComm());

    std::vector<int> here(static_cast<std::size_t>(global_max) + 1, 0);
    for (int e = 0; e < pmesh.GetNE(); e++) {
        here[static_cast<std::size_t>(pmesh.GetAttribute(e))] = 1;
    }
    std::vector<int> anywhere(here.size(), 0);
    MPI_Allreduce(here.data(), anywhere.data(), static_cast<int>(here.size()),
                  MPI_INT, MPI_MAX, pmesh.GetComm());

    std::vector<int> out;
    for (std::size_t a = 1; a < anywhere.size(); a++) {
        if (anywhere[a]) { out.push_back(static_cast<int>(a)); }
    }
    return out;
}

/// The attributes to keep, given the ones to freeze: the mesh's own set minus
/// those. Empty `freeze_attrs` means keep everything, which callers spell as
/// an empty keep list.
inline std::vector<int> KeepAllBut(mfem::ParMesh& pmesh,
                                   const std::vector<int>& freeze_attrs) {
    if (freeze_attrs.empty()) { return {}; }
    std::set<int> frozen(freeze_attrs.begin(), freeze_attrs.end());
    std::vector<int> keep;
    for (int a : AllMeshAttributes(pmesh)) {
        if (!frozen.count(a)) { keep.push_back(a); }
    }
    return keep;
}

/// `--freeze-attr ID1,ID2,...`, the one attribute option of the gradient tools.
///
/// The elements of the named attributes are zero in a tool's output, take no
/// part in any statistic it computes, are not crossed by smoothing and are
/// never updated. Per element-local value: `Frozen(i)` is whether value `i`
/// lies in a frozen element.
///
///   Freeze freeze;                      // the tool's parser fills the list:
///   args.Add({"--freeze-attr"}, freeze.Attrs());
///   ...
///   if (!freeze.Setup(fes, "tool")) return 1;   // once the space exists
class Freeze {
public:
    bool Any() const { return !attrs_.empty(); }
    const std::vector<int>& Attrs() const { return attrs_; }
    /// The list to parse `--freeze-attr` into, before Setup.
    std::vector<int>& Attrs() { return attrs_; }

    /// Marks the frozen values on this space. Collective. False (after rank 0
    /// says why) when the list freezes every attribute the mesh has: every
    /// output would be zero and every statistic undefined.
    bool Setup(mfem::ParFiniteElementSpace& fes, const char* tool) {
        frozen_.clear();
        on_ = false;
        if (!Any()) { return true; }
        mfem::ParMesh& pmesh = *fes.GetParMesh();
        kept_attrs_ = KeepAllBut(pmesh, attrs_);
        if (kept_attrs_.empty()) {
            int rank = 0;
            MPI_Comm_rank(pmesh.GetComm(), &rank);
            if (rank == 0) {
                std::cerr << tool << ": --freeze-attr names every attribute "
                             "the mesh has, so nothing would be left\n";
            }
            return false;
        }
        const int ne = fes.GetNE();
        int per = 1;
        for (int d = 0; d < pmesh.Dimension(); d++) { per *= GllPerDirection(fes); }
        per_element_ = per;
        frozen_.assign(static_cast<std::size_t>(ne) * per, 0);
        const std::set<int> fset(attrs_.begin(), attrs_.end());
        for (int e = 0; e < ne; e++) {
            if (fset.count(pmesh.GetAttribute(e))) {
                std::fill_n(frozen_.begin() + static_cast<std::ptrdiff_t>(e) * per,
                            per, static_cast<unsigned char>(1));
            }
        }
        on_ = true;
        return true;
    }

    bool Frozen(int i) const {
        return on_ && frozen_[static_cast<std::size_t>(i)];
    }

    /// Every frozen value of an element-local vector set to exactly zero.
    void Zero(mfem::Vector& v) const {
        if (!on_) { return; }
        CheckSize(v.Size());
        mfem::real_t* d = v.HostReadWrite();
        for (int i = 0; i < v.Size(); i++) { if (frozen_[i]) { d[i] = 0.0; } }
    }

    /// The attributes left free, for a smoothing operator restricted to them
    /// (empty: nothing frozen, smooth everything).
    const std::vector<int>& KeptAttrs() const { return kept_attrs_; }

    /// An element-local field as a grid function, from the unfrozen values
    /// only. A node unfrozen elements touch takes its value from them; a node
    /// only frozen elements touch is zero. Going through the grid function
    /// with every value would write a frozen element's value over its
    /// neighbour's at the shared nodes -- a field that jumps there (Vs 0 in
    /// the water, 1700 m/s in the rock) comes back smeared into both. On a
    /// partition seam the copies are averaged over the ranks that wrote one,
    /// so a rank holding only frozen elements there does not impose its zero.
    void ToGridFunction(const mfem::Vector& element_local,
                        mfem::ParFiniteElementSpace& fes,
                        mfem::ParGridFunction& gf) const {
        // Collective when on, on every rank -- one holding no elements too.
        if (!on_) {
            FieldToParGridFunction(element_local, fes, gf);
            return;
        }
        CheckSize(element_local.Size());
        const int ne = fes.GetNE();
        const int ngll = GllPerDirection(fes);
        auto convert = [&](auto field) {
            field.Data() = element_local;
            field.ToParGridFunction(fes, gf, frozen_);
        };
        if (fes.GetParMesh()->Dimension() == 3) { convert(MaterialField3D(ne, ngll)); }
        else { convert(MaterialField(ne, ngll)); }
        mfem::Vector written(fes.GetVSize());
        written = 0.0;
        for (int e = 0; e < ne; e++) {
            if (frozen_[static_cast<std::size_t>(e) * per_element_]) { continue; }
            mfem::Array<int> dofs;
            fes.GetElementDofs(e, dofs);
            for (int j = 0; j < dofs.Size(); j++) {
                written((dofs[j] < 0) ? -1 - dofs[j] : dofs[j]) = 1.0;
            }
        }
        mfem::Vector weighted(gf.Size());
        const mfem::real_t* g = gf.HostRead();
        for (int i = 0; i < gf.Size(); i++) { weighted(i) = g[i] * written(i); }
        ReduceSharedDofs(fes, weighted, &mfem::GroupCommunicator::Sum<mfem::real_t>);
        ReduceSharedDofs(fes, written, &mfem::GroupCommunicator::Sum<mfem::real_t>);
        mfem::real_t* out = gf.HostReadWrite();
        for (int i = 0; i < gf.Size(); i++) {
            out[i] = (written(i) > 0.0) ? weighted(i) / written(i)
                                        : mfem::real_t(0.0);
        }
    }

    /// Per node: an unfrozen element touches it. What a statistic over a grid
    /// function runs over. All ones when nothing is frozen.
    std::vector<unsigned char> KeptDofs(mfem::ParFiniteElementSpace& fes) const {
        return BuildKeptDofMask(fes, *fes.GetParMesh(), kept_attrs_);
    }

    /// Refuses a field whose element-local layout is not this space's.
    void CheckSize(int n) const {
        SEM_CONFIG_REQUIRE(static_cast<std::size_t>(n) == frozen_.size(),
            "--freeze-attr: the mesh holds " << frozen_.size()
            << " element-local values on this rank and the field " << n);
    }

private:
    std::vector<int> attrs_;
    std::vector<int> kept_attrs_;
    std::vector<unsigned char> frozen_;
    int per_element_ = 1;
    bool on_ = false;
};

} // namespace SEM
