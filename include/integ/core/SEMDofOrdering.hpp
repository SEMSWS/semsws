// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMDofOrdering.hpp
 * @brief The gather map of a space: GLL point -> DOF
 */

#ifndef SEM_DOF_ORDERING_HPP
#define SEM_DOF_ORDERING_HPP

#include <mfem.hpp>
#include <memory>
#include "integ/core/PerSpace.hpp"
#include "integ/core/PointView.hpp"

namespace SEM {


using namespace mfem;

/**
 * @brief Gather map of an H1 GLL space in Dim dimensions
 *
 * Scalar field: (e, [iz,] iy, ix) -> DOF. Vector field: the vdof of the point's
 * x component; component c is at + c * comp_offset. One map serves all the
 * components: the vdof of component c of scalar dof i is i + c * ndofs under
 * Ordering::byNODES and i * vdim + c under byVDIM, a fixed distance from x
 * either way.
 */
template <int Dim>
struct SEMDofOrdering {
    Array<int> gather_map;

    /// Vector field: the vdof distance between consecutive components of one
    /// node -- the space's scalar DOF count for byNODES, 1 for byVDIM.
    int comp_offset = 0;

    int ne = 0;
    int ngll = 0;
    int vdim = 0;

    /// For the space's own number of components: one, or Dim.
    void Compute(const FiniteElementSpace& fes);

    /// Whether this is the map `fes` needs (PerSpace).
    bool Fits(const FiniteElementSpace& fes) const;

    /// Force host→device sync
    void SyncToDevice() { gather_map.Read(); }

    /// (ix, iy[, iz], e); for a vector field the x component, the others at
    /// + c * ComponentOffset().
    auto ViewGatherMap() const { return PointView<Dim>(gather_map.Read(), ngll, ne); }

    /// Vector field: vdof(component c) = gather_map(...) + c * ComponentOffset().
    int ComponentOffset() const { return comp_offset; }
};

using SEMDofOrdering2D = SEMDofOrdering<2>;
using SEMDofOrdering3D = SEMDofOrdering<3>;

/// The gather map of `fes` to hold (PerSpace).
template <int Dim>
std::shared_ptr<SEMDofOrdering<Dim>> DofsOf(const FiniteElementSpace& fes)
{
    return HoldOnSpace<SEMDofOrdering<Dim>>(fes);
}

/// The gather map an integrator holds for `fes`, else `own`, computed for it.
template <int Dim>
const SEMDofOrdering<Dim>* SharedDofs(const FiniteElementSpace& fes, SEMDofOrdering<Dim>& own)
{
    return SharedOnSpace(fes, own);
}

}  // namespace SEM

#endif  // SEM_DOF_ORDERING_HPP
