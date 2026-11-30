// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMDofOrdering.cpp
 * @brief See SEMDofOrdering.hpp.
 */

#include "integ/core/SEMDofOrdering.hpp"
#include "util/FESOrder.hpp"

namespace SEM {

template <int Dim>
void SEMDofOrdering<Dim>::Compute(const FiniteElementSpace& fes)
{
    const int order = SafeFESOrder(fes);
    ne = fes.GetMesh()->GetNE();
    ngll = order + 1;
    vdim = fes.GetVDim();
    MFEM_VERIFY(vdim == 1 || vdim == Dim, "SEMDofOrdering: a space of " << vdim
                << " components in " << Dim << "D");
    comp_offset = vdim == 1 ? 0
                  : fes.GetOrdering() == Ordering::byNODES ? fes.GetNDofs() : 1;

    const int points = PointsPerElement<Dim>(ngll);
    gather_map.SetSize(ne * points);
    // Written through the host pointer: the map may already live on the
    // device from an earlier call, and operator[] would write a host copy
    // the device never sees.
    int* gmap = gather_map.HostWrite();

    const H1TensorElement<Dim> fe(order, BasisType::GaussLobatto);
    const Array<int>& lex = fe.GetLexicographicOrdering();

    Array<int> vdofs;
    for (int e = 0; e < ne; e++) {
        fes.GetElementVDofs(e, vdofs);
        for (int q = 0; q < points; q++) {
            // The element vdofs list component by component, `points` apart.
            const int v = vdofs[lex[q]];
            for (int c = 1; c < vdim; c++) {
                MFEM_VERIFY(vdofs[lex[q] + c * points] == v + c * comp_offset,
                            "SEMDofOrdering: the component " << c << " vdof of a node is "
                            "not its x vdof + " << c * comp_offset);
            }
            gmap[e * points + q] = v;
        }
    }

    // Device memory after the data is written, so that the first Read() syncs.
    gather_map.GetMemory().UseDevice(true);
    SyncToDevice();
}

template <int Dim>
bool SEMDofOrdering<Dim>::Fits(const FiniteElementSpace& fes) const
{
    return ne == fes.GetMesh()->GetNE() && ngll == SafeFESOrder(fes) + 1
           && vdim == fes.GetVDim();
}

template struct SEMDofOrdering<2>;
template struct SEMDofOrdering<3>;

}  // namespace SEM
