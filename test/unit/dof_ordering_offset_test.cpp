// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file dof_ordering_offset_test.cpp
 * @brief A vector gather map is one map plus a fixed component offset, under
 *        either vdof ordering.
 *
 * SEMDofOrdering keeps only the x component's vdof per GLL point and puts
 * component c at + c * ComponentOffset(). That holds because the vdof of
 * component c of scalar dof i is i + c * ndofs under Ordering::byNODES and
 * i * vdim + c under byVDIM -- a fixed distance from x either way. Every
 * solver space is byNODES, so byVDIM is checked here or nowhere: each
 * component of every node is compared with what GetElementVDofs says.
 */

#include "integ/core/SEMDofOrdering.hpp"
#include "Require.hpp"
#include <mfem.hpp>

using namespace mfem;

namespace {

constexpr int kOrder = 3;

template <class Dofs>
void Check(Mesh& mesh, int dim, Ordering::Type ordering) {
    H1_FECollection fec(kOrder, dim, BasisType::GaussLobatto);
    FiniteElementSpace fes(&mesh, &fec, dim, ordering);
    Dofs dofs;
    dofs.Compute(fes);

    const int expected = ordering == Ordering::byNODES ? fes.GetNDofs() : 1;
    REQUIRE(dofs.ComponentOffset() == expected);

    const int ngll = kOrder + 1;
    const int per = dim == 2 ? ngll * ngll : ngll * ngll * ngll;
    const int* map = dofs.gather_map.HostRead();
    H1_QuadrilateralElement quad(kOrder, BasisType::GaussLobatto);
    H1_HexahedronElement hex(kOrder, BasisType::GaussLobatto);
    const Array<int>& lex = dim == 2 ? quad.GetLexicographicOrdering()
                                     : hex.GetLexicographicOrdering();
    Array<int> vdofs;
    for (int e = 0; e < mesh.GetNE(); e++) {
        fes.GetElementVDofs(e, vdofs);
        for (int q = 0; q < per; q++) {
            for (int c = 0; c < dim; c++) {
                REQUIRE(map[e * per + q] + c * dofs.ComponentOffset()
                        == vdofs[lex[q] + c * per]);
            }
        }
    }
}

}  // namespace

int main() {
    Mesh m2 = Mesh::MakeCartesian2D(3, 2, Element::QUADRILATERAL);
    Mesh m3 = Mesh::MakeCartesian3D(2, 2, 3, Element::HEXAHEDRON);
    for (const auto ord : {Ordering::byNODES, Ordering::byVDIM}) {
        Check<SEM::SEMDofOrdering2D>(m2, 2, ord);
        Check<SEM::SEMDofOrdering3D>(m3, 3, ord);
    }
    std::printf("dof_ordering_offset_test: PASS\n");
    return 0;
}
