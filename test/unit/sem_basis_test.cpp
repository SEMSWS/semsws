// SPDX-License-Identifier: GPL-3.0-or-later
// sem_basis_test — the collocation SEM is built on, checked rather than named.
//
// SEMGeometry builds its integration rule as IntegrationRules(0,
// Quadrature1D::GaussLobatto) unconditionally. The mass matrix is diagonal
// only while the basis nodes sit on those same points, and the whole
// matrix-free explicit scheme rests on that diagonal.
//
// Every H1 collection names GaussLobatto, but an argument at a construction
// site cannot fail, so the check is at the choke point -- VerifySEMBasis,
// called where
// SEMGeometry fixes the rule. This test is what keeps the check honest: it
// hands the predicate a space SEM cannot integrate on and requires it to say
// so. If SEMSWS ever wants a different basis, this test and the quadrature in
// SEMGeometry have to move together, which is the point.

#include "util/FESOrder.hpp"

#include "Require.hpp"

#include <mfem.hpp>

using namespace mfem;

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    Mesh serial = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    const int order = 3;

    // What the solver builds.
    H1_FECollection gll(order, mesh.Dimension(), BasisType::GaussLobatto);
    ParFiniteElementSpace gll_fes(&mesh, &gll);
    REQUIRE(SEM::IsSEMBasis(gll_fes));
    REQUIRE(SEM::SafeFESOrder(gll_fes) == order);

    // MFEM's default is GaussLobatto, which is the reason none of this ever
    // failed. Written out so the day that stops being true has a test on it.
    H1_FECollection defaulted(order, mesh.Dimension());
    ParFiniteElementSpace defaulted_fes(&mesh, &defaulted);
    REQUIRE(SEM::IsSEMBasis(defaulted_fes));

    // A nodal H1 basis whose nodes are somewhere else. Same space, same
    // order, same element count -- everything SEMSWS looks at elsewhere
    // agrees, and the quadrature would silently stop collocating.
    H1_FECollection positive(order, mesh.Dimension(), BasisType::Positive);
    ParFiniteElementSpace positive_fes(&mesh, &positive);
    REQUIRE(!SEM::IsSEMBasis(positive_fes));

    // Not H1 at all.
    L2_FECollection l2(order, mesh.Dimension());
    ParFiniteElementSpace l2_fes(&mesh, &l2);
    REQUIRE(!SEM::IsSEMBasis(l2_fes));

    if (Mpi::Root()) {
        std::printf("sem_basis_test: ok\n");
    }
    return 0;
}
