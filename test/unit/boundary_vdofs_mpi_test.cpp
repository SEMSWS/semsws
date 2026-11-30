// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file boundary_vdofs_mpi_test.cpp
 * @brief boundary.dirichlet on a rank that touches the boundary in one vertex.
 *
 * A strip of quadrilaterals whose top carries one attribute on its left half
 * and another on its right, the left half on rank 0 and the right on rank 1.
 * Rank 1 has no face of the left attribute and one of its vertices, which rank
 * 0 owns: its copy has to be held too. Both fields, and the operator's
 * inverse mass.
 */

#include "config/ConfigLoaders.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "operator/OperatorFactory.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>

#include "Require.hpp"

using namespace mfem;
using namespace SEM;

int main(int argc, char** argv)
{
    Mpi::Init(argc, argv);
    Hypre::Init();

    constexpr int nx = 6, ny = 2, order = 3;
    constexpr int kLeft = 3, kRight = 5;
    Mesh serial = Mesh::MakeCartesian2D(nx, ny, Element::QUADRILATERAL, false, 6.0, 2.0);
    for (int b = 0; b < serial.GetNBE(); b++) {
        Array<int> v;
        serial.GetBdrElementVertices(b, v);
        const real_t* p = serial.GetVertex(v[0]);
        const real_t* q = serial.GetVertex(v[1]);
        if (p[1] > 1.9 && q[1] > 1.9) {
            serial.SetBdrAttribute(b, 0.5 * (p[0] + q[0]) < 3.0 ? kLeft : kRight);
        }
    }
    serial.SetAttributes();
    Array<int> part(serial.GetNE());
    for (int e = 0; e < serial.GetNE(); e++) {
        Vector c(2);
        serial.GetElementCenter(e, c);
        part[e] = (c(0) < 3.0 || Mpi::WorldSize() == 1) ? 0 : 1;
    }
    ParMesh mesh(MPI_COMM_WORLD, serial, part.GetData());

    H1_FECollection fec(order, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace scalar(&mesh, &fec);
    ParFiniteElementSpace vector(&mesh, &fec, 2, Ordering::byNODES);
    const Array<int> attrs({kLeft});
    const bool second = Mpi::WorldSize() == 2 && Mpi::WorldRank() == 1;
    const int on_left = nx / 2 * order + 1;   // the left half's nodes, the middle included

    for (ParFiniteElementSpace* fes : {&scalar, &vector}) {
        const Array<int> held = GetBoundaryVDofs(*fes, attrs);
        REQUIRE(held.Size() == (second ? 1 : on_left) * fes->GetVDim());
        Array<int> tdofs, marked(mesh.bdr_attributes.Max());
        marked = 0;
        marked[kLeft - 1] = 1;
        fes->GetEssentialTrueDofs(marked, tdofs);
        // What makes this the case: the second rank owns none of them.
        if (second) { REQUIRE(tdofs.Size() == 0); }
    }

    IsotropicAcousticMaterial material(mesh.GetNE(), order + 1);
    material.Kappa().SetConstant(2.0);
    material.InvRho().SetConstant(1.0);
    OperatorConfig config;
    config.held_dofs = GetBoundaryVDofs(scalar, attrs);
    const auto op = CreateAcousticOperator<2>(scalar, order, material, config);
    const real_t* m = op->InverseMassDiagonalPtr()->HostRead();
    int zeros = 0;
    for (int i = 0; i < scalar.GetVSize(); i++) { zeros += (m[i] == real_t(0)); }
    REQUIRE(zeros == config.held_dofs.Size());
    for (int i : config.held_dofs) { REQUIRE(m[i] == real_t(0)); }

    if (Mpi::Root()) { std::printf("boundary_vdofs_mpi_test: OK\n"); }
    return 0;
}
