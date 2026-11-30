// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file shared_dof_sum_mpi_test.cpp
 * @brief SharedDofSum is P P^T, bit for bit, on a scalar and a vector space.
 *
 * The time loop assembles its right-hand side with it in place of
 * ParallelAssemble + SetFromTrueDofs, and a trace must not change with that.
 * The values differ from copy to copy and in magnitude, so that a sum taken
 * in another order shows. SEMSWS_TEST_DEVICE=cuda (or =debug) covers the
 * device exchange.
 */

#include "operator/SharedDofSum.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace mfem;

namespace {

int Differences(ParFiniteElementSpace& fes, int seed)
{
    Vector v(fes.GetVSize()), expected(fes.GetVSize()), t(fes.GetTrueVSize());
    for (Vector* x : {&v, &expected, &t}) { x->UseDevice(true); }
    real_t* h = v.HostWrite();
    for (int i = 0; i < v.Size(); i++) {
        h[i] = static_cast<real_t>(std::sin(1.0 + 0.7 * i + 13.0 * seed + 5.0 * fes.GetMyRank())
                                   * std::pow(10.0, (i + fes.GetMyRank()) % 7));
    }
    const Operator* P = fes.GetProlongationMatrix();
    P->MultTranspose(v, t);
    P->Mult(t, expected);

    SEM::SharedDofSum sum(fes);
    sum.Apply(v);

    int bad = 0;
    const real_t* a = v.HostRead();
    const real_t* b = expected.HostRead();
    for (int i = 0; i < v.Size(); i++) { bad += (a[i] != b[i]); }
    return bad;
}

}  // namespace

int main(int argc, char** argv)
{
    Mpi::Init(argc, argv);
    Hypre::Init();
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");

    int bad = 0;
    for (int dim : {2, 3}) {
        Mesh serial = dim == 2 ? Mesh::MakeCartesian2D(6, 5, Element::QUADRILATERAL)
                               : Mesh::MakeCartesian3D(4, 3, 3, Element::HEXAHEDRON);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        H1_FECollection fec(4, dim, BasisType::GaussLobatto);
        ParFiniteElementSpace scalar(&mesh, &fec);
        ParFiniteElementSpace vector(&mesh, &fec, dim, Ordering::byNODES);
        bad += Differences(scalar, 1) + Differences(vector, 2);
    }
    int all = 0;
    MPI_Allreduce(&bad, &all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (Mpi::Root()) {
        std::printf("shared_dof_sum_mpi_test: %d of the DOFs differ from P P^T%s\n", all,
                    all == 0 ? ": OK" : "");
    }
    return all == 0 ? 0 : 1;
}
