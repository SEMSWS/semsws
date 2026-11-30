// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file shared_geometry_test.cpp
 * @brief A space's geometry is shared while its integrator lives, and only
 *        then.
 *
 * SharedGeometry hands a sensitivity kernel the stiffness integrator's
 * geometry of the same space instead of a copy of its own. The kernel holds
 * the pointer for its lifetime, so two things have to be true: the geometry
 * it gets is the integrator's (the point of it), and once the integrator is
 * gone the registry no longer offers it -- a later kernel computes its own
 * rather than reading freed memory. A different space never gets another
 * space's geometry.
 *
 * Integrators on one space own the geometry and the gather map together: a
 * Born run's dK stands on the stepping operator's, and keeps them if the
 * operator goes first.
 */

#include "integ/core/SEMIntegratorBase.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <memory>

using namespace mfem;
using namespace SEM;

namespace {

/// The base class is abstract only in its operator action.
struct Probe3D : SEMIntegratorBase3D {
    void AddMultPA(const Vector&, Vector&) const override {}
};

int g_failures = 0;
void Expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_failures; }
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Mesh serial = Mesh::MakeCartesian3D(2, 2, 2, Element::HEXAHEDRON, 1.0, 1.0, 1.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(3, 3);
    ParFiniteElementSpace fes(&mesh, &fec);
    H1_FECollection fec2(2, 3);
    ParFiniteElementSpace other(&mesh, &fec2);

    {
        Probe3D integ;
        integ.AssemblePA(fes);
        SEMGeometry3D own;
        const SEMGeometry3D* g = SharedGeometry(fes, own);
        Expect(g == &integ.Geometry(), "the integrator's geometry is shared");
        Expect(!own.IsValid(), "no copy is computed when one is shared");

        SEMGeometry3D own2;
        Expect(SharedGeometry(other, own2) == &own2, "another space computes its own");
        Expect(own2.IsValid(), "and it is computed");
    }
    SEMGeometry3D own3;
    Expect(SharedGeometry(fes, own3) == &own3,
           "after the integrator is gone its geometry is no longer offered");
    Expect(own3.IsValid() && own3.ngll == 4, "and the own copy is the space's");

    auto first = std::make_unique<Probe3D>();
    first->AssemblePA(fes);
    Probe3D second, elsewhere;
    second.AssemblePA(fes);
    elsewhere.AssemblePA(other);
    const SEMGeometry3D* geom = &first->Geometry();
    Expect(&second.Geometry() == geom && &second.Dofs() == &first->Dofs(),
           "two integrators on a space share its geometry and gather map");
    Expect(&elsewhere.Geometry() != geom, "one on another space has its own");
    first.reset();
    SEMGeometry3D own4;
    Expect(&second.Geometry() == geom && SharedGeometry(fes, own4) == geom && geom->IsValid(),
           "the second keeps them when the first goes");

    if (g_failures == 0) { std::printf("shared_geometry_test: OK\n"); }
    return g_failures == 0 ? 0 : 1;
}
