// SPDX-License-Identifier: GPL-3.0-or-later
// coupled_two_interfaces_test — a fluid layer has two boundaries, and they face
// opposite ways.
//
// The arrangement is the Earth's, flattened: solid, fluid, solid, bottom to top,
// which is inner core / outer core / mantle. One fluid domain, two interfaces.
//
// The rule is one rule -- the normal points out of the fluid element -- and what
// this pins is that it is applied per element rather than assumed once. The
// fluid is above one boundary and below the other, so out of it is downward at
// the first and upward at the second. A single hardcoded sign, or a normal taken
// as radially outward, is right at one boundary and inverted at the other.
//
// Inverted is not a crash. It flips the sign of the traction one side hands the
// other, which is a plausible-looking run with the wrong answer at one boundary.
//
// What is pinned:
//   A  a mesh with two fluid-solid boundaries names both, and the interface
//      couples both.
//   B  the normals at the two boundaries point in opposite senses, each out of
//      its own fluid element.

#include "coupling/FluidSolidInterface.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace SEM;
using mfem::Array;
using mfem::Element;
using mfem::H1_FECollection;
using mfem::Mesh;
using mfem::ParFiniteElementSpace;
using mfem::ParMesh;
using mfem::ParSubMesh;

static int g_rank = 0;

#include "Require.hpp"
namespace {

constexpr int kNx = 4;
constexpr int kNy = 4;      // rows, bottom first: solid fluid fluid solid
constexpr int kOrder = 2;

constexpr real_t kLower = 0.25;   // fluid above, solid below  (the ICB's case)
constexpr real_t kUpper = 0.75;   // fluid below, solid above  (the CMB's case)

/// Solid / fluid / fluid / solid, bottom row first, with each fluid-solid face
/// given its own boundary attribute -- which is what the mesher does, one per
/// pair of bands that meet, and what makes `fluid_solid` name more than one.
Mesh MakeSandwich() {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNy, Element::QUADRILATERAL,
                                      /*generate_edges=*/false,
                                      /*sx=*/1.0, /*sy=*/1.0,
                                      /*sfc_ordering=*/false);
    const std::vector<int> attr_by_row = {1, 2, 2, 3};   // 2 is the fluid
    mfem::Vector center;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementCenter(e, center);
        mesh.SetAttribute(e, attr_by_row[static_cast<int>(center(1) * kNy)]);
    }
    mesh.SetAttributes();

    int next = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        next = std::max(next, mesh.GetBdrAttribute(b));
    }
    const int lower_attr = next + 1;    // 1 | 2
    const int upper_attr = next + 2;    // 2 | 3

    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) { continue; }
        const int a1 = mesh.GetAttribute(e1);
        const int a2 = mesh.GetAttribute(e2);
        if (a1 == a2) { continue; }
        const int lo = std::min(a1, a2), hi = std::max(a1, a2);

        mfem::Array<int> v;
        mesh.GetFaceVertices(f, v);
        Element* be = mesh.NewElement(mfem::Geometry::SEGMENT);
        be->SetVertices(v.GetData());
        be->SetAttribute((lo == 1 && hi == 2) ? lower_attr : upper_attr);
        mesh.AddBdrElement(be);
    }
    mesh.FinalizeTopology();
    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);

    Array<int> both(2);
    both[0] = lower_attr;
    both[1] = upper_attr;
    mesh.bdr_attribute_sets.SetAttributeSet("fluid_solid", both);
    return mesh;
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    g_rank = mfem::Mpi::WorldRank();

    Mesh serial = MakeSandwich();
    ParMesh parent(MPI_COMM_WORLD, serial);

    Array<int> fluid_dom(1), solid_dom(2);
    fluid_dom[0] = 2;
    solid_dom[0] = 1;
    solid_dom[1] = 3;
    ParSubMesh fluid = ParSubMesh::CreateFromDomain(parent, fluid_dom);
    ParSubMesh solid = ParSubMesh::CreateFromDomain(parent, solid_dom);

    H1_FECollection fec(kOrder, 2, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fluid_fes(&fluid, &fec);
    ParFiniteElementSpace solid_fes(&solid, &fec, 2, mfem::Ordering::byNODES);

    FluidSolidInterface<2> iface;
    iface.Setup(parent, fluid, solid, {2}, {1, 3}, fluid_fes, solid_fes);

    // A. Both boundaries are named, and both are coupled.
    const std::set<int>& attrs = iface.InterfaceAttributes();
    if (g_rank == 0) {
        std::printf("fluid_solid names %d attributes\n",
                    static_cast<int>(attrs.size()));
    }
    REQUIRE(attrs.size() == 2);

    // B. The normals. Each quadrature point is sorted by which boundary it
    // sits on, and the vertical component of its normal is what says which way
    // the boundary faces.
    const mfem::Vector& n = iface.Normals();
    const mfem::Vector& x = iface.QuadPositions();
    const int nq = iface.NumLocalQuadPoints();
    REQUIRE(n.Size() == nq * 2 && x.Size() == nq * 2);

    int lower_seen = 0, upper_seen = 0;
    real_t lower_worst = 1.0, upper_worst = 1.0;
    for (int q = 0; q < nq; ++q) {
        const real_t y  = x(q * 2 + 1);
        const real_t ny = n(q * 2 + 1);
        if (std::fabs(y - kLower) < 1e-9) {
            // Fluid above, solid below: away from the fluid is downward.
            lower_seen++;
            lower_worst = std::min(lower_worst, -ny);
        } else if (std::fabs(y - kUpper) < 1e-9) {
            // Fluid below, solid above: away from the fluid is upward.
            upper_seen++;
            upper_worst = std::min(upper_worst, ny);
        } else {
            std::fprintf(stderr, "[rank %d] quad at y=%.6f is on neither "
                         "interface\n", g_rank, static_cast<double>(y));
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Reduce before asserting: a REQUIRE that exits on one rank leaves the
    // others inside the next collective call for ever.
    int seen[2] = {lower_seen, upper_seen};
    int total[2] = {0, 0};
    MPI_Allreduce(seen, total, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    real_t worst[2] = {lower_worst, upper_worst};
    real_t worst_all[2] = {0.0, 0.0};
    MPI_Allreduce(worst, worst_all, 2, MFEM_MPI_REAL_T, MPI_MIN,
                  MPI_COMM_WORLD);

    if (g_rank == 0) {
        std::printf("lower interface (fluid above): %d quads, "
                    "worst -n_y = %.6f\n", total[0],
                    static_cast<double>(worst_all[0]));
        std::printf("upper interface (fluid below): %d quads, "
                    "worst  n_y = %.6f\n", total[1],
                    static_cast<double>(worst_all[1]));
    }

    // Both boundaries carry points: kNx faces each, kOrder+1 points per face.
    REQUIRE(total[0] == kNx * (kOrder + 1));
    REQUIRE(total[1] == kNx * (kOrder + 1));

    // And every one of them points away from the fluid, which is downward on
    // one boundary and upward on the other. If a single orientation were
    // assumed, one of these two would come back at -1.
    REQUIRE(worst_all[0] > 0.99);
    REQUIRE(worst_all[1] > 0.99);

    if (g_rank == 0) {
        std::printf("  each normal points out of its fluid element: downward at "
                    "one boundary, upward at the other\n");
    }
    return 0;
}
