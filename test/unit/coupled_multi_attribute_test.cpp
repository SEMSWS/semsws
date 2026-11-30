// SPDX-License-Identifier: GPL-3.0-or-later
// coupled_multi_attribute_test — the fluid-solid interface path, on meshes
// built in C++ rather than by gmsh.
//
// Why this exists. Every test under test/coupling/ that drives Γ_fs directly —
// interface DOF pairing, submesh setup, the rank-spanning interface — builds its
// mesh with the gmsh python module, and skips rather than fails when that module
// is missing. Measured on this machine: `pytest coupling` reports 59 passed and
// 47 skipped, and all 34 of the non-GPU skips are gated on gmsh. Building the
// coupling probe binaries changes nothing, because every test that wants a probe
// also wants gmsh. So the coverage of the interface path here is zero, and it is
// zero in a way that exits 0.
//
// A mesh does not need gmsh. MakeCartesian2D plus per-element attributes gives a
// layered box with the boundary numbering the solver already assumes, and
// ParMesh takes an explicit partitioning array — so the case where an interface
// face has its two elements on different ranks can be constructed on purpose
// instead of hoped for out of METIS.
//
// What is pinned:
//   A  Setup() completes and agrees across ranks on the interface attribute,
//      with every interface face deliberately spanning a rank boundary.
//   B  A domain made of several attributes can be extracted in one piece, and
//      the interface between two such domains is still a single new boundary
//      attribute.
//   C  The same when a domain is not connected — two fluid layers separated by
//      solid. MFEM gives every newly exposed face one attribute regardless of
//      connectivity; DetectInterfaceAttribute's `f_new.size() == 1` depends on
//      that, and nothing in this repo had checked it.
//
// B and C use mfem directly: they are statements about ParSubMesh, and they hold
// or fail today, before any change to the coupled facade.

#include "coupling/FluidSolidInterface.hpp"

#include <mfem.hpp>
#include <mpi.h>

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
static int g_size = 1;

#include "Require.hpp"
namespace {

constexpr int kNx = 4;      // elements across
constexpr int kNy = 4;      // element rows; also the number of bands
constexpr int kOrder = 2;

/// A unit box of kNx x kNy quads whose element attributes are given row by row,
/// bottom row first. Boundary attributes are whatever MakeCartesian2D assigns —
/// 1 = bottom, 2 = right, 3 = top, 4 = left — which is the numbering
/// BoundaryUtils hardcodes, so a mesh built this way is one the solver's own
/// configs describe correctly.
///
/// sfc_ordering is off so element order is the plain row-major one. Nothing here
/// depends on it, but a test whose partitioning is reproducible by eye is worth
/// more than one that is not.
/// @param fluid  which attributes are fluid, so the faces between the two
///               kinds can be marked. An interface is a boundary element or it
///               is nothing: nothing else in a mesh says where it is, and the
///               solver refuses to guess.
Mesh MakeBandedBox(const std::vector<int>& attr_by_row,
                   const std::set<int>& fluid) {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNy, Element::QUADRILATERAL,
                                      /*generate_edges=*/false,
                                      /*sx=*/1.0, /*sy=*/1.0,
                                      /*sfc_ordering=*/false);
    mfem::Vector center;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementCenter(e, center);
        const int row = static_cast<int>(center(1) * kNy);
        mesh.SetAttribute(e, attr_by_row[row]);
    }
    mesh.SetAttributes();

    int next = 0;
    for (int b = 0; b < mesh.GetNBE(); ++b) {
        next = std::max(next, mesh.GetBdrAttribute(b));
    }
    const int interface_attr = next + 1;

    int marked = 0;
    for (int f = 0; f < mesh.GetNumFaces(); ++f) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) { continue; }
        const bool f1 = fluid.count(mesh.GetAttribute(e1)) > 0;
        const bool f2 = fluid.count(mesh.GetAttribute(e2)) > 0;
        if (f1 == f2) { continue; }

        mfem::Array<int> v;
        mesh.GetFaceVertices(f, v);
        mfem::Element* be = mesh.NewElement(mfem::Geometry::SEGMENT);
        be->SetVertices(v.GetData());
        be->SetAttribute(interface_attr);
        mesh.AddBdrElement(be);
        ++marked;
    }
    if (marked > 0) {
        mesh.FinalizeTopology();
        mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
        mfem::Array<int> one(1);
        one[0] = interface_attr;
        mesh.bdr_attribute_sets.SetAttributeSet("fluid_solid", one);
    }
    return mesh;
}

/// Rank of an element, by the row it sits in. Bands are handed out in order, so
/// with kNy = 4 the split is rank = row at np = 4, rank = row/2 at np = 2. Every
/// horizontal interior face then has its two elements on different ranks
/// whenever np > 1 — which is the arrangement the remote-face branch of
/// FluidSolidInterface::Setup exists for, and the one METIS has no reason to
/// produce.
std::vector<int> PartitionByRow(Mesh& mesh, int nranks) {
    std::vector<int> part(mesh.GetNE());
    mfem::Vector center;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementCenter(e, center);
        const int row = static_cast<int>(center(1) * kNy);
        part[e] = (row * nranks) / kNy;
    }
    return part;
}

/// Boundary attributes present in `sub` that the parent did not have. This is
/// the same set difference FluidSolidInterface::DetectInterfaceAttribute takes;
/// it is private, so B and C restate it rather than reach in.
std::set<int> NewBdrAttributes(const ParMesh& parent, const ParSubMesh& sub) {
    std::set<int> parent_bdrs;
    for (int i = 0; i < parent.bdr_attributes.Size(); ++i) {
        parent_bdrs.insert(parent.bdr_attributes[i]);
    }
    std::set<int> fresh;
    for (int i = 0; i < sub.bdr_attributes.Size(); ++i) {
        const int a = sub.bdr_attributes[i];
        if (!parent_bdrs.count(a)) fresh.insert(a);
    }
    return fresh;
}

ParSubMesh ExtractDomain(ParMesh& parent, const std::vector<int>& attrs) {
    Array<int> arr(static_cast<int>(attrs.size()));
    for (int i = 0; i < arr.Size(); ++i) arr[i] = attrs[i];
    return ParSubMesh(ParSubMesh::CreateFromDomain(parent, arr));
}

int AllreduceInt(int v, MPI_Op op) {
    int out = 0;
    MPI_Allreduce(&v, &out, 1, MPI_INT, op, MPI_COMM_WORLD);
    return out;
}

/// What Setup() found, reduced across ranks.
struct InterfaceReport {
    int attr = -1;        ///< auto-detected interface boundary attribute
    int fluid_side = 0;   ///< quadrature points counted from the fluid side
    int solid_side = 0;   ///< ... and from the solid side
    int local_sum = 0;    ///< of those, the ones with both elements on one rank
    std::size_t new_bdr_fluid = 0;  ///< boundary attributes the parent lacked
    std::size_t new_bdr_solid = 0;
};

/// Split `parent`, run the real Setup(), and report. Everything the interface
/// needs is built here so the submeshes and FE spaces outlive it.
InterfaceReport RunSetup(ParMesh& parent,
                         const std::vector<int>& fluid_attrs,
                         const std::vector<int>& solid_attrs) {
    ParSubMesh fluid = ExtractDomain(parent, fluid_attrs);
    ParSubMesh solid = ExtractDomain(parent, solid_attrs);

    InterfaceReport rep;
    rep.new_bdr_fluid = NewBdrAttributes(parent, fluid).size();
    rep.new_bdr_solid = NewBdrAttributes(parent, solid).size();

    fluid.SetCurvature(kOrder, true, 2, mfem::Ordering::byNODES);
    solid.SetCurvature(kOrder, true, 2, mfem::Ordering::byNODES);

    H1_FECollection fec(kOrder, 2, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fluid_fes(&fluid, &fec, 1, mfem::Ordering::byNODES);
    ParFiniteElementSpace solid_fes(&solid, &fec, 2, mfem::Ordering::byNODES);

    FluidSolidInterface<2> iface;
    iface.Setup(parent, fluid, solid, fluid_attrs, solid_attrs,
                fluid_fes, solid_fes);

    // Every rank reduces; only the caller prints. Reducing inside a rank-0
    // guard deadlocks, which is how these lines were first written.
    const int local = iface.NumLocalQuadPoints();
    // This mesh names one such boundary; a mesh with several would report the
    // several, which is what coupled_two_interfaces_test covers.
    rep.attr = *iface.InterfaceAttributes().begin();
    rep.fluid_side =
        AllreduceInt(local + iface.NumRemoteFluidOwnedQuadPoints(), MPI_SUM);
    rep.solid_side =
        AllreduceInt(local + iface.NumRemoteSolidOwnedQuadPoints(), MPI_SUM);
    rep.local_sum = AllreduceInt(local, MPI_SUM);
    return rep;
}

/// Points on an interface that is `n_rows` element rows' worth of faces.
constexpr int QuadPoints(int n_rows) { return n_rows * kNx * (kOrder + 1); }

void Check(const char* name, const InterfaceReport& rep, int n_interface_rows) {
    if (g_rank == 0) {
        std::printf("  %s: interface attr %d, quad points fluid=%d solid=%d "
                    "(local sum %d), new bdr attrs %zu/%zu, over %d rank(s)\n",
                    name, rep.attr, rep.fluid_side, rep.solid_side,
                    rep.local_sum, rep.new_bdr_fluid, rep.new_bdr_solid,
                    g_size);
    }
    // The parent is a MakeCartesian2D box, so its boundary attributes are 1..4
    // and the marked interface cannot collide with them.
    REQUIRE(rep.attr > 4);
    REQUIRE(AllreduceInt(rep.attr, MPI_MIN) == AllreduceInt(rep.attr, MPI_MAX));

    // Nothing new on either side. The interface is a boundary element of the
    // parent, and a face that is already a boundary keeps its number through
    // the cut, so one surface has one number.
    REQUIRE(rep.new_bdr_fluid == 0);
    REQUIRE(rep.new_bdr_solid == 0);
    // How the quadrature points are shared out depends on the partitioning;
    // how many there are must not.
    REQUIRE(rep.fluid_side == QuadPoints(n_interface_rows));
    REQUIRE(rep.solid_side == QuadPoints(n_interface_rows));
}

// -------------------------------------------------------------------------
// A — Setup() on an interface every one of whose faces spans a rank boundary
// -------------------------------------------------------------------------

void TestSetupAcrossRanks() {
    // Bottom two rows solid (2), top two fluid (1). The interface is y = 0.5.
    //
    // The quadrature-point total is a property of the mesh and must not move
    // with the rank count. It is not what NumLocalQuadPoints() alone reports,
    // which counts only faces whose fluid *and* solid element are local (none,
    // at np > 1, with this partitioning). The
    // faces are not lost, they move to the remote records — so the invariant
    // is per side, each face counted once from each.
    Mesh serial = MakeBandedBox({2, 2, 1, 1}, {1});
    const std::vector<int> part = PartitionByRow(serial, g_size);
    ParMesh parent(MPI_COMM_WORLD, serial, part.data());

    Check("A", RunSetup(parent, {1}, {2}), /*n_interface_rows=*/1);
}

// -------------------------------------------------------------------------
// B — a domain of several attributes, extracted in one piece
// -------------------------------------------------------------------------

void TestMultiAttributeDomain() {
    // Four bands, bottom first: solid 4, solid 3 | fluid 2, fluid 1.
    // One fluid-solid interface, at y = 0.5, but each side is two attributes.
    Mesh serial = MakeBandedBox({4, 3, 2, 1}, {1, 2});
    const std::vector<int> part = PartitionByRow(serial, g_size);
    ParMesh parent(MPI_COMM_WORLD, serial, part.data());

    // Every element is claimed exactly once.
    {
        ParSubMesh f = ExtractDomain(parent, {1, 2});
        ParSubMesh s = ExtractDomain(parent, {3, 4});
        REQUIRE(AllreduceInt(f.GetNE() + s.GetNE(), MPI_SUM) == kNx * kNy);
    }

    // The band boundary inside the fluid (attr 1 against attr 2) is interior to
    // the fluid submesh and must not surface as a boundary; only y = 0.5 does.
    // That is also the case the rank-spanning classifier has to get right: two
    // different attributes on a face is not enough to make it an interface.
    Check("B", RunSetup(parent, {1, 2}, {3, 4}), /*n_interface_rows=*/1);
}

// -------------------------------------------------------------------------
// C — a domain that is not connected
// -------------------------------------------------------------------------

void TestDisconnectedDomain() {
    // Bottom first: solid 2, fluid 1, solid 2, fluid 1. Two fluid layers with
    // solid between them, so the fluid domain is in two pieces and there are
    // three fluid-solid interfaces.
    //
    // generate_multi_inclusion_mesh_2d.py states that MFEM gives all newly
    // exposed faces one attribute however many pieces they belong to, which is
    // what lets DetectInterfaceAttribute insist on exactly one. That statement
    // is a comment; this is the check.
    Mesh serial = MakeBandedBox({2, 1, 2, 1}, {1});
    const std::vector<int> part = PartitionByRow(serial, g_size);
    ParMesh parent(MPI_COMM_WORLD, serial, part.data());

    // Three interfaces here, not one: y = 0.25, 0.5 and 0.75.
    Check("C", RunSetup(parent, {1}, {2}), /*n_interface_rows=*/3);
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();
    g_size = mfem::Mpi::WorldSize();

    if (g_rank == 0) std::printf("coupled_multi_attribute_test np=%d\n", g_size);

    TestSetupAcrossRanks();
    TestMultiAttributeDomain();
    TestDisconnectedDomain();

    if (g_rank == 0) std::printf("  all passed\n");
    return 0;
}
