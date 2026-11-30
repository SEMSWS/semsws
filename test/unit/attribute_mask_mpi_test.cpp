// SPDX-License-Identifier: GPL-3.0-or-later
// attribute_mask_mpi_test — the attribute mask must be a property of the mesh,
// not of how many ranks are looking at it.
//
// `BuildKeptDofMask`'s documented convention is that a DOF is kept if ANY
// containing element carries a keep-set attribute, "so DOFs on attribute
// boundaries are preserved". The loop implementing it ran over
// `fes.GetNE()` -- this rank's elements. Elements are not shared between
// ranks, but the DOFs on an inter-rank face are duplicated in every
// neighbour's local vector, so for a DOF sitting on both an attribute boundary
// and a partition boundary "ANY containing element" was evaluated over a
// proper subset of them: kept on the rank holding the keep-set element, zeroed
// on the other. Nothing reduced it, so the masked gradient depended on the
// rank count, and each rank's answer was self-consistent.
//
// The count below is a property of the mesh and the space alone: a 4x4 square
// of order-3 elements has a 13x13 node lattice, and keeping the right half --
// the seven node columns from the attribute boundary rightwards -- is 91
// nodes, whatever METIS does with them.

#include "material/AttributeMask.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

constexpr int kNx = 4;
constexpr int kOrder = 3;
/// (kNx * kOrder + 1) node columns in all; the right half is the 7 from the
/// attribute boundary at x = 0.5 rightwards, over 13 rows.
constexpr int kKeptNodes = 7 * 13;

/// A unit square of quadrilaterals, attribute 2 to the right of x = 0.5 and 1
/// to the left. Taken from the vertices rather than from the element index,
/// because MFEM's Cartesian numbering runs down the columns.
Mesh TwoAttributeSquare() {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNx, Element::QUADRILATERAL, false,
                                      1.0, 1.0);
    for (int e = 0; e < mesh.GetNE(); e++) {
        Array<int> v;
        mesh.GetElementVertices(e, v);
        double cx = 0.0;
        for (int i = 0; i < v.Size(); i++) { cx += mesh.GetVertex(v[i])[0]; }
        cx /= v.Size();
        mesh.SetAttribute(e, cx > 0.5 ? 2 : 1);
    }
    mesh.SetAttributes();
    return mesh;
}

/// The kept DOFs counted once each, however many ranks hold a copy.
double KeptTrueDofs(ParFiniteElementSpace& fes,
                    const std::vector<unsigned char>& kept) {
    ParGridFunction gf(&fes);
    for (int i = 0; i < gf.Size(); i++) {
        gf(i) = kept[static_cast<std::size_t>(i)] ? 1.0 : 0.0;
    }
    Vector owned(fes.GetTrueVSize());
    gf.GetTrueDofs(owned);
    double local = owned.Sum();
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, fes.GetComm());
    return total;
}

/// Every rank holding a copy of a DOF has to have the same answer for it.
///
/// This is the property, stated directly: reducing the mask across the ranks
/// that share each DOF may not change it. It is not a restatement of the
/// implementation -- it is a claim about what `BuildKeptDofMask` returns, and
/// before the reduction went in, taking the maximum over the copies turned
/// zeros into ones at every seam that crossed the attribute boundary.
void TestTheMaskAgreesOnEveryRankThatHoldsADof() {
    Mesh serial = TwoAttributeSquare();
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);

    const std::vector<unsigned char> kept = BuildKeptDofMask(fes, mesh, {2});

    Vector as_given(fes.GetVSize());
    for (int i = 0; i < as_given.Size(); i++) {
        as_given(i) = kept[static_cast<std::size_t>(i)] ? 1.0 : 0.0;
    }
    Vector agreed(as_given);
    KeepMaxOnSharedDofs(fes, agreed);

    int disagreed = 0;
    for (int i = 0; i < as_given.Size(); i++) {
        if (agreed(i) != as_given(i)) { disagreed++; }
    }
    int total_disagreed = 0;
    MPI_Allreduce(&disagreed, &total_disagreed, 1, MPI_INT, MPI_SUM,
                  fes.GetComm());
    if (Mpi::Root()) {
        std::printf("np=%d: %d DOF copies disagreed with their neighbours\n",
                    Mpi::WorldSize(), total_disagreed);
    }
    REQUIRE(total_disagreed == 0);
}

void TestTheKeptSetIsTheSameAtEveryRankCount() {
    Mesh serial = TwoAttributeSquare();
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);

    const std::vector<unsigned char> kept =
        BuildKeptDofMask(fes, mesh, {2});
    const double total = KeptTrueDofs(fes, kept);

    // On its own this one can pass while the mask is wrong: the sum is taken
    // over true DOFs, so each shared DOF is read from its owner, and the owner
    // is often the rank that does hold the keep-set element. It is here for
    // the number -- 91 is a fact about the mesh and the order -- not as the
    // discriminating case, which is the one above and the one below.
    if (Mpi::Root()) {
        std::printf("np=%d: kept %.0f true DOFs, expected %d\n",
                    Mpi::WorldSize(), total, kKeptNodes);
    }
    REQUIRE(total == static_cast<double>(kKeptNodes));
}

/// Keeping attribute 1 instead is the mirror image, so the two masks overlap
/// in exactly the one node column they share: 91 + 91 - 169 = 13. A mask that
/// dropped interface DOFs on a partition seam does not add up, whichever rank
/// owns them -- which is what caught the defect at 2 and 4 ranks.
void TestTheOtherHalfIsItsComplementOnTheInterior() {
    Mesh serial = TwoAttributeSquare();
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);

    const double left = KeptTrueDofs(fes, BuildKeptDofMask(fes, mesh, {1}));
    const double right = KeptTrueDofs(fes, BuildKeptDofMask(fes, mesh, {2}));
    const double all = KeptTrueDofs(fes, BuildKeptDofMask(fes, mesh, {1, 2}));

    REQUIRE(all == static_cast<double>((kNx * kOrder + 1) * (kNx * kOrder + 1)));
    REQUIRE(left + right - all == static_cast<double>(kNx * kOrder + 1));
}

void TestAnEmptyKeepListKeepsEverything() {
    Mesh serial = TwoAttributeSquare();
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);

    const std::vector<unsigned char> kept = BuildKeptDofMask(fes, mesh, {});
    for (int i = 0; i < fes.GetVSize(); i++) {
        REQUIRE(kept[static_cast<std::size_t>(i)] == 1);
    }
}

void TestTheComplementIsTakenFromTheWholeMesh() {
    /// `KeepAllBut` has to see attributes this rank may not hold: a partition
    /// of a layered model routinely contains a subset of the layers, and a
    /// per-rank complement would freeze different regions on different ranks.
    Mesh serial = TwoAttributeSquare();
    ParMesh mesh(MPI_COMM_WORLD, serial);

    const std::vector<int> all = AllMeshAttributes(mesh);
    REQUIRE(all.size() == 2u);
    REQUIRE(all[0] == 1);
    REQUIRE(all[1] == 2);

    const std::vector<int> keep = KeepAllBut(mesh, {1});
    REQUIRE(keep.size() == 1u);
    REQUIRE(keep[0] == 2);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    TestTheMaskAgreesOnEveryRankThatHoldsADof();
    TestTheKeptSetIsTheSameAtEveryRankCount();
    TestTheOtherHalfIsItsComplementOnTheInterior();
    TestAnEmptyKeepListKeepsEverything();
    TestTheComplementIsTakenFromTheWholeMesh();

    if (Mpi::Root()) {
        std::printf("attribute_mask_mpi_test: all checks passed\n");
    }
    return 0;
}
