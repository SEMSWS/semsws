// SPDX-License-Identifier: GPL-3.0-or-later
// coupled_partition_test — mesh.partition_method: metis_coupled.
//
// What it promises, checked on the partition it returns: every part has
// elements and some of both phases, the two elements across an interface face
// are on one part unless the group they would join is over the cap, the phases
// are balanced, and where it cannot (more parts than elements, than fluid) it
// says so. On boxes in 2D and 3D, with several fluid regions, with steps whose
// interface faces chain a whole slope together, at 1 to 8 parts and at many
// more.

#include "util/CoupledPartition.hpp"

#include "Require.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace mfem;
using namespace SEM;

namespace {

using Where = std::function<bool(const Vector&)>;

/// A box whose elements are fluid (attribute 1, or 3 where `second`) or solid.
Mesh Box(const std::vector<int>& n, const Where& fluid, const Where& second = nullptr) {
    Mesh mesh = n.size() == 2
        ? Mesh::MakeCartesian2D(n[0], n[1], Element::QUADRILATERAL, false, n[0], n[1])
        : Mesh::MakeCartesian3D(n[0], n[1], n[2], Element::HEXAHEDRON, n[0], n[1], n[2]);
    for (int e = 0; e < mesh.GetNE(); e++) {
        Vector c;
        mesh.GetElementCenter(e, c);
        mesh.SetAttribute(e, !fluid(c) ? 2 : second && second(c) ? 3 : 1);
    }
    mesh.SetAttributes();
    return mesh;
}

/// Independent of the code under test: count what it is judged by.
PartitionStats Check(const std::string& name, const Mesh& mesh, const std::set<int>& fluid,
                     int nparts, double max_imbalance) {
    const CoupledPartition p = PartitionCoupled(mesh, nparts, fluid);
    std::printf("%-28s np=%-3d %s | group %d, loose %d, moved %d\n", name.c_str(), nparts,
                p.stats.ToString().c_str(), p.largest_group, p.loose_faces, p.repaired);
    REQUIRE(static_cast<int>(p.part.size()) == mesh.GetNE());
    std::vector<int> f(nparts, 0), s(nparts, 0);
    for (int e = 0; e < mesh.GetNE(); e++) {
        REQUIRE(p.part[e] >= 0 && p.part[e] < nparts);
        (fluid.count(mesh.GetAttribute(e)) ? f : s)[p.part[e]]++;
    }
    int split = 0;
    for (int i = 0; i < mesh.GetNumFaces(); i++) {
        int a, b;
        mesh.GetFaceElements(i, &a, &b);
        if (b < 0 || p.part[a] == p.part[b]) { continue; }
        split += fluid.count(mesh.GetAttribute(a)) != fluid.count(mesh.GetAttribute(b));
    }
    for (int q = 0; q < nparts; q++) {
        REQUIRE(f[q] > 0);
        REQUIRE(s[q] > 0);
    }
    REQUIRE(split == p.stats.split_faces);
    REQUIRE(split <= p.loose_faces);
    REQUIRE(p.stats.FluidImbalance() <= max_imbalance);
    REQUIRE(p.stats.SolidImbalance() <= max_imbalance);
    REQUIRE(p.Warning().empty() == (split == 0));

    // The same again: every program that loads the mesh partitions it.
    REQUIRE(PartitionCoupled(mesh, nparts, fluid).part == p.part);
    return p.stats;
}

void TestBoxes() {
    const Mesh flat2 = Box({32, 16}, [](const Vector& c) { return c(1) > 12; });
    const Mesh flat3 = Box({12, 12, 10}, [](const Vector& c) { return c(2) > 8; });
    // A sheet of solid between two waters, and a pocket of a third attribute
    // aside: an element can be in an interface face on both its sides.
    const Mesh sheet = Box({16, 8, 12},
        [](const Vector& c) { return (c(2) > 6 && c(2) < 8) || c(2) > 9; },
        [](const Vector& c) { return c(2) > 9; });
    const Mesh thin = Box({24, 12}, [](const Vector& c) { return std::fabs(c(1) - 6.5) > 1; });
    const Mesh pockets = Box({16, 16, 8}, [](const Vector& c) {
        return std::pow(c(0) - 4, 2) + std::pow(c(1) - 4, 2) + std::pow(c(2) - 4, 2) < 9
            || (c(0) > 10 && c(1) > 10 && c(2) > 4);
    });
    for (int np = 1; np <= 8; np++) {
        REQUIRE(Check("2D flat", flat2, {1}, np, 1.15).split_faces == 0);
        REQUIRE(Check("3D flat", flat3, {1}, np, 1.15).split_faces == 0);
        REQUIRE(Check("3D, two waters", sheet, {1, 3}, np, 1.2).split_faces == 0);
        REQUIRE(Check("2D, solid sheet in water", thin, {1}, np, 1.2).split_faces == 0);
        Check("3D, pockets", pockets, {1}, np, 1.25);
    }
}

/// Steps: a solid element's side touches water too, so the interface faces of
/// a slope chain all its elements into one group. The cap cuts the chain.
void TestChains() {
    const Mesh slope2 = Box({64, 64}, [](const Vector& c) { return c(1) > c(0) + 0.5; });
    const Mesh stairs3 = Box({20, 20, 16}, [](const Vector& c) {
        return c(2) > 8 + 4 * std::sin(c(0) / 3) * std::cos(c(1) / 4);
    });
    for (int np = 1; np <= 8; np++) {
        const CoupledPartition whole = PartitionCoupled(slope2, np, {1});
        // The slope is one chain of 127 elements. No group holds more than an
        // eighth of a part's average of either phase, so past a few parts the
        // chain is cut, and METIS keeps most of the cuts off a part's edge.
        REQUIRE(whole.largest_group <= std::min(127, 64 * 64 / np / 8 + 2));
        REQUIRE((whole.loose_faces > 0) == (whole.largest_group < 127));
        Check("2D slope", slope2, {1}, np, 1.15);
        Check("3D stairs", stairs3, {1}, np, 1.15);
    }
    for (int np : {16, 32, 64}) {
        Check("2D slope", slope2, {1}, np, 1.4);
        Check("3D stairs", stairs3, {1}, np, 1.4);
    }
}

/// More parts than there are interface pairs, down to an element or two of a
/// phase to a part.
void TestMoreParts() {
    const Mesh mesh = Box({4, 40}, [](const Vector& c) { return c(1) > 20; });   // 4 pairs
    for (int np : {5, 8, 16, 32, 40}) { Check("4 pairs", mesh, {1}, np, 2.5); }
    // As many parts as fluid elements: each has exactly one.
    const Mesh layer = Box({4, 4, 8}, [](const Vector& c) { return c(2) > 7; });
    REQUIRE(Check("one water element a part", layer, {1}, 16, 1.5).max_fluid == 1);
}

void TestWhatCannotBeDone() {
    const Mesh mesh = Box({4, 4, 8}, [](const Vector& c) { return c(2) > 7; });
    // 16 water elements for 20 parts: four parts have none, and it says so.
    const CoupledPartition few = PartitionCoupled(mesh, 20, {1});
    REQUIRE(few.part.size() == 128);
    REQUIRE(few.stats.no_fluid == 4);
    REQUIRE(few.stats.no_solid == 0);
    REQUIRE(few.stats.empty == 0);
    REQUIRE(few.Warning().find("4 of 20 parts have no fluid elements: the mesh has 16")
            != std::string::npos);

    // Nearly a part to every element: none is left empty, and no pair is kept.
    const Mesh tall = Box({4, 40}, [](const Vector& c) { return c(1) > 20; });
    for (int np : {100, 150, 160}) {
        const CoupledPartition many = PartitionCoupled(tall, np, {1});
        REQUIRE(many.part.size() == 160);
        REQUIRE(many.stats.empty == 0);
        REQUIRE(many.stats.no_fluid >= np - 80 && many.stats.no_solid >= np - 80);
        REQUIRE(many.Warning().find("have no fluid elements: the mesh has 80")
                != std::string::npos);
    }

    // Nothing to do it with: no partition, and a reason to fall back with.
    for (const auto& [np, fluid, why] :
         {std::make_tuple(200, std::set<int>{1}, "fewer elements (128) than parts (200)"),
          std::make_tuple(4, std::set<int>{7}, "no fluid"),
          std::make_tuple(4, std::set<int>{1, 2}, "no solid")}) {
        const CoupledPartition none = PartitionCoupled(mesh, np, fluid);
        REQUIRE(none.part.empty());
        REQUIRE(none.Warning().find(why) != std::string::npos);
        REQUIRE(none.Warning().find("metis was") != std::string::npos);
    }

    const CoupledPartition one = PartitionCoupled(mesh, 1, {1});
    for (int p : one.part) { REQUIRE(p == 0); }
}

/// MeasurePartition of a partition somebody else made.
void TestMeasure() {
    const Mesh mesh = Box({4, 2}, [](const Vector& c) { return c(1) > 1; });
    // Cut between water and solid, the worst there is.
    std::vector<int> part(mesh.GetNE());
    for (int e = 0; e < mesh.GetNE(); e++) { part[e] = mesh.GetAttribute(e) == 1; }
    const PartitionStats s = MeasurePartition(mesh, part.data(), 2, {1});
    REQUIRE(s.interface_faces == 4 && s.split_faces == 4 && s.edge_cut == 4);
    REQUIRE(s.no_fluid == 1 && s.no_solid == 1 && s.empty == 0);
    REQUIRE_NEAR(s.FluidImbalance(), 2.0, 1e-12);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestBoxes();
    TestChains();
    TestMoreParts();
    TestWhatCannotBeDone();
    TestMeasure();
    std::printf("coupled_partition_test: ok\n");
    return 0;
}
