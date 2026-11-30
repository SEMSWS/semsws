// SPDX-License-Identifier: GPL-3.0-or-later
// operator_cerjan_taper_test — the sponge has to land on the point it was
// computed for.
//
// The taper is written one value per element-local node and read back by
// WaveOperatorBase against GetElementVDofs, which hands out MFEM's native
// nodal order. A GLL integration rule over the same element hands out the
// tensor-product order instead. The two agree on which points exist and
// disagree on their numbering, so a taper written in one and read in the other
// is a permutation of the right answer: still smooth, still between zero and
// one, still absorbing something, and absorbing it in the wrong place.
//
// With only the inner shell damped the taper is an explicit function of radius
// alone, so the expected value can be written down rather than compared against
// another run of the same code.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "operator/WaveOperator.hpp"
#include "operator/damping/CerjanABC.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

constexpr int kOrder = 4;
constexpr double kShellThickness = 200000.0;  ///< [m]
constexpr double kSpongeLength = 100000.0;    ///< [m], less than the shell
constexpr double kAbsorptionPercent = 6.0;

/// A chunk deep enough that the sponge covers part of it and not the rest.
Mesh MakeChunk(const Geo::RadialModel1D& model) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 20.0;
    options.angular_width_eta_deg = 20.0;
    options.center_lat_deg = 35.0;
    options.center_lon_deg = 140.0;
    options.n_xi = 4;
    options.n_eta = 4;
    options.geometry_order = 2;

    const double r_top = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {r_top - kShellThickness, r_top}, {3}, &model);
    return BuildChunkMesh(options, layering);
}

DampingConfig InnerShellOnly() {
    DampingConfig config;
    config.spherical_chunk = true;
    config.attrs = {1};  // the inner shell, and nothing lateral
    config.abc_lengths = {0.0, 0.0, kSpongeLength};
    config.alpha = {kAbsorptionPercent, kAbsorptionPercent, kAbsorptionPercent};
    return config;
}

/**
 * The value the taper must hold at a node that sits at radius r, from the
 * profile in CerjanABC.hpp: taper = exp(-a^2 d^2) with d the normalised
 * distance into the sponge and a = sqrt(-log(1 - alpha/100)).
 */
double Expected(double r, double r_bottom) {
    const double a2 = -std::log(1.0 - kAbsorptionPercent / 100.0);
    const double gap = r - r_bottom;
    if (gap >= kSpongeLength) { return 1.0; }
    const double d = std::max(0.0, std::min(1.0, 1.0 - gap / kSpongeLength));
    return std::exp(-a2 * d * d);
}

/**
 * Every entry is the taper at the node that entry will be applied to.
 *
 * The failure this pins is not a wrong profile -- the profile was right -- but
 * a right profile stored against the wrong node. Reading the node positions
 * from GetNodes() is what makes it a statement about the consumer's numbering
 * rather than about the producer's.
 */
void TestTheTaperLandsOnTheNodeItWasComputedFor() {
    const Geo::PremModel prem;
    Mesh serial = MakeChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);

    const int ngll = kOrder + 1;
    const int ngll3 = ngll * ngll * ngll;

    Vector taper;
    damping::ComputeCerjanTaper(fes, InnerShellOnly(), ngll, taper);
    REQUIRE(taper.Size() == mesh.GetNE() * ngll3);

    // The same radius the sponge measures from: the innermost vertex of the
    // mesh, which the layering put on the bottom shell.
    const double r_bottom = prem.SurfaceRadius() - kShellThickness;

    double worst = 0.0;
    int worst_element = -1;
    bool saw_damped = false, saw_undamped = false;

    Vector point(3);
    for (int e = 0; e < mesh.GetNE(); e++) {
        const FiniteElement* fe = fes.GetFE(e);
        const IntegrationRule& nodes = fe->GetNodes();
        REQUIRE(nodes.GetNPoints() == ngll3);

        ElementTransformation* trans = fes.GetElementTransformation(e);
        for (int j = 0; j < ngll3; j++) {
            trans->Transform(nodes.IntPoint(j), point);
            const double r = std::sqrt(point(0) * point(0) +
                                       point(1) * point(1) +
                                       point(2) * point(2));
            const double want = Expected(r, r_bottom);
            if (want < 1.0) { saw_damped = true; } else { saw_undamped = true; }

            const double err = std::fabs(taper(e * ngll3 + j) - want);
            if (err > worst) { worst = err; worst_element = e; }
        }
    }

    std::printf("worst taper error %.3e (element %d of %d)\n",
                worst, worst_element, mesh.GetNE());

    // Both branches have to be exercised or the check is vacuous: a taper that
    // is 1.0 everywhere passes any permutation.
    REQUIRE(saw_damped);
    REQUIRE(saw_undamped);
    REQUIRE(worst < SemTestTol(1.0e-12));
}

/**
 * The two numberings really are different, so the test above is not passing by
 * a coincidence of the element geometry.
 *
 * They differ from order 1 upward, but the order-1 permutation only exchanges
 * nodes that share a face of the reference cube; it takes order 2 before a
 * node moves in the direction the radial sponge reads.
 */
void TestTheTwoNumberingsDisagree() {
    static IntegrationRules gll_rules(0, Quadrature1D::GaussLobatto);
    for (int order = 1; order <= kOrder; order++) {
        H1_HexahedronElement fe(order, mfem::BasisType::GaussLobatto);
        const IntegrationRule& nodes = fe.GetNodes();
        const IntegrationRule& rule =
            gll_rules.Get(Geometry::CUBE, 2 * (order + 1) - 3);
        REQUIRE(rule.GetNPoints() == nodes.GetNPoints());

        int moved = 0, moved_in_z = 0;
        for (int i = 0; i < nodes.GetNPoints(); i++) {
            const IntegrationPoint& a = nodes.IntPoint(i);
            const IntegrationPoint& b = rule.IntPoint(i);
            if (std::fabs(a.x - b.x) > 1.0e-12 ||
                std::fabs(a.y - b.y) > 1.0e-12 ||
                std::fabs(a.z - b.z) > 1.0e-12) { moved++; }
            if (std::fabs(a.z - b.z) > 1.0e-12) { moved_in_z++; }
        }
        std::printf("order %d: %d of %d nodes differ, %d of them in z\n",
                    order, moved, nodes.GetNPoints(), moved_in_z);
        REQUIRE(moved > 0);
        if (order >= 2) { REQUIRE(moved_in_z > 0); }
    }
}

/**
 * @brief The box sponge refuses a chunk instead of quietly mis-damping it.
 *
 * `ComputeCerjanTaper` measures depth from a plane of the global bounding
 * box, which is the distance to the absorbing boundary only when the boundary
 * IS that plane. A chunk's inner shell is a sphere, so the box builder turns
 * the sponge into a flat slab resting on the deepest point of the chunk: full
 * thickness under the centre, nothing at all near the corners, and no
 * diagnostic either way.
 *
 * It is reachable. `CoupledSimulationFacade` builds its `DampingConfig` with
 * the three-argument constructor, which leaves `spherical_chunk` false, so a
 * coupled run on a curved chunk that asked for `geometry: spherical` in its
 * YAML was dispatched into the box builder. That is fixed, and this is the
 * guard behind the fix: the next hand-built `DampingConfig` that forgets the
 * flag stops at setup rather than absorbing nothing along most of its shell.
 *
 * The same check catches a tilted floor and relief on an absorbing free
 * surface, which are the same defect wearing different meshes.
 */
void TestTheBoxSpongeRefusesACurvedShell() {
    const Geo::PremModel model;
    Mesh mesh = MakeChunk(model);
    ParMesh pmesh(MPI_COMM_WORLD, mesh);

    H1_FECollection fec(kOrder, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&pmesh, &fec);

    // Exactly the spherical configuration, minus the one flag that routes it
    // to the builder that can handle it.
    DampingConfig config = InnerShellOnly();
    config.spherical_chunk = false;

    Vector taper;
    bool refused = false;
    try {
        damping::ComputeCerjanTaper(fes, config, kOrder + 1, taper);
    } catch (const std::exception& e) {
        refused = true;
        std::printf("refused, as it should: %.240s\n", e.what());
    }
    REQUIRE(refused);
}

/**
 * @brief And it does not refuse the box it was written for.
 *
 * A guard that fires on everything would stop every Cartesian run in the
 * repository, so the negative case is the half worth pinning: a plain box with
 * every side absorbing has to pass, and its taper has to be the profile the
 * builder has always produced.
 */
void TestTheBoxSpongeAcceptsABox() {
    Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON,
                                      1000.0, 1000.0, 1000.0);
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    H1_FECollection fec(kOrder, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&pmesh, &fec);

    DampingConfig config;
    config.spherical_chunk = false;
    config.attrs = {1, 2, 3, 4, 5, 6};
    config.abc_lengths = {250.0, 250.0, 250.0};
    config.alpha = {kAbsorptionPercent, kAbsorptionPercent, kAbsorptionPercent};

    Vector taper;
    damping::ComputeCerjanTaper(fes, config, kOrder + 1, taper);

    REQUIRE(taper.Size() > 0);
    real_t lo = 1.0, hi = 0.0;
    for (int i = 0; i < taper.Size(); i++) {
        lo = std::min(lo, taper(i));
        hi = std::max(hi, taper(i));
    }
    std::printf("box taper spans %.6f .. %.6f\n", lo, hi);
    // Damped somewhere and undamped somewhere: a sponge that did nothing, or
    // everything, would satisfy a bounds check alone.
    REQUIRE(hi > 0.999999);
    REQUIRE(lo < 0.999);
    REQUIRE(lo >= 1.0 - kAbsorptionPercent / 100.0 - SemTestTol(1.0e-12));
}

/**
 * @brief Every node SpongeRegion puts inside the sponge is damped.
 *
 * The taper and SpongeRegion -- which the sponge-point check and the `mask`
 * tool use -- are one sponge, so they agree node by node, including where the
 * sponge's inner edge cuts an element (300 m here, on 250 m elements).
 */
void TestTheTaperDampsEveryNodeTheRegionPutsInside() {
    Mesh mesh = Mesh::MakeCartesian3D(4, 4, 4, Element::HEXAHEDRON,
                                      1000.0, 1000.0, 1000.0);
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    H1_FECollection fec(kOrder, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&pmesh, &fec);

    DampingConfig config;
    config.spherical_chunk = false;
    config.attrs = {5};   // x- only
    config.abc_lengths = {300.0, 300.0, 300.0};
    config.alpha = {kAbsorptionPercent, kAbsorptionPercent, kAbsorptionPercent};

    Vector taper;
    damping::ComputeCerjanTaper(fes, config, kOrder + 1, taper);
    const damping::SpongeRegion region(pmesh, config);

    const int ngll3 = (kOrder + 1) * (kOrder + 1) * (kOrder + 1);
    const real_t a2 = -std::log(1.0 - kAbsorptionPercent / 100.0);
    int checked = 0;
    DenseMatrix points;
    Vector x;
    for (int e = 0; e < fes.GetNE(); e++) {
        const IntegrationRule& nodes = fes.GetFE(e)->GetNodes();
        fes.GetElementTransformation(e)->Transform(nodes, points);
        for (int j = 0; j < ngll3; j++) {
            points.GetColumnReference(j, x);
            const real_t d = region.Depth(x);
            const real_t t = taper(e * ngll3 + j);
            REQUIRE(std::abs(t - std::exp(-a2 * d * d)) <= SemTestTol(1.0e-12));
            if (d > 0.0 && x(0) > 250.0 - 1.0e-6) { checked++; }
        }
    }
    // Some of them sit in the elements whose centre (375 m) is outside.
    REQUIRE(checked > 0);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestTheTwoNumberingsDisagree();
    TestTheTaperLandsOnTheNodeItWasComputedFor();
    TestTheBoxSpongeRefusesACurvedShell();
    TestTheBoxSpongeAcceptsABox();
    TestTheTaperDampsEveryNodeTheRegionPutsInside();
    return 0;
}
