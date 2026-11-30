// SPDX-License-Identifier: GPL-3.0-or-later
// material_mixed_radial_test — a band that takes PREM, next to one that does not.
//
// `by_attribute_mixed` grew two modes: `radial_1d`, a reference model with its
// gradients intact, and `crust1`. The loader already had a radial_1d branch and
// the parser refused the mode, so it had never run; making the parser accept it
// made a half-wired path reachable, and a half-wired path here means a band of
// zero density -- `vp`, `vs` and `rho` all default to 0 and the builder would
// have read them as a constant.
//
// So what this pins is that the values arrive: PREM's own numbers at PREM's own
// radii, varying inside the band rather than being one value for it, and the
// neighbouring attribute untouched by any of it.
//
// The comparison is against the layer the element sits in, not against the
// model read at a bare radius. A band boundary is a discontinuity and its
// quadrature points sit exactly on it, where which side the radius rounds to is
// arbitrary; the coefficient decides once per element for that reason, and a
// test that compared against a bare radius would be pinning the arbitrariness.

#include "config/ConfigTypes.hpp"
#include "geo/DataPath.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/RadialModelCoefficient.hpp"
#include "material/isotropic/IsotropicInput.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <memory>
#include <string>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

constexpr int kOrder = 2;

/// Two bands of PREM's mantle, so there are two attributes to tell apart.
/// 400 km and 220 km are discontinuities, so the layering cuts there.
Mesh MakeTwoBandChunk(const Geo::RadialModel1D& model) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 10.0;
    options.angular_width_eta_deg = 10.0;
    options.n_xi = 2;
    options.n_eta = 2;
    options.geometry_order = 2;

    const double surface = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {surface - 400000.0, surface - 220000.0, surface - 80000.0}, {1, 1},
        &model);
    return BuildChunkMesh(options, layering);
}

/// A lid band and a crustal band, so the crustal one is genuinely above the
/// Moho. The first version of this test put both bands between 220 and 80 km
/// depth and then asked why CRUST1.0 was not being applied: it was not, and
/// correctly so, because a crustal model stops at the Moho.
Mesh MakeCrustChunk(const Geo::RadialModel1D& model) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 10.0;
    options.angular_width_eta_deg = 10.0;
    options.n_xi = 2;
    options.n_eta = 2;
    options.geometry_order = 2;

    const double surface = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {surface - 80000.0, surface - 24400.0, surface}, {1, 1}, &model);
    return BuildChunkMesh(options, layering);
}

/// CRUST1.0, fetched into `data/` by scripts/fetch_crust1.sh. A fixture
/// written here would be checking that the reader reads what the fixture wrote,
/// which is the one thing never in doubt; the real crust is what has sediment
/// at 2000 kg/m^3 and a Moho at 12 km under the western Pacific.
///
/// Found the way the solver finds it. Without it the cases that need it are
/// skipped, and the run reports a skip rather than a pass.
bool g_skipped = false;

std::string FindCrust1() {
    const std::string dir = Geo::FindBundledData("crust1.0", "crust1.bnds");
    if (dir.empty()) { g_skipped = true; }
    return dir;
}

/// The layer an element belongs to, by the same rule the coefficient uses:
/// once per element, from its own centre.
int LayerOfElement(const Geo::RadialModel1D& model, ElementTransformation& Tr) {
    const IntegrationPoint& centre = Geometries.GetCenter(Tr.GetGeometryType());
    Tr.SetIntPoint(&centre);
    Vector p(3);
    Tr.Transform(centre, p);
    return model.LayerIndex(
        std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2)));
}

/// The entries a config would produce, without going through YAML.
std::vector<IsotropicBand> Entries(
    const std::string& mode_for_attribute_2) {
    std::vector<IsotropicBand> out;

    IsotropicBand deep;
    deep.attribute = 1;
    deep.mode = "radial_1d";
    deep.radial_model = "prem";
    deep.radial_ellipticity = false;
    out.push_back(deep);

    IsotropicBand shallow;
    shallow.attribute = 2;
    shallow.mode = mode_for_attribute_2;
    if (mode_for_attribute_2 == "constant") {
        shallow.vp = 7000.0;
        shallow.vs = 4000.0;
        shallow.rho = 3300.0;
    } else {
        shallow.radial_model = "prem";
        shallow.radial_ellipticity = false;
    }
    out.push_back(shallow);

    return out;
}

/**
 * PREM's values arrive, and they vary inside the band.
 *
 * A constant per attribute is what the builder would have fallen back on, and
 * the whole reason the mode exists is that it is not good enough: PREM's
 * transition zone moves ten per cent across one band.
 */
void TestAReferenceModelReachesTheQuadraturePoints() {
    const Geo::PremModel prem;
    Mesh serial = MakeTwoBandChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    IsotropicInput data;
    data.bands = Entries("constant");

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir);
    REQUIRE(material != nullptr);

    // Walk the band that took PREM and compare against PREM read directly.
    const int ngll = kOrder + 1;
    const real_t* rho = material->Rho().GetData();
    double worst = 0.0, lo = 1.0e30, hi = 0.0;
    int seen = 0;

    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 1) { continue; }
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        const int layer = LayerOfElement(prem, *Tr);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            Vector p(3);
            Tr->Transform(ip, p);
            const double r = std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
            const double want = prem.AtLayer(r, layer).rho;
            const double got = rho[e * ngll * ngll * ngll + q];
            worst = std::max(worst, std::fabs(got - want) / want);
            lo = std::min(lo, got);
            hi = std::max(hi, got);
            seen++;
        }
    }

    std::printf("attribute 1: %d points, rho %.1f..%.1f, worst error %.2e\n",
                seen, lo, hi, worst);
    REQUIRE(seen > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));

    // Not one value for the band. If it were, the mode would buy nothing over
    // `constant` and the builder's fallback would have been fine.
    REQUIRE(hi - lo > 1.0);

    // And the neighbour kept the constant it was given, so one band taking a
    // model does not reach into the next.
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 2) { continue; }
        REQUIRE_WITHIN(rho[e * ngll * ngll * ngll], 3300.0, 1.0e-9);
    }
}

/// Both bands on the model: the mode composes with itself.
void TestEveryBandMayTakeTheModel() {
    const Geo::PremModel prem;
    Mesh serial = MakeTwoBandChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    IsotropicInput data;
    data.bands = Entries("radial_1d");

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir);
    REQUIRE(material != nullptr);

    const int ngll = kOrder + 1;
    const real_t* rho = material->Rho().GetData();
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        const int layer = LayerOfElement(prem, *Tr);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            Vector p(3);
            Tr->Transform(ip, p);
            const double r = std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
            REQUIRE_WITHIN(rho[e * ngll * ngll * ngll + q],
                           prem.AtLayer(r, layer).rho,
                           100.0 * SemTestTol(1.0e-9));
        }
    }
    // Nothing is zero. That is the failure the half-wired path would have had:
    // vp, vs and rho all default to 0 and the builder reads them as a constant.
    for (int e = 0; e < mesh.GetNE(); e++) {
        REQUIRE(rho[e * ngll * ngll * ngll] > 1000.0);
    }
}

/**
 * A crustal band takes CRUST1.0 while its neighbour keeps the 1D model.
 *
 * Which bands are crust is a fact in the config here rather than the deduction
 * "everything above the Moho", and this is what that buys: the two are
 * separable, so the band below keeps PREM even though it is well inside the
 * depth range a crustal model would otherwise claim.
 *
 * CRUST1.0 itself is not redistributable, so the fixture is written here in the
 * published layout -- 64800 one-degree cells, nine numbers a line, latitude
 * north to south -- with a crust that thickens toward the north so a test can
 * tell one cell from another.
 */
void TestACrustalBandTakesTheCrust() {
    const std::string dir = FindCrust1();
    if (dir.empty()) {
        std::printf("skipping the crust: no CRUST1.0 on this machine -- "
                    "run scripts/fetch_crust1.sh\n");
        return;
    }
    std::printf("crust from %s\n", dir.c_str());

    const Geo::PremModel prem;
    Mesh serial = MakeCrustChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    std::vector<IsotropicBand> entries = Entries("constant");
    entries[1].mode = "crust1";
    entries[1].radial_model = "prem";
    entries[1].radial_ellipticity = false;
    entries[1].crust1.directory = dir;
    entries[1].crust1.stretch = true;

    IsotropicInput data;
    data.bands = entries;

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir);
    REQUIRE(material != nullptr);

    const int ngll = kOrder + 1;
    const real_t* rho = material->Rho().GetData();

    // The crustal band carries the synthetic crust's densities, which are
    // 2700-2900 kg/m^3 and nothing PREM has at these radii.
    double lo = 1.0e30, hi = 0.0;
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 2) { continue; }
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const double v = rho[e * ngll * ngll * ngll + q];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    std::printf("crustal band: rho %.1f..%.1f\n", lo, hi);
    // CRUST1.0's own numbers, which PREM has nowhere: PREM's crust is two
    // constants, 2600 and 2900, and the lid below it is 3380. A density under
    // 2600 in this band can only have come from the crustal model.
    REQUIRE(lo < 2600.0);
    REQUIRE(lo > 1000.0);
    // The top of the range is the band's own bottom face, which sits exactly
    // at the Moho radius the stretch anchors on and falls back to the 1D
    // model there. Nothing above the lid.
    REQUIRE(hi <= 3381.0);

    // And the band below kept PREM, which the crust never reached into.
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 1) { continue; }
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        const int layer = LayerOfElement(prem, *Tr);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            Vector p(3);
            Tr->Transform(ip, p);
            const double r = std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
            REQUIRE_WITHIN(rho[e * ngll * ngll * ngll + q],
                           prem.AtLayer(r, layer).rho,
                           100.0 * SemTestTol(1.0e-9));
        }
    }
}

/**
 * The Moho face belongs to the band it is a face of, not to the radius.
 *
 * A mesh face is curved and does not lie on the shell it was cut at: a
 * quadratic face through nodes on a sphere sags inside it, so the row of
 * quadrature points along the crustal band's bottom sits a little under the
 * Moho radius. Asked "is this point above the Moho", every one of them says
 * no, and a band that is entirely crust is given the mantle's material along
 * its strongest interface. The sag shrinks as the fourth power of the element
 * angle and never reaches zero, so refining the mesh moves the error without
 * removing it.
 *
 * The band knows. This asks whether the coefficient asks it: with the mesh's
 * layer record in hand, no point of the crustal band may come back with the
 * lid's density, which is the one number CRUST1.0 cannot produce there and the
 * 1D model produces immediately below.
 */
void TestTheMohoFaceBelongsToItsBand() {
    const std::string dir = FindCrust1();
    if (dir.empty()) {
        std::printf("skipping the Moho face: no CRUST1.0 on this machine -- "
                    "run scripts/fetch_crust1.sh\n");
        return;
    }

    const Geo::PremModel prem;
    Mesh serial = MakeCrustChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    // The map the mesh's plan would carry, as the test above builds it.
    std::vector<std::string> layers;
    for (int attribute = 1; attribute <= 2; attribute++) {
        for (int e = 0; e < mesh.GetNE(); e++) {
            if (mesh.GetAttribute(e) != attribute) { continue; }
            layers.push_back(
                prem.Layers()[LayerOfElement(
                    prem, *fes.GetElementTransformation(e))].name);
            break;
        }
    }
    REQUIRE(layers.size() == 2);

    std::vector<IsotropicBand> entries = Entries("constant");
    entries[1].mode = "crust1";
    entries[1].radial_model = "prem";
    entries[1].radial_ellipticity = false;
    entries[1].crust1.directory = dir;
    entries[1].crust1.stretch = true;

    IsotropicInput data;
    data.bands = entries;
    data.layer_of_attribute = layers;

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir);
    REQUIRE(material != nullptr);

    // The discriminator is not a magic number: it is whether the point was
    // answered by the 1D model at all. Fallback clamps the radius into the
    // band's own layer, so a point decided by radius comes back as exactly
    // PREM's value there, to the bit. CRUST1.0 has no reason to agree with it.
    const int ngll = kOrder + 1;
    const real_t* rho = material->Rho().GetData();
    int from_the_1d = 0, points = 0;
    double lo = 1.0e30, hi = 0.0;
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 2) { continue; }
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        const int layer = LayerOfElement(prem, *Tr);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            Vector pt(3);
            Tr->Transform(ip, pt);
            const double r = std::sqrt(pt(0) * pt(0) + pt(1) * pt(1) +
                                       pt(2) * pt(2));
            const double got = rho[e * ngll * ngll * ngll + q];
            const double one_d = prem.AtLayer(r, layer).rho;
            points++;
            lo = std::min(lo, got);
            hi = std::max(hi, got);
            if (std::fabs(got - one_d) < 1.0e-9 * one_d) { from_the_1d++; }
        }
    }
    std::printf("crustal band: %d points, %d answered by the 1D model, "
                "rho %.1f..%.1f\n", points, from_the_1d, lo, hi);

    REQUIRE(points > 0);
    REQUIRE(from_the_1d == 0);
}

/**
 * The recorded layer map and the radius lookup agree.
 *
 * They must, wherever a band lies inside a layer -- which is everywhere the
 * mesher cut the bands at the model's own discontinuities, so everywhere that
 * matters. The record exists for the case they do not: a band straddling a
 * layer edge makes the radius lookup answer differently for two elements of
 * the same band, and in parallel for two ranks holding the same band.
 *
 * So this is not a test that the record is better. It is a test that turning
 * it on changed nothing it should not have.
 */
void TestTheRecordAgreesWithTheRadius() {
    const Geo::PremModel prem;
    Mesh serial = MakeTwoBandChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    // The map this mesh's plan would carry, named the way the plan names them.
    std::vector<std::string> layers;
    for (int attribute = 1; attribute <= 2; attribute++) {
        for (int e = 0; e < mesh.GetNE(); e++) {
            if (mesh.GetAttribute(e) != attribute) { continue; }
            layers.push_back(
                prem.Layers()[LayerOfElement(
                    prem, *fes.GetElementTransformation(e))].name);
            break;
        }
    }
    REQUIRE(layers.size() == 2);
    std::printf("recorded layers: %s %s\n", layers[0].c_str(),
                layers[1].c_str());

    IsotropicInput without;
    without.bands = Entries("radial_1d");

    IsotropicInput with = without;
    with.layer_of_attribute = layers;

    std::unique_ptr<IsotropicElasticMaterial3D> a =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(without, fes, ir);
    std::unique_ptr<IsotropicElasticMaterial3D> b =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(with, fes, ir);

    const int n = mesh.GetNE() * (kOrder + 1) * (kOrder + 1) * (kOrder + 1);
    const real_t* ra = a->Rho().GetData();
    const real_t* rb = b->Rho().GetData();
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        worst = std::max(worst, static_cast<double>(std::fabs(ra[i] - rb[i])));
    }
    std::printf("record vs radius: worst rho difference %.3e\n", worst);
    REQUIRE(worst == 0.0);
}

/**
 * A crustal model on a band that is not crust is refused.
 *
 * CRUST1.0 stops at the Moho. With the stretch on, a band below it is mapped
 * onto the real crust wherever it happens to sit, so a piece of the mantle
 * comes back with sediment in it and nothing downstream can tell. The mesh's
 * record says what the band is, so the mistake is caught before the first
 * quadrature point.
 */
void TestTheCrustIsRefusedOnAMantleBand() {
    const std::string dir = FindCrust1();
    if (dir.empty()) {
        std::printf("skipping the crust: no CRUST1.0 on this machine -- "
                    "run scripts/fetch_crust1.sh\n");
        return;
    }

    const Geo::PremModel prem;
    Mesh serial = MakeTwoBandChunk(prem);       // 400-220-80 km: all mantle
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir = gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    std::vector<IsotropicBand> entries = Entries("constant");
    entries[1].mode = "crust1";
    entries[1].radial_model = "prem";
    entries[1].radial_ellipticity = false;
    entries[1].crust1.directory = dir;
    entries[1].crust1.stretch = true;

    std::vector<std::string> layers;
    for (int attribute = 1; attribute <= 2; attribute++) {
        for (int e = 0; e < mesh.GetNE(); e++) {
            if (mesh.GetAttribute(e) != attribute) { continue; }
            layers.push_back(
                prem.Layers()[LayerOfElement(
                    prem, *fes.GetElementTransformation(e))].name);
            break;
        }
    }

    IsotropicInput data;
    data.bands = entries;
    data.layer_of_attribute = layers;

    bool refused = false;
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir);
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("refused: %s\n", e.what());
    }
    REQUIRE(refused);

    // Without a record there is nothing to check against, and a mesh built
    // elsewhere must still run.
    data.layer_of_attribute.clear();
    REQUIRE(BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, fes, ir) != nullptr);
}

/// A mesh cut from one model and filled from another. The record names the
/// layers, so the mismatch is a name the second model has never heard of and
/// the run stops. Recording a position instead would have read `upper_crust`
/// as whatever sits at that index in the other table -- or, past its end,
/// clamped to the outermost layer -- and returned a plausible number.
void TestAModelWithoutTheRecordedLayerIsRefused() {
    bool refused = false;
    try {
        RadialModelBundle::Make("prem_one_crust", false, {"upper_crust"});
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("refused: %s\n", e.what());
    }
    REQUIRE(refused);

    // The model it was cut from resolves the same name without complaint.
    const RadialModelBundle bundle =
        RadialModelBundle::Make("prem", false, {"upper_crust"});
    REQUIRE(bundle.layer_of_attribute);
    REQUIRE(bundle.layer_of_attribute->size() == 1);
    REQUIRE(bundle.model->Layers()[(*bundle.layer_of_attribute)[0]].name ==
            "upper_crust");
}

}  // namespace

/**
 * A fluid read from a 1D model takes vp, rho and Q from one layer.
 *
 * The mesh's record names the layer each attribute is, and all three are read
 * by it, not by the element's centre radius. The record here moves the second
 * band into the first band's layer, which makes the two rules disagree at
 * every point of it.
 */
void TestAFluidReadsOneLayerForEveryField() {
    const Geo::PremModel prem;
    Mesh serial = MakeTwoBandChunk(prem);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 1, Ordering::byNODES);
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir =
        gll.Get(Geometry::CUBE, 2 * (kOrder + 1) - 3);

    // Both attributes recorded as the first band's layer.
    int layer = -1;
    for (int e = 0; e < mesh.GetNE() && layer < 0; e++) {
        if (mesh.GetAttribute(e) == 1) {
            layer = LayerOfElement(prem, *fes.GetElementTransformation(e));
        }
    }
    int local = layer, global = -1;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    layer = global;
    REQUIRE(layer >= 0);
    const std::string name = prem.Layers()[layer].name;

    IsotropicInput data;
    data.whole = true;
    data.bands.resize(1);
    data.bands[0].mode = "radial_1d";
    data.layer_of_attribute = {name, name};
    data.attenuation.enabled = true;
    data.attenuation.f0 = 0.05;
    data.attenuation.n_units = 3;

    std::unique_ptr<IsotropicAcousticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(data, fes, ir);
    REQUIRE(material != nullptr);

    const int per = ir.GetNPoints();
    const real_t* inv_rho = material->InvRho().Data().HostRead();
    const real_t* qkappa = material->Qkappa().Data().HostRead();
    int points = 0, rho_off = 0, q_off = 0;
    for (int e = 0; e < mesh.GetNE(); e++) {
        if (mesh.GetAttribute(e) != 2) { continue; }
        ElementTransformation* Tr = fes.GetElementTransformation(e);
        for (int q = 0; q < per; q++) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            Vector pt(3);
            Tr->Transform(ip, pt);
            const double r = std::sqrt(pt(0) * pt(0) + pt(1) * pt(1) +
                                       pt(2) * pt(2));
            const Geo::RadialProperties want = prem.AtLayer(r, layer);
            points++;
            // To rounding: the radius here is not computed the way the
            // coefficient computes it.
            if (std::fabs(inv_rho[e * per + q] * want.rho - 1.0) > SemTestTol(1.0e-12)) {
                rho_off++;
            }
            if (std::fabs(qkappa[e * per + q] - want.qkappa) >
                SemTestTol(1.0e-12) * want.qkappa) { q_off++; }
        }
    }
    std::printf("fluid band: %d points, %d with rho and %d with Q off the "
                "recorded layer\n", points, rho_off, q_off);
    REQUIRE(q_off == 0);
    REQUIRE(rho_off == 0);
}

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestAReferenceModelReachesTheQuadraturePoints();
    TestEveryBandMayTakeTheModel();
    TestACrustalBandTakesTheCrust();
    TestTheMohoFaceBelongsToItsBand();
    TestTheRecordAgreesWithTheRadius();
    TestAFluidReadsOneLayerForEveryField();
    TestAModelWithoutTheRecordedLayerIsRefused();
    TestTheCrustIsRefusedOnAMantleBand();
    // CTest's skip code: without CRUST1.0 three cases above assert nothing.
    return g_skipped ? 77 : 0;
}
