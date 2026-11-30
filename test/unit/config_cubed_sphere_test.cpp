// SPDX-License-Identifier: GPL-3.0-or-later
// config_cubed_sphere_test — the mesh section that the mesher and the run share.
//
// The mesher stays a separate program; what it stops being is a separate
// parameter surface. So what this pins is the half of that which is a
// statement about the config: the block parses, the geometry comes back, and
// the two values that cannot be recovered from a mesh file -- the model and
// the ellipticity -- are demanded rather than defaulted.
//
// The other half, that sphere_mesh and the solver read the same fields out of it,
// belongs to those programs and is checked where they are.

#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <stdexcept>
#include <vector>

#include "Require.hpp"
#include <cmath>

using namespace SEM;

namespace {

const char* kPath = "config_cubed_sphere_test.yaml";

/// The rest of a config, so each case can say only what it is about.
const char* kAround =
    "simulation:\n"
    "  dimension: 3\n"
    "  order: 4\n"
    "  dt: 0.06\n"
    "  steps: 10\n"
    "  directory: ./out\n"
    "material:\n"
    "  type: isotropic_elastic\n"
    "  format: radial_1d\n"
    "  model: prem\n"
    "  ellipticity: false\n"
    "boundary: {}\n"
    "sources:\n"
    "  list:\n"
    "  - {type: force, location: [0.0, 0.0, 6300000.0],\n"
    "     direction: [0.0, 0.0, 1.0],\n"
    "     wavelet: {type: ricker, frequency: 0.01, delay: 100.0, amplitude: 1.0}}\n"
    "receivers:\n"
    "  type: [DISP]\n"
    "  output:\n"
    "    formats: [ascii]\n"
    "    filename: seismograms\n"
    "  list:\n"
    "  - {name: R1, location: [0.0, 100000.0, 6300000.0]}\n"
    "device:\n"
    "  type: cpu\n";

YamlConfig Load(const std::string& body) {
    std::ofstream out(kPath);
    out << body;
    out.close();
    return YamlConfig(kPath);
}

std::string WithMesh(const std::string& mesh_and_geo) {
    return std::string(kAround) + mesh_and_geo;
}

/// The two mesh-level keys every cubed-sphere config has to carry. They sit in
/// `mesh:` because they describe the mesh, not a coordinate system: the model
/// its bands were cut at, and whether it was stretched onto the spheroid.
const char* kMeshModel =
    "  model: prem\n"
    "  ellipticity: false\n";

/// A block that states everything comes back stating everything.
void TestTheGeometryComesBack() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n" + std::string(kMeshModel) +
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"
        "  cubed_sphere:\n"
        "    domain: ball\n"
        "    geometry_order: 3\n"
        "    n_along: 16\n"
        "    n_across: 12\n"
        "    cube_radius: 610000.0\n"
        "    doubling_margin: 0.9\n"
        "    doubling_radii: [5271666.0, 3103583.0]\n"
        "    topography: /data/ETOPO1.grd\n"
        "    taper_depth: 180000.0\n"
        "    topography_nodes: 3.0\n"));
    REQUIRE_VALID(config);

    const CubedSphereConfig cs = config.GetCubedSphereConfig();
    REQUIRE(cs.domain == "ball");
    REQUIRE(cs.geometry_order == 3);
    REQUIRE(cs.n_along == 16);
    REQUIRE(cs.n_across == 12);
    REQUIRE_NEAR(cs.cube_radius, 610000.0, 1e-9);
    REQUIRE_NEAR(cs.doubling_margin, 0.9, 1e-12);
    REQUIRE(cs.doubling_radii.size() == 2);
    REQUIRE_NEAR(cs.doubling_radii[1], 3103583.0, 1e-9);
    REQUIRE(cs.topography == "/data/ETOPO1.grd");
    REQUIRE_NEAR(cs.taper_depth, 180000.0, 1e-9);
    REQUIRE_NEAR(cs.topography_nodes, 3.0, 1e-12);
}

/// A chunk states where it is, and the defaults are the mesher's own.
void TestAChunkAndTheDefaults() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n" + std::string(kMeshModel) +
        "  file: japan.mesh\n"
        "  max_freq: 0.05\n"
        "  ppw: 5.0\n"
        "  cubed_sphere:\n"
        "    domain: chunk\n"
        "    latitude: 38.0\n"
        "    longitude: 141.0\n"
        "    azimuth: 20.0\n"
        "    width_along: 30.0\n"
        "    width_across: 10.0\n"
        "    depth: 700000.0\n"));
    REQUIRE_VALID(config);

    const CubedSphereConfig cs = config.GetCubedSphereConfig();
    REQUIRE(cs.domain == "chunk");
    REQUIRE_NEAR(cs.center_lat_deg, 38.0, 1e-12);
    REQUIRE_NEAR(cs.center_lon_deg, 141.0, 1e-12);
    REQUIRE_NEAR(cs.azimuth_deg, 20.0, 1e-12);
    REQUIRE_NEAR(cs.width_along_deg, 30.0, 1e-12);
    REQUIRE_NEAR(cs.width_across_deg, 10.0, 1e-12);
    REQUIRE_NEAR(cs.depth, 700000.0, 1e-9);

    // Silent about the rest, so the rest is the mesher's default.
    const CubedSphereConfig fresh;
    REQUIRE(cs.geometry_order == fresh.geometry_order);
    REQUIRE(cs.n_along == fresh.n_along);
    REQUIRE_NEAR(cs.taper_depth, fresh.taper_depth, 1e-9);
    REQUIRE(cs.topography.empty());
}

/// The block may be omitted entirely: every field has a default.
void TestTheBlockIsOptional() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n" + std::string(kMeshModel) +
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"));
    REQUIRE_VALID(config);
    REQUIRE(config.GetCubedSphereConfig().domain == CubedSphereConfig().domain);
}

/**
 * The two that cannot be read back out of a mesh file are demanded.
 *
 * This is the whole reason the section exists. A mesh built on the sphere and
 * a run that thinks it is a spheroid put every station up to 14 km from where
 * it belongs, which is more than a crustal element is thick, and nothing
 * downstream notices.
 */
void TestItDemandsWhatAMeshCannotSay() {
    // To build one. A run reads it from the mesh's record instead, which is
    // why the same file is valid at Scope::Run and not at Scope::Mesh.
    const std::string body = WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n"
        "  model: prem\n"
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"
        "  cubed_sphere:\n"
        "    domain: ball\n");
    {
        std::ofstream out(kPath);
        out << body;
    }
    const YamlConfig no_ell(kPath, YamlConfig::Scope::Mesh);
    REQUIRE(!no_ell.IsValid());
    REQUIRE(no_ell.GetValidationError().find("ellipticity") !=
            std::string::npos);
}

/// The solver never builds a mesh, so it has to be told where to find one.
void TestItDemandsAFile() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n" + std::string(kMeshModel) +
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"));
    REQUIRE(!config.IsValid());
    REQUIRE(config.GetValidationError().find("file") != std::string::npos);
}

/// Typos and nonsense are refused up front rather than defaulted around.
void TestItRefusesWhatItCannotUse() {
    struct Case { const char* block; const char* expect; };
    const Case cases[] = {
        {"    domain: hemisphere\n", "domain"},
        {"    geometry_order: 0\n", "geometry_order"},
        {"    box: [10.0, 20.0, 30.0]\n", "box"},
        {"    n_along: -4\n", "n_along"},
        {"    depth: 0.0\n", "depth"},
        {"    taper_depth: -1.0\n", "taper_depth"},
        {"    tapper_depth: 220000.0\n", "tapper_depth"},
    };

    for (const Case& c : cases) {
        const YamlConfig config = Load(WithMesh(
            "mesh:\n"
            "  type: cubed_sphere\n" + std::string(kMeshModel) +
            "  file: earth.mesh\n"
            "  max_freq: 0.004\n"
            "  ppw: 5.0\n"
            "  cubed_sphere:\n" + c.block));
        std::printf("  %-32s -> %s\n", c.block,
                    config.IsValid() ? "ACCEPTED" : config.GetValidationError().c_str());
        REQUIRE(!config.IsValid());
        REQUIRE(config.GetValidationError().find(c.expect) != std::string::npos);
    }
}

/// A box is four numbers, and four numbers are accepted.
void TestABoxIsFourNumbers() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n" + std::string(kMeshModel) +
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"
        "  cubed_sphere:\n"
        "    box: [25.0, 50.0, 125.0, 150.0]\n"
        "    box_margin: 2.0\n"));
    REQUIRE_VALID(config);
    const CubedSphereConfig cs = config.GetCubedSphereConfig();
    REQUIRE(cs.box_deg.size() == 4);
    REQUIRE_NEAR(cs.box_deg[0], 25.0, 1e-12);
    REQUIRE_NEAR(cs.box_deg[3], 150.0, 1e-12);
    REQUIRE_NEAR(cs.box_margin_deg, 2.0, 1e-12);
}

/**
 * `mesh.model` takes a built-in name and nothing else.
 *
 * A mesh's discontinuities are its own structure. Letting a path in here would
 * make where the bands are cut a thing a file elsewhere decides, and the run
 * that uses the mesh would have no way to tell what it had been cut at.
 */
void TestTheMeshModelIsABuiltInName() {
    const YamlConfig config = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n"
        "  model: models/mine.yaml\n"
        "  ellipticity: false\n"
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"));
    REQUIRE(!config.IsValid());
    std::printf("  %s\n", config.GetValidationError().c_str());
    REQUIRE(config.GetValidationError().find("prem_one_crust") !=
            std::string::npos);

    // And a typo in an unknown mesh key is still refused by name.
    const YamlConfig typo = Load(WithMesh(
        "mesh:\n"
        "  type: cubed_sphere\n"
        "  mdoel: prem\n"
        "  ellipticity: false\n"
        "  file: earth.mesh\n"
        "  max_freq: 0.004\n"
        "  ppw: 5.0\n"));
    REQUIRE(!typo.IsValid());
    REQUIRE(typo.GetValidationError().find("mdoel") != std::string::npos);
}

/// Nothing above disturbs the mesh types that were already there.
void TestTheOtherMeshTypesStillWork() {
    const YamlConfig external = Load(WithMesh(
        "mesh:\n"
        "  type: external\n"
        "  file: chunk.mesh\n"
        "  max_freq: 0.03\n"
        "  ppw: 5.0\n"));
    REQUIRE_VALID(external);
}

/**
 * A run takes the mesh's word for how the mesh was built.
 *
 * `mesh.model` and `mesh.ellipticity` describe the mesh, and the mesh records
 * them beside itself. A run that states neither is not guessing: it reads the
 * record. Stating one is an assertion and is checked, which is what
 * `VerifyStatedEllipticity` is for.
 *
 * `by_attribute_mixed` has no ellipticity key of its own, so its entries take
 * the mesh's record too.
 */
void TestTheRunTakesTheMeshsWordForIt() {
    const char* kMesh = "config_cubed_sphere_test.mesh";
    {
        std::ofstream mesh(kMesh);
        mesh << "MFEM mesh v1.0\n";      // never read; only its name is
    }
    const auto write_plan = [&](int ellipticity) {
        std::ofstream plan(std::string(kMesh) + ".plan");
        plan << "# how this mesh was built\n"
                "built_model prem\n"
                "built_ellipticity " << ellipticity << "\n"
                "built_order 4\n"
                "built_geometry_order 2\n"
                "built_domain ball\n"
                "built_layer  1  inner_core\n"
                "built_layer  2  outer_core\n";
    };

    const std::string body =
        "simulation:\n"
        "  dimension: 3\n  order: 4\n  dt: 0.06\n  steps: 10\n"
        "  directory: ./out\n"
        "material:\n"
        "  type: isotropic_elastic\n"
        "  format: radial_1d\n"
        "  model: prem\n"
        "boundary: {}\n"
        "sources:\n"
        "  list:\n"
        "  - {type: force, latitude: 70.0, longitude: 139.0, depth: 30000.0,\n"
        "     direction: [0.0, 0.0, 1.0],\n"
        "     wavelet: {type: ricker, frequency: 0.01, delay: 100.0,"
        " amplitude: 1.0}}\n"
        "receivers:\n"
        "  type: [DISP]\n"
        "  output: {formats: [ascii], filename: seismograms}\n"
        "  list:\n"
        "  - {name: R1, latitude: 40.0, longitude: 140.0, depth: 0.0}\n"
        "device:\n  type: cpu\n"
        "mesh:\n"
        "  type: cubed_sphere\n"
        "  file: config_cubed_sphere_test.mesh\n"
        "  max_freq: 0.03\n"
        "  ppw: 5.0\n";

    // No mesh.model, no mesh.ellipticity, no mesh.cubed_sphere: the shape a
    // solver config has once the mesher has its own file.
    //
    // The same config against two records has to place the same station in two
    // places, because the two meshes are two different shapes. That is the
    // whole of the claim, and it does not depend on knowing the flattening.
    const auto place_with = [&](int ellipticity, double at[3]) {
        write_plan(ellipticity);
        const YamlConfig config = Load(body);
        REQUIRE_VALID(config);
        const std::vector<SourceDef> sources = config.GetAllSources();
        REQUIRE(sources.size() == 1);
        for (int i = 0; i < 3; i++) { at[i] = sources[0].location[i]; }
    };
    double on[3], off[3];
    place_with(1, on);
    place_with(0, off);

    // At high latitude, because the stretch is a degree-two harmonic and 35 N
    // is almost exactly where it changes sign -- the latitude at which the
    // spheroid crosses the sphere, where a wrong flag costs 150 m rather than
    // the 14 km it costs at the pole. A test placed there would pass whatever
    // the code did.
    const double moved = std::sqrt((on[0] - off[0]) * (on[0] - off[0]) +
                                   (on[1] - off[1]) * (on[1] - off[1]) +
                                   (on[2] - off[2]) * (on[2] - off[2]));
    std::printf("the record moves the source by %.3f km\n", moved / 1000.0);
    REQUIRE(moved > 1000.0);

    write_plan(1);

    // And a config that states the opposite of the record is refused.
    MeshProvenance spheroid;
    spheroid.recorded = true;
    spheroid.ellipticity = true;
    bool refused = false;
    try {
        Load(body).VerifyStatedEllipticity(spheroid);   // matches: no complaint
        Load(body + "  ellipticity: false\n").VerifyStatedEllipticity(spheroid);
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("refused: %s\n", e.what());
    }
    REQUIRE(refused);

    // A mesh nobody recorded says nothing, so there is nothing to disagree
    // with. Refusing here asserted the struct's own default as a fact about
    // the mesh, and cost a whole-Earth run its start with a message naming a
    // spheroid nobody had claimed.
    MeshProvenance unrecorded;          // recorded = false, ellipticity = true
    Load(body + "  ellipticity: false\n").VerifyStatedEllipticity(unrecorded);
    Load(body + "  ellipticity: true\n").VerifyStatedEllipticity(unrecorded);

    // Then the config is what there is, on a flat block too: mesh.ellipticity,
    // which is what places the stations, or the block's own. Both were dropped
    // and the model put on the sphere.
    std::remove((std::string(kMesh) + ".plan").c_str());
    const std::string prem = "  model: prem\n";
    const std::string block = std::string(body).replace(
        body.find(prem), prem.size(), prem + "  ellipticity: true\n");
    REQUIRE(!LoadMaterialConfig(Load(body)).radial_ellipticity);
    REQUIRE(LoadMaterialConfig(Load(body + "  ellipticity: true\n")).radial_ellipticity);
    REQUIRE(LoadMaterialConfig(Load(block)).radial_ellipticity);
    const YamlConfig two = Load(block + "  ellipticity: false\n");
    REQUIRE(two.GetValidationError().find("disagree") != std::string::npos);

    std::remove(kMesh);
}

/**
 * A mesh may be cut from a model file (`sphere_mesh -m layers.yaml`), and its
 * record then names the file. The run reads the same file: a station goes on
 * that model's surface, and a band the file says is fluid cannot be listed as
 * solid.
 */
void TestAMeshCutFromAModelFile() {
    const char* kMesh = "config_cubed_sphere_test.mesh";
    const char* kModel = "config_cubed_sphere_test.layers";
    { std::ofstream(kMesh) << "MFEM mesh v1.0\n"; }
    {
        std::ofstream(kModel) << "surface_radius: 3389500.0\n"
            "layers:\n"
            "  - {name: mantle, bottom: 1600000.0, vp: 8000.0, vs: 4500.0, rho: 3500.0}\n"
            "  - {name: core, bottom: 3389000.0, vp: 5000.0, rho: 6000.0}\n";
        std::ofstream(std::string(kMesh) + ".plan") << "built_model " << kModel << "\n"
            "built_ellipticity 0\nbuilt_order 4\nbuilt_geometry_order 2\n"
            "built_domain ball\nbuilt_layer  1  core\nbuilt_layer  2  mantle\n";
    }
    const auto with = [](const char* fluid, const char* solid) {
        return std::string("simulation:\n"
            "  {dimension: 3, order: 4, dt: 0.06, steps: 10, directory: ./out}\n"
            "material:\n"
            "  type: coupled\n"
            "  fluid: {attribute: ") + fluid + ", type: isotropic_acoustic,"
            " format: constant, vp: 5000.0, rho: 6000.0}\n"
            "  solid: {attribute: " + solid + ", type: isotropic_elastic,"
            " format: constant, vp: 8000.0, vs: 4500.0, rho: 3500.0}\n"
            "boundary: {}\n"
            "sources:\n"
            "  list:\n"
            "  - {type: force, latitude: 70.0, longitude: 139.0, direction: [0.0, 0.0, 1.0],\n"
            "     wavelet: {type: ricker, frequency: 0.01, amplitude: 1.0}}\n"
            "device: {type: cpu}\n"
            "mesh: {type: cubed_sphere, file: config_cubed_sphere_test.mesh, max_freq: 0.03,"
            " ppw: 5.0}\n";
    };
    const YamlConfig config = Load(with("1", "2"));
    REQUIRE_VALID(config);
    const SourceDef source = config.GetAllSources().at(0);
    const double r = std::sqrt(source.location[0] * source.location[0] +
                               source.location[1] * source.location[1] +
                               source.location[2] * source.location[2]);
    REQUIRE_NEAR(r, 3389500.0, 1.0);

    (void)LoadCoupledMaterialConfig(config);
    REQUIRE_THROWS_AS(LoadCoupledMaterialConfig(Load(with("2", "1"))), std::invalid_argument);

    // The record names the file, so the run needs it where the mesher read it.
    std::remove(kModel);
    REQUIRE_THROWS_AS(Load(with("1", "2")).GetAllSources(), std::invalid_argument);

    std::remove(kMesh);
    std::remove((std::string(kMesh) + ".plan").c_str());
}

}  // namespace

int main() {
    TestTheGeometryComesBack();
    TestAChunkAndTheDefaults();
    TestTheBlockIsOptional();
    TestItDemandsWhatAMeshCannotSay();
    TestItDemandsAFile();
    TestItRefusesWhatItCannotUse();
    TestABoxIsFourNumbers();
    TestTheMeshModelIsABuiltInName();
    TestTheOtherMeshTypesStillWork();
    TestTheRunTakesTheMeshsWordForIt();
    TestAMeshCutFromAModelFile();
    std::remove(kPath);
    return 0;
}
