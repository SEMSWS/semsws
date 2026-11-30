// SPDX-License-Identifier: GPL-3.0-or-later
// config_schema_test — every row of ConfigSchema(), stated and mis-stated.
//
// config_validation_test pins the refusals one by one. This walks the schema
// instead: the configs below state nearly every key, and each key of each of
// them is in turn left out, given a value of the wrong type, and joined by a
// key nobody knows. A wrong type and an unknown key have to be refused with
// the key's path in the message; a key left out has to be refused if its row
// says it is needed there, and accepted otherwise. A row added without a
// config that states it fails the last test.

#include "common/AnisotropicModuli.hpp"
#include "config/ConfigSchema.hpp"
#include "config/YamlConfig.hpp"

#include "Require.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <iostream>
#include <string>
#include <vector>

using namespace SEM;

namespace {

const char* kPath = "config_schema_test.yaml";

const char* kBox = R"(
name: box
simulation: {dimension: 2, order: 3, dt: 0.0002, steps: 20, directory: ./out, cfl_factor: 0.4,
  t0: -0.1, log_interval: 10, summary_file: s.txt, scaling: auto, time_scheme: newmark,
  mode: forward}
mesh: {type: internal, origin: [0, 0], size: [1000, 500], elements: [20, 10], max_freq: 25,
  ppw: 3, partition_method: cartesian, partition_grid: [2, 1]}
material: {type: isotropic_elastic, format: constant, vp: 3000, vs: 1800, rho: 2500,
  attenuation: {enabled: true, f0: 20, n_units: 3, qkappa: 50, qmu: 40}}
boundary:
  absorbing: {sides: [left], thickness: 100, alpha: 0.007, geometry: cartesian,
    allow_points_inside: true}
sources:
  relative_to: ground
  phi_integrate: true
  list:
  - {id: 3, name: s, type: force, direction: [1, 0], location: [500, 250], relative_to: seabed,
     wavelet: {type: ricker, frequency: 20, delay: 0.06, amplitude: 1}}
  - {type: force, location: [500, 250], direction: [0, 1],
     wavelet: {type: gaussian, frequency: 20, amplitude: 1}}
  - {type: moment_tensor, location: [500, 250], moment_tensor: {Mxx: 1, Myy: 2, Mxy: 0.5},
     wavelet: {type: external, file: config_schema_test.stf, frequency: 3}}
receivers:
  relative_to: surface
  depth_below: 30
  type: [PS, DISP]
  output: {formats: [ascii, hdf5], filename: seis, buffer_steps: 5, frame: cartesian}
  list:
  - {name: A, location: [400, 250], weight: 0.5, relative_to: ground}
  line: {start: [100, 250], end: [900, 250], n_points: 3}
device: {type: cpu}
vis:
  directory: v
  mesh: {enabled: true}
  wavefield: {enabled: true, interval: 5, fields: [DISP, VEL], components: [0, -1],
    formats: [glvis,
      {type: gmt, resolution: [10, 20], cross_sections: {xy: [0], xz: [1], yz: [2]}},
      {type: paraview, refinement: 2, data_format: ascii, compression: 3},
      {type: surface, name: s, spacing: 2, depth: 3},
      {type: great_circle, latitude: 1, longitude: 2, azimuth: 3, n_angle: 4, n_radius: 5}],
    fluid: {enabled: true, interval: 2, fields: [PS], formats: [glvis], components: [1]},
    solid: {enabled: false}}
  material: {enabled: true, fields: [vp], formats: [glvis],
    fluid: {enabled: true, fields: [vp], formats: [paraview]}, solid: {enabled: false}}
dft: {frequencies: [1, 2.5], interval: 2, file: f.h5, displacement: true, q_memory: false}
)";

const char* kGlobe = R"(
simulation: {dimension: 3, order: 4, dt: 0.1, steps: 20, directory: ./out}
mesh: {type: cubed_sphere, file: m.mesh, max_freq: 0.02, ppw: 4, model: prem,
  ellipticity: true, cubed_sphere: {domain: chunk, geometry_order: 2, width_along: 10,
    width_across: 12, latitude: 1, longitude: 2, azimuth: 3, depth: 500000,
    box: [1, 2, 3, 4], box_margin: 1, cube_radius: 5, n_along: 0, n_across: 4,
    doubling_margin: 1.2, doubling_radii: [3, 2], topography: t.grd, taper_depth: 1,
    moho: crust1, topography_nodes: 4}}
material: {type: isotropic_elastic, format: radial_1d, model: prem, ellipticity: true,
  crust1: {enabled: true, directory: c1, stretch: false, moho_radius: 6.0e6,
    surface_radius: 6.371e6, min_sediment_thickness: 100}}
boundary: {ocean_load: {enabled: true, source: grid, grid: g.grd, thickness: 3000,
  density: 1020, min_depth: 10, surface_attribute: 2}}
sources:
  list:
  - {type: moment_tensor, latitude: 10, longitude: 20, depth: 30000,
     geocentric_latitude: false,
     moment_tensor: {Mrr: 1, Mtt: 2, Mpp: 3, Mrt: 4, Mrp: 5, Mtp: 6},
     wavelet: {type: gaussian, frequency: 0.01, amplitude: 1}}
  - {type: moment_tensor, location: [1, 2, 3],
     moment_tensor: {Mxx: 1, Myy: 2, Mzz: 3, Mxy: 4, Mxz: 5, Myz: 6},
     wavelet: {type: gaussian, frequency: 0.01, amplitude: 1}}
receivers:
  type: [DISP]
  depth_below: 5
  output: {formats: [ascii], frame: zne}
  list: [{latitude: 1, longitude: 2, depth: 5}]
device: {type: cpu}
)";

const char* kInversion = R"(
simulation: {dimension: 2, order: 3, dt: 0.0002, steps: 20, directory: ./out,
  mode: inversion}
mesh: {type: prepart_mfem, prepart_mfem: {directory: d, n_parts: 4}, max_freq: 25, ppw: 3}
material:
  type: coupled
  fluid: {attribute: 1, type: isotropic_acoustic, format: constant, vp: 1500, rho: 1000}
  solid: {attributes: [2, 3], type: isotropic_elastic, format: adios2, vp_file: a,
    vs_file: b, rho_file: c, attenuation: {enabled: true, f0: 1, n_units: 3,
      files: {qinv_kappa: d, qinv_mu: e}}}
boundary: {}
sources: {file: config_schema_test.h5, shot_id: 2}
device: {type: cpu}
inversion: {misfit_type: vanrossum, kernel_directory: k,
  checkpoints: {n_checkpoints: 8, storage: memory, device: host}, sensitivity_backend: hand,
  sensitivity_q_kernel: false, adjoint_taper: {enabled: true, fraction: 0.1},
  data_weighting: none, pseudo_hessian: source, gn_hvp_diagnostics: true, vanrossum_tau: 1,
  vanrossum_polarity_split: true, vanrossum_normalization: self,
  vanrossum_normalize_unit: window, vanrossum_amplitude_weight: 0.3,
  energy_floor_rel: 0.01, misfit_scale: 2}
)";

const char* kBoxMesh = R"(
simulation: {dimension: 2, order: 3, dt: 0.0002, steps: 20, directory: ./out}
mesh: {type: box, file: box.mesh, max_freq: 25, ppw: 3, box: {origin: [0, -3000],
  size: [4000], elements: [64], geometry_order: 2, topography_nodes: 4,
  bands: [{name: water, thickness: 300, elements: 2, attribute: 1, fluid: true,
           dry: {attribute: 2, min_thickness: 20}},
          {name: rock, thickness: 2700, elements: 20, attribute: 2, double_below: false}],
  surfaces: [{name: seafloor, at: water, file: bathy.grid, taper_depth: 2000,
              taper_above: 300}]}}
material: {type: isotropic_elastic, format: constant, vp: 3000, vs: 1800, rho: 2500}
boundary: {}
sources: {list: []}
device: {type: cpu}
)";

struct Config {
    const char* name;
    std::string yaml;
    YamlConfig::Scope scope = YamlConfig::Scope::Run;
};

std::string Replaced(std::string text, const std::string& find, const std::string& with) {
    const auto at = text.find(find);
    REQUIRE(at != std::string::npos);
    return text.replace(at, find.size(), with);
}

std::vector<Config> Configs() {
    const std::string gn = Replaced(kInversion, "mode: inversion", "mode: gn_hvp");
    const std::string solid = "type: isotropic_elastic, format: adios2, vp_file: a,\n"
                              "    vs_file: b, rho_file: c, attenuation: {enabled: true, f0: 1,"
                              " n_units: 3,\n      files: {qinv_kappa: d, qinv_mu: e}}";
    return {
        {"box", kBox},
        // DAS fibres: a path, channels' positions and a file.
        {"das", Replaced(kBox, "n_points: 3}\n", "n_points: 3}\n"
            "  das:\n"
            "  - {name: F, path: [[100, 250], [900, 250]], channel_spacing: 10,"
            " gauge_length: 20, gauge_anchor: start, quantity: strain,"
            " first_channel_at: 5, n_channels: 70,"
            " pulse_length: 20, spatial_average: 5}\n"
            "  - {name: G, gauge_length: 10, channels: [[400, 250], [412, 250], [430, 250]],"
            " spatial_average: 3, average_spacing: 12}\n"
            "  - {name: H, file: config_schema_test.h5}\n")},
        {"globe", kGlobe},
        {"globe mesh", kGlobe, YamlConfig::Scope::Mesh},
        {"box mesh", kBoxMesh},
        {"box mesh only", kBoxMesh, YamlConfig::Scope::Mesh},
        {"inversion", kInversion},
        {"envelope", Replaced(Replaced(kInversion, "misfit_type: vanrossum",
                                       "misfit_type: envelope"),
            "vanrossum_tau: 1,\n  vanrossum_polarity_split: true, vanrossum_normalization: self,\n"
            "  vanrossum_normalize_unit: window, vanrossum_amplitude_weight: 0.3,",
            "envelope_normalize: true,")},
        {"cc normalize", Replaced(Replaced(kInversion, "misfit_type: vanrossum",
                                           "misfit_type: cc_pair"),
                                  "misfit_scale: 2}", "cc_pair_normalize: true, misfit_scale: 2}")},
        {"grid", Replaced(kBox, "format: constant, vp: 3000, vs: 1800, rho: 2500,\n"
            "  attenuation: {enabled: true, f0: 20, n_units: 3, qkappa: 50, qmu: 40}",
            "format: grid, file: g.txt")},
        {"qinv keys", Replaced(Replaced(kInversion, "rho_file: c,",
                                        "rho_file: c, qinv_kappa_file: d, qinv_mu_file: e,"),
            ",\n      files: {qinv_kappa: d, qinv_mu: e}", "")},
        {"memory budget", Replaced(kInversion, "n_checkpoints: 8, storage", "memory_mb: 100, storage")},
        {"dirichlet", Replaced(kInversion, "boundary: {}", "boundary: {dirichlet: [outer]}")},
        {"gn exact", gn + "born: {method: exact, dvp: a, dvs: b, drho: c, dqinv_kappa: d,"
                          " dqinv_mu: e}\n"},
        {"gn difference", gn + "born: {method: finite_difference, epsilon: 0.1, model: {vp: a,"
                               " vs: b, rho: c, qinv_kappa: d, qinv_mu: e}}\n"},
        {"linearized", Replaced(kInversion, "mode: inversion", "mode: linearized_residual")
            + "linearized: {background: a, perturbation: b, output: c}\n"},
        {"thomsen", Replaced(Replaced(kInversion, "dimension: 2", "dimension: 3"), solid,
            "type: anisotropic_elastic, format: constant, parameterization: thomsen,"
            " azimuth_reference: 5, vp0: 1, vs0: 1, epsilon: 0, delta: 0, gamma: 0, tilt: 0,"
            " azimuth: 0, rho: 1")},
        {"voigt", Replaced(kInversion, solid, "type: anisotropic_elastic, format: adios2,"
            " c11_file: a, c13_file: a, c15_file: a, c33_file: a, c35_file: a, c55_file: a,"
            " rho_file: r")},
    };
}

/// Why the config is refused, "" when it is not.
std::string Refusal(const Config& config, const YAML::Node& root) {
    { std::ofstream(kPath) << root; }
    const YamlConfig read(kPath, config.scope);
    return read.IsValid() ? "" : read.GetValidationError();
}

/// A key of a config: the keys and indices that lead to it.
using Steps = std::vector<std::string>;

YAML::Node Walk(YAML::Node node, const Steps& steps, size_t n) {
    for (size_t i = 0; i < n; i++) {
        node.reset(node.IsSequence() ? node[std::stoul(steps[i])] : node[steps[i]]);
    }
    return node;
}

void Collect(const YAML::Node& node, Steps at, std::vector<Steps>& out) {
    if (!at.empty() && !std::isdigit(at.back()[0])) { out.push_back(at); }
    if (node.IsMap()) {
        for (const auto& kv : node) {
            Steps next = at;
            next.push_back(kv.first.as<std::string>());
            Collect(kv.second, next, out);
        }
    } else if (node.IsSequence()) {
        for (size_t i = 0; i < node.size(); i++) {
            Steps next = at;
            next.push_back(std::to_string(i));
            Collect(node[i], next, out);
        }
    }
}

std::string Path(const Steps& steps) {
    std::string path;
    for (const std::string& s : steps) {
        path += std::isdigit(s[0]) ? "[" + s + "]" : (path.empty() ? "" : ".") + s;
    }
    return path;
}

void Expect(bool ok, const Config& config, const std::string& what, const std::string& why) {
    if (ok) { return; }
    const std::string msg = std::string(config.name) + ": " + what + " -> \"" + why + "\"";
    ::sem_test::Fail(__FILE__, __LINE__, msg.c_str());
}

/// Whether nothing below @a section of this scope is read at all.
bool Read(const Config& config, const Steps& steps) {
    static const std::set<std::string> mesh = {"name", "simulation", "vis", "dft", "mesh"};
    return config.scope == YamlConfig::Scope::Run || mesh.count(steps[0]) > 0;
}

void TestEveryKeyOf(const Config& config) {
    const YAML::Node base = YAML::Load(config.yaml);
    Expect(Refusal(config, base).empty(), config, "as written", Refusal(config, base));

    std::vector<Steps> all;
    Collect(base, {}, all);
    for (const Steps& steps : all) {
        if (!Read(config, steps)) { continue; }
        const std::string path = Path(steps);

        // A list of lists of mappings is no key's type.
        YAML::Node wrong = YAML::Load(config.yaml);
        Walk(wrong, steps, steps.size() - 1)[steps.back()] = YAML::Load("[[{a: 1}]]");
        std::string why = Refusal(config, wrong);
        Expect(why.find(path) != std::string::npos, config, path + " of the wrong type", why);

        if (steps.size() > 1 || Walk(YAML::Load(config.yaml), steps, steps.size()).IsMap()) {
            YAML::Node unknown = YAML::Load(config.yaml);
            YAML::Node section = Walk(unknown, steps, steps.size());
            if (section.IsMap()) {
                section["no_such_key"] = 1;
                why = Refusal(config, unknown);
                Expect(why.find("no_such_key") != std::string::npos
                       && why.find(path) != std::string::npos,
                       config, path + ".no_such_key", why);
            }
        }

        // Left out: refused by its own name, or not at all.
        YAML::Node without = YAML::Load(config.yaml);
        Walk(without, steps, steps.size() - 1).remove(steps.back());
        why = Refusal(config, without);
        Expect(why.empty() || why.find(steps.back()) != std::string::npos,
               config, path + " left out", why);
    }
}

/// An omitted `enabled` never means on.
void TestAnOmittedSwitchIsNeverOn() {
    auto refused = [](const std::string& yaml, const std::string& key) {
        const Config c{"omitted switch", yaml};
        const std::string why = Refusal(c, YAML::Load(yaml));
        Expect(why.find(key) != std::string::npos
               && why.find("`enabled: true`") != std::string::npos, c, key, why);
    };
    refused(Replaced(kGlobe, "crust1: {enabled: true, ", "crust1: {"),
            "material.crust1.enabled");
    refused(Replaced(kGlobe, "ocean_load: {enabled: true, ", "ocean_load: {"),
            "boundary.ocean_load.enabled");
    refused(Replaced(kInversion, "adjoint_taper: {enabled: true, ", "adjoint_taper: {"),
            "inversion.adjoint_taper.enabled");
    refused(Replaced(Replaced(kInversion, "dimension: 2", "dimension: 3"), "format: adios2, "
                     "vp_file: a,\n    vs_file: b, rho_file: c,",
                     "format: radial_1d, crust1: {directory: c},"),
            "material.solid.crust1.enabled");

    auto read = [](const std::string& yaml) {
        { std::ofstream(kPath) << yaml; }
        YamlConfig c(kPath);
        REQUIRE_VALID(c);
        return c;
    };
    REQUIRE(!read(Replaced(kBox, "attenuation: {enabled: true,", "attenuation: {"))
                 .IsAttenuationEnabled());
    REQUIRE(!read(Replaced(kBox, "wavefield: {enabled: true,", "wavefield: {"))
                 .IsWavefieldOutputEnabled());
    REQUIRE(!read(Replaced(kBox, "  material: {enabled: true,", "  material: {"))
                 .GetMaterialOutputConfig().enabled);
    REQUIRE(!read(Replaced(kBox, "mesh: {enabled: true}", "mesh: {}")).GetMeshSave());
    // Left out whole, the taper keeps its default.
    REQUIRE(read(Replaced(kInversion, "adjoint_taper: {enabled: true, fraction: 0.1},", ""))
                .GetAdjointTaperEnabled());

    // A mesh config's material is not validated and its crust is read.
    { std::ofstream(kPath) << Replaced(kGlobe, "crust1: {enabled: true, ", "crust1: {"); }
    const YamlConfig mesh(kPath, YamlConfig::Scope::Mesh);
    REQUIRE_VALID(mesh);
    REQUIRE_THROWS_AS(mesh.GetCrust1Config(), std::invalid_argument);
}

/// A key that takes one of a few words refuses any other, naming itself and
/// the words. These took any: a partition_method that was no method meant
/// metis, a data_format that was none meant binary, and the rest stopped the
/// run, or wrote nothing, once the mesh was built.
void TestAWordOutsideTheListIsRefused() {
    struct Case { const char *yaml, *find, *with, *path, *word; };
    const Case cases[] = {
        {kBox, "partition_method: cartesian", "partition_method: scotch",
         "mesh.partition_method", "'metis', 'cartesian' or 'metis_coupled'"},
        {kBox, "data_format: ascii", "data_format: ASCII",
         "vis.wavefield.formats[2].data_format", "'binary32'"},
        {kBox, "formats: [glvis,", "formats: [vtk,", "vis.wavefield.formats[0].type",
         "'great_circle'"},
        {kBox, "type: paraview,", "type: vtk,", "vis.wavefield.formats[2].type", "'paraview'"},
        {kBox, "fields: [PS], formats: [glvis]", "fields: [PS], formats: [vtk]",
         "vis.wavefield.fluid.formats[0].type", "'glvis'"},
        {kBox, "fields: [vp], formats: [glvis]", "fields: [vp], formats: [surface]",
         "vis.material.formats[0].type", "'glvis', 'paraview' or 'gmt'"},
        {kGlobe, "format: radial_1d, model: prem", "format: radial_1d, model: ak135",
         "material.model", "prem_one_crust"},
    };
    for (const Case& c : cases) {
        const Config config{c.path, Replaced(c.yaml, c.find, c.with)};
        const std::string why = Refusal(config, YAML::Load(config.yaml));
        Expect(why.find(c.path) != std::string::npos && why.find(c.word) != std::string::npos,
               config, c.with, why);
    }
    // metis_coupled is for a coupled medium's mesh that is still whole.
    const std::string coupled_box = Replaced(kBox, "type: isotropic_elastic, format: constant,"
        " vp: 3000, vs: 1800, rho: 2500,\n  attenuation: {enabled: true, f0: 20, n_units: 3,"
        " qkappa: 50, qmu: 40}}",
        "type: coupled,\n  fluid: {attributes: [1, 4], type: isotropic_acoustic, format: constant,"
        " vp: 1500, rho: 1000},\n  solid: {attribute: 2, type: isotropic_elastic,"
        " format: constant, vp: 3000, vs: 1800, rho: 2500}}");
    const std::string method = "partition_method: cartesian";
    {
        const std::string yaml = Replaced(coupled_box, method, "partition_method: metis_coupled");
        const Config c{"metis_coupled", yaml};
        Expect(Refusal(c, YAML::Load(yaml)).empty(), c, "coupled", Refusal(c, YAML::Load(yaml)));
        { std::ofstream(kPath) << yaml; }
        REQUIRE((YamlConfig(kPath).GetFluidAttributes() == std::set<int>{1, 4}));
    }
    for (const std::string& yaml :
         {Replaced(kBox, method, "partition_method: metis_coupled"),
          Replaced(kInversion, "mesh: {type: prepart_mfem,",
                   "mesh: {type: prepart_mfem, partition_method: metis_coupled,")}) {
        const Config c{"metis_coupled where it has no meaning", yaml};
        const std::string why = Refusal(c, YAML::Load(yaml));
        Expect(why.find("mesh.partition_method: metis_coupled") != std::string::npos, c, "refused",
               why);
    }

    const Config metis{"metis", Replaced(kBox, "partition_method: cartesian",
                                         "partition_method: metis")};
    Expect(Refusal(metis, YAML::Load(metis.yaml)).empty(), metis, "metis",
           Refusal(metis, YAML::Load(metis.yaml)));
}

/// A format given by name alone has only its defaults, so one that has to be
/// told where to be is refused, naming what it needs: a plain great_circle drew
/// a circle through 0, 0. Every key of a surface has a default.
void TestAPlainNameHasNothingToState() {
    auto refusal = [](const char* name) {
        const Config c{name, Replaced(kBox, "formats: [glvis,", std::string("formats: [") + name
                                                                + ",")};
        return Refusal(c, YAML::Load(c.yaml));
    };
    const Config c{"a plain great_circle", ""};
    const std::string why = refusal("great_circle");
    for (const char* needs : {"vis.wavefield.formats[0]", "latitude", "longitude", "azimuth"}) {
        Expect(why.find(needs) != std::string::npos, c, needs, why);
    }
    for (const char* name : {"glvis", "paraview", "surface"}) {
        Expect(refusal(name).empty(), c, name, refusal(name));
    }
}

/// What a getter returns of a section that is not there, or of one this run
/// does not check. An inversion whose stations come from the bundle states
/// `receivers.relative_to` alone, and a run asks it for the output formats all
/// the same.
void TestAGetterOfAnAbsentSection() {
    auto load = [](const std::string& yaml, YamlConfig::Scope scope = YamlConfig::Scope::Run) {
        { std::ofstream(kPath) << yaml; }
        YamlConfig c(kPath, scope);
        REQUIRE_VALID(c);
        return c;
    };
    for (const char* receivers : {"receivers: {relative_to: surface}\n", "receivers: {}\n", ""}) {
        for (const char* mode : {"inversion", "misfit_only", "gn_hvp"}) {
            std::string yaml = Replaced(kInversion, "mode: inversion",
                                        std::string("mode: ") + mode) + receivers;
            if (std::string(mode) == "gn_hvp") { yaml += "born: {dvp: a}\n"; }
            const YamlConfig c = load(yaml);
            REQUIRE(c.GetReceiverOutputFormats().empty());
            REQUIRE(!c.GetReceiverOutputZNE());
            REQUIRE(c.GetReceiverOutputFilename() == "shot");
            REQUIRE(c.GetReceiverBufferSteps() == 0);
            REQUIRE(c.GetReceiverDatum().IsProjected()
                    == (std::string(receivers).find("surface") != std::string::npos));
        }
    }
    const std::string full = kInversion;
    const YamlConfig bare = load(full.substr(0, full.find("inversion: {misfit")));
    REQUIRE(bare.GetMisfitType() == "l2_waveform");
    REQUIRE(bare.GetNumCheckpoints() == 10);
    REQUIRE(bare.GetKernelOutputDir() == "./out/kernels");
    REQUIRE(bare.GetVisDirectory() == "./out/vis");
    REQUIRE(!bare.GetStrainDftConfig().enabled);
    REQUIRE(!bare.GetWavefieldOutputConfig().enabled);
    REQUIRE(bare.GetDirichletAttributes().empty());
    REQUIRE(bare.GetABCConfig().sides.empty());

    // Old names in a section that is not checked: a forward run's `inversion:`,
    // and everything a mesh config says beyond its mesh.
    const std::string forward = Replaced(Replaced(std::string(kInversion),
        "mode: inversion", "mode: forward"), "n_checkpoints: 8", "n: 8");
    REQUIRE(load(forward).GetNumCheckpoints() == 8);
    const YamlConfig mesh = load(Replaced(Replaced(kBox, "n_points: 3", "count: 3"),
                                          ", directory: ./out", "")
                                 + "inversion: {kernel_dir: k}\n", YamlConfig::Scope::Mesh);
    REQUIRE(mesh.GetAllReceivers().size() == 4);
    REQUIRE(mesh.GetKernelOutputDir() == "k");
}

/// @a yaml with @a find replaced is refused, naming @a key, and with @a fine in
/// its place -- when there is one -- accepted.
struct Refused {
    std::string yaml, find, with, key, fine;
};

void Check(const std::vector<Refused>& cases) {
    for (const Refused& c : cases) {
        const Config bad{"a value that is not honoured", Replaced(c.yaml, c.find, c.with)};
        const std::string why = Refusal(bad, YAML::Load(bad.yaml));
        Expect(why.find(c.key) != std::string::npos, bad, c.with, why);
        if (c.fine.empty()) { continue; }
        const Config good{"a value that is", Replaced(c.yaml, c.find, c.fine)};
        const std::string no = Refusal(good, YAML::Load(good.yaml));
        Expect(no.empty(), good, c.fine, no);
    }
}

/// What validating @a yaml says on stderr.
std::string Said(const std::string& yaml,
                 YamlConfig::Scope scope = YamlConfig::Scope::Run) {
    { std::ofstream(kPath) << yaml; }
    std::ostringstream said;
    std::streambuf* was = std::cerr.rdbuf(said.rdbuf());
    const YamlConfig config(kPath, scope);
    std::cerr.rdbuf(was);
    REQUIRE_VALID(config);
    return said.str();
}

/// @a yaml with @a find replaced runs, and is told that @a key is not read.
struct Told {
    std::string yaml, find, with, key;
};

void Check(const std::vector<Told>& cases) {
    for (const Told& c : cases) {
        const std::string said = Said(Replaced(c.yaml, c.find, c.with));
        const Config config{"a key that is not read", c.yaml};
        Expect(said.find("WARNING: " + c.key + " is not read: ") != std::string::npos, config,
               c.with, said);
    }
}

/// `seafloor` is a word for a boundary, read with whether the ocean is a load
/// on the free surface -- which the mesh cannot say, so the config does.
void TestTheSeafloorKnowsWhereTheSeaIs() {
    auto datum = [](const std::string& yaml) {
        { std::ofstream(kPath) << yaml; }
        const YamlConfig c(kPath);
        REQUIRE_VALID(c);
        return c.GetReceiverDatum();
    };
    const VerticalReference load = datum(Replaced(kGlobe, "  type: [DISP]\n",
        "  type: [DISP]\n  relative_to: seafloor\n"));
    REQUIRE(load.datum == VerticalDatum::Seafloor && load.sea_is_a_load);
    const VerticalReference water = datum(Replaced(kBox, "relative_to: surface\n",
                                                   "relative_to: seafloor\n"));
    REQUIRE(water.datum == VerticalDatum::Seafloor && !water.sea_is_a_load);
    REQUIRE(water.text == "seafloor");
}

/// `receivers.depth_below` is one depth for every station, below a boundary
/// the run can name.
void TestADepthIsBelowSomething() {
    auto load = [](const std::string& yaml, std::string* said = nullptr) {
        { std::ofstream(kPath) << yaml; }
        auto c = std::make_unique<YamlConfig>(kPath);
        REQUIRE_VALID(*c);
        std::ostringstream err;
        std::streambuf* was = std::cerr.rdbuf(err.rdbuf());
        c->GetAllReceivers();
        std::cerr.rdbuf(was);
        if (said) { *said = err.str(); }
        return c;
    };
    // A box: the list, its entry with a datum of its own, and the line, all
    // 30 m below; the four of them stated another offset, and are counted.
    std::string said;
    const auto box = load(kBox, &said);
    REQUIRE(box->GetReceiverDepthBelow() && *box->GetReceiverDepthBelow() == 30);
    REQUIRE(box->GetAllReceivers().size() == 4);
    for (const ReceiverDef& r : box->GetAllReceivers()) {
        REQUIRE(r.relative_to.IsProjected());
        REQUIRE(r.has_height_above_boundary && r.height_above_boundary == -30);
    }
    REQUIRE(box->GetAllReceivers()[0].relative_to.text == "ground");
    REQUIRE(said.find("receivers.depth_below") != std::string::npos);
    REQUIRE(said.find("4 of 4") != std::string::npos);

    // Without the key nothing moves and nothing is said.
    const auto plain = load(Replaced(kBox, "  depth_below: 30\n", ""), &said);
    REQUIRE(!plain->GetReceiverDepthBelow());
    REQUIRE(plain->GetAllReceivers()[0].height_above_boundary == 250);
    REQUIRE(said.empty());

    // A globe measures it from the mesh's surface when no boundary is named;
    // its one station already stated the depth, so nothing is overridden.
    const auto globe = load(kGlobe, &said);
    REQUIRE(globe->GetReceiverDatum().datum == VerticalDatum::Surface);
    REQUIRE(globe->GetAllReceivers()[0].height_above_boundary == -5);
    REQUIRE(said.empty());


    // A box with no boundary named has nothing to measure from; a negative
    // depth is a height, which the key is not.
    Check(std::vector<Refused>{
        {kBox, "  relative_to: surface\n", "", "relative_to", ""},
        {kBox, "depth_below: 30", "depth_below: -1", "receivers.depth_below",
         "depth_below: 0"},
    });
}

/// A source says one thing once: a second position, a second tensor, or a
/// wavelet's key the wavelet does not have is refused.
void TestASourceIsWhatItSays() {
    const std::string geo = "latitude: 10, longitude: 20, depth: 30000,\n"
                            "     geocentric_latitude: false";
    const std::string cart = "location: [1, 2, 3]";
    const std::string tensor = "moment_tensor: {Mxx: 1, Myy: 2, Mzz: 3, Mxy: 4, Mxz: 5, Myz: 6}";
    const std::string wave = "{type: external, file: config_schema_test.stf, frequency: 3}";
    const std::string ricker = "{type: ricker, frequency: 20, delay: 0.06, amplitude: 1}";
    Check(std::vector<Refused>{
        {kGlobe, geo, geo + ", location: [1, 2, 3]", "sources.list[0].location", geo},
        {kGlobe, cart, cart + ", depth: 3", "sources.list[1].depth", cart},
        {kGlobe, cart, cart + ", geocentric_latitude: true",
            "sources.list[1].geocentric_latitude", ""},
        {kGlobe, "latitude: 10,", "latitude: 91,", "sources.list[0].latitude", "latitude: -90,"},
        {kGlobe, "longitude: 20,", "longitude: 400,", "sources.list[0].longitude",
            "longitude: 359,"},
        {kGlobe, "{latitude: 1, longitude: 2, depth: 5}", "{latitude: 120, longitude: 2}",
            "receivers.list[0].latitude", ""},
        {kGlobe, tensor, "moment_tensor: {Mxx: 1, Myy: 2, Mzz: 3, Mxy: 4, Mxz: 5, Myz: 6,"
            " Mtt: 1}", "moment_tensor", tensor},
        {kGlobe, "Mrr: 1, Mtt: 2,", "Mxx: 7, Mrr: 1, Mtt: 2,", "moment_tensor.Mxx", ""},
        {kBox, ricker, "{type: ricker, frequency: 20, amplitude: 1, file: config_schema_test.stf}",
            "wavelet.file", ricker},
        {kBox, ricker, "{type: ricker, frequency: 0, amplitude: 1}", "wavelet.frequency", ""},
        {kBox, ricker, "{type: gaussian, frequency: -3, amplitude: 1}", "wavelet.frequency", ""},
        {kBox, wave, "{type: external, file: config_schema_test.stf, amplitude: 1.0e9}",
            "wavelet.amplitude", "{type: external, file: config_schema_test.stf, amplitude: 1}"},
        {kBox, wave, "{type: external, file: config_schema_test.stf, delay: 0.1}",
            "wavelet.delay", "{type: external, file: config_schema_test.stf, delay: 0}"},
    });
}

/// A source the medium cannot carry is refused with what to write: a pressure
/// in a solid was a vertical force, and a force or a moment tensor in a fluid a
/// pressure, their direction and components dropped. A coupled run takes all.
void TestASourceIsOneTheMediumCarries() {
    const std::string force = "type: force, location: [500, 250], direction: [0, 1]";
    const std::string fluid = Replaced(Replaced(Replaced(kBox, "type: isotropic_elastic, format:"
        " constant, vp: 3000, vs: 1800", "type: isotropic_acoustic, format: constant, vp: 3000"),
        "type: force, direction: [1, 0], location", "type: pressure, location"),
        force, "type: pressure, location: [500, 250]");
    const std::string tensor = "type: moment_tensor, location: [500, 250], moment_tensor:"
                               " {Mxx: 1, Myy: 2, Mxy: 0.5}";
    const std::string pressure = "type: pressure, location: [500, 250]";
    const std::string ok = Replaced(fluid, tensor, pressure);
    Check(std::vector<Refused>{
        {kBox, force, pressure, "sources.list[1].type", force},
        {kBox, force, pressure, "moment_tensor with an equal diagonal", ""},
        {kBox, force, pressure, "type: force", ""},
        {fluid, tensor, tensor, "sources.list[2].type", pressure},
        {fluid, tensor, tensor, "write type: pressure", ""},
        {ok, pressure, force, "sources.list[0].type", pressure},
    });
}

/// A DAS fibre is recorded in a box run of a solid, and refused with the reason
/// in an acoustic medium and on a geographic run. An adjoint run takes its channels from its bundle, so
/// there the key is accepted and said not to be read; a born run records it.
/// One fibre is one of path, channels or file; a path is points of the run's
/// dimension; and a fibre-only receivers section needs no `type`.
void TestAFibreIsRecordedWhereItCanBe() {
    const std::string fibre = "  das: [{name: F, path: [[100, 250], [900, 250]],"
                              " channel_spacing: 10, gauge_length: 20}]\n";
    const std::string with = Replaced(kBox, "n_points: 3}\n", "n_points: 3}\n" + fibre);
    const auto refused = [](const std::string& yaml, const std::string& words) {
        const Config c{"das", yaml};
        const std::string why = Refusal(c, YAML::Load(yaml));
        Expect(why.find(words) != std::string::npos, c, words, why);
    };
    REQUIRE(Refusal(Config{"das", with}, YAML::Load(with)).empty());
    const std::string das = "receivers: {das: [{name: F, path: [[100, -250], [900, -250]],"
                            " channel_spacing: 10, gauge_length: 20}]}\n";
    const std::string unread = "WARNING: receivers.das is not read: ";
    for (const char* mode : {"inversion", "misfit_only", "linearized_residual"}) {
        std::string yaml = Replaced(kInversion, "mode: inversion", std::string("mode: ") + mode)
                         + das;
        if (std::string(mode) == "linearized_residual") {
            yaml += "linearized: {background: b.h5, perturbation: p.h5, output: o.h5}\n";
        }
        REQUIRE(Refusal(Config{mode, yaml}, YAML::Load(yaml)).empty());
        REQUIRE(Said(yaml).find(unread) != std::string::npos);
    }
    const std::string gn = Replaced(kInversion, "mode: inversion", "mode: gn_hvp") + das
                         + "born: {method: exact, dvp: a}\n";
    REQUIRE(Refusal(Config{"gn_hvp", gn}, YAML::Load(gn)).empty());
    REQUIRE(Said(gn).find(unread) != std::string::npos);
    // A born run records the fibre, J v along it: read, and no warning.
    const std::string inv = kInversion;
    const std::string born = Replaced(inv.substr(0, inv.find("inversion: {")),
        "mode: inversion", "mode: born")
        + Replaced(das, "receivers: {", "receivers: {output: {formats: [hdf5]}, ")
        + "born: {method: exact, dvp: a}\n";
    REQUIRE(Refusal(Config{"born", born}, YAML::Load(born)).empty());
    REQUIRE(Said(born).find(unread) == std::string::npos);
    // An acoustic run, its sources pressures as such a run's must be.
    const std::string fluid = Replaced(Replaced(Replaced(Replaced(with,
        "type: isotropic_elastic, format: constant, vp: 3000, vs: 1800",
        "type: isotropic_acoustic, format: constant, vp: 3000"),
        "type: force, direction: [1, 0], location", "type: pressure, location"),
        "type: force, location: [500, 250], direction: [0, 1]", "type: pressure, location: [500, 250]"),
        "type: moment_tensor, location: [500, 250], moment_tensor: {Mxx: 1, Myy: 2, Mxy: 0.5}",
        "type: pressure, location: [500, 250]");
    refused(fluid, "a fibre records the strain of the solid");
    // Nor on a globe or a chunk of one.
    const std::string globe_fibre = "  das: [{name: F, path: [[1, 2, 3], [4, 5, 6]],"
                                    " channel_spacing: 10, gauge_length: 20}]\n";
    const std::string globe = Replaced(kGlobe, "  type: [DISP]\n", "  type: [DISP]\n" + globe_fibre);
    refused(globe, "DAS is not supported on a global or regional");
    refused(Replaced(with, "gauge_length: 20}",
                     "gauge_length: 20, channels: [[1, 2], [3, 4]]}"),
            "exactly one of path");
    // A fibre of channels' positions is points too, two or more, and is not
    // cut by a spacing.
    const std::string at = Replaced(with, "path: [[100, 250], [900, 250]], channel_spacing: 10,",
                                    "channels: [[100, 250], [130, 250]],");
    REQUIRE(Refusal(Config{"das", at}, YAML::Load(at)).empty());
    refused(Replaced(at, "[[100, 250], [130, 250]]", "[[100, 250]]"), "two or more points");
    refused(Replaced(at, "[[100, 250], [130, 250]]", "[{center: [1, 2], direction: [1, 0]}]"),
            "must be a list of two or more points");
    refused(Replaced(at, "channels:", "channel_spacing: 10, channels:"), "has none");
    refused(Replaced(with, "[[100, 250], [900, 250]]", "[[100, 250, 3], [900, 250, 1]]"),
            "must be a point of 2 numbers");
    refused(Replaced(with, "[[100, 250], [900, 250]]", "[[100, 250]]"), "two or more points");
    refused(Replaced(with, ", gauge_length: 20}", "}"), "gauge_length");
    refused(Replaced(with, "gauge_length: 20}]", "gauge_length: 20}, {name: F, file: f.h5}]"),
            "two fibres named 'F'");
    // Fibres alone: no station types to give.
    const std::string only = Replaced(Replaced(with, "  type: [PS, DISP]\n", ""),
        "  list:\n  - {name: A, location: [400, 250], weight: 0.5, relative_to: ground}\n"
        "  line: {start: [100, 250], end: [900, 250], n_points: 3}\n", "");
    REQUIRE(Refusal(Config{"das only", only}, YAML::Load(only)).empty());
}

/// What a vis block asks for is written, or refused: an output of no format
/// or no field, a field none of the formats makes, and an option of another
/// format were all dropped without a word.
void TestAVisBlockIsWritten() {
    const std::string fields = "fields: [DISP, VEL]";
    const std::string mat = "fields: [vp], formats: [glvis],\n";
    const std::string aniso = Replaced(kBox,
        "type: isotropic_elastic, format: constant, vp: 3000, vs: 1800, rho: 2500",
        "type: anisotropic_elastic, format: constant, c11: 1, c13: 1, c15: 0, c33: 1, c35: 0,"
        " c55: 1, rho: 1");
    Check(std::vector<Refused>{
        {kBox, "interval: 5", "interval: 0", "vis.wavefield.interval", "interval: 1"},
        {kBox, fields, "fields: [PS]", "vis.wavefield.fields", fields},
        {kBox, fields, "fields: []", "vis.wavefield.fields", fields},
        {Replaced(kBox, "{type: surface, name: s, spacing: 2, depth: 3},\n"
                        "      {type: great_circle, latitude: 1, longitude: 2, azimuth: 3,"
                        " n_angle: 4, n_radius: 5}", "paraview"),
            fields, "fields: [DISP, DIV]", "DIV", fields},
        {kBox, "spacing: 2", "spacing: 0", "spacing", "spacing: 1"},
        {kBox, "latitude: 1, longitude: 2, azimuth", "latitude: 99, longitude: 2, azimuth",
            "latitude", ""},
        {kBox, mat, "fields: [vp], formats: [],\n", "vis.material", mat},
        {kBox, mat, "fields: [c11], formats: [glvis],\n", "c11", mat},
        {aniso, mat, "fields: [c12], formats: [glvis],\n", "c12",
            "fields: [c11, rho], formats: [glvis],\n"},
    });
    Check(std::vector<Told>{
        {kBox, "{type: paraview, refinement: 2", "{type: paraview, spacing: 3",
            "vis.wavefield.formats[2].spacing"},
        {kBox, "{type: gmt, resolution", "{type: gmt, refinement: 3, resolution",
            "vis.wavefield.formats[1].refinement"},
        {kBox, "spacing: 2, depth: 3", "spacing: 2, n_angle: 30",
            "vis.wavefield.formats[3].n_angle"},
        {kBox, "fluid: {enabled: true, interval: 2", "fluid: {enabled: true, interval: 2",
            "vis.wavefield.fluid"},
        {kInversion, "device: {type: cpu}", "device: {type: cpu}\ndft: {frequencies: [1]}",
            "dft"},
        {kInversion, "device: {type: cpu}", "device: {type: cpu}\nvis: {wavefield: {enabled:"
            " true, interval: 1, formats: [glvis]}}", "vis.wavefield"},
        {kInversion, "device: {type: cpu}", "device: {type: cpu}\nvis: {material: {enabled:"
            " true, formats: [glvis]}}", "vis.material"},
    });

    // Left out, an anisotropic medium's fields are what it has.
    { std::ofstream(kPath) << Replaced(aniso, "fields: [vp], formats: [glvis],\n",
                                       "formats: [glvis],\n"); }
    const YamlConfig c(kPath);
    REQUIRE_VALID(c);
    REQUIRE((c.GetMaterialOutputConfig().fields
             == std::vector<std::string>{"c11", "c13", "c15", "c33", "c35", "c55", "rho"}));
}

/// An ocean is a solid's in 3D: in 2D and on a fluid it was dropped, and one
/// that is off was refused for what only one that is on needs.
void TestTheBoundaryIsAppliedOrRefused() {
    const std::string empty = "boundary:\n", sponge = "thickness: 100, alpha";
    const std::string ocean = empty + "  ocean_load: {enabled: true, source: mesh}\n";
    const std::string off = empty + "  ocean_load: {enabled: false, source: mesh}\n";
    const std::string acoustic = Replaced(Replaced(kGlobe, "isotropic_elastic",
        "isotropic_acoustic"), "crust1: {enabled: true", "crust1: {enabled: false");
    Check(std::vector<Refused>{
        {kBox, empty, ocean, "boundary.ocean_load", off},
        {acoustic, "ocean_load: {enabled: true", "ocean_load: {enabled: true ",
            "boundary.ocean_load", ""},
        {kBox, sponge, "thickness: 0, alpha", "boundary.absorbing.thickness", sponge},
    });
    Check(std::vector<Told>{
        {kGlobe, "thickness: 3000", "thickness: 3000", "boundary.ocean_load.thickness"},
        {kGlobe, "source: grid", "source: mesh", "boundary.ocean_load.grid"},
    });
}

/// What a mesh of another type, or a cubed sphere of the other domain, is made
/// from is said not to be read, and no mesh but its own is asked for a record.
void TestAMeshKeyOfAnotherTypeIsNamed() {
    const std::string type = "mesh: {type: cubed_sphere,", ball = "domain: chunk", n = "domain: ball";
    const std::string file = "file: m.mesh,";
    Check(std::vector<Refused>{
        {kGlobe, "latitude: 1, longitude: 2, azimuth: 3", "latitude: 95, longitude: 2, azimuth: 3",
            "mesh.cubed_sphere.latitude", ""},
    });
    std::vector<Told> told = {
        {kGlobe, file, file + " origin: [0, 0, 0],", "mesh.origin"},
        {kGlobe, file, file + " size: [1, 1, 1],", "mesh.size"},
        {kGlobe, file, file + " elements: [1, 1, 1],", "mesh.elements"},
        {kGlobe, file, file + " prepart_mfem: {directory: d, n_parts: 2},", "mesh.prepart_mfem"},
        {kBox, "mesh: {type: internal,", "mesh: {type: internal, file: m.mesh,", "mesh.file"},
        {kBox, "mesh: {type: internal,", "mesh: {type: internal, cubed_sphere: {domain: ball},",
            "mesh.cubed_sphere"},
        {kGlobe, ball, ball, "mesh.cubed_sphere.cube_radius"},
        {kGlobe, ball, ball, "mesh.cubed_sphere.width_along"},
        {kGlobe, "box: [1, 2, 3, 4], ", "", "mesh.cubed_sphere.box_margin"},
    };
    for (const std::string key : {"width_along", "width_across", "latitude", "longitude",
                                  "azimuth", "depth", "box", "box_margin"}) {
        told.push_back({kGlobe, ball, n, "mesh.cubed_sphere." + key});
    }
    Check(told);

    // The plan beside a partition is not an internal mesh's.
    { std::ofstream("mesh.mesh.plan") << "# how this mesh was built\nbuilt_model prem\n"
        "built_ellipticity 1\nbuilt_order 4\nbuilt_geometry_order 2\nbuilt_domain ball\n"; }
    { std::ofstream(kPath) << Replaced(kBox, "mesh: {type: internal,",
        "mesh: {type: internal, prepart_mfem: {directory: ., n_parts: 2},"); }
    const bool recorded = YamlConfig(kPath).MeshRecord().has_value();
    std::remove("mesh.mesh.plan");
    REQUIRE(!recorded);
}

/// A material's numbers are ones a medium can have, and a key of another
/// format, or of another medium, is named as not read.
void TestAMaterialIsItsFormats() {
    const std::string q = "f0: 20, n_units: 3, qkappa: 50, qmu: 40";
    const std::string solid = "{attributes: [2, 3], type: isotropic_elastic,";
    const std::string flat = "material: {type: isotropic_elastic, format: constant,";
    Check(std::vector<Refused>{
        {kBox, "vs: 1800", "vs: 3200", "a negative bulk modulus", "vs: 2900"},
        {kBox, "vs: 1800", "vs: 0", "material.vs", ""},
        {kBox, "vp: 3000", "vp: -3000", "material.vp", ""},
        {kBox, "rho: 2500", "rho: 0", "material.rho", ""},
        {kBox, q, "f0: 0, n_units: 3, qkappa: 50, qmu: 40", "material.attenuation.f0", q},
        {kBox, q, "f0: 20, n_units: 0, qkappa: 50, qmu: 40", "material.attenuation.n_units", ""},
        {kBox, q, "f0: 20, n_units: 3, qkappa: 0, qmu: 40", "material.attenuation.qkappa", ""},
        {kBox, q, "f0: 20, n_units: 3, qkappa: 50, qmu: -1", "material.attenuation.qmu", ""},
        {kBoxMesh, "format: constant, vp: 3000, vs: 1800, rho: 2500", "format: radial_1d",
            "material.format=radial_1d", ""},
        {kInversion, "  type: coupled\n", "  type: coupled\n  c11: 1\n", "material.c11", ""},
        {kInversion, "  type: coupled\n", "  type: coupled\n  model: prem\n", "material.model",
            ""},
        {kInversion, "  type: coupled\n", "  type: coupled\n  ellipticity: true\n",
            "material.ellipticity", ""},
    });
    std::vector<Told> told = {
        {kInversion, solid, solid + " vp: 1,", "material.solid.vp"},
        {kInversion, solid, solid + " c11: 1,", "material.solid.c11"},
        {kInversion, solid, solid + " c11_file: a,", "material.solid.c11_file"},
        {kInversion, "rho: 1000", "rho: 1000, vs: 1", "material.fluid.vs"},
        {Replaced(kInversion, "vp: 1500, rho: 1000", "vp: 1500, rho: 1000, attenuation:"
                  " {enabled: true, f0: 1, n_units: 3, qkappa: 50, qmu: 40}"),
            "qmu: 40", "qmu: 40", "material.fluid.attenuation.qmu"},
    };
    for (const std::string key : {"file: f", "vp_file: f", "vs_file: f", "rho_file: f",
                                  "model: prem", "ellipticity: true", "parameterization: voigt",
                                  "azimuth_reference: 3",
                                  "crust1: {enabled: true, directory: d}"}) {
        told.push_back({kBox, flat, flat + " " + key + ",",
                        "material." + key.substr(0, key.find(':'))});
    }
    Check(told);
}

/// A misfit's settings beside another misfit, and a station's weight, which
/// only a misfit's data carries, are named as not read.
void TestAnotherMisfitsKeysAreNamed() {
    const std::string vr = "misfit_type: vanrossum";
    std::vector<Told> told = {
        {kInversion, vr, "misfit_type: l2_waveform", "inversion.energy_floor_rel"},
        {kInversion, vr, "misfit_type: cc_pair", "inversion.energy_floor_rel"},
        {kInversion, "misfit_scale: 2}", "cc_pair_normalize: true, misfit_scale: 2}",
         "inversion.cc_pair_normalize"},
        {kBox, "weight: 0.5", "weight: 0.5", "receivers.list[0].weight"},
    };
    for (const std::string key : {"tau", "polarity_split", "normalization", "normalize_unit",
                                  "amplitude_weight"}) {
        told.push_back({kInversion, vr, "misfit_type: normalized_correlation",
                        "inversion.vanrossum_" + key});
    }
    told.push_back({Replaced(kInversion, "energy_floor_rel: 0.01",
                             "energy_floor_rel: 0.01, envelope_normalize: true"),
                    vr, "misfit_type: normalized_correlation", "inversion.envelope_normalize"});
    Check(told);
    REQUIRE(Said(Replaced(kInversion, vr, vr)).find("is not read") == std::string::npos);
    REQUIRE(Said(Replaced(kInversion, vr, "misfit_type: envelope"))
                .find("energy_floor_rel") == std::string::npos);
    REQUIRE(Said(Replaced(kInversion, vr, "misfit_type: normalized_correlation"))
                .find("energy_floor_rel") == std::string::npos);
    REQUIRE(Said(Replaced(kBox, "weight: 0.5", "weight: 0")).find("weight") == std::string::npos);
}

/// A key that has been renamed is still read under its old name, with the same
/// value and a warning; under both names it is refused.
void TestOldNamesAreStillRead() {
    struct Renamed { const char *yaml, *now, *path, *old_name, *value; };
    const Renamed renamed[] = {
        {kBox, "n_points: 3", "receivers.line.n_points", "count", "3"},
        {kBox, "interval: 2, file", "dft.interval", "stride", "2"},
        {kBoxMesh, "topography_nodes: 4", "mesh.box.topography_nodes", "ppw", "4"},
        {kInversion, "n_parts: 4", "mesh.prepart_mfem.n_parts", "nparts", "4"},
        {kInversion, "n_checkpoints: 8", "inversion.checkpoints.n_checkpoints", "n", "8"},
        {kInversion, "kernel_directory: k", "inversion.kernel_directory", "kernel_dir", "k"},
    };
    // What a run reads of any of them.
    auto values = [](const YamlConfig& c) {
        std::string v = std::to_string(c.GetNumCheckpoints()) + " "
                      + std::to_string(c.GetStrainDftConfig().stride) + " "
                      + c.GetKernelOutputDir();
        if (c.UsePartitionedMesh()) { v += " " + std::to_string(c.GetPartitionCount()); }
        for (const ReceiverDef& r : c.GetSourceFile().empty() ? c.GetAllReceivers()
                                                              : std::vector<ReceiverDef>()) {
            v += " " + r.name;
        }
        return v;
    };
    auto load = [](const std::string& yaml) {
        { std::ofstream(kPath) << yaml; }
        return YamlConfig(kPath);
    };
    for (const Renamed& r : renamed) {
        const std::string key = std::string(r.path).substr(std::string(r.path).rfind('.') + 1);
        const std::string tail = std::string(r.now).substr(key.size());   // ": 3"
        const std::string old_yaml = Replaced(r.yaml, r.now, r.old_name + tail);
        const YamlConfig now = load(r.yaml), old = load(old_yaml);
        REQUIRE_VALID(now);
        REQUIRE_VALID(old);
        REQUIRE(values(now) == values(old));

        const std::string both = Replaced(r.yaml, r.now, std::string(r.old_name) + ": " + r.value
                                                         + ", " + r.now);
        const Config c{r.path, both};
        const std::string why = Refusal(c, YAML::Load(both));
        Expect(why.find(r.path) != std::string::npos && why.find("both") != std::string::npos,
               c, "both names", why);
        // The old name's value is checked as the new one's, by its name.
        const std::string bad = Replaced(old_yaml, r.old_name + tail,
                                         r.old_name + std::string(": [[{a: 1}]]")
                                         + (tail.find(',') == std::string::npos ? "" :
                                            tail.substr(tail.find(','))));
        const Config b{r.path, bad};
        Expect(Refusal(b, YAML::Load(bad)).find(r.path) != std::string::npos, b, "a bad value",
               Refusal(b, YAML::Load(bad)));
    }
}

void Names(const std::vector<Schema::Key>& keys, std::set<std::string>& out) {
    for (const Schema::Key& k : keys) {
        out.insert(k.Name());
        Names(k.Keys(), out);
    }
}

/// Every name the schema knows is stated by some config above, except the
/// parameters of an anisotropic medium (aniso_parameterization_test) and the
/// keys that are only ever refused.
void TestEveryRowIsStated() {
    std::set<std::string> known;
    Names(ConfigSchema(), known);
    std::set<std::string> stated = {"dir"};
    for (const Config& config : Configs()) {
        std::vector<Steps> all;
        Collect(YAML::Load(config.yaml), {}, all);
        for (const Steps& s : all) { stated.insert(s.back()); }
    }
    for (int dim : {2, 3}) {
        for (const auto& param : AnisoParams()) {
            for (const std::string& n : AnisotropicParameterNames(param.first, dim)) {
                for (const std::string& k : {n, n + "_file", "d" + n}) { stated.insert(k); }
            }
        }
    }
    for (const std::string& name : known) {
        const std::string msg = "no config states `" + name + "`";
        if (!stated.count(name)) { ::sem_test::Fail(__FILE__, __LINE__, msg.c_str()); }
    }
}

}  // namespace

int main() {
    for (const char* file : {"config_schema_test.stf", "config_schema_test.h5"}) {
        std::ofstream(file) << "0 1\n";
    }
    for (const Config& config : Configs()) { TestEveryKeyOf(config); }
    TestEveryRowIsStated();
    TestAnOmittedSwitchIsNeverOn();
    TestOldNamesAreStillRead();
    TestAWordOutsideTheListIsRefused();
    TestAPlainNameHasNothingToState();
    TestAGetterOfAnAbsentSection();
    TestTheSeafloorKnowsWhereTheSeaIs();
    TestADepthIsBelowSomething();
    TestASourceIsWhatItSays();
    TestASourceIsOneTheMediumCarries();
    TestAVisBlockIsWritten();
    TestTheBoundaryIsAppliedOrRefused();
    TestAMeshKeyOfAnotherTypeIsNamed();
    TestAMaterialIsItsFormats();
    TestAnotherMisfitsKeysAreNamed();
    TestAFibreIsRecordedWhereItCanBe();
    for (const char* file : {kPath, "config_schema_test.stf", "config_schema_test.h5"}) {
        std::remove(file);
    }
    std::printf("config_schema_test: ok\n");
    return 0;
}
