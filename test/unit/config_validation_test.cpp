// SPDX-License-Identifier: GPL-3.0-or-later
// config_validation_test — what YamlConfig::Validate() accepts and refuses.
//
// Validate() is one long function with about a hundred refusals in it. This
// pins its behaviour rather than its implementation, so that splitting it can
// be checked. Each case says
// what it changed and what should be refused for it, and asserts the message
// names the field -- because "config invalid" tells the person who wrote the
// YAML nothing. It does not try to reach all hundred and eight; it covers the
// refusals each of the seven sections is there for, and the accepted
// baseline, which is the part a split is most likely to break silently by
// dropping a section's checks altogether.
//
// The geographic_grid sections at the bottom reach one step past Validate(),
// into ConfigLoaders. They have to: that format's two routes are validated in
// two different places and only one of them is Validate(). `format:` is, and
// `mode:` inside a mixed-attribute file is not validated at all -- it is read
// by LoadAttributeMixedFromYaml, which refuses by aborting. Both live in
// sem_config, so both are in reach here, and leaving the second uncovered
// because the first is the file's title would leave the half that fails
// hardest untested.

#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include "config/YamlConfig.hpp"
#include "geo/CartesianGrid.hpp"
#include "material/MaterialFactory.hpp"

#include "Require.hpp"

#include <sys/resource.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace SEM;

namespace {

const char* kPath = "config_validation_test.yaml";

/// A config that has to validate. Every case below is this with one thing
/// changed, so a failure names the change rather than the whole file.
std::string Valid() {
    return
        "name: validation baseline\n"
        "simulation:\n"
        "  dimension: 2\n"
        "  order: 3\n"
        "  dt: 0.0002\n"
        "  steps: 20\n"
        "  directory: ./out\n"
        "mesh:\n"
        "  type: internal\n"
        "  origin: [0.0, 0.0]\n"
        "  size: [1000.0, 500.0]\n"
        "  elements: [20, 10]\n"
        "  max_freq: 25.0\n"
        "  ppw: 3.0\n"
        "material:\n"
        "  type: isotropic_elastic\n"
        "  format: constant\n"
        "  vp: 3000.0\n"
        "  vs: 1800.0\n"
        "  rho: 2500.0\n"
        "boundary:\n"
        "  absorbing:\n"
        "    sides: []\n"
        "    thickness: 100.0\n"
        "    alpha: 0.007\n"
        "  dirichlet: []\n"
        "sources:\n"
        "  list:\n"
        "  - type: force\n"
        "    direction: [0.0, 1.0]\n"
        "    location: [500.0, 250.0]\n"
        "    wavelet:\n"
        "      type: ricker\n"
        "      frequency: 20.0\n"
        "      delay: 0.06\n"
        "      amplitude: 1.0\n"
        "receivers:\n"
        "  output:\n"
        "    formats: [ascii]\n"
        "    filename: seis\n"
        "  type: [PS]\n"
        "  list:\n"
        "  - name: R01\n"
        "    location: [400.0, 250.0]\n"
        "device:\n"
        "  type: cpu\n";
}

/// @a yaml with `find` replaced by `replace`. Fails loudly rather than
/// silently testing the unmodified text when the anchor moves.
std::string Replace(const std::string& yaml, const std::string& find,
                    const std::string& replace) {
    const auto at = yaml.find(find);
    REQUIRE(at != std::string::npos);
    return yaml.substr(0, at) + replace + yaml.substr(at + find.size());
}

/// The baseline with `find` replaced by `replace`.
std::string With(const std::string& find, const std::string& replace) {
    return Replace(Valid(), find, replace);
}

/// @a path is where the config is written, which matters only to the cases
/// about a config that names a file: a path in a YAML is taken from the
/// directory that YAML sits in, and with the config in the working directory
/// the two are the same and the case asserts nothing.
YamlConfig Load(const std::string& yaml, const std::string& path = kPath) {
    { std::ofstream out(path); out << yaml; }
    return YamlConfig(path);
}

void Accepts(const std::string& yaml, const std::string& path = kPath) {
    YamlConfig c = Load(yaml, path);
    REQUIRE_VALID(c);
}

/// Refused, and the message says enough to find the field.
void Refuses(const std::string& yaml, const std::string& names,
             const std::string& path = kPath) {
    YamlConfig c = Load(yaml, path);
    REQUIRE(!c.IsValid());
    const std::string why = c.GetValidationError();
    if (why.find(names) == std::string::npos) {
        std::string msg = "expected a message naming \"" + names
                        + "\", got \"" + why + "\"";
        ::sem_test::Fail(__FILE__, __LINE__, msg.c_str());
    }
}

// ---------------------------------------------------------------------------

void TestTheBaselineValidates() {
    Accepts(Valid());
}

/// Root keys are warn-only on purpose: the drivers put their own blocks in
/// the same file, and the binary has to ignore them rather than refuse.
void TestAnUnknownRootKeyIsIgnored() {
    Accepts(Valid() + "run:\n  shots: 4\n");
}

/// What std::cerr received while `yaml` was loaded (and accepted).
std::string WarningsOf(const std::string& yaml) {
    std::ostringstream captured;
    std::streambuf* old = std::cerr.rdbuf(captured.rdbuf());
    YamlConfig c = Load(yaml);
    std::cerr.rdbuf(old);
    REQUIRE_VALID(c);
    return captured.str();
}

/// `frequency` belongs to the frequency-domain solver that shares the file:
/// passed over in silence, while a section nobody owns is still warned about.
void TestTheFrequencySectionIsIgnoredSilently() {
    const std::string freq = WarningsOf(Valid() + "frequency:\n  omega: [1.0, 2.0]\n");
    REQUIRE(freq.find("unknown root key") == std::string::npos);
    const std::string other = WarningsOf(Valid() + "spectrum:\n  omega: [1.0]\n");
    REQUIRE(other.find("unknown root key `spectrum`") != std::string::npos);
}

const char* kBundlePath = "config_validation_test_obs.h5";

/// An inversion baseline, so the `inversion:` section can be varied. Only
/// `mode` and the sources change: inversion reads observed data from a bundle
/// rather than a source list. The bundle only has to exist -- the validator
/// checks the path, not the contents.
std::string ValidInversion() {
    std::string s = With("  directory: ./out\n",
                         "  directory: ./out\n  mode: inversion\n");
    const auto at = s.find("sources:\n");
    REQUIRE(at != std::string::npos);
    const auto end = s.find("receivers:\n", at);
    REQUIRE(end != std::string::npos);
    return s.substr(0, at)
         + "sources:\n  file: " + kBundlePath + "\n  shot_id: 0\n"
         + s.substr(end)
         + "inversion:\n"
           "  misfit_type: l2_waveform\n"
           "  kernel_directory: ./kernels\n"
           "  checkpoints:\n"
           "    n_checkpoints: 8\n";
}

/// A forward run may carry the `inversion:` block -- one config serves both --
/// and its keys are checked there too, so a typo is caught before the same
/// file is run as an inversion. The values are left to the modes that read
/// them.
void TestTheInversionBlockIsKeyCheckedInAForwardRun() {
    Accepts(Valid() + "inversion:\n  misfit_type: l2_waveform\n");
    Refuses(Valid() + "inversion:\n  misfit_tpye: l2_waveform\n",
            "misfit_tpye");
}

/// A receiver line's count is a positive whole number.
void TestAReceiverLineCountIsPositive() {
    auto line = [](const std::string& count) {
        return With("  list:\n  - name: R01\n    location: [400.0, 250.0]\n",
                    "  line:\n    start: [100.0, 250.0]\n    end: [900.0, 250.0]\n"
                    "    n_points: " + count + "\n");
    };
    Accepts(line("5"));
    Accepts(line("1"));
    Refuses(line("0"), "receivers.line.n_points");
    Refuses(line("2.5"), "receivers.line.n_points");
    Refuses(line("five"), "receivers.line.n_points");
}

/// A GMT grid of one point an axis has no spacing: its coordinates were NaN.
void TestGMTResolutionIsAtLeastTwo() {
    auto vis = [](const std::string& block, const std::string& res) {
        return Valid() + "vis:\n  directory: ./vis\n" + block
             + "formats: [{type: gmt, resolution: " + res + "}]\n";
    };
    const std::string wave = "  wavefield:\n    enabled: true\n    interval: 5\n    ";
    const std::string fluid = "  wavefield:\n    enabled: true\n    interval: 5\n"
        "    formats: [glvis]\n    fluid:\n      ";
    const std::string mat = "  material:\n    enabled: true\n    ";
    Accepts(vis(wave, "[2, 2]"));
    Accepts(vis(wave, "[200, 100]"));
    Refuses(vis(wave, "[1, 100]"), "vis.wavefield.formats[0].resolution");
    Refuses(vis(wave, "[100, 0]"), "vis.wavefield.formats[0].resolution");
    Refuses(vis(wave, "[100, 2.5]"), "vis.wavefield.formats[0].resolution");
    Refuses(vis(wave, "100"), "vis.wavefield.formats[0].resolution");
    Refuses(vis(fluid, "[1, 100]"), "vis.wavefield.fluid.formats[0].resolution");
    Refuses(vis(mat, "[1, 100]"), "vis.material.formats[0].resolution");
}

/// Two stations of one name are one station to every writer: the second's
/// HDF5 channels could not be created and its ASCII traces overwrote the
/// first's. A `line` names its points R001, R002, ..., so a list entry can
/// collide with one.
void TestReceiverNamesAreUnique() {
    const std::string list =
        "  list:\n  - name: R01\n    location: [400.0, 250.0]\n";
    const std::string line =
        "  line:\n    start: [100.0, 250.0]\n    end: [900.0, 250.0]\n"
        "    n_points: 3\n";
    Accepts(With(list, list + "  - name: R02\n    location: [450.0, 250.0]\n"));
    Accepts(With(list, list + line));
    Refuses(With(list, list + "  - name: R01\n    location: [450.0, 250.0]\n"),
            "Duplicate receiver name 'R01': receivers.list[0] and receivers.list[1]");
    Refuses(With(list, "  list:\n  - name: R002\n    location: [400.0, 250.0]\n" + line),
            "Duplicate receiver name 'R002': receivers.list[0] and "
            "receivers.line point 2 (auto-named)");
}

/**
 * @brief The checkpoint block may only say what the solver does.
 *
 * `AdjointRun::AllocateCheckpoints` constructs an `InMemoryStorage` and there is
 * no other backend. `storage: disk` was accepted -- and `dir` demanded
 * alongside it -- and the run then checkpointed into host RAM, so a run that
 * asked to spill to disk because it does not fit in memory got exactly the
 * failure it was avoiding, with nothing said. `device` says where the slots
 * are: `auto`, with the run's fields, or `host`, in host memory off the GPU.
 */
void TestCheckpoints() {
    Accepts(ValidInversion());

    const std::string anchor = "    n_checkpoints: 8\n";
    std::string s = ValidInversion();
    const auto at = s.find(anchor);
    REQUIRE(at != std::string::npos);
    auto plus = [&](const std::string& line) {
        return s.substr(0, at + anchor.size()) + line
             + s.substr(at + anchor.size());
    };

    Accepts(plus("    storage: memory\n"));
    Accepts(plus("    device: auto\n"));

    Accepts(plus("    device: host\n"));

    Refuses(plus("    storage: disk\n"), "storage");
    Refuses(plus("    device: device\n"), "device");
    Refuses(plus("    device: gpu\n"), "device");
    Refuses(plus("    dir: ./ckpt\n"), "dir");

    // And a value that was never valid stays refused, naming the field.
    Refuses(plus("    storage: tape\n"), "storage");

    // memory_mb sets the count, so it replaces n rather than joining it.
    const std::string budget = Replace(s, anchor, "    memory_mb: 512\n");
    Accepts(budget);
    Refuses(plus("    memory_mb: 512\n"), "memory_mb");
    Refuses(Replace(s, anchor, "    memory_mb: 0\n"), "memory_mb");
}

/**
 * `inversion.pseudo_hessian` takes `source` or `source_receiver`, and the
 * receiver side is implemented by the coupled inversion only: a single-physics
 * run asking for it would precondition with the source side and not say so.
 */
void TestPseudoHessian() {
    const std::string anchor = "    n_checkpoints: 8\n";
    auto with = [&](const std::string& v) {
        return Replace(ValidInversion(), anchor,
                       anchor + "  pseudo_hessian: " + v + "\n");
    };
    Accepts(with("source"));
    Refuses(with("receiver"), "pseudo_hessian");
    Refuses(with("source_receiver"), "pseudo_hessian");
}

/**
 * `misfit_type: vanrossum`, its time constant `vanrossum_tau` (seconds, > 0),
 * `vanrossum_polarity_split` (a boolean), `vanrossum_normalization`
 * (observed | self) and `vanrossum_amplitude_weight` (>= 0, self only).
 */
void TestVanRossum() {
    const std::string mt = "  misfit_type: l2_waveform\n";
    const std::string vr = Replace(ValidInversion(), mt, "  misfit_type: vanrossum\n");
    Accepts(vr);
    const std::string anchor = "    n_checkpoints: 8\n";
    auto with = [&](const std::string& line) {
        return Replace(vr, anchor, anchor + "  " + line + "\n");
    };
    Accepts(with("vanrossum_tau: 1.0"));
    Accepts(with("vanrossum_polarity_split: false"));
    Refuses(with("vanrossum_tau: 0"), "vanrossum_tau");
    Refuses(with("vanrossum_tau: -0.5"), "vanrossum_tau");
    Refuses(with("vanrossum_polarity_split: maybe"), "vanrossum_polarity_split");
    Refuses(Replace(ValidInversion(), mt, "  misfit_type: van_rossum\n"), "misfit_type");
    Accepts(with("energy_floor_rel: 1.0e-8"));
    Accepts(with("energy_floor_rel: 0"));
    Refuses(with("energy_floor_rel: -1.0e-8"), "energy_floor_rel");
    Refuses(with("energy_floor_rel: 1.0"), "energy_floor_rel");
    // What the synthetic is divided by, and the amplitude term only the
    // self-normalised misfit has.
    Accepts(with("vanrossum_normalization: observed"));
    Accepts(with("vanrossum_normalization: self"));
    Refuses(with("vanrossum_normalization: both"), "vanrossum_normalization");
    Accepts(with("vanrossum_normalize_unit: trace"));
    Accepts(with("vanrossum_normalize_unit: window"));
    Refuses(with("vanrossum_normalize_unit: phase"), "vanrossum_normalize_unit");
    auto with2 = [&](const std::string& a, const std::string& b) {
        return Replace(vr, anchor, anchor + "  " + a + "\n  " + b + "\n");
    };
    Accepts(with2("vanrossum_normalization: self", "vanrossum_amplitude_weight: 0.3"));
    Accepts(with("vanrossum_amplitude_weight: 0"));
    Refuses(with("vanrossum_amplitude_weight: 0.3"), "vanrossum_amplitude_weight");
    Refuses(with2("vanrossum_normalization: self", "vanrossum_amplitude_weight: -1"),
            "vanrossum_amplitude_weight");
}

/**
 * `inversion.cc_pair_normalize` (a boolean, default false): cc_pair's
 * correlations divided by their own norms.
 */
void TestCCPairNormalize() {
    const std::string mt = "  misfit_type: l2_waveform\n";
    const std::string cc = Replace(ValidInversion(), mt, "  misfit_type: cc_pair\n");
    const std::string anchor = "    n_checkpoints: 8\n";
    auto with = [&](const std::string& base, const std::string& line) {
        return Replace(base, anchor, anchor + "  " + line + "\n");
    };
    YamlConfig plain = Load(cc);
    REQUIRE(plain.IsValid());
    REQUIRE(!plain.GetCCPairNormalize());
    YamlConfig on = Load(with(cc, "cc_pair_normalize: true"));
    REQUIRE(on.IsValid());
    REQUIRE(on.GetCCPairNormalize());
    Refuses(with(cc, "cc_pair_normalize: sometimes"), "cc_pair_normalize");
    // Another misfit's config may carry it, unread.
    Accepts(with(ValidInversion(), "cc_pair_normalize: true"));
}

/**
 * `boundary.absorbing.allow_points_inside` (a boolean): the opt-out from the
 * setup check that stops a run with a source or receiver in the sponge.
 */
void TestAllowPointsInside() {
    const std::string anchor = "    alpha: 0.007\n";
    auto with = [&](const std::string& v) {
        return Replace(Valid(), anchor,
                       anchor + "    allow_points_inside: " + v + "\n");
    };
    Accepts(with("true"));
    Accepts(with("false"));
    Refuses(with("sometimes"), "allow_points_inside");
}

/**
 * `inversion.energy_floor_rel` defaults to 1e-4 for vanrossum, which
 * divides each component by its own observed energy, and to 0 for the
 * others; an explicit value, 0 included, is taken as written.
 */
void TestEnergyFloorDefault() {
    Refuses(Replace(ValidInversion(), "  misfit_type: l2_waveform\n",
                    "  misfit_type: mmd_time\n"), "misfit_type");
    const std::string mt = "  misfit_type: l2_waveform\n";
    const std::string anchor = "    n_checkpoints: 8\n";
    for (const char* kind : {"vanrossum"}) {
        const std::string y = Replace(ValidInversion(), mt,
                                      std::string("  misfit_type: ") + kind + "\n");
        // A real_t: 1e-4 read into a float is 2.5e-12 off it.
        const double eps = 4.0 * std::numeric_limits<real_t>::epsilon();
        REQUIRE_NEAR(Load(y, kPath).GetEnergyFloorRel(), 1.0e-4, 1.0e-4 * eps);
        REQUIRE_NEAR(Load(Replace(y, anchor, anchor + "  energy_floor_rel: 0\n"), kPath)
                         .GetEnergyFloorRel(), 0.0, 0.0);
        REQUIRE_NEAR(Load(Replace(y, anchor, anchor + "  energy_floor_rel: 0.01\n"), kPath)
                         .GetEnergyFloorRel(), 0.01, 0.01 * eps);
    }
    for (const char* kind : {"l2_waveform", "normalized_correlation"}) {
        const std::string y = Replace(ValidInversion(), mt,
                                      std::string("  misfit_type: ") + kind + "\n");
        REQUIRE_NEAR(Load(y, kPath).GetEnergyFloorRel(), 0.0, 0.0);
    }
}

/**
 * @brief `sensitivity_backend: ad` is refused by name, `hand` read with a
 *        warning.
 *
 * The key chose between the hand-written kernels and an AD backend that was
 * removed. A config that asks for the AD one must not run with the other in
 * silence, whichever mode it is in; one that says `hand` asks for what it gets.
 */
void TestSensitivityBackend() {
    const std::string anchor = "    n_checkpoints: 8\n";
    auto inversion = [&](const std::string& b) {
        return Replace(ValidInversion(), anchor, anchor + "  sensitivity_backend: " + b + "\n");
    };
    auto misfit_only = [](const std::string& y) {
        return Replace(y, "  mode: inversion\n", "  mode: misfit_only\n");
    };
    auto warnings = [](const std::string& y) {
        std::ostringstream said;
        std::streambuf* old = std::cerr.rdbuf(said.rdbuf());
        Accepts(y);
        std::cerr.rdbuf(old);
        return said.str();
    };

    Refuses(inversion("ad"), "inversion.sensitivity_backend: the AD backend was removed");
    Refuses(misfit_only(inversion("ad")), "the AD backend was removed");
    Refuses(inversion("handwritten"), "sensitivity_backend must be hand");

    REQUIRE(warnings(inversion("hand")).find(
        "WARNING: inversion.sensitivity_backend has no effect") != std::string::npos);
    REQUIRE(warnings(ValidInversion()).find("sensitivity_backend") == std::string::npos);
}

void TestSimulation() {
    Refuses(With("simulation:\n", "simulation_typo:\n"), "simulation");
    Refuses(With("  dimension: 2\n", ""), "simulation.dimension");
    Refuses(With("  dimension: 2\n", "  dimension: 4\n"), "dimension");
    Refuses(With("  order: 3\n", ""), "simulation.order");
    Refuses(With("  order: 3\n", "  order: 0\n"), "order");
    Refuses(With("  dt: 0.0002\n", ""), "simulation.dt");
    Refuses(With("  dt: 0.0002\n", "  dt: -1.0\n"), "dt");
    Refuses(With("  steps: 20\n", ""), "simulation.steps");
    Refuses(With("  steps: 20\n", "  steps: 0\n"), "steps");
    Refuses(With("  directory: ./out\n", ""), "simulation.directory");
}

void TestMesh() {
    Refuses(With("mesh:\n", "mesh_typo:\n"), "mesh");
    Refuses(With("  type: internal\n", ""), "mesh.type");
    Refuses(With("  type: internal\n", "  type: nonsense\n"), "mesh.type");
    // An internal mesh needs all three, and each must match the dimension.
    Refuses(With("  origin: [0.0, 0.0]\n", ""), "origin");
    Refuses(With("  size: [1000.0, 500.0]\n", "  size: [1000.0]\n"), "length");
    Refuses(With("  max_freq: 25.0\n", ""), "mesh.max_freq");
    Refuses(With("  max_freq: 25.0\n", "  max_freq: 0.0\n"), "max_freq");
    Refuses(With("  ppw: 3.0\n", ""), "mesh.ppw");
    Refuses(With("  ppw: 3.0\n", "  ppw: -1.0\n"), "ppw");
    // An external mesh needs the file it is in.
    Refuses(With("  type: internal\n", "  type: external\n"), "file");
}

void TestMaterial() {
    Refuses(With("material:\n", "material_typo:\n"), "material");
    Refuses(With("  type: isotropic_elastic\n", ""), "material.type");
    // A type that is no material fails validation naming it.
    Refuses(With("  type: isotropic_elastic\n", "  type: isotropic_elastik\n"),
            "isotropic_elastik");
    Refuses(With("  format: constant\n", ""), "material.format");
    Refuses(With("  format: constant\n", "  format: nonsense\n"),
            "material.format");
    // Constant elastic needs all three moduli; dropping one is the case that
    // a split would most easily lose, since the check depends on both the
    // type and the format.
    Refuses(With("  vs: 1800.0\n", ""), "vs");
    Refuses(With("  rho: 2500.0\n", ""), "rho");
    // Acoustic asks for two of them and must not ask for the third.
    const std::string fluid = Replace(Replace(With("  vs: 1800.0\n", ""),
        "  type: isotropic_elastic\n", "  type: isotropic_acoustic\n"),
        "type: force\n    direction: [0.0, 1.0]\n", "type: pressure\n");
    Accepts(fluid);
}

void TestAttenuation() {
    const std::string on =
        "  attenuation:\n"
        "    enabled: true\n";
    Refuses(With("boundary:\n", on + "boundary:\n"),
            "material.attenuation.f0");
    Refuses(With("boundary:\n", on + "    f0: 1.0\n" + "boundary:\n"),
            "material.attenuation.n_units");
    Accepts(With("boundary:\n",
                 on + "    f0: 1.0\n    n_units: 3\n"
                      "    qkappa: 100.0\n    qmu: 80.0\n" + "boundary:\n"));
}

void TestSourcesAndReceivers() {
    Refuses(With("sources:\n", "sources_typo:\n"), "sources");
    // `receivers:` is optional and has to stay optional: a forward run that
    // only wants wavefield snapshots omits it, and an FWI run inherits the
    // stations from the bundle that sources.file names. Easy to lose in a
    // split, and nothing else would notice.
    Accepts(With("receivers:\n", "receivers_unused:\n"));
    // Without that bundle, though, the types have to be stated.
    Refuses(With("  type: [PS]\n", ""), "receivers.type");
    // ZNE is applied by the ASCII and HDF5 writers only, so pairing it with
    // SU, which would write x/y/z under a z/n/e config, is refused.
    Accepts(With("    formats: [ascii]\n",
                 "    formats: [ascii]\n    frame: zne\n"));
    Accepts(With("    formats: [ascii]\n",
                 "    formats: [ascii, hdf5]\n    frame: zne\n"));
    Refuses(With("    formats: [ascii]\n",
                 "    formats: [su]\n    frame: zne\n"), "frame");
    Refuses(With("    formats: [ascii]\n",
                 "    formats: [hdf5, su]\n    frame: zne\n"), "frame");
    // A type the solver does not record fails validation, naming the token:
    // GRAD, which nothing computes, and a token that is no type at all.
    Refuses(With("  type: [PS]\n", "  type: [GRAD]\n"), "GRAD");
    Refuses(With("  type: [PS]\n", "  type: [PS, VELO]\n"), "VELO");
}

void TestDevice() {
    Refuses(With("  type: cpu\n", "  type: quantum\n"), "device");
}

// ---------------------------------------------------------------------------
// geographic_grid — a model the run brings with it
//
// Everything else a material can be is described in the config itself. This
// one is a file, and the only thing a config layer can say about a file is
// whether it is there, which is why these cases are mostly about where the
// path was taken from. `model/tiny.txt` is written under a directory of its
// own and the config is written beside it, so a path taken from the working
// directory instead of from the config's is not a path that happens to work:
// it is a path that opens nothing, and the difference between the two rules
// shows up as a refusal rather than as an argument.

const char* kDir = "config_validation_test_dir";
const char* kRunPath = "config_validation_test_dir/run.yaml";
const char* kMixedPath = "config_validation_test_dir/mixed.yaml";

/// The fixture directory, and a model small enough to read by eye.
///
/// Validate() never opens the file -- it asks whether it opens and stops --
/// so anything at all would pass these cases. It is written as a model a band
/// could genuinely be filled from anyway, because a fixture that would not
/// load is one nobody can reuse when the next case needs it to.
void WriteTheModel() {
    namespace fs = std::filesystem;
    fs::create_directories(std::string(kDir) + "/model");
    std::ofstream out(std::string(kDir) + "/model/tiny.txt");
    out << "columns  lon lat depth vp vs rho\n";
    for (int lon = 120; lon <= 140; lon += 20) {
        for (int lat = 20; lat <= 40; lat += 20) {
            for (int depth = 0; depth <= 200000; depth += 200000) {
                out << lon << ' ' << lat << ' ' << depth
                    << " 8000.0 4400.0 3300.0\n";
            }
        }
    }
}

/// The baseline in three dimensions. `geographic_grid` is a model indexed by
/// latitude and longitude and is refused outright in 2D, so every case that is
/// not about that refusal starts here. Only the things with a coordinate in
/// them move; a case that changed anything else would be testing two things.
std::string Valid3D() {
    std::string s = With("  dimension: 2\n", "  dimension: 3\n");
    s = Replace(s, "  origin: [0.0, 0.0]\n", "  origin: [0.0, 0.0, 0.0]\n");
    s = Replace(s, "  size: [1000.0, 500.0]\n",
                "  size: [1000.0, 500.0, 500.0]\n");
    s = Replace(s, "  elements: [20, 10]\n", "  elements: [20, 10, 10]\n");
    s = Replace(s, "    location: [500.0, 250.0]\n",
                "    location: [500.0, 250.0, 250.0]\n");
    s = Replace(s, "    location: [400.0, 250.0]\n",
                "    location: [400.0, 250.0, 250.0]\n");
    s = Replace(s, "    direction: [0.0, 1.0]\n", "    direction: [0.0, 0.0, 1.0]\n");
    return s;
}

/// The material block swapped whole. `geographic_grid` takes `model` and
/// nothing else, and the constant baseline carries three moduli it must not
/// keep, so there is no single key to substitute. A fluid takes the pressure
/// the baseline's force would be in it.
std::string WithMaterial(const std::string& yaml,
                         const std::string& material) {
    if (material.rfind("  type: isotropic_acoustic\n", 0) == 0) {
        const size_t at = yaml.find("type: force\n"), end = yaml.find("\n", at + 12);
        if (at != std::string::npos) {
            return WithMaterial(std::string(yaml).replace(at, end - at, "type: pressure"),
                                material);
        }
    }
    return Replace(yaml,
                   "  type: isotropic_elastic\n"
                   "  format: constant\n"
                   "  vp: 3000.0\n"
                   "  vs: 1800.0\n"
                   "  rho: 2500.0\n",
                   material);
}

/// A solid's bulk modulus is positive: vp above vs in 2D (plane strain),
/// above sqrt(4/3) vs in 3D. vs above vp was all that was refused, so 3D took
/// a vp of 1.1 vs, which is no solid.
void TestASolidHasABulkModulus() {
    const std::string slow = "  vs: 1800.0\n", ratio = "  vs: 2727.0\n";   // vp / vs = 1.1
    Accepts(With(slow, ratio));
    Refuses(WithMaterial(Valid3D(), "  type: isotropic_elastic\n  format: constant\n"
                                    "  vp: 3000.0\n  vs: 2727.0\n  rho: 2500.0\n"),
            "negative bulk modulus");
    Accepts(WithMaterial(Valid3D(), "  type: isotropic_elastic\n  format: constant\n"
                                    "  vp: 3000.0\n  vs: 2500.0\n  rho: 2500.0\n"));
}

const char* kElasticGeographic =
    "  type: isotropic_elastic\n"
    "  format: geographic_grid\n"
    "  model: model/tiny.txt\n";

/// The resolved spelling of the fixture, which is what a message has to quote
/// and what the loader has to hand on.
std::string Resolved(const std::string& name) {
    return std::string(kDir) + "/" + name;
}

void TestGeographicGridFormat() {
    WriteTheModel();

    // Accepted, and the path arrives at the loader resolved. Two assertions
    // rather than one: a getter that resolved and a loader that read a
    // different field would both leave Validate() looking right.
    {
        Accepts(WithMaterial(Valid3D(), kElasticGeographic), kRunPath);
        YamlConfig c = Load(WithMaterial(Valid3D(), kElasticGeographic),
                            kRunPath);
        REQUIRE(c.GetGeographicModelFile() == Resolved("model/tiny.txt"));
        const MaterialConfig loaded = LoadMaterialConfig(c);
        REQUIRE(loaded.format == "geographic_grid");
        REQUIRE(loaded.material_file == Resolved("model/tiny.txt"));
    }

    // There is no default model and there cannot be one: a geographic model is
    // the run's own data, where `radial_1d` names something that ships with
    // the code.
    Refuses(WithMaterial(Valid3D(),
                         "  type: isotropic_elastic\n"
                         "  format: geographic_grid\n"),
            "material.model", kRunPath);

    // Quoted as resolved rather than as written. A user who is told
    // `model/absent.txt` cannot see a wrong relative path is wrong.
    Refuses(WithMaterial(Valid3D(),
                         "  type: isotropic_elastic\n"
                         "  format: geographic_grid\n"
                         "  model: model/absent.txt\n"),
            Resolved("model/absent.txt"), kRunPath);

    // The same file in 2D, where latitude and longitude index nothing.
    Refuses(WithMaterial(Valid(), kElasticGeographic), "simulation.dimension",
            kRunPath);

    // The acoustic side is not an afterthought: a coupled whole Earth has the
    // outer core as its fluid, and a format that works on one side of one and
    // refuses on the other is worse than one that does not exist.
    Accepts(WithMaterial(Valid3D(),
                         "  type: isotropic_acoustic\n"
                         "  format: geographic_grid\n"
                         "  model: model/tiny.txt\n"),
            kRunPath);
}

/// The two sides of a coupled material, which validate through their own code
/// path and would otherwise be the place the refusals quietly stopped
/// existing.
void TestGeographicGridCoupled() {
    WriteTheModel();
    const std::string both =
        "  type: coupled\n"
        "  fluid:\n"
        "    attribute: 1\n"
        "    type: isotropic_acoustic\n"
        "    format: geographic_grid\n"
        "    model: model/tiny.txt\n"
        "  solid:\n"
        "    attribute: 2\n"
        "    type: isotropic_elastic\n"
        "    format: geographic_grid\n"
        "    model: model/tiny.txt\n";
    Accepts(WithMaterial(Valid3D(), both), kRunPath);
    // And on either side of a coupled block.
    Refuses(WithMaterial(Valid3D(), Replace(both, "    type: isotropic_acoustic\n",
                                             "    type: acoustic\n")),
            "acoustic", kRunPath);

    // And the path arrives at the loader on both sides, resolved. Validate()
    // is not the wiring: a coupled block is parsed side by side after it, and
    // a side that parsed the key and stored it nowhere would leave every case
    // here green and every coupled run aborting for want of a model.
    {
        YamlConfig c = Load(WithMaterial(Valid3D(), both), kRunPath);
        const CoupledMaterialConfig loaded = LoadCoupledMaterialConfig(c);
        REQUIRE(loaded.fluid.format == "geographic_grid");
        REQUIRE(loaded.fluid.material_file == Resolved("model/tiny.txt"));
        REQUIRE(loaded.solid.format == "geographic_grid");
        REQUIRE(loaded.solid.material_file == Resolved("model/tiny.txt"));
    }

    // One refusal from each side, so that a side wired to the wrong label --
    // or to nothing -- cannot hide behind the other.
    Refuses(WithMaterial(Valid3D(),
                         Replace(both, "    model: model/tiny.txt\n"
                                       "  solid:\n",
                                       "  solid:\n")),
            "material.fluid.model", kRunPath);

    const std::string absent_solid =
        WithMaterial(Valid3D(),
                     Replace(both, "    type: isotropic_elastic\n"
                                   "    format: geographic_grid\n"
                                   "    model: model/tiny.txt\n",
                                   "    type: isotropic_elastic\n"
                                   "    format: geographic_grid\n"
                                   "    model: model/absent.txt\n"));
    Refuses(absent_solid, "material.solid.model", kRunPath);
    Refuses(absent_solid, Resolved("model/absent.txt"), kRunPath);
}

/// CRUST1.0 on the solid side of a coupled whole Earth. The key passed the
/// side's key check and was never read: the run went on the 1D model's crust
/// in silence. Now parsed by the flat block's reader, and refused where the
/// flat block refuses it.
void TestCrust1Coupled() {
    const std::string both =
        "  type: coupled\n"
        "  fluid:\n"
        "    attribute: 1\n"
        "    type: isotropic_acoustic\n"
        "    format: radial_1d\n"
        "    model: prem\n"
        "    ellipticity: false\n"
        "  solid:\n"
        "    attribute: 2\n"
        "    type: isotropic_elastic\n"
        "    format: radial_1d\n"
        "    model: prem\n"
        "    ellipticity: false\n"
        "    crust1:\n"
        "      enabled: true\n"
        "      directory: crust\n"
        "      stretch: false\n";
    {
        YamlConfig c = Load(WithMaterial(Valid3D(), both));
        REQUIRE_VALID(c);
        const CoupledMaterialConfig cc = c.GetCoupledMaterialConfig();
        REQUIRE(cc.solid.radial_crust1.directory == "crust");
        REQUIRE(!cc.solid.radial_crust1.stretch);
        REQUIRE(cc.fluid.radial_crust1.directory.empty());
    }
    Refuses(WithMaterial(Valid3D(), Replace(both, "      directory: crust\n", "")),
            "material.solid.crust1");
    Refuses(WithMaterial(Valid3D(), Replace(both, "    ellipticity: false\n  solid:\n",
                                            "    ellipticity: false\n"
                                            "    crust1:\n"
                                            "      enabled: true\n"
                                            "      directory: crust\n"
                                            "  solid:\n")),
            "material.fluid.crust1");
}

// ---------------------------------------------------------------------------
// One material reader for the flat block and both sides of a coupled one
//
// Each case below is a block that means one thing in both places, checked by
// parsing it in both.

/// @a block (two-space indented, as under `material:`) as the solid side of a
/// coupled material over an acoustic constant fluid.
std::string AsCoupledSolid(const std::string& block) {
    std::string side;
    size_t at = 0;
    while (at < block.size()) {
        const size_t end = block.find('\n', at);
        side += "  " + block.substr(at, end - at + 1);
        at = end + 1;
    }
    return "  type: coupled\n"
           "  fluid:\n"
           "    attribute: 1\n"
           "    type: isotropic_acoustic\n"
           "    format: constant\n"
           "    vp: 1500.0\n"
           "    rho: 1000.0\n"
           "  solid:\n"
           "    attribute: 2\n" + side;
}

/// What a block says, compared field by field. aniso_local_frame and
/// layer_of_attribute are left out: both come from the mesh, not the block.
void RequireSameMaterial(const MaterialConfig& a, const MaterialConfig& b) {
    REQUIRE(a.material_type == b.material_type);
    REQUIRE(a.format == b.format);
    REQUIRE(a.params == b.params);
    REQUIRE(a.attenuation.enabled == b.attenuation.enabled);
    REQUIRE(a.attenuation.f0 == b.attenuation.f0);
    REQUIRE(a.attenuation.n_units == b.attenuation.n_units);
    REQUIRE(a.attenuation.qkappa == b.attenuation.qkappa);
    REQUIRE(a.attenuation.qmu == b.attenuation.qmu);
    REQUIRE(a.material_file == b.material_file);
    REQUIRE(a.by_attribute_file == b.by_attribute_file);
    REQUIRE(a.radial_model == b.radial_model);
    REQUIRE(a.radial_ellipticity == b.radial_ellipticity);
    REQUIRE(a.radial_crust1.directory == b.radial_crust1.directory);
    REQUIRE(a.radial_crust1.stretch == b.radial_crust1.stretch);
    REQUIRE(a.radial_crust1.moho_radius == b.radial_crust1.moho_radius);
    REQUIRE(a.radial_crust1.surface_radius == b.radial_crust1.surface_radius);
    REQUIRE(a.radial_crust1.min_sediment_thickness
            == b.radial_crust1.min_sediment_thickness);
    REQUIRE(a.adios2_vp_file == b.adios2_vp_file);
    REQUIRE(a.adios2_vs_file == b.adios2_vs_file);
    REQUIRE(a.adios2_rho_file == b.adios2_rho_file);
    REQUIRE(a.adios2_qinv_kappa_file == b.adios2_qinv_kappa_file);
    REQUIRE(a.adios2_qinv_mu_file == b.adios2_qinv_mu_file);
    REQUIRE(a.adios2_moduli_files == b.adios2_moduli_files);
    REQUIRE(a.aniso_parameterization == b.aniso_parameterization);
    REQUIRE(a.aniso_azimuth_reference == b.aniso_azimuth_reference);
}

/// @a block parsed as `material:` and as a coupled solid is one material.
void RequireParsedAlike(const std::string& base, const std::string& block) {
    YamlConfig flat = Load(WithMaterial(base, block));
    REQUIRE_VALID(flat);
    YamlConfig coupled = Load(WithMaterial(base, AsCoupledSolid(block)));
    REQUIRE_VALID(coupled);
    RequireSameMaterial(LoadMaterialConfig(flat),
                        coupled.GetCoupledMaterialConfig().solid);
}

/// `ellipticity` describes the mesh and is read from the mesh's record; the
/// flat block stopped requiring it for that reason and a side went on
/// refusing a block without it.
void TestACoupledRadialSideNeedsNoEllipticity() {
    const std::string radial =
        "  type: isotropic_elastic\n"
        "  format: radial_1d\n"
        "  model: prem\n"
        "  crust1:\n"
        "    enabled: true\n"
        "    directory: crust\n"
        "    stretch: false\n"
        "    moho_radius: 6346600.0\n"
        "    min_sediment_thickness: 250.0\n";
    Accepts(WithMaterial(Valid3D(), AsCoupledSolid(radial)));
    RequireParsedAlike(Valid3D(), radial);
}

/// A 1/Q file is `qinv_kappa_file` (the spelling the driver writes) or
/// `attenuation.files.qinv_kappa`. Both blocks take both, and refuse the two
/// at once or one an attenuating material names where no format reads it.
void TestQinvFileSpellings() {
    const std::string adios2 =
        "  type: isotropic_elastic\n"
        "  format: adios2\n"
        "  vp_file: m/vp.bp\n"
        "  vs_file: m/vs.bp\n"
        "  rho_file: m/rho.bp\n"
        "  qinv_kappa_file: m/qinv_kappa.bp\n"
        "  qinv_mu_file: m/qinv_mu.bp\n"
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n";
    RequireParsedAlike(Valid(), adios2);
    {
        YamlConfig c = Load(WithMaterial(Valid(), adios2));
        const MaterialConfig m = LoadMaterialConfig(c);
        REQUIRE(m.adios2_qinv_kappa_file == "m/qinv_kappa.bp");
        REQUIRE(m.adios2_qinv_mu_file == "m/qinv_mu.bp");
    }
    // The flat block's own spelling still reads the same file.
    {
        YamlConfig c = Load(WithMaterial(Valid(), Replace(Replace(adios2,
            "  qinv_kappa_file: m/qinv_kappa.bp\n"
            "  qinv_mu_file: m/qinv_mu.bp\n", ""),
            "    n_units: 3\n",
            "    n_units: 3\n"
            "    files:\n"
            "      qinv_kappa: m/qinv_kappa.bp\n"
            "      qinv_mu: m/qinv_mu.bp\n")));
        REQUIRE_VALID(c);
        const MaterialConfig m = LoadMaterialConfig(c);
        REQUIRE(m.adios2_qinv_kappa_file == "m/qinv_kappa.bp");
        REQUIRE(m.adios2_qinv_mu_file == "m/qinv_mu.bp");
    }
    Refuses(WithMaterial(Valid(), Replace(adios2, "    n_units: 3\n",
                                          "    n_units: 3\n"
                                          "    files:\n"
                                          "      qinv_kappa: m/other.bp\n")),
            "material.qinv_kappa_file");
    Refuses(WithMaterial(Valid(), "  type: isotropic_elastic\n"
                                  "  format: grid\n"
                                  "  file: m/model.txt\n"
                                  "  qinv_kappa_file: m/qinv_kappa.bp\n"
                                  "  attenuation:\n"
                                  "    enabled: true\n"
                                  "    f0: 1.0\n"
                                  "    n_units: 3\n"),
            "material.qinv_kappa_file");
    // A coupled side reads `attenuation.files` as the flat block does.
    const std::string files =
        "  type: isotropic_elastic\n"
        "  format: adios2\n"
        "  vp_file: m/vp.bp\n"
        "  vs_file: m/vs.bp\n"
        "  rho_file: m/rho.bp\n"
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n"
        "    files:\n"
        "      qinv_kappa: m/qinv_kappa.bp\n"
        "      qinv_mu: m/qinv_mu.bp\n";
    RequireParsedAlike(Valid(), files);
    {
        YamlConfig c = Load(WithMaterial(Valid(), AsCoupledSolid(files)));
        const MaterialConfig m = c.GetCoupledMaterialConfig().solid;
        REQUIRE(m.adios2_qinv_kappa_file == "m/qinv_kappa.bp");
        REQUIRE(m.adios2_qinv_mu_file == "m/qinv_mu.bp");
    }
    // And refuses the two spellings at once, as the flat block does.
    Refuses(WithMaterial(Valid(), AsCoupledSolid(Replace(adios2, "    n_units: 3\n",
                                          "    n_units: 3\n"
                                          "    files:\n"
                                          "      qinv_kappa: m/other.bp\n"))),
            "material.solid.qinv_kappa_file");
    // Still refused above the two sides of a coupled material, where it
    // would belong to neither.
    Refuses(WithMaterial(Valid(), AsCoupledSolid(adios2)
                                  + "  qinv_kappa_file: m/qinv_kappa.bp\n"),
            "qinv_kappa_file");
}

/// An anisotropic solid on a coupled side reads everything the flat block
/// reads: its attenuation, its 1D model, its CRUST1.0 and its 1/Q files.
void TestACoupledAnisotropicSideReadsAllItsKeys() {
    const std::string thomsen =
        "  type: anisotropic_elastic\n"
        "  format: constant\n"
        "  parameterization: thomsen\n"
        "  vp0: 3000.0\n"
        "  vs0: 1800.0\n"
        "  epsilon: 0.1\n"
        "  delta: 0.05\n"
        "  gamma: 0.02\n"
        "  tilt: 10.0\n"
        "  azimuth: 20.0\n"
        "  azimuth_reference: 5.0\n"
        "  rho: 2500.0\n"
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n"
        "    qkappa: 100.0\n"
        "    qmu: 50.0\n";
    RequireParsedAlike(Valid3D(), thomsen);
    {
        YamlConfig c = Load(WithMaterial(Valid3D(), AsCoupledSolid(thomsen)));
        const MaterialConfig m = c.GetCoupledMaterialConfig().solid;
        REQUIRE(m.attenuation.enabled);
        REQUIRE(m.attenuation.qkappa == real_t(100.0));
        REQUIRE(m.attenuation.qmu == real_t(50.0));
    }
    // The attenuation checks reach it too.
    Refuses(WithMaterial(Valid3D(), AsCoupledSolid(Replace(thomsen,
                                                           "    f0: 1.0\n", ""))),
            "material.solid.attenuation.f0");

    RequireParsedAlike(Valid3D(),
        "  type: anisotropic_elastic\n"
        "  format: radial_1d\n"
        "  model: prem_one_crust\n"
        "  crust1:\n"
        "    enabled: true\n"
        "    directory: crust\n"
        "    stretch: false\n"
        "    min_sediment_thickness: 250.0\n");
    Refuses(WithMaterial(Valid3D(), AsCoupledSolid(
                "  type: anisotropic_elastic\n"
                "  format: radial_1d\n"
                "  crust1:\n"
                "    enabled: true\n"
                "    stretch: false\n")),
            "material.solid.crust1");

    RequireParsedAlike(Valid3D(),
        "  type: anisotropic_elastic\n"
        "  format: adios2\n"
        "  parameterization: azimuthal\n"
        "  a_file: m/a.bp\n"
        "  c_file: m/c.bp\n"
        "  f_file: m/f.bp\n"
        "  l_file: m/l.bp\n"
        "  n_file: m/n.bp\n"
        "  rho_file: m/rho.bp\n"
        "  qinv_kappa_file: m/qinv_kappa.bp\n"
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n"
        "    files:\n"
        "      qinv_mu: m/qinv_mu.bp\n");
}

/// `attenuation.enabled` is the only switch, on the flat block and on a
/// coupled side alike. A 1/Q file named with it off runs without attenuation,
/// with a warning naming the key, and the file is not read. An attenuating
/// adios2 material with no 1/Q file for one of its Q is refused by name.
void TestAttenuationIsSwitchedByEnabledAlone() {
    const std::string elastic =
        "  type: isotropic_elastic\n"
        "  format: adios2\n"
        "  vp_file: m/vp.bp\n"
        "  vs_file: m/vs.bp\n"
        "  rho_file: m/rho.bp\n";
    const std::string acoustic =
        "  type: isotropic_acoustic\n"
        "  format: adios2\n"
        "  vp_file: m/vp.bp\n"
        "  rho_file: m/rho.bp\n";
    const std::string on =
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n";
    const std::string off =
        "  attenuation:\n"
        "    enabled: false\n";
    auto files = [](const std::string& head, bool kappa, bool mu) {
        std::string f = head + "    files:\n";
        if (kappa) { f += "      qinv_kappa: m/qinv_kappa.bp\n"; }
        if (mu) { f += "      qinv_mu: m/qinv_mu.bp\n"; }
        return f;
    };
    auto flat = [](const std::string& block) { return WithMaterial(Valid(), block); };
    auto side = [](const std::string& block) {
        return WithMaterial(Valid(), AsCoupledSolid(block));
    };

    // Files with attenuation off, or with no attenuation block at all: valid,
    // not attenuating, and no file read -- on every format, where no format
    // would have read it anyway.
    auto runs_elastic = [](const MaterialConfig& m) {
        REQUIRE(!m.attenuation.enabled);
        REQUIRE(m.adios2_qinv_kappa_file.empty());
        REQUIRE(m.adios2_qinv_mu_file.empty());
    };
    for (const std::string& block :
             {elastic + files(off, true, true),
              elastic + "  qinv_kappa_file: m/qinv_kappa.bp\n",
              elastic + "  qinv_mu_file: m/qinv_mu.bp\n" + off,
              std::string("  type: isotropic_elastic\n"
                          "  format: grid\n"
                          "  file: m/model.txt\n"
                          "  qinv_kappa_file: m/qinv_kappa.bp\n")}) {
        YamlConfig f = Load(flat(block));
        REQUIRE_VALID(f);
        runs_elastic(LoadMaterialConfig(f));
        YamlConfig c = Load(side(block));
        REQUIRE_VALID(c);
        runs_elastic(c.GetCoupledMaterialConfig().solid);
    }

    // On, with a Q left without a file.
    Refuses(flat(elastic + on), "qinv_kappa");
    Refuses(side(elastic + on), "material.solid.attenuation.enabled");
    Refuses(flat(elastic + files(on, true, false)), "qinv_mu");
    Refuses(side(elastic + files(on, true, false)), "qinv_mu");
    Refuses(WithMaterial(Valid3D(),
                         "  type: anisotropic_elastic\n"
                         "  format: adios2\n"
                         "  parameterization: azimuthal\n"
                         "  a_file: m/a.bp\n"
                         "  c_file: m/c.bp\n"
                         "  f_file: m/f.bp\n"
                         "  l_file: m/l.bp\n"
                         "  n_file: m/n.bp\n"
                         "  rho_file: m/rho.bp\n" + on),
            "qinv_kappa");

    // Complete, it is accepted; off with no files is plain elastic.
    Accepts(flat(elastic + files(on, true, true)));
    Accepts(side(elastic + files(on, true, true)));
    Accepts(flat(elastic + off));
    Accepts(side(elastic + off));
    // An acoustic material has one Q, and no shear Q to name.
    Accepts(flat(acoustic + files(on, true, false)));
    Refuses(flat(acoustic + files(on, true, true)),
            "material.attenuation.files.qinv_mu");
}

/// Constant and file-backed blocks, isotropic and anisotropic. The azimuthal
/// case is the one that differed: a side kept only the terms it was given,
/// where the flat block gives the unnamed ones their zero.
void TestACoupledSideParsesLikeTheFlatBlock() {
    RequireParsedAlike(Valid(),
        "  type: isotropic_elastic\n"
        "  format: constant\n"
        "  vp: 3000.0\n"
        "  vs: 1800.0\n"
        "  rho: 2500.0\n"
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 2.0\n"
        "    n_units: 4\n"
        "    qkappa: 400.0\n"
        "    qmu: 90.0\n");
    RequireParsedAlike(Valid(),
        "  type: isotropic_elastic\n"
        "  format: grid\n"
        "  file: m/model.txt\n");
    RequireParsedAlike(Valid3D(),
        "  type: anisotropic_elastic\n"
        "  format: constant\n"
        "  parameterization: azimuthal\n"
        "  a: 1.0e10\n"
        "  c: 1.1e10\n"
        "  f: 4.0e9\n"
        "  l: 3.0e9\n"
        "  n: 3.2e9\n"
        "  rho: 2500.0\n");
    RequireParsedAlike(Valid3D(),
        "  type: anisotropic_elastic\n"
        "  format: adios2\n"
        "  parameterization: azimuthal\n"
        "  a_file: m/a.bp\n"
        "  c_file: m/c.bp\n"
        "  f_file: m/f.bp\n"
        "  l_file: m/l.bp\n"
        "  n_file: m/n.bp\n"
        "  rho_file: m/rho.bp\n");
}

// ---------------------------------------------------------------------------
// The other route: `mode:` inside a mixed-attribute file
//
// LoadAttributeMixedFromYaml is not a validator. It has no error string to
// return and no `valid_` to clear; it refuses with MFEM_VERIFY, and this MFEM
// is built without MFEM_USE_EXCEPTIONS, so set_error_action cannot turn those
// into anything catchable. Reading what it said therefore means running it
// where the abort does not take the asserting process with it.
//
// sphere_mesh_tool_test does the same thing to the mesher, and for the same
// reason. The difference is only that the program to run is this one: these
// refusals are a library call rather than a tool, so the child is the test
// binary re-entered with a flag, which is the smallest thing that works.

/// argv[0], so the refusal cases can run this binary again.
std::string g_self;

/// What the loader said, and whether it refused.
struct Attempt {
    std::string said;     ///< stdout and stderr together, as a user sees them
    bool refused = false;
};

Attempt LoadTheMixedFile(const std::string& path) {
    const std::string command =
        "\"" + g_self + "\" --load-mixed \"" + path + "\" 2>&1";
    Attempt attempt;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    char buffer[4096];
    while (std::fgets(buffer, static_cast<int>(sizeof(buffer)), pipe)) {
        attempt.said += buffer;
    }
    const int closed = pclose(pipe);
    // The loader refuses by throwing, which uncaught in the child ends it
    // with a signal rather than an exit status. Both count as refused; only a
    // clean nought does not.
    attempt.refused = !(WIFEXITED(closed) && WEXITSTATUS(closed) == 0);
    return attempt;
}

void WriteTheMixedFile(const std::string& entry) {
    std::ofstream out(kMixedPath);
    out << "attributes:\n  1:\n" << entry;
}

/// Refused, and the message says enough to find the entry. The same contract
/// as Refuses() above, against a different mechanism.
void LoaderRefuses(const std::string& entry, const std::string& names) {
    WriteTheMixedFile(entry);
    const Attempt attempt = LoadTheMixedFile(kMixedPath);
    if (!attempt.refused) {
        ::sem_test::Fail(__FILE__, __LINE__,
                         ("expected a refusal, the loader returned nought: "
                          + attempt.said).c_str());
    }
    if (attempt.said.find(names) == std::string::npos) {
        const std::string msg = "expected a message naming \"" + names
                              + "\", got \"" + attempt.said + "\"";
        ::sem_test::Fail(__FILE__, __LINE__, msg.c_str());
    }
}

/// The material a run config parses to, read in a child for the same reason
/// as the mixed file above: a band's refusal is an abort.
Attempt LoadTheMaterial(const std::string& path) {
    const std::string command =
        "\"" + g_self + "\" --load-material \"" + path + "\" 2>&1";
    Attempt attempt;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    char buffer[4096];
    while (std::fgets(buffer, static_cast<int>(sizeof(buffer)), pipe)) {
        attempt.said += buffer;
    }
    const int closed = pclose(pipe);
    attempt.refused = !(WIFEXITED(closed) && WEXITSTATUS(closed) == 0);
    return attempt;
}

/// `attenuation.enabled` switches a mixed file's adios2 bands too. Off, a
/// band's 1/Q file is dropped with a warning naming the band and key; on, a
/// band missing a Q the material has is refused by name.
void TestMixedBandQFollowsEnabled() {
    namespace fs = std::filesystem;
    fs::create_directories(kDir);
    WriteTheMixedFile("    mode: adios2\n"
                      "    vp_file: m/vp.bp\n"
                      "    vs_file: m/vs.bp\n"
                      "    rho_file: m/rho.bp\n"
                      "    qinv_kappa_file: m/qinv_kappa.bp\n");
    const std::string mixed =
        "  type: isotropic_elastic\n"
        "  format: by_attribute_mixed\n"
        "  file: config_validation_test_dir/mixed.yaml\n";
    const std::string on =
        "  attenuation:\n"
        "    enabled: true\n"
        "    f0: 1.0\n"
        "    n_units: 3\n";
    auto runs_elastic = [](const MaterialConfig& m) {
        REQUIRE(!m.attenuation.enabled);
        REQUIRE(m.attribute_entries.size() == 1);
        REQUIRE(m.attribute_entries[0].adios2_qinv_kappa_file.empty());
        REQUIRE(!m.attribute_entries[0].adios2_files.count("qinv_kappa"));
    };
    {
        YamlConfig c = Load(WithMaterial(Valid(), mixed));
        REQUIRE_VALID(c);
        runs_elastic(LoadMaterialConfig(c));
        YamlConfig s = Load(WithMaterial(Valid(), AsCoupledSolid(mixed)));
        REQUIRE_VALID(s);
        runs_elastic(s.GetCoupledMaterialConfig().solid);
    }
    for (const std::string& block : {mixed + on, AsCoupledSolid(mixed + on)}) {
        { std::ofstream out(kRunPath); out << WithMaterial(Valid(), block); }
        const Attempt a = LoadTheMaterial(kRunPath);
        REQUIRE(a.refused);
        REQUIRE(a.said.find("attribute 1") != std::string::npos);
        REQUIRE(a.said.find("qinv_mu_file") != std::string::npos);
    }
    // Complete, the band keeps both files.
    WriteTheMixedFile("    mode: adios2\n"
                      "    vp_file: m/vp.bp\n"
                      "    vs_file: m/vs.bp\n"
                      "    rho_file: m/rho.bp\n"
                      "    qinv_kappa_file: m/qinv_kappa.bp\n"
                      "    qinv_mu_file: m/qinv_mu.bp\n");
    {
        YamlConfig c = Load(WithMaterial(Valid(), mixed + on));
        REQUIRE_VALID(c);
        const MaterialConfig m = LoadMaterialConfig(c);
        REQUIRE(m.attribute_entries[0].adios2_qinv_kappa_file
                == Resolved("m/qinv_kappa.bp"));
        REQUIRE(m.attribute_entries[0].adios2_qinv_mu_file
                == Resolved("m/qinv_mu.bp"));
    }
}

/// A parameter of none of the medium's, in a mixed band or a by_attribute
/// column, is refused by name: an optional one mistyped (`cg` for `gc`) ran with
/// its term at zero, and one of another parameterization was dropped.
void TestABandsParametersAreTheMediums() {
    std::filesystem::create_directories(kDir);
    const std::string file = "  file: config_validation_test_dir/mixed.yaml\n";
    const std::string iso = "  type: isotropic_elastic\n  format: by_attribute_mixed\n" + file;
    const std::string aniso = "  type: anisotropic_elastic\n  parameterization: azimuthal\n"
                              "  format: by_attribute_mixed\n" + file;
    const std::string vti = "    a: 2.0e10\n    c: 2.0e10\n    f: 1.0e10\n    l: 5.0e9\n    n: 5.0e9\n"
                            "    rho: 2000\n";
    const std::string files = "    mode: adios2\n    a_file: a\n    c_file: c\n    f_file: f\n"
                              "    l_file: l\n    n_file: n\n    rho_file: c\n";
    const std::string fast = "    mode: constant\n    vp: 1500\n    vs: 3000\n    rho: 2000\n";
    struct Case { std::string block, data, key; };   // no key: accepted
    const std::vector<Case> cases = {
        {iso, "    mode: constant\n    vp: 3000\n    vs: 1500\n    rho: 2000\n", ""},
        {iso, "    mode: constant\n    vp: 3000\n    vs: 1500\n    rho: 2000\n    qkapa: 50\n",
            "qkapa"},
        {iso, fast, "vs"},   // above its vp, as in a table
        {iso, "    mode: constant\n    vp: 3300\n    vs: 3000\n    rho: 2000\n", "vs"},
        {iso, "    mode: adios2\n    vp_file: a\n    vs_file: b\n    rho_file: c\n"
              "    gc_file: d\n", "gc_file"},
        {aniso, "    mode: constant\n" + vti + "    gc: 1.0e9\n    qmu: 50\n", ""},
        {aniso, "    mode: constant\n" + vti + "    cg: 1.0e9\n", "cg"},
        {aniso, "    mode: constant\n" + vti + "    c11: 1.0e10\n", "c11"},
        {aniso, files + "    gc_file: e\n", ""},
        {aniso, files + "    cg_file: e\n", "cg_file"},
    };
    for (const Case& c : cases) {
        WriteTheMixedFile(c.data);
        for (const std::string& block : {c.block, AsCoupledSolid(c.block)}) {
            if (block != c.block) {
                // A band of the fluid's is the fluid's to read.
                std::ofstream(kMixedPath) << "attributes:\n  1: {mode: constant, vp: 1500,"
                                             " rho: 1000, anything: 1}\n  2:\n" << c.data;
            }
            { std::ofstream out(kRunPath); out << WithMaterial(Valid3D(), block); }
            const Attempt a = LoadTheMaterial(kRunPath);
            const bool named = a.said.find("`" + c.key + "`") != std::string::npos;
            if (a.refused == c.key.empty() || (a.refused && !named)) {
                ::sem_test::Fail(__FILE__, __LINE__, (c.data + " -> " + a.said).c_str());
            }
        }
    }
}

/// The material a run config gives, built on one element.
void BuildTheMaterial(const std::string& yaml, int dim) {
    const MaterialConfig config = LoadMaterialConfig(Load(yaml, kRunPath));
    mfem::Mesh serial = dim == 3
        ? mfem::Mesh::MakeCartesian3D(1, 1, 1, mfem::Element::HEXAHEDRON)
        : mfem::Mesh::MakeCartesian2D(1, 1, mfem::Element::QUADRILATERAL);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    mesh.SetCurvature(2, true, dim, mfem::Ordering::byNODES);
    const mfem::H1_FECollection fec(2, dim, mfem::BasisType::GaussLobatto);
    mfem::ParFiniteElementSpace fes(&mesh, &fec);
    mfem::IntegrationRules rules(0, mfem::Quadrature1D::GaussLobatto);
    material::CreateMaterial(config, fes, rules.Get(serial.GetElementGeometry(0), 3), dim);
}

/// What a material reads for itself is looked at too: an anisotropic table's
/// columns, as a band's keys are; and a grid that looks written in km/s says
/// so, which nothing printed.
void TestAMaterialFileIsLookedAt() {
    mfem::Mpi::Init();
    std::filesystem::create_directories(kDir);
    const std::string path = "config_validation_test_dir/table.txt";
    const std::string table = WithMaterial(Valid3D(), "  type: anisotropic_elastic\n"
        "  parameterization: azimuthal\n  format: by_attribute\n  file: " + path + "\n");
    const std::string row = "\n1 2.0e10 2.0e10 1.0e10 5.0e9 5.0e9 2000 1.0e9\n";
    std::ofstream(path) << "columns attribute a c f l n rho gc" + row;
    BuildTheMaterial(table, 3);
    std::ofstream(path) << "columns attribute a c f l n rho cg" + row;
    REQUIRE_THROWS_AS(BuildTheMaterial(table, 3), std::invalid_argument);

    std::ofstream(path) << "columns x y vp vs rho\n0 0 3 1.5 2000\n1 0 3 1.5 2000\n"
                           "0 1 3 1.5 2000\n1 1 3 1.5 2000\n";
    std::ostringstream said;
    std::streambuf* was = std::cerr.rdbuf(said.rdbuf());
    BuildTheMaterial(WithMaterial(Valid(), "  type: isotropic_elastic\n  format: grid\n"
                                           "  file: " + path + "\n"), 2);
    std::cerr.rdbuf(was);
    REQUIRE(said.str().find("WARNING: " + path + ": `vp` reaches only 3") != std::string::npos);

    // A table's points are solids in the dimensions it spans: vp = 1.1 vs is
    // one on x, y and none on x, y, z.
    auto lattice = [&](const std::string& z) {
        std::ofstream out(path);
        out << "columns x y" << (z.empty() ? "" : " z") << " vp vs rho\n";
        for (const std::string& k : {std::string("0"), std::string("1")}) {
            if (z.empty() && k == "1") { continue; }
            for (const char* xy : {"0 0", "1 0", "0 1", "1 1"}) {
                out << xy << (z.empty() ? "" : " " + k) << " 3300 3000 2000\n";
            }
        }
    };
    lattice("");
    Geo::CartesianGrid flat(path);
    lattice("z");
    REQUIRE_THROWS_AS(Geo::CartesianGrid{path}, std::invalid_argument);
}

void TestGeographicGridMode() {
    WriteTheModel();

    // Accepted, with the path taken from the directory the mixed file sits in
    // -- a different rule from the one above, because a different file names
    // it, and the same answer.
    {
        WriteTheMixedFile("    mode: geographic_grid\n"
                          "    model: model/tiny.txt\n");
        std::vector<AttributeMaterialEntry> entries;
        LoadAttributeMixedFromYaml(kMixedPath, entries);
        REQUIRE(entries.size() == 1);
        REQUIRE(entries[0].attribute == 1);
        REQUIRE(entries[0].mode == "geographic_grid");
        REQUIRE(entries[0].grid_file == Resolved("model/tiny.txt"));
    }

    // And the whole way: a run config naming the mixed file, through the
    // format the mixed file belongs to.
    {
        const std::string mixed =
            "  type: isotropic_elastic\n"
            "  format: by_attribute_mixed\n"
            "  file: config_validation_test_dir/mixed.yaml\n";
        Accepts(WithMaterial(Valid3D(), mixed), kRunPath);
        YamlConfig c = Load(WithMaterial(Valid3D(), mixed), kRunPath);
        const MaterialConfig loaded = LoadMaterialConfig(c);
        REQUIRE(loaded.attribute_entries.size() == 1);
        REQUIRE(loaded.attribute_entries[0].mode == "geographic_grid");
        REQUIRE(loaded.attribute_entries[0].grid_file ==
                Resolved("model/tiny.txt"));
    }

    // No model. `crust1` defaults to the bundled tables when its `model` is
    // absent and this must not: there is nothing bundled to fall back on.
    LoaderRefuses("    mode: geographic_grid\n", "'model'");

    // A mistyped key is refused by name, in every mode, rather than read as
    // an omitted one.
    LoaderRefuses("    mode: geographic_grid\n"
                  "    mdoel: model/tiny.txt\n", "Unknown key `mdoel`");
    LoaderRefuses("    mode: grid\n"
                  "    fil: model/tiny.txt\n", "Unknown key `fil`");
    LoaderRefuses("    mode: adios2\n"
                  "    rho_file: rho.bp\n"
                  "    vp_fiel: vp.bp\n", "Unknown key `vp_fiel`");

    // A constant property that is not a number is a mistake, not a key to
    // skip.
    LoaderRefuses("    mode: constant\n"
                  "    vp: 3000\n"
                  "    rho: 2000\n"
                  "    vs: fast\n", "`vs` in attribute 1 (constant)");

    // A file that is not there, named as resolved, as on the other route.
    LoaderRefuses("    mode: geographic_grid\n"
                  "    model: model/absent.txt\n",
                  Resolved("model/absent.txt"));

    // And a mode nobody has implemented is refused by name rather than
    // ignored. That refusal is why the builders' own guard has never fired in
    // practice -- a mode this dispatch does not know never reaches them -- so
    // it is the thing standing between a misspelt entry and a band of zeros.
    LoaderRefuses("    mode: geographic_gird\n"
                  "    model: model/tiny.txt\n", "geographic_gird");
}

}  // namespace

/// boundary.dirichlet is p = 0 in a fluid: a solid naming a side is refused,
/// attenuating or not, isotropic or not, in every mode. An empty list names none.
void TestDirichletIsAFluidsCondition() {
    auto top = [](const std::string& yaml) {
        return Replace(yaml, "  dirichlet: []\n", "  dirichlet: [top]\n");
    };
    const std::string iso = "  type: isotropic_elastic\n  format: constant\n"
                            "  vp: 3000.0\n  vs: 1800.0\n  rho: 2500.0\n";
    const std::string q = iso + "  attenuation:\n    enabled: true\n    f0: 10.0\n"
                                "    n_units: 3\n    qkappa: 60.0\n    qmu: 30.0\n";
    const std::string aniso = "  type: anisotropic_elastic\n  format: constant\n"
                              "  c11: 2.25e10\n  c13: 7.5e9\n  c15: 0.0\n"
                              "  c33: 2.25e10\n  c35: 0.0\n  c55: 7.5e9\n"
                              "  rho: 2500.0\n";
    const std::string gn = Replace(ValidInversion(), "  mode: inversion\n",
                                   "  mode: gn_hvp\n");
    for (const std::string& solid : {Valid(), With(iso, q), With(iso, aniso),
                                     ValidInversion(), gn + "born:\n  dvp: a.bp\n"}) {
        Accepts(solid);
        Refuses(top(solid), "pressure condition p = 0 of a fluid");
    }
    const std::string water = "  type: isotropic_acoustic\n  format: constant\n"
                              "  vp: 1500.0\n  rho: 1000.0\n";
    Accepts(top(WithMaterial(Valid(), water)));
    Accepts(top(With(iso, AsCoupledSolid(iso))));
}

/**
 * `simulation.mode: gn_hvp` takes any of born.dvp, dvs, drho (BornSource
 * linearises each), in an isotropic elastic or acoustic medium as well as a
 * coupled one, in 3D as in 2D; at least one, none empty, and no dvs in an
 * acoustic medium, which has no shear velocity.
 */
void TestBorn() {
    const std::string gn = Replace(ValidInversion(), "  mode: inversion\n",
                                   "  mode: gn_hvp\n");
    auto with = [&](const std::string& yaml, const std::string& born) {
        return yaml + "born:\n" + born;
    };
    Accepts(with(gn, "  dvp: a.bp\n  dvs: b.bp\n"));
    Accepts(with(gn, "  drho: c.bp\n"));
    Accepts(with(gn, "  dvp: a.bp\n  dvs: b.bp\n  drho: c.bp\n"));
    Refuses(with(gn, "  dq: a.bp\n"), "dq");
    Refuses(with(gn, "  dvp: \"\"\n"), "born.dvp");
    Refuses(gn + "born: {}\n", "at least one");
    const std::string acoustic = Replace(Replace(gn, "  type: isotropic_elastic\n",
                                                 "  type: isotropic_acoustic\n"),
                                         "  vs: 1800.0\n", "");
    Accepts(with(acoustic, "  dvp: a.bp\n  drho: c.bp\n"));
    Refuses(with(acoustic, "  dvs: b.bp\n"), "shear");
    // born.method: finite_difference takes the perturbed model whole, any
    // field the material reads, and the step it was taken with.
    const std::string fd = "  method: finite_difference\n  epsilon: 0.01\n"
                           "  model:\n    vp: a.bp\n    qinv_mu: q.bp\n";
    Accepts(with(gn, fd));
    Refuses(with(gn, "  method: finite_difference\n  model:\n    vp: a.bp\n"),
            "epsilon");
    Refuses(with(gn, "  method: finite_difference\n  epsilon: 0.01\n"), "born.model");
    Refuses(with(gn, fd + "  dvp: a.bp\n"), "not dvp");
    Refuses(with(gn, "  method: finite_difference\n  epsilon: 0.01\n"
                     "  model:\n    vq: a.bp\n"), "vq");
    Refuses(with(gn, "  dvp: a.bp\n  epsilon: 0.01\n"), "finite_difference");
    // A field for a parameter no medium of the run has would be dropped: a 1/Q
    // where nothing attenuates, another medium's modulus in the perturbed
    // model. (A 1/Q file of that model with attenuation off is warned about.)
    Refuses(with(gn, "  dvp: a.bp\n  dqinv_kappa: q.bp\n"), "born.dqinv_kappa");
    Refuses(with(gn, fd + "    c11: c.bp\n"), "born.model.c11");
    Refuses(with(acoustic, "  method: finite_difference\n  epsilon: 0.01\n"
                           "  model:\n    vp: a.bp\n    vs: b.bp\n"), "born.model.vs");
    const std::string attenuates = "  attenuation:\n    enabled: true\n    f0: 10.0\n"
                                   "    n_units: 3\n    qkappa: 60.0\n    qmu: 30.0\n";
    const std::string q = Replace(gn, "  rho: 2500.0\n", "  rho: 2500.0\n" + attenuates);
    Accepts(with(q, "  dqinv_kappa: q.bp\n  dqinv_mu: r.bp\n"));
    // A coupled run: the water alone attenuating has a qinv_kappa, no qinv_mu.
    const std::string water_q = Replace(
        gn, "  type: isotropic_elastic\n  format: constant\n"
            "  vp: 3000.0\n  vs: 1800.0\n  rho: 2500.0\n",
        "  type: coupled\n"
        "  fluid:\n    attribute: 1\n    type: isotropic_acoustic\n"
        "    format: constant\n    vp: 1500.0\n    rho: 1000.0\n"
        "    attenuation:\n      enabled: true\n      f0: 10.0\n"
        "      n_units: 3\n      qkappa: 60.0\n"
        "  solid:\n    attribute: 2\n    type: isotropic_elastic\n"
        "    format: constant\n    vp: 3000.0\n    vs: 1800.0\n    rho: 2500.0\n");
    Accepts(with(water_q, "  dqinv_kappa: q.bp\n"));
    Accepts(with(water_q, "  dvs: s.bp\n"));
    Refuses(with(water_q, "  dqinv_mu: r.bp\n"), "born.dqinv_mu");
    Refuses(with(gn, "  method: newton\n  dvp: a.bp\n"), "born.method");
    // simulation.mode: born is the coupled run's; gn_hvp takes every medium
    // BornSource linearises (MaterialTypeTable), each accepted in these tests.
    const std::string born = Replace(gn, "  mode: gn_hvp\n", "  mode: born\n");
    Refuses(with(born, "  dvp: a.bp\n"), "simulation.mode: born is implemented for"
            " material.type: coupled only (got 'isotropic_elastic')");
    // Not a gn_hvp or born run: the section means nothing.
    Refuses(with(ValidInversion(), "  dvp: a.bp\n"), "born");
}

/// The general-stiffness solid: six Voigt moduli and rho, 2D, lossless,
/// from constants or GLL fields; perturbed in its moduli in a Born run.
void TestAnisotropicElastic() {
    const std::string iso = "  type: isotropic_elastic\n  format: constant\n"
                            "  vp: 3000.0\n  vs: 1800.0\n  rho: 2500.0\n";
    const std::string aniso = "  type: anisotropic_elastic\n  format: constant\n"
                              "  c11: 2.25e10\n  c13: 7.5e9\n  c15: 0.0\n"
                              "  c33: 2.25e10\n  c35: 0.0\n  c55: 7.5e9\n"
                              "  rho: 2500.0\n";
    Accepts(With(iso, aniso));
    Refuses(With(iso, Replace(aniso, "  c55: 7.5e9\n", "")), "c55");
    // Every Cartesian format is taken; a grid needs its file.
    Accepts(With(iso, Replace(aniso, "  format: constant\n", "  format: grid\n"
                                     "  file: m.txt\n")));
    Refuses(With(iso, Replace(aniso, "  format: constant\n", "  format: grid\n")), "file");
    // Attenuating, it needs its Q.
    Refuses(With(iso, aniso + "  attenuation:\n    enabled: true\n"
                              "    f0: 1.0\n    n_units: 3\n"), "attenuation");
    Accepts(With(iso, aniso + "  attenuation:\n    enabled: true\n"
                              "    f0: 1.0\n    n_units: 3\n    qkappa: 60.0\n"
                              "    qmu: 30.0\n"));
    {
        std::string three = Replace(With(iso, aniso), "  dimension: 2\n", "  dimension: 3\n");
        three = Replace(three, "  origin: [0.0, 0.0]\n", "  origin: [0.0, 0.0, 0.0]\n");
        three = Replace(three, "  size: [1000.0, 500.0]\n", "  size: [1000.0, 500.0, 500.0]\n");
        three = Replace(three, "  elements: [20, 10]\n", "  elements: [20, 10, 10]\n");
        three = Replace(three, "    direction: [0.0, 1.0]\n", "    direction: [0.0, 0.0, 1.0]\n");
        three = Replace(three, "    location: [500.0, 250.0]\n", "    location: [500.0, 250.0, 250.0]\n");
        three = Replace(three, "    location: [400.0, 250.0]\n", "    location: [400.0, 250.0, 250.0]\n");
        // 3D wants the 21 moduli: the 2D six name c12 as the first missing.
        Refuses(three, "c12");
        std::string all21;
        for (int i = 1; i <= 6; i++) {
            for (int j = i; j <= 6; j++) {
                all21 += "  c" + std::to_string(10 * i + j) + ": "
                       + (i == j ? "2.0e10" : "1.0e9") + "\n";
            }
        }
        Accepts(Replace(three, "  c11: 2.25e10\n  c13: 7.5e9\n  c15: 0.0\n"
                               "  c33: 2.25e10\n  c35: 0.0\n  c55: 7.5e9\n", all21));
    }
    // A 3D modulus in a 2D config is not read, so it is refused.
    Refuses(With(iso, aniso + "  c12: 1.0e9\n"), "c12");

    // Parameterizations: thomsen in its own parameters; a Voigt modulus with
    // it is not read; azimuthal is 3D only; azimuth_reference is not for voigt.
    const std::string thomsen = "  type: anisotropic_elastic\n  format: constant\n"
                                "  parameterization: thomsen\n  vp0: 3000.0\n"
                                "  vs0: 1732.0\n  epsilon: 0.15\n  delta: 0.05\n"
                                "  tilt: 30.0\n  rho: 2500.0\n";
    Accepts(With(iso, thomsen));
    Refuses(With(iso, Replace(thomsen, "  tilt: 30.0\n", "")), "tilt");
    Refuses(With(iso, thomsen + "  c11: 1.0e10\n"), "c11");
    Refuses(With(iso, Replace(thomsen, "parameterization: thomsen",
                              "parameterization: azimuthal")), "3D only");
    Refuses(With(iso, aniso + "  parameterization: voigt\n  azimuth_reference: 10.0\n"),
            "azimuth_reference");
    Refuses(With(iso, Replace(thomsen, "parameterization: thomsen",
                              "parameterization: tti")), "parameterization");
    Accepts(Replace(Replace(ValidInversion(), "  mode: inversion\n", "  mode: gn_hvp\n"),
                    iso, thomsen) + "born:\n  depsilon: e.bp\n");
    const std::string files = "  type: anisotropic_elastic\n  format: adios2\n"
                              "  c11_file: c11.bp\n  c13_file: c13.bp\n"
                              "  c15_file: c15.bp\n  c33_file: c33.bp\n"
                              "  c35_file: c35.bp\n  c55_file: c55.bp\n"
                              "  rho_file: rho.bp\n";
    Accepts(With(iso, files));
    Refuses(With(iso, Replace(files, "  c15_file: c15.bp\n", "")), "c15_file");

    const std::string gn = Replace(Replace(ValidInversion(), "  mode: inversion\n",
                                           "  mode: gn_hvp\n"), iso, aniso);
    Accepts(gn + "born:\n  dc11: a.bp\n  drho: r.bp\n");
    Refuses(gn + "born:\n  dvp: a.bp\n", "own parameters");
    const std::string gn_iso = Replace(ValidInversion(), "  mode: inversion\n",
                                       "  mode: gn_hvp\n");
    Refuses(gn_iso + "born:\n  dc11: a.bp\n", "anisotropic");
}

int main(int argc, char* argv[]) {
    // Re-entered as the child of the `mode:` refusal cases: load the file
    // named and let the abort happen here, where it costs a subprocess rather
    // than the whole run.
    if (argc == 3 && std::string(argv[1]) == "--load-mixed") {
        // The abort is the thing being tested, so it is expected, and a run of
        // the suite must not leave three core dumps behind for it.
        const rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);
        std::vector<AttributeMaterialEntry> entries;
        LoadAttributeMixedFromYaml(argv[2], entries);
        return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--load-material") {
        const rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);
        YamlConfig c(argv[2]);
        if (!c.IsValid()) { std::printf("%s\n", c.GetValidationError().c_str()); return 2; }
        if (c.IsCoupledMaterial()) { c.GetCoupledMaterialConfig(); }
        else { LoadMaterialConfig(c); }
        return 0;
    }
    g_self = argv[0];
    { std::ofstream bundle(kBundlePath); bundle << "not read"; }

    TestTheBaselineValidates();
    TestAnUnknownRootKeyIsIgnored();
    TestTheFrequencySectionIsIgnoredSilently();
    TestABandsParametersAreTheMediums();
    TestTheInversionBlockIsKeyCheckedInAForwardRun();
    TestAReceiverLineCountIsPositive();
    TestReceiverNamesAreUnique();
    TestGMTResolutionIsAtLeastTwo();
    TestSimulation();
    TestMesh();
    TestMaterial();
    TestASolidHasABulkModulus();
    TestAttenuation();
    TestSourcesAndReceivers();
    TestDevice();
    TestCheckpoints();
    TestSensitivityBackend();
    TestPseudoHessian();
    TestVanRossum();
    TestCCPairNormalize();
    TestAllowPointsInside();
    TestEnergyFloorDefault();
    TestDirichletIsAFluidsCondition();
    TestBorn();
    TestAnisotropicElastic();
    TestGeographicGridFormat();
    TestGeographicGridCoupled();
    TestCrust1Coupled();
    TestACoupledRadialSideNeedsNoEllipticity();
    TestQinvFileSpellings();
    TestACoupledSideParsesLikeTheFlatBlock();
    TestACoupledAnisotropicSideReadsAllItsKeys();
    TestAttenuationIsSwitchedByEnabledAlone();
    TestGeographicGridMode();
    TestMixedBandQFollowsEnabled();
    TestAMaterialFileIsLookedAt();   // starts MPI, which no child may
    std::remove(kPath);
    std::remove(kBundlePath);
    std::filesystem::remove_all(kDir);
    std::printf("config_validation_test: ok\n");
    return 0;
}
