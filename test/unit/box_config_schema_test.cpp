// SPDX-License-Identifier: GPL-3.0-or-later
// box_config_schema_test — mesh.box means one thing to the solver and to
// box_mesh.
//
// The two read it apart, because the mesher meets the solver at a mesh file and
// shares no library with it: the solver's schema has a row for every key
// (src/config/ConfigSchema.cpp), the mesher reads them one by one
// (mesher/box/src/BoxConfig.cpp). This is what keeps them together: the same
// keys in every mapping, and on each of the descriptions below the same
// verdict, both naming the key. A key added on one side fails the first test; a
// check added on one side fails the second, given a case for it here.

#include "config/ConfigSchema.hpp"
#include "config/YamlConfig.hpp"
#include "mesher/box/BoxConfig.hpp"
#include "mesher/common/BoxRules.hpp"

#include "Require.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace SEM;

namespace {

const char* kPath = "box_config_schema_test.yaml";

std::vector<std::string> Sorted(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    return v;
}

std::vector<std::string> NamesOf(const std::vector<Schema::Key>& keys) {
    std::vector<std::string> names;
    for (const Schema::Key& k : keys) { names.push_back(k.Name()); }
    return Sorted(names);
}

const std::vector<Schema::Key>& Below(const std::vector<Schema::Key>& keys,
                                      const std::string& name) {
    const Schema::Key* key = Schema::Find(keys, name);
    REQUIRE(key != nullptr);
    return key->Keys();
}

void TestTheKeysAreTheSame() {
    const auto& box = Below(Below(ConfigSchema(), "mesh"), "box");
    REQUIRE(NamesOf(box) == Sorted(mesher::box::BoxKeys()));
    const auto& bands = Below(box, "bands");
    REQUIRE(NamesOf(bands) == Sorted(mesher::box::BandKeys()));
    REQUIRE(NamesOf(Below(bands, "dry")) == Sorted(mesher::box::DryKeys()));
    REQUIRE(NamesOf(Below(box, "surfaces")) == Sorted(mesher::box::SurfaceKeys()));
}

/// A config that has mesh.box @a box, in @a dim dimensions.
std::string Run(int dim, const std::string& box) {
    return "simulation: {dimension: " + std::to_string(dim) + ", order: 4}\n"
           "mesh: {type: box, file: box.mesh, max_freq: 10, ppw: 5, box: " + box + "}\n";
}

/// Both refuse @a yaml naming @a key, or with no key both accept it.
void Both(const std::string& yaml, const std::string& key) {
    { std::ofstream(kPath) << yaml; }
    const YamlConfig config(kPath, YamlConfig::Scope::Mesh);
    const std::string solver = config.IsValid() ? "" : config.GetValidationError();
    mesher::box::BoxConfig read;
    const std::string mesher = mesher::box::ReadBoxConfig(YAML::Load(yaml), read);
    for (const std::string& why : {solver, mesher}) {
        const bool as_expected = key.empty() ? why.empty() : why.find(key) != std::string::npos;
        if (!as_expected) {
            const std::string msg = yaml + "\nexpected \"" + key + "\"\nsolver: \"" + solver
                                  + "\"\nmesher: \"" + mesher + "\"";
            ::sem_test::Fail(__FILE__, __LINE__, msg.c_str());
        }
    }
}

const std::string kBand = "{name: rock, thickness: 100, elements: 4}";

std::string Box(const std::string& rest) {
    return "{size: [40], elements: [8], " + rest + "}";
}

void TestTheVerdictsAreTheSame() {
    // Accepted.
    for (const std::string& yaml : {
             Run(2, Box("bands: [" + kBand + "]")),
             Run(2, Box("origin: [-1, -2.5], geometry_order: 1, topography_nodes: 3.5, bands: ["
                        + kBand + "]")),
             Run(3, "{size: [40, 20], elements: [8, 6], bands: [" + kBand + "]}"),
             Run(2, Box("ppw: 4, bands: [" + kBand + "]")),
             Run(2, Box("bands: [{thickness: 1, elements: 4, double_below: true}, " + kBand + "]")),
             Run(2, Box("bands: [" + kBand + "], surfaces: [{at: top, file: f}]")),
             Run(2, Box("surfaces: [{name: s, at: rock, file: f, taper_depth: 1, taper_above: 2}],"
                        " bands: [" + kBand + "]")),
             Run(2, Box("bands: [{name: sea, thickness: 9, elements: 1, attribute: 2, fluid: true,"
                        " dry: {attribute: 1, min_thickness: 2}}, " + kBand + "],"
                        " surfaces: [{at: sea, file: f}]"))}) {
        Both(yaml, "");
    }

    // Refused, and for what.
    struct Case { std::string yaml, key; };
    const std::string bands = "bands: [" + kBand + "]";
    auto band = [](const std::string& b) { return Run(2, Box("bands: [" + b + "]")); };
    auto dry = [](const std::string& d, const std::string& more = "", const std::string& sea =
                      "name: sea, thickness: 9, elements: 1, attribute: 2, fluid: true") {
        return Run(2, Box("bands: [{" + sea + ", dry: " + d + more + "}, " + kBand
                          + "], surfaces: [{at: sea, file: f}]"));
    };
    const std::vector<Case> cases = {
        {Run(4, Box(bands)), "dimension"},
        {"simulation: {order: 4}\nmesh: {type: box, file: f, max_freq: 1, ppw: 1, box: "
             + Box(bands) + "}\n", "simulation.dimension"},
        {"simulation: {dimension: 2, order: 4}\nmesh: {type: box, max_freq: 1, ppw: 1, box: "
             + Box(bands) + "}\n", "mesh.file"},
        {"simulation: {dimension: 2, order: 4}\nmesh: {type: box, file: f, max_freq: 1,"
         " ppw: 1}\n", "mesh.box"},
        {Run(2, "7"), "mesh.box"},
        {Run(2, Box("dimension: 2, " + bands)), "dimension"},
        {Run(2, Box("bandz: 1, " + bands)), "bandz"},
        {Run(2, "{elements: [8], " + bands + "}"), "mesh.box.size"},
        {Run(2, "{size: [40], " + bands + "}"), "mesh.box.elements"},
        {Run(3, Box(bands)), "mesh.box.size"},
        {Run(2, "{size: [40], elements: [8, 8], " + bands + "}"), "mesh.box.elements"},
        {Run(2, "{size: 40, elements: [8], " + bands + "}"), "mesh.box.size"},
        {Run(2, "{size: [-1], elements: [8], " + bands + "}"), "mesh.box.size"},
        {Run(2, "{size: [40], elements: [0], " + bands + "}"), "mesh.box.elements"},
        {Run(2, "{size: [40], elements: [2.5], " + bands + "}"), "mesh.box.elements"},
        {Run(2, Box("origin: [0], " + bands)), "mesh.box.origin"},
        {Run(2, Box("origin: [a, b], " + bands)), "mesh.box.origin"},
        {Run(2, Box("geometry_order: 0, " + bands)), "mesh.box.geometry_order"},
        {Run(2, Box("geometry_order: two, " + bands)), "mesh.box.geometry_order"},
        {Run(2, Box("topography_nodes: 0, " + bands)), "mesh.box.topography_nodes"},
        {Run(2, Box("topography_nodes: 3, ppw: 3, " + bands)), "both"},
        {Run(2, Box("bands: []")), "mesh.box.bands"},
        {Run(2, Box("origin: [0, 0]")), "mesh.box.bands"},
        {Run(2, Box("bands: 3")), "mesh.box.bands"},
        {Run(2, Box("bands: [3]")), "mesh.box.bands[0]"},
        {band("{elements: 4}"), "mesh.box.bands[0].thickness"},
        {band("{thickness: 4}"), "mesh.box.bands[0].elements"},
        {band(kBand + ", {thickness: 0, elements: 1}"), "mesh.box.bands[1].thickness"},
        {band("{thickness: thick, elements: 1}"), "mesh.box.bands[0].thickness"},
        {band("{thickness: 1, elements: 0}"), "mesh.box.bands[0].elements"},
        {band("{thickness: 1, elements: 1, attribute: 0}"), "mesh.box.bands[0].attribute"},
        {band("{thickness: 1, elements: 1, fluid: wet}"), "mesh.box.bands[0].fluid"},
        {band("{thickness: 1, elements: 1, double_below: 1}"), "mesh.box.bands[0].double_below"},
        {band("{thickness: 1, elements: 1, name: [a]}"), "mesh.box.bands[0].name"},
        {band("{thickness: 1, elements: 1, thikness: 1}"), "thikness"},
        // Several keys at once.
        {band("{thickness: 1, elements: 1, double_below: true}, " + kBand), "element rows"},
        {Run(2, "{size: [40], elements: [6], bands: [{thickness: 1, elements: 4,"
             " double_below: true}, " + kBand + "]}"), "multiple of 4"},
        {Run(3, "{size: [40, 40], elements: [8, 3], bands: [{thickness: 1, elements: 4,"
             " double_below: true}, " + kBand + "]}"), "multiple of 2"},
        {band(kBand + ", {thickness: 1, elements: 1, fluid: true}"), "both a fluid and a solid"},
        // Surfaces.
        {Run(2, Box(bands + ", surfaces: 1")), "mesh.box.surfaces"},
        {Run(2, Box(bands + ", surfaces: [{file: f}]")), "mesh.box.surfaces[0].at"},
        {Run(2, Box(bands + ", surfaces: [{at: top}]")), "mesh.box.surfaces[0].file"},
        {Run(2, Box(bands + ", surfaces: [{at: sand, file: f}]")), "names neither `top` nor"},
        {Run(2, Box(bands + ", surfaces: [{at: top, file: f, taper: 1}]")), "taper"},
        {Run(2, Box(bands + ", surfaces: [{at: top, file: f, taper_depth: x}]")),
            "mesh.box.surfaces[0].taper_depth"},
        // A band that runs dry.
        {dry("{min_thickness: 2}"), "mesh.box.bands[0].dry.attribute"},
        {dry("{attribute: 1}"), "mesh.box.bands[0].dry.min_thickness"},
        {dry("{attribute: 1, min_thickness: 9}"), "min_thickness"},
        {dry("{attribute: 1, min_thickness: 2, thickness: 1}"), "thickness"},
        {dry("3"), "mesh.box.bands[0].dry"},
        {dry("{attribute: 5, min_thickness: 2}"), "not the attribute of any solid band"},
        {dry("{attribute: 1, min_thickness: 2}", "", "name: sea, thickness: 9, elements: 1"),
            "only if it is a fluid"},
        {dry("{attribute: 1, min_thickness: 2}", "",
             "name: sea, thickness: 9, elements: 4, attribute: 2, fluid: true,"
             " double_below: true"), "carries a doubling"},
        {Run(2, Box("bands: [{name: sea, thickness: 9, elements: 1, attribute: 2, fluid: true,"
             " dry: {attribute: 1, min_thickness: 2}}, " + kBand + "]")), "`surfaces`"},
        {Run(3, "{size: [40, 40], elements: [8, 8], bands: [{name: sea, thickness: 9,"
             " elements: 1, attribute: 2, fluid: true, dry: {attribute: 1, min_thickness: 2}}, "
             + kBand + "], surfaces: [{at: sea, file: f}]}"), "2D only"},
    };
    for (const Case& c : cases) { Both(c.yaml, c.key); }
    std::printf("%d descriptions refused by both\n", static_cast<int>(cases.size()));
}

/// The older file, a top-level `box:` with its own dimension: read as ever,
/// with a warning that names the new place, and the same box.
void TestTheOldPlace() {
    const std::string geometry =
        "origin: [0, -100], size: [40], elements: [8], geometry_order: 3, bands: [" + kBand
        + "], surfaces: [{at: top, file: f, taper_depth: 3}]";
    mesher::box::BoxConfig was, is;
    REQUIRE(ReadBoxConfig(YAML::Load("box: {dimension: 2, ppw: 4, " + geometry + "}"), was)
            .empty());
    REQUIRE(ReadBoxConfig(YAML::Load(Run(2, "{topography_nodes: 4, " + geometry + "}")), is)
            .empty());
    REQUIRE(was.warnings.size() == 1 && is.warnings.empty());
    REQUIRE(was.warnings[0].find("mesh.box") != std::string::npos);
    REQUIRE(was.mesh_file.empty() && is.mesh_file == "box.mesh");
    REQUIRE(was.spec.dim == is.spec.dim && was.spec.origin == is.spec.origin);
    REQUIRE(was.spec.sx == is.spec.sx && was.spec.nx == is.spec.nx);
    REQUIRE(was.spec.geometry_order == is.spec.geometry_order);
    REQUIRE(was.topography_nodes == 4.0 && is.topography_nodes == 4.0);
    REQUIRE(was.spec.bands.size() == 1 && was.spec.bands[0].thickness
            == is.spec.bands[0].thickness);
    REQUIRE(was.surfaces.size() == 1 && was.surfaces[0].level == is.surfaces[0].level);

    // What it never looked at it goes on ignoring, and says so.
    REQUIRE(ReadBoxConfig(YAML::Load("box: {colour: red, bands: [" + kBand + "]}"), was).empty());
    REQUIRE(was.warnings.size() == 2 && was.warnings[1].find("colour") != std::string::npos);

    // One description, in one place, for this program.
    for (const std::string& yaml :
         {"box: {bands: [" + kBand + "]}\n" + Run(2, Box("bands: [" + kBand + "]")),
          std::string("simulation: {dimension: 2}\nmesh: {type: external, file: f}\n"),
          std::string("mesh: {file: f}\n"), std::string("other: 1\n"), std::string("[1]\n")}) {
        REQUIRE(!ReadBoxConfig(YAML::Load(yaml), was).empty());
    }
}

}  // namespace

int main() {
    TestTheKeysAreTheSame();
    TestTheVerdictsAreTheSame();
    TestTheOldPlace();
    std::remove(kPath);
    std::printf("box_config_schema_test: ok\n");
    return 0;
}
