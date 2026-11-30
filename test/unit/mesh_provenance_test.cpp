// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_provenance_test — the record a mesh travels with.
//
// Two of the fields here are repeated in the solver's config and cannot be
// recovered from the mesh: which 1D model the bands were cut against, and
// whether the mesh was stretched onto the spheroid. Both are silent when they
// disagree -- a station placed on the sphere against a spheroidal mesh is out
// by up to 14 km and lands in the wrong layer -- so what this pins is that the
// record survives the round trip and that a file without one says so instead of
// reading as a set of defaults.

#include "geo/MeshProvenance.hpp"

#include <filesystem>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

const char* kPath = "mesh_provenance_test.plan";
// CarryMeshProvenance takes the mesh path and derives the plan path.
// kPath is that derivation applied to this stem.

void WriteToFile(const std::string& body) {
    std::ofstream out(kPath);
    out << body;
}

std::string Written(const MeshProvenance& p) {
    std::ostringstream out;
    WriteMeshProvenance(out, p);
    return out.str();
}

MeshProvenance RoundTrip(const MeshProvenance& p, const std::string& before) {
    WriteToFile(before + Written(p));
    return ReadMeshProvenance(kPath);
}

/// Everything written comes back, including the values that are not defaults.
void TestTheRecordSurvivesTheRoundTrip() {
    MeshProvenance p;
    p.recorded = true;
    p.model = "prem";
    p.ellipticity = false;
    p.order = 4;
    p.geometry_order = 2;
    p.domain = "ball";
    p.topography = "/data/ETOPO1_Bed_g_gmt4.grd";
    p.crust1 = "/data/crust1";
    // A chunk that stops above the core: its attribute 1 is the mantle, not
    // the inner core, which is the whole reason this is written down rather
    // than guessed.
    p.layer_of_attribute = {"lower_mantle", "lower_mantle_771",
                            "transition_670_600", "transition_600_400",
                            "transition_400_220", "lvz_220_80",
                            "lid_80_moho", "lower_crust", "upper_crust"};

    const MeshProvenance back = RoundTrip(p, "");
    REQUIRE(back.recorded);
    REQUIRE(back.model == p.model);
    REQUIRE(back.ellipticity == p.ellipticity);
    REQUIRE(back.order == p.order);
    REQUIRE(back.geometry_order == p.geometry_order);
    REQUIRE(back.domain == p.domain);
    REQUIRE(back.topography == p.topography);
    REQUIRE(back.crust1 == p.crust1);
    REQUIRE(back.layer_of_attribute == p.layer_of_attribute);
}

/// And it survives being appended to a plan, which is where it actually lives.
void TestItReadsPastThePlanItIsAppendedTo() {
    MeshProvenance p;
    p.recorded = true;
    p.model = "prem";
    p.ellipticity = true;
    p.domain = "chunk";

    // A plan carries lines that start the same way and mean something else.
    const std::string plan =
        "# semsws mesh plan\n"
        "source 1D model\n"
        "order 4\n"
        "max_freq 0.004000\n"
        "doublings 1\n"
        "  5271666.7 64 32 lower_mantle\n"
        "profile 2\n"
        "  6363500.0 3200.0 160000.0 156183.8 64\n"
        "  6351300.0 3900.0 195000.0 155884.4 64\n";

    const MeshProvenance back = RoundTrip(p, plan);
    REQUIRE(back.recorded);
    REQUIRE(back.model == "prem");
    REQUIRE(back.ellipticity);
    REQUIRE(back.domain == "chunk");
    // `order 4` in the plan above is the plan's own key, not this record's.
    // The record left its order at the default, which is what must come back.
    REQUIRE(back.order == MeshProvenance().order);
}

/// An empty path is written explicitly, or it would read back as a missing key.
void TestNothingIsWrittenAsSomething() {
    MeshProvenance p;
    p.recorded = true;
    p.model = "prem";
    p.topography.clear();
    p.crust1.clear();

    const MeshProvenance back = RoundTrip(p, "");
    REQUIRE(back.recorded);
    REQUIRE(back.topography.empty());
    REQUIRE(back.crust1.empty());
}

/**
 * A plan with no record reports that, rather than reporting the defaults.
 *
 * This is the distinction the whole file turns on. `ellipticity` defaults to
 * true, so a reader that could not tell "no record" from "record says true"
 * would wave through every mesh built before the record existed and would wave
 * through exactly the mismatch that misplaces stations by kilometres.
 */
void TestAPlanWithoutARecordSaysSo() {
    WriteToFile("# semsws-GR mesh plan\nsource 1D model\norder 4\n");
    const MeshProvenance back = ReadMeshProvenance(kPath);
    REQUIRE(!back.recorded);
    REQUIRE(back.layer_of_attribute.empty());
}

void TestAMissingFileThrows() {
    bool threw = false;
    try {
        ReadMeshProvenance("no_such_file_here.plan");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    REQUIRE(threw);
}

/**
 * The record follows a mesh through the tools that derive one from another.
 *
 * The standard route to a large run is sphere_mesh, then partition_mesh, then the
 * solver, and none of those middle tools wrote any of this down -- so a check
 * at the far end would have had to be waived for the one workflow it matters
 * most in. What does not follow is the resolution half of the plan: refining
 * changes the counts that half is a statement about.
 */
void TestTheRecordFollowsADerivedMesh() {
    MeshProvenance p;
    p.recorded = true;
    p.model = "prem";
    p.ellipticity = false;
    p.geometry_order = 2;
    p.domain = "ball";

    // A plan as sphere_mesh wrote it before the header lost "-GR": the
    // header is not read, so an old plan carries like a new one.
    WriteToFile(
        "# semsws-GR mesh plan\n"
        "source 1D model\n"
        "shell_elements 43520\n"
        "profile 1\n"
        "  6363500.0 3200.0 160000.0 156183.8 64\n" + Written(p));

    const char* derived = "mesh_provenance_test_derived.mesh";
    REQUIRE(CarryMeshProvenance("mesh_provenance_test", derived,
                                "Partitioned into 64 parts by metis"));

    const MeshProvenance back = ReadMeshProvenance(PlanPathForMesh(derived));
    REQUIRE(back.recorded);
    REQUIRE(back.model == "prem");
    REQUIRE(!back.ellipticity);
    REQUIRE(back.domain == "ball");
    REQUIRE(back.geometry_order == 2);

    // The counts did not come along, because they are not this mesh's.
    std::ifstream in(PlanPathForMesh(derived));
    const std::string body((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    REQUIRE(body.find("shell_elements") == std::string::npos);
    REQUIRE(body.find("profile") == std::string::npos);
    // Under today's header.
    REQUIRE(body.rfind("# semsws mesh plan\n", 0) == 0);
    // But what happened did.
    REQUIRE(body.find("Partitioned into 64 parts by metis") !=
            std::string::npos);

    std::remove(PlanPathForMesh(derived).c_str());
}

/// A mesh from somewhere else has no record, and saying so is not an error.
void TestCarryingFromAMeshWithoutARecord() {
    WriteToFile("# semsws-GR mesh plan\nsource 1D model\n");
    REQUIRE(!CarryMeshProvenance("mesh_provenance_test",
                                 "mesh_provenance_test_none.mesh", "Refined"));
    // Nothing was written, so nothing claims a record the source did not have.
    std::ifstream in(PlanPathForMesh("mesh_provenance_test_none.mesh"));
    REQUIRE(!in.good());

    // And a mesh with no plan beside it at all.
    REQUIRE(!CarryMeshProvenance("no_such_mesh_at_all.mesh",
                                 "mesh_provenance_test_none.mesh", "Refined"));
}

/**
 * A plan left beside the target by an earlier mesh goes when the new one has
 * none to carry. The solver reads whatever plan sits beside the mesh it is
 * given, so one that outlives its mesh describes a mesh that is not there any
 * more, and the run is checked against it.
 */
void TestAStalePlanBesideTheTargetIsRemoved() {
    const std::string target = "mesh_provenance_test_stale.mesh";
    const std::string stale = PlanPathForMesh(target);
    MeshProvenance old;
    old.recorded = true;
    old.model = "prem";
    auto plant = [&] {
        std::ofstream out(stale);
        WriteMeshProvenance(out, old);
    };
    auto gone = [&] { return !std::ifstream(stale).good(); };

    // From a mesh with no plan at all.
    plant();
    REQUIRE(!CarryMeshProvenance("no_such_mesh_at_all.mesh", target, "Refined"));
    REQUIRE(gone());

    // From a mesh whose plan has no record in it.
    plant();
    WriteToFile("# semsws-GR mesh plan\nsource 1D model\n");
    REQUIRE(!CarryMeshProvenance("mesh_provenance_test", target, "Refined"));
    REQUIRE(gone());

    // Written in place, the mesh's own plan stays: it is not stale, only
    // without a record.
    REQUIRE(!CarryMeshProvenance("mesh_provenance_test", "mesh_provenance_test",
                                 "Refined"));
    REQUIRE(std::ifstream(kPath).good());
}

/**
 * A disagreement is named, in both directions, one line per field.
 *
 * "They disagree" is not a diagnosis. What a user needs is which of the two to
 * change, so each line says what the mesh has and what the run asked for.
 */
void TestADisagreementSaysWhichAndBothWays() {
    MeshProvenance built;
    built.recorded = true;
    built.model = "prem";
    built.ellipticity = false;
    built.order = 4;

    MeshProvenance wanted = built;
    wanted.recorded = false;  // ignored by the comparison

    REQUIRE(MeshProvenanceMismatch(built, wanted).empty());

    wanted.ellipticity = true;
    const std::vector<std::string> one = MeshProvenanceMismatch(built, wanted);
    REQUIRE(one.size() == 1);
    std::printf("  %s\n", one[0].c_str());
    REQUIRE(one[0].find("mesh.ellipticity") != std::string::npos);
    REQUIRE(one[0].find("built with false") != std::string::npos);
    REQUIRE(one[0].find("asks for true") != std::string::npos);

    // Several at once are all reported, not just the first.
    wanted.model = "prem_one_crust";
    wanted.order = 6;
    wanted.crust1 = "/data/crust1";
    const std::vector<std::string> all = MeshProvenanceMismatch(built, wanted);
    REQUIRE(all.size() == 3);

    // The order is the one that is reported and not refused: it is not among
    // the mismatches, and it has a line of its own.
    REQUIRE(MeshOrderMismatch(built, built).empty());
    const std::string order_line = MeshOrderMismatch(built, wanted);
    REQUIRE(order_line.find("simulation.order") != std::string::npos);
    REQUIRE(order_line.find("built with 4") != std::string::npos);
    REQUIRE(order_line.find("asks for 6") != std::string::npos);
    for (const std::string& line : all) {
        REQUIRE(line.find("simulation.order") == std::string::npos);
    }
    for (const std::string& line : all) { std::printf("  %s\n", line.c_str()); }

    // Every line names the key the reader will look for. The model and the
    // spheroid moved to `mesh.` when the `geographic:` section went away, and
    // an abort that names the old key sends the reader to edit something the
    // parser does not read -- an unknown root key is only a warning, so the
    // edit changes nothing and the same abort comes back.
    for (const std::string& line : all) {
        REQUIRE(line.find("geographic.") == std::string::npos);
    }
    bool said_model = false;
    for (const std::string& line : all) {
        if (line.find("mesh.model") != std::string::npos) { said_model = true; }
    }
    REQUIRE(said_model);

    // An empty path reads as a word rather than as nothing at all.
    bool said_none = false;
    for (const std::string& line : all) {
        if (line.find("crust1") != std::string::npos &&
            line.find("none") != std::string::npos) { said_none = true; }
    }
    REQUIRE(said_none);
}

/**
 * The fields with no counterpart in a run's config are not compared.
 *
 * `domain` and `topography` are recorded for a reader; nothing in a solver
 * config states either, so comparing them would fail every run.
 */
void TestWhatTheRunCannotStateIsNotCompared() {
    MeshProvenance built;
    built.recorded = true;
    built.model = "prem";
    built.domain = "ball";
    built.topography = "/data/ETOPO1.grd";
    built.geometry_order = 3;

    MeshProvenance wanted;
    wanted.model = "prem";
    wanted.ellipticity = built.ellipticity;
    wanted.order = built.order;
    // domain, topography and geometry_order left at their defaults, which is
    // what a config-derived one would carry.

    REQUIRE(MeshProvenanceMismatch(built, wanted).empty());
}

/// The plan sits beside the mesh under a name derived from it, so a mesh and
/// its record cannot be separated by a rename of one of them alone.
/// The sponge's geometry and the mesh's domain describe the same shape or
/// they do not, and this compares them.
///
/// `boundary.absorbing.geometry` defaults to cartesian. A chunk's lateral
/// faces are planes through the origin and its inner boundary is a sphere, so
/// a bounding box describes none of them; the taper that comes out is smooth,
/// bounded and plausible, and absorbs where the boundary is not. Omitting one
/// line of YAML on a spherical run was enough.
void TestASpongeAndAMeshDescribeTheSameShapeOrTheyDoNot() {
    REQUIRE(SpongeGeometryMatchesDomain("chunk", true));
    REQUIRE(SpongeGeometryMatchesDomain("ball", true));
    REQUIRE(!SpongeGeometryMatchesDomain("chunk", false));
    REQUIRE(!SpongeGeometryMatchesDomain("ball", false));

    // Anything that is not a round domain wants the box taper.
    REQUIRE(SpongeGeometryMatchesDomain("box", false));
    REQUIRE(!SpongeGeometryMatchesDomain("box", true));

    // An unrecorded plan carries no domain. The caller skips the comparison
    // when the record is absent; if it ever asks anyway, an empty domain is
    // not round.
    REQUIRE(SpongeGeometryMatchesDomain("", false));
    REQUIRE(!SpongeGeometryMatchesDomain("", true));
}

void TestThePlanIsNamedAfterTheMesh() {
    REQUIRE(PlanPathForMesh("earth.mesh") == "earth.mesh.plan");
    REQUIRE(PlanPathForMesh("/a/b/c.mesh") == "/a/b/c.mesh.plan");
}

/// A directory is the directory it names, not the string it was written as.
///
/// The comparison was `built.crust1 != wanted.crust1` on the raw strings, so
/// `data/crust1.0` and the same directory written absolutely were judged
/// different meshes and the run refused. Strictness is right here; literalism
/// is not.
void TestOneDirectoryWrittenTwoWaysIsOneDirectory() {
    const std::string rel = "provenance_dir_probe";
    std::filesystem::create_directory(rel);
    const std::string abs = std::filesystem::absolute(rel).string();

    REQUIRE(SameDirectory(rel, abs));
    REQUIRE(SameDirectory(rel, "./" + rel));
    REQUIRE(SameDirectory(abs, abs + "/"));
    REQUIRE(SameDirectory(rel, rel));

    // Still strict about the thing it is there to catch.
    REQUIRE(!SameDirectory(rel, "some_other_crust"));
    REQUIRE(!SameDirectory(rel, ""));
    REQUIRE(!SameDirectory("", rel));
    REQUIRE(SameDirectory("", ""));

    // And a run that names this directory two ways is not a mismatch.
    MeshProvenance built, wanted;
    built.recorded = wanted.recorded = true;
    built.crust1 = rel;
    wanted.crust1 = abs;
    REQUIRE(MeshProvenanceMismatch(built, wanted).empty());

    std::filesystem::remove(rel);
}

}  // namespace

int main() {
    TestTheRecordSurvivesTheRoundTrip();
    TestItReadsPastThePlanItIsAppendedTo();
    TestNothingIsWrittenAsSomething();
    TestAPlanWithoutARecordSaysSo();
    TestAMissingFileThrows();
    TestTheRecordFollowsADerivedMesh();
    TestCarryingFromAMeshWithoutARecord();
    TestAStalePlanBesideTheTargetIsRemoved();
    TestADisagreementSaysWhichAndBothWays();
    TestWhatTheRunCannotStateIsNotCompared();
    TestASpongeAndAMeshDescribeTheSameShapeOrTheyDoNot();
    TestThePlanIsNamedAfterTheMesh();
    TestOneDirectoryWrittenTwoWaysIsOneDirectory();
    std::remove(kPath);
    return 0;
}
