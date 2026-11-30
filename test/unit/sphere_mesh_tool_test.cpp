// SPDX-License-Identifier: GPL-3.0-or-later
// sphere_mesh_tool_test — runs the mesher and checks what it says about itself.
//
// The checks here are the tool's invariants: the plan describes the mesh that
// gets built, nothing is inverted, interfaces sit on element faces, and bad
// input is refused. They are cheap because most of them need only
// `-planonly`, which allocates no mesh.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>

#include "geo/DataPath.hpp"

#include "GmtGridFixture.hpp"
#include "Require.hpp"
namespace {

std::string g_tool;
std::string g_dir;

struct Result {
    std::string out;   ///< stdout and stderr together, as a user sees them
    int status = 0;
};

/// Run the tool. Output is captured whole; these runs produce a few kB.
Result Run(const std::string& args) {
    const std::string command =
        g_tool + " " + args + " -o " + g_dir + "/m.mesh 2>&1";
    Result result;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    std::array<char, 4096> buffer;
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {
        result.out += buffer.data();
    }
    const int closed = pclose(pipe);
    result.status = WIFEXITED(closed) ? WEXITSTATUS(closed) : -1;
    return result;
}

/// The number following @a label, or -1 when the label is absent.
double After(const std::string& text, const std::string& label) {
    const std::size_t at = text.find(label);
    if (at == std::string::npos) { return -1.0; }
    return std::strtod(text.c_str() + at + label.size(), nullptr);
}

bool Has(const Result& r, const std::string& what) {
    return r.out.find(what) != std::string::npos;
}

/// Set when a case gave up for want of data, so that the run reports itself as
/// skipped rather than as passed. Two of the cases below are the only coverage
/// of `-crust1` and `-moho` there is.
bool g_skipped = false;

/// CRUST1.0, found the way the tool itself finds it.
///
/// Through `Geo::FindBundledData`, so the `SEMSWS_DATA` environment variable
/// and the install prefix count here too.
std::string FindCrust1() {
    try {
        return SEM::Geo::BundledCrust1();
    } catch (const std::exception&) {
        return std::string();
    }
}

/// The `offset[m]` column of the Moho's row in the interface table, which is
/// zero for a sphere and the relief itself for a fitted surface.
double MohoOffset(const std::string& text) {
    const std::size_t row = text.find("lid_80_moho               6291.00");
    if (row == std::string::npos) { return -1.0; }
    // asked, faces, offset -- take the third number after the name.
    const char* p = text.c_str() + row + std::strlen("lid_80_moho");
    char* end = nullptr;
    std::strtod(p, &end); p = end;   // asked
    std::strtod(p, &end); p = end;   // faces
    return std::strtod(p, &end);     // offset
}

/// Run without the implicit `-o`, which a config supplies for itself.
Result RunRaw(const std::string& args) {
    const std::string command = g_tool + " " + args + " 2>&1";
    Result result;
    FILE* pipe = popen(command.c_str(), "r");
    REQUIRE(pipe != nullptr);
    std::array<char, 4096> buffer;
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {
        result.out += buffer.data();
    }
    const int closed = pclose(pipe);
    result.status = WIFEXITED(closed) ? WEXITSTATUS(closed) : -1;
    return result;
}

/// A run config whose mesh section is the one this tool builds from.
std::string WriteConfig(const std::string& name, const std::string& mesh_type,
                        const std::string& cubed_sphere) {
    const std::string path = g_dir + "/" + name;
    FILE* f = std::fopen(path.c_str(), "w");
    REQUIRE(f != nullptr);
    std::fprintf(f,
        "simulation:\n"
        "  dimension: 3\n"
        "  order: 4\n"
        "  dt: 0.02\n"
        "  steps: 10\n"
        "  directory: ./out\n"
        "mesh:\n"
        "  type: %s\n"
        "  model: prem\n"
        "  ellipticity: false\n"
        "  file: %s/from_config.mesh\n"
        "  max_freq: 0.02\n"
        "  ppw: 5.0\n"
        "%s"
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
        "     wavelet: {type: ricker, frequency: 0.02, delay: 60.0,\n"
        "               amplitude: 1.0}}\n"
        "receivers:\n"
        "  type: [DISP]\n"
        "  output: {formats: [ascii], filename: seismograms}\n"
        "  list:\n"
        "  - {name: R1, location: [0.0, 100000.0, 6300000.0]}\n"
        "device:\n"
        "  type: cpu\n",
        mesh_type.c_str(), g_dir.c_str(), cubed_sphere.c_str());
    std::fclose(f);
    return path;
}

/**
 * @brief The plan describes the mesh that gets built.
 *
 * The plan's element count was derived separately from both builders and
 * disagreed with both -- 162996 against 89012 on one chunk, 288 short on one
 * ball. It is the number `memory to build` comes from, which is the whole
 * reason the plan stage exists, so a plan that is 83 per cent out is worse than
 * no plan at all.
 */
void TestThePlanMatchesTheMesh() {
    const char* cases[] = {
        "-x chunk -nalong 4 -f 0.005 -no-e",
        "-x chunk -walong 30 -wacross 10 -nalong 8 -d 500 -no-e -f 0.005",
        "-x chunk -walong 60 -wacross 60 -d 2890 -nalong 8 -no-e -f 0.005",
        "-x ball -nalong 4 -f 0.005 -no-e",
    };
    for (const char* args : cases) {
        const Result r = Run(args);
        REQUIRE(r.status == 0);
        const double planned = After(r.out, "shell elements  ");
        const double built = After(r.out, "\n  elements            ");
        std::printf("  %-58s plan %.0f, mesh %.0f\n", args, planned, built);
        REQUIRE(planned > 0.0);
        REQUIRE(planned == built);
    }
}

/**
 * @brief Nothing inverted, ever, and the tool says so honestly.
 *
 * A 90 degree chunk 2890 km deep is included.
 */
void TestNothingIsInverted() {
    const char* cases[] = {
        // The exact configuration that folded 5056 elements. At a coarser
        // frequency no doubling is placed at all and nothing can invert, so
        // the default -f is load-bearing here.
        "-x chunk -walong 90 -wacross 90 -d 2890 -nalong 16 -no-e",
        "-x chunk -walong 60 -wacross 60 -d 2890 -nalong 16 -no-e",
        "-x chunk -walong 40 -wacross 40 -d 2890 -nalong 16 -no-e",
        "-x ball -nalong 4 -f 0.005",
    };
    for (const char* args : cases) {
        const Result r = Run(args);
        REQUIRE(r.status == 0);
        REQUIRE(After(r.out, "inverted elements   ") == 0.0);
        REQUIRE(After(r.out, "min |J|             ") > 0.0);
        std::printf("  %-58s 0 inverted\n", args);
    }
}

/**
 * @brief Interfaces sit exactly on element faces, and none goes missing.
 *
 * Without ellipticity and without topography there is nothing that could move
 * them, so anything but zero is a lost band or a mis-cut layering -- which is
 * how both of the bugs that produced inverted elements first showed.
 */
void TestInterfacesAreExact() {
    const Result r = Run("-x ball -nalong 4 -f 0.005 -no-e");
    REQUIRE(r.status == 0);
    REQUIRE(Has(r, "Internal interfaces"));
    REQUIRE(!Has(r, "MISSING"));

    // Every row of the table carries an offset and a spread; both must read
    // zero. The columns are the last two numbers on each row.
    const std::size_t start = r.out.find("Internal interfaces");
    const std::size_t end = r.out.find("\nMesh", start);
    REQUIRE(end != std::string::npos);
    const double kRounding = SemTestTol(0.0) * 6371.0e3;
    int rows = 0;
    std::size_t at = r.out.find('\n', r.out.find("spread[km]", start));
    while (at != std::string::npos && at < end) {
        const std::size_t line_end = r.out.find('\n', at + 1);
        if (line_end == std::string::npos || line_end > end) { break; }
        const std::string line = r.out.substr(at + 1, line_end - at - 1);
        if (line.find_first_of("0123456789") != std::string::npos) {
            // Read the trailing two numbers.
            double values[8] = {0};
            int n = 0;
            const char* p = line.c_str();
            while (*p && n < 8) {
                char* next = nullptr;
                const double v = std::strtod(p, &next);
                if (next == p) { p++; continue; }
                values[n++] = v;
                p = next;
            }
            REQUIRE(n >= 3);
            // Zero in double. In single the node coordinates themselves
            // round at ~0.5 m on the Earth's radius, so allow that rounding.
            REQUIRE(values[n - 1] <= kRounding / 1e3);   // spread [km]
            REQUIRE(values[n - 2] <= kRounding);         // offset [m]
            rows++;
        }
        at = line_end;
    }
    std::printf("  %d interfaces, all exact\n", rows);
    REQUIRE(rows >= 5);
}

/**
 * @brief What the plan stage refuses, the build refuses, and the other way.
 *
 * `-planonly` is the cheap question asked before the memory is spent, so a
 * clean plan for a configuration that always fails is the one answer it must
 * not give. Every entry below was such a case.
 */
void TestPlanAndBuildAgree() {
    const char* cases[] = {
        "-x chunk -walong 0 -wacross 20",
        "-x chunk -nalong 16 -db \"3000\"",
        "-x chunk -nalong 16 -db \"-5271.7\"",
        "-x chunk -nalong 7 -db \"5271.7\"",
        "-x chunk -nalong 8 -topo /nonexistent/foo.grd",
        "-x ball -nalong 7 -db \"4600\"",
        "-x ball -nalong 8 -db \"9000\"",
        "-x ball -nalong 8 -db \"4600 4610\"",
        "-x ball -nalong 8 -c -100",
        "-x chunk -nalong 4 -f 0.005",          // and a valid one
    };
    for (const char* args : cases) {
        const Result plan = Run(std::string(args) + " -planonly");
        const Result build = Run(args);
        std::printf("  %-46s planonly=%d build=%d\n", args, plan.status,
                    build.status);
        REQUIRE(plan.status == build.status);
    }
}

/**
 * @brief Bad input is refused with a message, not absorbed.
 *
 * Commas and blanks both separate a list (`-db "a,b,c"` is three doublings),
 * and a field that is not a number is refused.
 */
void TestBadInputIsRefused() {
    const char* cases[] = {
        "-x sphere",
        "-x ball -nalong 8 -db \"4600,,3000\"",
        "-x chunk -box \"a b c d\"",
        "-x chunk -box \"30 40 130\"",
        // A box is a centre and widths; giving one of those beside it is two
        // answers, refused rather than ranked.
        "-x chunk -box \"30 40 130 140\" -lat 35",
        "-x chunk -box \"30 40 130 140\" -walong 5",
        "-x chunk --no-such-option",
        "-x chunk -box \"42 30 128 146\"",
        "-x chunk -box \"-90 90 -180 180\"",
        "-x chunk -nalong -8",
        "-x chunk -walong 200",
        "-x chunk -f 0",
        "-x chunk -ppw 0",
        "-x chunk -walong 0",
        "-x chunk -wacross -5",
        "-x chunk -gorder 0",
        "-x chunk -taper 0",
    };
    for (const char* args : cases) {
        const Result r = Run(args);
        std::printf("  %-46s exit=%d\n", args, r.status);
        REQUIRE(r.status != 0);
        REQUIRE(!r.out.empty());
    }

    // Refused before the plan is written: a plan beside no mesh describes a
    // file that does not exist.
    REQUIRE(std::system(("rm -f " + g_dir + "/m.mesh.plan").c_str()) == 0);
    const Result g0 = Run("-x chunk -nalong 4 -f 0.005 -gorder 0");
    REQUIRE(g0.status != 0);
    REQUIRE(std::system(("test ! -e " + g_dir + "/m.mesh.plan").c_str()) == 0);

    // A mesh that cannot be written is an error, not "wrote". `-o` naming a
    // directory printed that, exited 0 and left only the plan.
    const std::string dir = g_dir + "/a_directory";
    REQUIRE(std::system(("mkdir -p " + dir).c_str()) == 0);
    const Result to_dir = RunRaw("-x chunk -nalong 4 -f 0.005 -no-e -o " + dir);
    std::printf("  -o <directory>                                 exit=%d\n",
                to_dir.status);
    REQUIRE(to_dir.status != 0);
    REQUIRE(!Has(to_dir, "wrote"));

    const Result help = Run("-h");
    REQUIRE(help.status == 0);

    // A list reads the same whichever separator it was written with.
    const Result commas = Run("-x ball -nalong 8 -f 0.005 -planonly "
                              "-db \"4600,3000\"");
    const Result blanks = Run("-x ball -nalong 8 -f 0.005 -planonly "
                              "-db \"4600 3000\"");
    REQUIRE(commas.status == 0);
    REQUIRE(commas.out == blanks.out);
    REQUIRE(Has(commas, "4600.0 km"));
}

/**
 * @brief A plan that solved nothing does not claim to have solved something.
 *
 * With an explicit list the header read "Doubling solved against the " with
 * nothing after it, a surface count of zero, and "one lateral count resolves
 * the whole radial range" -- while the radii sat unmentioned.
 */
void TestAnExplicitListSaysSo() {
    const Result r = Run("-x ball -nalong 8 -db \"4600\" -f 0.005 -planonly");
    REQUIRE(r.status == 0);
    REQUIRE(Has(r, "Doubling radii given"));
    REQUIRE(Has(r, "4600.0 km"));
    REQUIRE(!Has(r, "solved against the \n"));
    REQUIRE(After(r.out, "surface lateral count  ") == 8.0);
    std::printf("  an explicit list is reported as given\n");
}

/// The plan reports a size in bytes, which is the figure it exists to give.
void TestThePlanCostsSomethingSayable() {
    const Result r = Run("-x ball -nalong 8 -f 0.005 -planonly");
    REQUIRE(r.status == 0);
    REQUIRE(After(r.out, "memory to build       ") > 0.0);
    REQUIRE(Has(r, "GB at geometry order"));
    std::printf("  the plan quotes %.2f GB\n",
                After(r.out, "memory to build       "));
}

/**
 * @brief The geometry order is its own number and the mesh costs what it says.
 *
 * The node coordinates are 3 * g^3 * sizeof(real_t) per element, so raising the
 * geometry order raises the estimate as the cube while the solution order does
 * not touch it at all. Both directions are checked, because the two were the
 * same variable until they were separated and the estimate followed the wrong
 * one.
 */
void TestTheGeometryOrderStandsAlone() {
    const Result two = Run("-x ball -nalong 8 -f 0.005 -planonly");
    const Result four = Run("-x ball -nalong 8 -f 0.005 -gorder 4 -planonly");
    const Result eight = Run("-x ball -nalong 8 -f 0.005 -O 8 -planonly");
    REQUIRE(two.status == 0 && four.status == 0 && eight.status == 0);

    // The default is two, and the file says so rather than the solution order.
    REQUIRE(Has(two, "GB at geometry order 2"));
    REQUIRE(Has(four, "GB at geometry order 4"));

    const double b2 = After(two.out, "GB at geometry order 2 (");
    const double b4 = After(four.out, "GB at geometry order 4 (");
    std::printf("  geometry order 2 %.0f B/element, order 4 %.0f\n", b2, b4);
    // The nodes are stored as real_t, so the bytes follow the build.
    REQUIRE(b2 == 2560.0 + 3.0 * 8.0 * sizeof(mfem::real_t));
    REQUIRE(b4 == 2560.0 + 3.0 * 64.0 * sizeof(mfem::real_t));

    // The solution order moves the element count, never the bytes per element.
    REQUIRE(After(eight.out, "GB at geometry order 2 (") == b2);

    // And the mesh that comes out carries the order it was asked for.
    const Result built = Run("-x ball -nalong 4 -f 0.005 -gorder 3 -no-e");
    REQUIRE(built.status == 0);
    REQUIRE(After(built.out, "geometry order      ") == 3.0);
    REQUIRE(After(built.out, "inverted elements   ") == 0.0);
    std::printf("  a mesh asked for geometry order 3 reports 3, 0 inverted\n");
}


/**
 * @brief The mesher reads the run's own config, and reads all of it.
 *
 * What this checks is that the single statement reaches the mesh: the geometry
 * from `mesh.cubed_sphere`, and the five that
 * live elsewhere because the run needs them too -- the order, the model, the
 * ellipticity, the frequency, the points per wavelength.
 */
void TestItBuildsFromTheRunsOwnConfig() {
    const std::string path = WriteConfig("run.yaml", "cubed_sphere",
        "  cubed_sphere:\n"
        "    domain: chunk\n"
        "    latitude: 38.0\n"
        "    longitude: 141.0\n"
        "    width_along: 20.0\n"
        "    width_across: 20.0\n"
        "    depth: 400000.0\n"
        "    n_along: 8\n"
        "    geometry_order: 3\n");

    const Result built = RunRaw("--config " + path);
    std::printf("%s", built.out.c_str());
    REQUIRE(built.status == 0);

    // The geometry order came from the block, not from the default.
    REQUIRE(Has(built, "geometry order      3"));
    // The ellipticity came from `geographic`, where the solver reads it.
    REQUIRE(Has(built, "ellipticity         off"));
    // And the file went where `mesh.file` said, not where `-o` would have.
    REQUIRE(Has(built, "from_config.mesh"));

    // The record beside it says what it was built from, in the same terms.
    const Result record =
        RunRaw("--config " + path + " -planonly > /dev/null; cat " +
               g_dir + "/from_config.mesh.plan");
    REQUIRE(Has(record, "# semsws mesh plan\n"));
    REQUIRE(Has(record, "built_model prem"));
    REQUIRE(Has(record, "built_ellipticity 0"));
    REQUIRE(Has(record, "built_order 4"));
    REQUIRE(Has(record, "built_geometry_order 3"));
    REQUIRE(Has(record, "built_domain chunk"));
}

/**
 * @brief Two answers to one question are refused, not silently ranked.
 *
 * A precedence rule would be the convenient choice and the wrong one: the
 * config is what the solver will read, so a mesh built from the command line
 * against a config that says otherwise is exactly the disagreement this whole
 * section exists to make impossible.
 */
void TestAConfigAndAGeometryOptionCannotBothBeGiven() {
    const std::string path = WriteConfig("clash.yaml", "cubed_sphere",
        "  cubed_sphere:\n    domain: chunk\n    n_along: 8\n");

    // Anything that describes the mesh.
    for (const char* option : {"-f 0.01", "-O 6", "-x ball", "-m prem_one_crust",
                               "-gorder 4", "-e", "-o elsewhere.mesh"}) {
        const Result r = RunRaw("--config " + path + " " + option);
        std::printf("  %-24s -> %s", option,
                    r.status == 0 ? "ACCEPTED\n" : r.out.c_str());
        REQUIRE(r.status != 0);
        REQUIRE(Has(r, "describes a mesh"));
    }

    // But how to run the mesher is still the command line's business.
    const Result vtu = RunRaw("--config " + path + " -planonly");
    REQUIRE(vtu.status == 0);
}

/**
 * @brief A chunk over the date line is a chunk, not the planet.
 *
 * `atan2` returns (-180, 180], so the nodes of a chunk centred near 180 fall
 * into two clusters, one at each end, and plain min/max over them reports the
 * whole globe. Everything downstream takes that box at its word: the doubling
 * planner then reads `MinVelocity` from the slowest crustal column anywhere at
 * those latitudes, and the interface-smoothing search -- whose entire purpose
 * is that one bad cell should not set the width for the planet -- is decided by
 * whatever the worst margin on Earth is.
 *
 * Measured on a Tonga chunk: the box read -181.9..181.9 E and the model asked
 * for 202 x 202 lateral cells; folded around the chunk it reads 165.7..192.3
 * and asks for 120 x 120. That is 2.8 times the elements per shell, and the
 * mesher's own docstring quotes the same comparison for Japan.
 */
void TestAChunkOverTheDateLineIsNotTheWholePlanet() {
    const std::string crust = FindCrust1();
    if (crust.empty()) {
        std::fprintf(stderr, "skipping: no CRUST1.0 anywhere sphere_mesh looks -- "
                             "run scripts/fetch_crust1.sh\n");
        g_skipped = true;
        return;
    }

    const Result r = Run("-x chunk -lat -20 -lon 179 -walong 20 -wacross 20 "
                         "-nalong 8 -f 0.05 -d 400 -no-e -planonly -crust1 " +
                         crust);
    REQUIRE(r.status == 0);

    const std::size_t at = r.out.find("crust read over");
    REQUIRE(at != std::string::npos);
    double lat_lo = 0.0, lat_hi = 0.0, lon_lo = 0.0, lon_hi = 0.0;
    REQUIRE(std::sscanf(r.out.c_str() + at,
                        "crust read over %lf..%lf N, %lf..%lf E",
                        &lat_lo, &lat_hi, &lon_lo, &lon_hi) == 4);

    const double span = lon_hi - lon_lo;
    std::printf("  date-line chunk reads %.1f..%.1f E (%.1f degrees)\n",
                lon_lo, lon_hi, span);
    // Twenty degrees wide plus the two-degree margin either side, and the
    // chunk's corners reach a little further than its centre line.
    REQUIRE(span > 20.0);
    REQUIRE(span < 60.0);
}

/**
 * @brief Relief on a chunk over the date line comes from both sides of it.
 *
 * The request to the grid was clamped to +-179.9, so the reader returned the
 * western half only and every node east of 180 took the western edge's
 * value: on a ramp that is +500 m five degrees east, the surface there came
 * out at -905 m, and the run exited 0.
 */
void TestReliefOverTheDateLineReadsBothSides() {
    const std::string grid = g_dir + "/ramp.grd";
    REQUIRE(sem_test::WriteGmtGrid(grid, -30.0, 30.0, -180.0, 180.0, 0.25,
                                   sem_test::DateLineRamp));
    const Result built = Run("-x chunk -lat 0 -lon 180 -walong 10 -wacross 10 "
                             "-nalong 8 -d 300 -no-e -f 0.005 -topo " + grid);
    REQUIRE(built.status == 0);
    double lo = 0.0, hi = 0.0;
    const std::size_t at = built.out.find("  relief  ");
    REQUIRE(at != std::string::npos);
    REQUIRE(std::sscanf(built.out.c_str() + at, "  relief %lf to %lf m", &lo,
                        &hi) == 2);
    std::printf("  relief over the date line %.1f .. %.1f m\n", lo, hi);
    // West of 180 the ramp is below sea level and east of it above, by up to
    // 500 m inside the chunk; the filter takes a little off each end.
    REQUIRE(lo < -300.0);
    REQUIRE(hi > 300.0);
}

/**
 * @brief A crustal model sizes the elements; moving the Moho is a second ask.
 *
 * Two decisions, two flags: naming a crust sizes the elements against it, and
 * only `-moho` moves the band boundary onto its surface.
 */
void TestTheCrustSizesElementsWithoutMovingTheMoho() {
    const std::string crust = FindCrust1();
    if (crust.empty()) {
        std::fprintf(stderr, "skipping: no CRUST1.0 anywhere sphere_mesh looks -- "
                             "run scripts/fetch_crust1.sh\n");
        g_skipped = true;
        return;
    }
    const std::string common =
        "-x chunk -nalong 8 -f 0.05 -d 400 -no-e -crust1 " + crust;

    const Result plain = Run(common);
    REQUIRE(plain.status == 0);
    // PREM's own Moho, and an interface that is still a sphere.
    REQUIRE(Has(plain, "the Moho stays"));
    REQUIRE(Has(plain, "lid_80_moho               6291.00"));

    const Result moved = Run(common + " -moho");
    REQUIRE(moved.status == 0);
    REQUIRE(!Has(moved, "the Moho stays"));

    // The band boundary moved onto the crustal model's mean, and the interface
    // is not flat -- CRUST1.0's Moho relief, in metres.
    const double offset = MohoOffset(moved.out);
    std::printf("  moho offset with -moho: %.0f m\n", offset);
    REQUIRE(offset > 1000.0);
    REQUIRE(MohoOffset(plain.out) < 1.0);

    // `crust1` is its name rather than its address, so the command says which
    // crust without saying where it is.
    const Result named = Run("-x chunk -nalong 8 -f 0.05 -d 400 -no-e -moho "
                             "-crust1 crust1");
    REQUIRE(named.status == 0);
    REQUIRE(MohoOffset(named.out) > 1000.0);

    // But -moho alone is refused rather than reading CRUST1.0 by default: the
    // crust that carries the Moho also sizes every element, and that is a
    // choice the command has to state.
    const Result alone = Run("-x chunk -nalong 8 -f 0.05 -d 400 -no-e -moho "
                             "-planonly");
    REQUIRE(alone.status != 0);
    REQUIRE(Has(alone, "no CRUST1.0 was given"));
}

/**
 * @brief The attribute numbers are readable before anything is built.
 *
 * A material file names bands by number and the numbers are neither chosen nor
 * guessable -- a chunk that stops in the lower mantle has its attribute 1 on
 * the model's fourth layer. They were only printed after the mesh was
 * assembled, so reading them meant building a mesh you could not yet write the
 * material for.
 */
void TestThePlanSaysWhichAttributeIsWhich() {
    const Result ball = Run("-x ball -nalong 8 -f 0.005 -planonly");
    REQUIRE(ball.status == 0);
    REQUIRE(Has(ball, "Material regions"));
    REQUIRE(Has(ball, "1          inner_core"));
    REQUIRE(Has(ball, "2          outer_core"));
    REQUIRE(Has(ball, "12         upper_crust"));

    // A chunk starts wherever its floor lands, so the same layer is a
    // different number. This is the reason the table exists.
    const Result chunk = Run("-x chunk -nalong 8 -f 0.05 -d 400 -planonly");
    REQUIRE(chunk.status == 0);
    REQUIRE(Has(chunk, "Material regions"));
    REQUIRE(!Has(chunk, "inner_core"));
    REQUIRE(Has(chunk, "1          "));
}

/// A config for some other kind of mesh is refused by name.
void TestItRefusesAConfigForAnotherMeshType() {
    const std::string path = WriteConfig("external.yaml", "external", "");
    const Result r = RunRaw("--config " + path);
    REQUIRE(r.status != 0);
    REQUIRE(Has(r, "mesh.type = external"));
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <path to sphere_mesh>\n", argv[0]);
        return 1;
    }
    g_tool = argv[1];
    g_dir = "gr_mesh_tool_test_dir";
    REQUIRE(std::system(("rm -rf " + g_dir + " && mkdir -p " + g_dir).c_str())
            == 0);

    TestThePlanMatchesTheMesh();
    TestNothingIsInverted();
    TestInterfacesAreExact();
    TestPlanAndBuildAgree();
    TestBadInputIsRefused();
    TestAnExplicitListSaysSo();
    TestThePlanCostsSomethingSayable();
    TestTheGeometryOrderStandsAlone();
    TestItBuildsFromTheRunsOwnConfig();
    TestAConfigAndAGeometryOptionCannotBothBeGiven();
    TestThePlanSaysWhichAttributeIsWhich();
    TestAChunkOverTheDateLineIsNotTheWholePlanet();
    TestTheCrustSizesElementsWithoutMovingTheMoho();
    TestReliefOverTheDateLineReadsBothSides();
    TestItRefusesAConfigForAnotherMeshType();

    REQUIRE(std::system(("rm -rf " + g_dir).c_str()) == 0);
    // CTest's skip code: without CRUST1.0 the two cases above assert nothing,
    // and a run that asserts nothing must not read as a pass.
    return g_skipped ? 77 : 0;
}
