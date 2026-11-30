// SPDX-License-Identifier: GPL-3.0-or-later
// model_grid_tool_test — the tool that writes a built-in model out as a
// coordinate table, which had no test.
//
// Its whole reason to exist is two safeguards. A level that lands on a
// discontinuity is split in two, one either side, because "a file that picked a
// side would disagree with the solver on one of them, and quietly". And two
// levels closer together than `ColumnTable`'s coordinate tolerance are refused,
// because the table would fold them into one and interpolate across a jump.
//
// Both are guarded on the axis being ascending -- the range is
// `back() - front()`, so a descending one makes it negative and the range test
// accepts every discontinuity as outside, while the fold check is skipped on a
// non-positive extent. `-z "400 0 41"` is the natural way to write a depth
// axis, and it turned both off without a word. The explicit form of the same
// option sorts; the linear form did not.

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "Require.hpp"

namespace {

std::string g_tool;
std::string g_dir;

struct Result {
    std::string out;
    int status = 0;
};

Result Run(const std::string& args) {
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

std::string Slurp(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    REQUIRE(f != nullptr);
    std::string out;
    std::array<char, 8192> buffer;
    std::size_t n = 0;
    while ((n = std::fread(buffer.data(), 1, buffer.size(), f)) > 0) {
        out.append(buffer.data(), n);
    }
    std::fclose(f);
    return out;
}

int CountLines(const std::string& text) {
    int n = 0;
    for (char c : text) { if (c == '\n') { n++; } }
    return n;
}

/**
 * @brief A depth axis written downwards means the same as one written upwards.
 *
 * The file itself does not care about row order -- `ColumnTable` sorts -- so
 * the two runs have to produce the same file, byte for byte. Before the linear
 * axis was sorted they did not: the descending one skipped the discontinuity
 * split, so it carried fewer levels and one of them sat on PREM's Moho with a
 * single value where the ascending one has two.
 */
void TestADepthAxisMeansTheSameWrittenEitherWay() {
    const std::string up = g_dir + "/up.txt";
    const std::string down = g_dir + "/down.txt";

    const std::string common =
        "-m prem -lat \"30 40 3\" -lon \"130 140 3\" ";

    const Result a = Run(common + "-z \"0 400 41\" -o " + up);
    std::printf("ascending: status %d\n%s", a.status, a.out.c_str());
    REQUIRE(a.status == 0);

    const Result b = Run(common + "-z \"400 0 41\" -o " + down);
    std::printf("descending: status %d\n%s", b.status, b.out.c_str());
    REQUIRE(b.status == 0);

    const std::string text_up = Slurp(up);
    const std::string text_down = Slurp(down);
    std::printf("ascending %d lines, descending %d\n",
                CountLines(text_up), CountLines(text_down));
    REQUIRE(text_up == text_down);
}

/**
 * @brief And the split really happens, so the comparison above has something
 *        to compare.
 *
 * A 400 km axis over PREM crosses the Moho, the 220, the 400 and the crustal
 * interfaces, so the written file has to carry more levels than the axis asked
 * for. If it did not, the two runs above would agree trivially.
 */
void TestTheDiscontinuitiesAreSplitOut() {
    const std::string path = g_dir + "/split.txt";
    const int asked = 41;
    const Result r = Run("-m prem -lat \"30 40 3\" -lon \"130 140 3\" "
                         "-z \"0 400 " + std::to_string(asked) + "\" -o " +
                         path);
    REQUIRE(r.status == 0);

    // The tool says how many rows it wrote; the file also carries a header and
    // comments, so counting lines is not the same number.
    const std::size_t at = r.out.find(" rows");
    REQUIRE(at != std::string::npos);
    std::size_t start = r.out.rfind(' ', at - 1);
    REQUIRE(start != std::string::npos);
    const int rows = std::atoi(r.out.substr(start + 1, at - start).c_str());

    // 3 x 3 in latitude and longitude, so nine rows per level.
    REQUIRE(rows % 9 == 0);
    const int levels = rows / 9;
    std::printf("asked for %d levels, wrote %d\n", asked, levels);
    REQUIRE(levels > asked);
}

/**
 * @brief An explicit level list reads every level, however it is separated.
 *
 * MFEM's list parser stopped at the first comma and kept what came before it,
 * so `-zl "10,50,100"` wrote a file with one level and said nothing.
 */
void TestAnExplicitListKeepsEveryLevel() {
    for (const char* list : {"\"10,50,100\"", "\"10 50 100\"", "10,50,100"}) {
        const std::string path = g_dir + "/zl.txt";
        const Result r = Run("-m prem -lat \"30 40 3\" -lon \"130 140 3\" -zl " +
                             std::string(list) + " -o " + path);
        REQUIRE(r.status == 0);
        const std::string text = Slurp(path);
        REQUIRE(text.find("# 3 levels, depth in km:") != std::string::npos);
        std::printf("-zl %s: 3 levels\n", list);
    }
}

/**
 * @brief A model file is read here as sphere_mesh and the run read it.
 *
 * The mesher took `-m layers.yaml` and this tool took only the built-in names,
 * so the file for a band of a mesh cut from a user's model could not be
 * written from that model at all.
 */
void TestAModelFileIsAModel() {
    const std::string model = g_dir + "/layers.yaml";
    {
        std::ofstream f(model);
        f << "layers:\n"
             "  - {name: crust,  bottom: 30000.0,  vp: 6000.0, vs: 3500.0, rho: 2700.0}\n"
             "  - {name: mantle, bottom: 400000.0, vp: 8000.0, vs: 4500.0, rho: 3300.0}\n";
    }
    const std::string path = g_dir + "/layers.txt";
    const Result r = Run("-m " + model + " -lat \"30 40 3\" -lon \"130 140 3\" "
                         "-zl \"10 50\" -o " + path);
    std::printf("-m <file>: status %d\n%s", r.status, r.out.c_str());
    REQUIRE(r.status == 0);
    const std::string text = Slurp(path);
    REQUIRE(text.find(" 6000 3500 2700\n") != std::string::npos);
    REQUIRE(text.find(" 8000 4500 3300\n") != std::string::npos);
}

/**
 * @brief A discontinuity between two generated levels gets its own two.
 *
 * Only a level that landed on a discontinuity was split, so -z "0 100 3" --
 * levels at 0, 50 and 100 km -- ramped PREM's Moho over 50 km, and the file
 * said nothing about it.
 */
void TestADiscontinuityBetweenLevelsIsNotRamped() {
    const std::string path = g_dir + "/between.txt";
    const Result r = Run("-m prem -lat \"30 40 3\" -lon \"130 140 3\" "
                         "-z \"0 100 3\" -o " + path);
    REQUIRE(r.status == 0);
    const std::string text = Slurp(path);
    // One metre either side of the Moho at 24.4 km (1e-5 of a 100 km range).
    const std::size_t header = text.find("levels, depth in km:");
    REQUIRE(header != std::string::npos);
    const std::size_t below = text.find(" 24.399", header);
    const std::size_t above = text.find(" 24.401", header);
    REQUIRE(below != std::string::npos && above != std::string::npos);
    REQUIRE(below < above && above < text.find(" 50 ", header));
    std::printf("the Moho between two levels gets a level either side\n");
}

/// A count that is not a whole number is refused, not rounded.
void TestAFractionalCountIsRefused() {
    const Result r = Run("-m prem -lat \"30 40 3\" -lon \"130 140 2.6\" "
                         "-z \"0 100 3\" -o " + g_dir + "/frac.txt");
    REQUIRE(r.status != 0);
    REQUIRE(r.out.find("whole") != std::string::npos);
}

bool g_skipped = false;

/// The rows of a file, without its comments and header.
std::string Rows(const std::string& text) {
    const std::size_t at = text.find("columns");
    return at == std::string::npos ? std::string()
                                   : text.substr(text.find('\n', at) + 1);
}

/**
 * @brief A mantle layer's file is mantle, CRUST1.0 or not.
 *
 * The crust was decided by `r >= moho_radius`, a copy of the solver's rule
 * that the solver had since replaced with the band's layer. On its top level,
 * which is the Moho, the file for lid_80_moho took CRUST1.0's lower crust
 * (vp 7100) where the solver gives that band PREM's lid (vp 8110.6).
 */
void TestAMantleLayerIsNotGivenTheCrust() {
    const std::string common = "-m prem -layer lid_80_moho -lat \"30 40 3\" "
                               "-lon \"130 140 3\" ";
    const Result with = Run(common + "-c crust1 -o " + g_dir + "/lid_c.txt");
    if (with.status != 0 && with.out.find("CRUST1") != std::string::npos) {
        std::fprintf(stderr, "skipping: no CRUST1.0 -- run "
                             "scripts/fetch_crust1.sh\n%s", with.out.c_str());
        g_skipped = true;
        return;
    }
    REQUIRE(with.status == 0);
    const Result without = Run(common + "-o " + g_dir + "/lid.txt");
    REQUIRE(without.status == 0);
    const std::string a = Rows(Slurp(g_dir + "/lid_c.txt"));
    REQUIRE(!a.empty());
    REQUIRE(a == Rows(Slurp(g_dir + "/lid.txt")));
    std::printf("lid_80_moho is PREM's lid with -c crust1 too\n");
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <path-to-model_grid>\n", argv[0]);
        return 2;
    }
    g_tool = argv[1];
    g_dir = "gr_model_grid_tool_test_dir";
    const std::string mk = "mkdir -p " + g_dir;
    REQUIRE(std::system(mk.c_str()) == 0);

    TestADepthAxisMeansTheSameWrittenEitherWay();
    TestTheDiscontinuitiesAreSplitOut();
    TestAnExplicitListKeepsEveryLevel();
    TestAModelFileIsAModel();
    TestADiscontinuityBetweenLevelsIsNotRamped();
    TestAFractionalCountIsRefused();
    TestAMantleLayerIsNotGivenTheCrust();

    std::printf("model_grid_tool_test: all checks passed\n");
    return g_skipped ? 77 : 0;
}
