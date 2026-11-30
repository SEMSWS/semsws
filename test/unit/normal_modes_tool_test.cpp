// SPDX-License-Identifier: GPL-3.0-or-later
// normal_modes_tool_test — the tool refuses what it cannot answer, and says
// which degrees it found nothing for.
//
// It printed an empty table for l = 1, for l_min above l_max, for no
// overtones and for a bottom radius off the planet, exit 0 each time; and a
// degree with no mode below -f simply had no row, which reads as a mode that
// does not exist.

#include <array>
#include <cstdio>
#include <string>

#include "Require.hpp"

namespace {

std::string g_tool;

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

void TestWhatItCannotAnswerIsRefused() {
    for (const char* args : {"-l 1", "-l 0 -L 3", "-l 5 -L 3", "-n 0",
                             "-r 0", "-r 7000", "-f 0"}) {
        const Result r = Run(args);
        std::printf("  %-12s exit=%d\n", args, r.status);
        REQUIRE(r.status != 0);
        REQUIRE(r.out.find("Usage") != std::string::npos);
    }
}

void TestAnEmptyDegreeIsNamed() {
    // 0T2 of PREM is at 0.38 mHz, so nothing lies below 0.2.
    const Result r = Run("-l 2 -L 3 -f 0.2");
    std::printf("%s", r.out.c_str());
    REQUIRE(r.status == 0);
    REQUIRE(r.out.find("no mode below 0.2 mHz at l = 2 3") != std::string::npos);

    const Result ok = Run("-l 2 -L 3");
    REQUIRE(ok.status == 0);
    REQUIRE(ok.out.find("no mode") == std::string::npos);
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <path-to-normal_modes>\n", argv[0]);
        return 2;
    }
    g_tool = argv[1];
    TestWhatItCannotAnswerIsRefused();
    TestAnEmptyDegreeIsNamed();
    std::printf("normal_modes_tool_test: all checks passed\n");
    return 0;
}
