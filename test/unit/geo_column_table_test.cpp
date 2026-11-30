// SPDX-License-Identifier: GPL-3.0-or-later
// geo_column_table_test — rows carrying their own coordinates, sorted back
// into a lattice.
//
// The reader this replaces fills a flat array in file order and trusts that the
// first coordinate varied fastest, so the same numbers nested the other way
// round load without a word with the model permuted -- and on a square grid the
// point count agrees as well. Nothing in the file and nothing in the output
// shows it, which is why the assertions below are not that a file parses. They
// are that fifteen ways of writing one table come back equal to each other,
// that a hole in the lattice is named by the point that is missing rather than
// counted, and that every ruling which refuses a file says which line, which
// column or which lattice point made it do so.

#include "geo/ColumnTable.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

const char* kPath = "column_table_test.txt";

/// Binary, so that the carriage returns a Windows file carries are the ones
/// this test wrote and not the ones the stream decided to add.
void Write(const std::string& text) {
    std::ofstream out(kPath, std::ios::binary);
    out << text;
}

// =============================================================================
// The vocabulary the files are read against
// =============================================================================

/**
 * @brief Every system and every column these tests use.
 *
 * One format for the whole file, because that is what makes the ambiguities
 * refusable: the three coordinate systems are separate rather than one system
 * with five axes precisely so that `attribute` beside `lon`, `x` beside `lon`
 * and `depth` beside `radius` each fit nothing and are refused.
 */
Geo::ColumnTableFormat Format() {
    Geo::ColumnTableFormat format;
    format.systems.push_back({{"lon", "lat", "depth"}, {}});
    format.systems.push_back({{"lon", "lat", "radius"}, {}});
    format.systems.push_back({{"x", "y", "z"}, {}});
    format.systems.push_back({{"attribute"}, {}});
    format.fields = {"vp", "vs", "rho", "qkappa", "qmu"};
    format.keys = {"latitude", "datum", "note"};
    return format;
}

/// The same names read the way a caller with physics behind it reads them: a
/// map needs both of its lateral coordinates and no material exists without vp
/// and rho.
Geo::ColumnTableFormat RequiringFormat() {
    Geo::ColumnTableFormat format = Format();
    format.systems[0].required = {"lon", "lat"};
    format.systems[1].required = {"lon", "lat"};
    format.required_fields = {"vp", "rho"};
    return format;
}

// =============================================================================
// Reading a table the way a caller has to
// =============================================================================

/// Which axes a file has and what order they are in are properties of the file,
/// so a coordinate is built by name and never by position.
std::vector<double> Coordinate(
    const Geo::ColumnTable& table,
    std::initializer_list<std::pair<const char*, double>> named) {
    std::vector<double> coordinate(
        static_cast<std::size_t>(table.AxisCount()), 0.0);
    for (const std::pair<const char*, double>& one : named) {
        const int axis = table.AxisIndex(one.first);
        if (axis >= 0) {
            coordinate[static_cast<std::size_t>(axis)] = one.second;
        }
    }
    return coordinate;
}

double Value(const Geo::ColumnTable& table,
             const std::vector<double>& coordinate, const char* field,
             Geo::ColumnTableMiss* miss = nullptr) {
    std::vector<double> value(static_cast<std::size_t>(table.FieldCount()),
                              0.0);
    const Geo::ColumnTableMiss got =
        table.ValueAt(coordinate.data(), value.data());
    if (miss != nullptr) { *miss = got; }
    const int index = table.FieldIndex(field);
    REQUIRE(index >= 0);
    return value[static_cast<std::size_t>(index)];
}

/// The lon/lat/depth reading, which is what most of the fixtures below are.
double At(const Geo::ColumnTable& table, double lon, double lat, double depth,
          const char* field = "vp") {
    return Value(table,
                 Coordinate(table, {{"lon", lon}, {"lat", lat},
                                    {"depth", depth}}),
                 field);
}

/// What a refusal said, or empty when the file was accepted. Only
/// std::invalid_argument is caught: refusing for another reason is refusing for
/// the wrong reason, and letting that one escape says so.
std::string RefusedAt(const std::string& path,
                      const Geo::ColumnTableFormat& format) {
    try {
        const Geo::ColumnTable table(path, format);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return std::string();
}

std::string Refused(const Geo::ColumnTableFormat& format) {
    return RefusedAt(kPath, format);
}

bool Names(const std::string& message, const char* what) {
    return message.find(what) != std::string::npos;
}

/// Report what was refused and what was said about it, so that a run of this
/// test reads as the catalogue of messages a user will actually meet.
void Say(const char* what, const std::string& message) {
    std::printf("  %-28s %s\n", what, message.c_str());
}

// =============================================================================
// One table, written fifteen ways
// =============================================================================

/// Eight lattice points, ascending, one row each and nothing unusual anywhere.
/// Every notation below has to come back equal to this.
const char* kAscending =
    "columns  lon lat depth  vp vs rho\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n";

const char* kShuffled =
    "columns  lon lat depth  vp vs rho\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n";

const char* kReversed =
    "columns  lon lat depth  vp vs rho\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n";

/// The axis order is the system's, not the file's, so this must not change a
/// single call.
const char* kPermutedColumns =
    "columns  depth vs lon rho lat vp\n"
    "     0.0 4400.0 130.5 3300.0 30.5 8100.0\n"
    "100000.0 4401.0 130.5 3301.0 30.5 8110.0\n"
    "     0.0 4402.0 130.5 3302.0 31.5 8120.0\n"
    "100000.0 4403.0 130.5 3303.0 31.5 8130.0\n"
    "     0.0 4404.0 131.5 3304.0 30.5 8140.0\n"
    "100000.0 4405.0 131.5 3305.0 30.5 8150.0\n"
    "     0.0 4406.0 131.5 3306.0 31.5 8160.0\n"
    "100000.0 4407.0 131.5 3307.0 31.5 8170.0\n";

const char* kCommentsAndBlanks =
    "# Upper mantle, my own inversion.\n"
    "\n"
    "columns  lon lat depth  vp vs rho\n"
    "\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "\n"
    "# the second parallel\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n"
    "\n"
    "# and nothing below here\n";

const char* kTrailingComments =
    "columns  lon lat depth  vp vs rho   # six of them\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0  # the corner\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0  #\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0  ### deliberately\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0  # noisy\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0  # but harmless\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0  # none of it\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0  # can change\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0  # what this means\n";

const char* kTabs =
    "columns\tlon\tlat\tdepth\tvp\tvs\trho\n"
    "130.5\t30.5\t0.0\t8100.0\t4400.0\t3300.0\n"
    "130.5\t30.5\t100000.0\t8110.0\t4401.0\t3301.0\n"
    "130.5\t31.5\t0.0\t8120.0\t4402.0\t3302.0\n"
    "130.5\t31.5\t100000.0\t8130.0\t4403.0\t3303.0\n"
    "131.5\t30.5\t0.0\t8140.0\t4404.0\t3304.0\n"
    "131.5\t30.5\t100000.0\t8150.0\t4405.0\t3305.0\n"
    "131.5\t31.5\t0.0\t8160.0\t4406.0\t3306.0\n"
    "131.5\t31.5\t100000.0\t8170.0\t4407.0\t3307.0\n";

const char* kRunsOfSpaces =
    "   columns     lon   lat   depth     vp    vs    rho   \n"
    "     130.5      30.5        0.0    8100.0    4400.0    3300.0   \n"
    "     130.5      30.5   100000.0    8110.0    4401.0    3301.0\n"
    "     130.5      31.5        0.0    8120.0    4402.0    3302.0\n"
    "     130.5      31.5   100000.0    8130.0    4403.0    3303.0\n"
    "     131.5      30.5        0.0    8140.0    4404.0    3304.0\n"
    "     131.5      30.5   100000.0    8150.0    4405.0    3305.0\n"
    "     131.5      31.5        0.0    8160.0    4406.0    3306.0\n"
    "     131.5      31.5   100000.0    8170.0    4407.0    3307.0   \n";

const char* kCommas =
    "columns  lon lat depth  vp vs rho\n"
    "130.5, 30.5,      0.0, 8100.0, 4400.0, 3300.0\n"
    "130.5, 30.5, 100000.0, 8110.0, 4401.0, 3301.0\n"
    "130.5, 31.5,      0.0, 8120.0, 4402.0, 3302.0\n"
    "130.5, 31.5, 100000.0, 8130.0, 4403.0, 3303.0\n"
    "131.5, 30.5,      0.0, 8140.0, 4404.0, 3304.0\n"
    "131.5, 30.5, 100000.0, 8150.0, 4405.0, 3305.0\n"
    "131.5, 31.5,      0.0, 8160.0, 4406.0, 3306.0\n"
    "131.5, 31.5, 100000.0, 8170.0, 4407.0, 3307.0\n";

/// Every number the same number, written the way a program writes them.
const char* kExponents =
    "columns  lon lat depth  vp vs rho\n"
    "1.305e2 3.05e1 0.0e0 8.100e3 4.400e3 3.300e3\n"
    "1.305e2 3.05e1 1.0e5 8.110e3 4.401e3 3.301e3\n"
    "1.305e2 3.15e1 0.0e0 8.120e3 4.402e3 3.302e3\n"
    "1.305e2 3.15e1 1.0e5 8.130e3 4.403e3 3.303e3\n"
    "1.315e2 3.05e1 0.0e0 8.140e3 4.404e3 3.304e3\n"
    "1.315e2 3.05e1 1.0e5 8.150e3 4.405e3 3.305e3\n"
    "1.315e2 3.15e1 0.0e0 8.160e3 4.406e3 3.306e3\n"
    "1.315e2 3.15e1 1.0e5 8.170e3 4.407e3 3.307e3\n";

const char* kCarriageReturns =
    "columns  lon lat depth  vp vs rho\r\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\r\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\r\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\r\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\r\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\r\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\r\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\r\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\r\n";

/// What a spreadsheet's "CSV UTF-8" and an editor on Windows put in front of a
/// file. It is three bytes of nothing on the one line that has to be read as
/// text, so a reader that does not know it refuses the file for its `columns`
/// line -- the one part of it that is right.
const char* kByteOrderMark =
    "\xEF\xBB\xBF"
    "columns  lon lat depth  vp vs rho\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n";

/// The same thing a file saved on Windows out of a spreadsheet actually is:
/// the mark and the carriage returns together, since neither one arrives alone.
const char* kByteOrderMarkAndCarriageReturns =
    "\xEF\xBB\xBF"
    "columns  lon lat depth  vp vs rho\r\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\r\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\r\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\r\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\r\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\r\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\r\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\r\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\r\n";

const char* kNoTrailingNewline =
    "columns  lon lat depth  vp vs rho\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0";

const char* kKeysFirst =
    "latitude geocentric\n"
    "datum  sea level   # spelled out on purpose\n"
    "columns  lon lat depth  vp vs rho\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n";

const char* kKeysLast =
    "columns  lon lat depth  vp vs rho\n"
    "datum  sea level   # spelled out on purpose\n"
    "latitude geocentric\n"
    "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
    "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
    "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
    "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
    "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
    "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
    "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
    "131.5 31.5 100000.0  8170.0 4407.0 3307.0\n";

/**
 * @brief Two readings of one model, asked everything and agreeing on all of it.
 *
 * Equality rather than plausibility: a notation that shifts a row by one, or
 * that drops the last line because the file did not end in a newline, still
 * produces a lattice and still interpolates. What it cannot do is agree with
 * the ascending file at sixty-four points, on and off the lattice, to the bit.
 */
void RequireSameModel(const Geo::ColumnTable& a, const Geo::ColumnTable& b) {
    REQUIRE_EQ(a.AxisCount(), b.AxisCount());
    REQUIRE_EQ(a.FieldCount(), b.FieldCount());

    const char* axes[3] = {"lon", "lat", "depth"};
    for (int k = 0; k < 3; k++) {
        const int ia = a.AxisIndex(axes[k]);
        const int ib = b.AxisIndex(axes[k]);
        REQUIRE(ia >= 0);
        REQUIRE(ib >= 0);
        REQUIRE(a.AxisValues(ia) == b.AxisValues(ib));
    }

    // Inside, on the lattice, at a cell centre, and off every edge in both
    // directions, since a notation is only equal if the clamping is too.
    const double lons[4] = {129.0, 130.5, 131.0, 133.0};
    const double lats[4] = {29.0, 30.5, 31.0, 32.0};
    const double depths[4] = {-5000.0, 0.0, 50000.0, 200000.0};
    const char* fields[3] = {"vp", "vs", "rho"};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 4; k++) {
                Geo::ColumnTableMiss ma, mb;
                for (int f = 0; f < 3; f++) {
                    const double va = Value(
                        a, Coordinate(a, {{"lon", lons[i]}, {"lat", lats[j]},
                                          {"depth", depths[k]}}),
                        fields[f], &ma);
                    const double vb = Value(
                        b, Coordinate(b, {{"lon", lons[i]}, {"lat", lats[j]},
                                          {"depth", depths[k]}}),
                        fields[f], &mb);
                    REQUIRE(va == vb);
                }
                REQUIRE_EQ(ma.axis, mb.axis);
                REQUIRE(ma.above == mb.above);
                REQUIRE(ma.coordinate == mb.coordinate);
                REQUIRE(ma.edge == mb.edge);
            }
        }
    }
}

// =============================================================================
// Column interpretation
// =============================================================================

/// The names decide the system, and the system decides the axis order. Five
/// spellings, each of which is a different shape of table.
void TestTheColumnsDecideTheSystem() {
    Write("columns  x y z  vp rho\n"
          "0.0 0.0 0.0  6000.0 2700.0\n"
          "0.0 0.0 1.0  6010.0 2701.0\n"
          "0.0 1.0 0.0  6020.0 2702.0\n"
          "0.0 1.0 1.0  6030.0 2703.0\n"
          "1.0 0.0 0.0  6040.0 2704.0\n"
          "1.0 0.0 1.0  6050.0 2705.0\n"
          "1.0 1.0 0.0  6060.0 2706.0\n"
          "1.0 1.0 1.0  6070.0 2707.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE(table.AxisName(0) == "x");
        REQUIRE(table.AxisName(1) == "y");
        REQUIRE(table.AxisName(2) == "z");
        REQUIRE_EQ(table.FieldCount(), 2);
        REQUIRE(table.AxisIndex("lon") < 0);
        REQUIRE(table.FieldIndex("vs") < 0);
    }

    // The same system with its third axis left out, which is legitimate: a box
    // constant in z is a box.
    Write("columns  x y  vp rho\n"
          "0.0 0.0  6000.0 2700.0\n"
          "0.0 1.0  6020.0 2702.0\n"
          "1.0 0.0  6040.0 2704.0\n"
          "1.0 1.0  6060.0 2706.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 2);
        REQUIRE(table.AxisName(0) == "x");
        REQUIRE(table.AxisName(1) == "y");
        REQUIRE(table.AxisIndex("z") < 0);
    }

    Write(kAscending);
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE(table.AxisName(0) == "lon");
        REQUIRE(table.AxisName(1) == "lat");
        REQUIRE(table.AxisName(2) == "depth");
        REQUIRE(table.AxisIndex("radius") < 0);
    }

    Write("columns  lon lat radius  vp rho\n"
          "130.5 30.5 6271000.0  8110.0 3301.0\n"
          "130.5 30.5 6371000.0  8100.0 3300.0\n"
          "130.5 31.5 6271000.0  8130.0 3303.0\n"
          "130.5 31.5 6371000.0  8120.0 3302.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE(table.AxisName(2) == "radius");
        REQUIRE(table.AxisIndex("depth") < 0);
    }

    // What by_attribute was: one axis, and the key on every row.
    Write("columns  attribute  vp vs rho qkappa qmu\n"
          "1  6000.0 3500.0 2700.0 9999.0 9999.0\n"
          "2  3000.0 2000.0 2200.0 9999.0 9999.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 1);
        REQUIRE(table.AxisName(0) == "attribute");
        REQUIRE_EQ(table.FieldCount(), 5);
        REQUIRE_NEAR(Value(table, Coordinate(table, {{"attribute", 2.0}}),
                           "vp"), 3000.0, 1.0e-12);
        REQUIRE_NEAR(Value(table, Coordinate(table, {{"attribute", 1.0}}),
                           "qmu"), 9999.0, 1.0e-12);
    }
    std::printf("five column spellings, five shapes of table\n");
}

/**
 * @brief The two verticals are one model written two ways.
 *
 * A radius does not depend on any surface, which is why it is the safer
 * spelling; what it must not be is a different model. The conversion is the
 * caller's -- the table has no surface radius and must not acquire one -- so it
 * is done here, in the query, exactly as GeographicGrid does it.
 */
void TestTheTwoVerticalsAgree() {
    Write("columns  lon lat depth  vp rho\n"
          "130.5 30.5      0.0  8100.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 3306.0\n"
          "131.5 31.5 100000.0  8170.0 3307.0\n");
    const Geo::ColumnTable by_depth(kPath, Format());

    Write("columns  lon lat radius  vp rho\n"
          "130.5 30.5 6271000.0  8110.0 3301.0\n"
          "130.5 30.5 6371000.0  8100.0 3300.0\n"
          "130.5 31.5 6271000.0  8130.0 3303.0\n"
          "130.5 31.5 6371000.0  8120.0 3302.0\n"
          "131.5 30.5 6271000.0  8150.0 3305.0\n"
          "131.5 30.5 6371000.0  8140.0 3304.0\n"
          "131.5 31.5 6271000.0  8170.0 3307.0\n"
          "131.5 31.5 6371000.0  8160.0 3306.0\n");
    const Geo::ColumnTable by_radius(kPath, Format());

    const double surface = 6371000.0;
    const double lons[3] = {130.5, 131.0, 131.5};
    const double lats[3] = {30.5, 31.0, 31.5};
    const double depths[3] = {0.0, 37500.0, 100000.0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                const double a = At(by_depth, lons[i], lats[j], depths[k]);
                const double b = Value(
                    by_radius,
                    Coordinate(by_radius, {{"lon", lons[i]}, {"lat", lats[j]},
                                           {"radius", surface - depths[k]}}),
                    "vp");
                REQUIRE_NEAR(a, b, 1.0e-9);
            }
        }
    }
    std::printf("depth and radius spellings agree at 27 points\n");
}

/// Coordinates that belong to no one system. Neither pair is any one thing, and
/// a file that carries both verticals is not a file with four axes.
void TestCoordinatesThatFitNoSystem() {
    Write("columns  lon attribute  vp rho\n"
          "130.5 1  8100.0 3300.0\n"
          "131.5 1  8110.0 3301.0\n"
          "130.5 2  8120.0 3302.0\n"
          "131.5 2  8130.0 3303.0\n");
    const std::string a = Refused(Format());
    REQUIRE(!a.empty());
    Say("attribute beside lon:", a);

    Write("columns  x lon  vp rho\n"
          "0.0 130.5  8100.0 3300.0\n"
          "1.0 130.5  8110.0 3301.0\n"
          "0.0 131.5  8120.0 3302.0\n"
          "1.0 131.5  8130.0 3303.0\n");
    const std::string b = Refused(Format());
    REQUIRE(!b.empty());
    Say("x beside lon:", b);

    Write("columns  lon lat depth radius  vp rho\n"
          "130.5 30.5 0.0 6371000.0  8100.0 3300.0\n"
          "131.5 30.5 0.0 6371000.0  8110.0 3301.0\n");
    const std::string c = Refused(Format());
    REQUIRE(!c.empty());
    Say("depth beside radius:", c);

    // And a system whose required axes are not all there is not a system that
    // fits either, however few columns are missing.
    Write("columns  lon depth  vp rho\n"
          "130.5      0.0  8100.0 3300.0\n"
          "130.5 100000.0  8110.0 3301.0\n"
          "131.5      0.0  8120.0 3302.0\n"
          "131.5 100000.0  8130.0 3303.0\n");
    const std::string d = Refused(RequiringFormat());
    REQUIRE(!d.empty());
    Say("lat left out where required:", d);
}

// =============================================================================
// Degenerate dimensions
// =============================================================================

/// A table is allowed to be flat in any direction, including all of them. Each
/// of these is a legitimate model and none of them is a special case in the
/// caller.
void TestDegenerateDimensions() {
    // Full 3D, for the contrast.
    Write(kAscending);
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE_EQ(static_cast<int>(table.Report().points), 8);
    }

    // No depth column at all: constant with depth, which a crustal correction
    // or a surface map legitimately is.
    Write("columns  lon lat  vp rho\n"
          "130.5 30.5  8100.0 3300.0\n"
          "130.5 31.5  8120.0 3302.0\n"
          "131.5 30.5  8140.0 3304.0\n"
          "131.5 31.5  8160.0 3306.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 2);
        REQUIRE(table.AxisIndex("depth") < 0);
        // The depth handed to Coordinate goes nowhere, and the reading is the
        // same at every depth because there is no axis to vary.
        REQUIRE_NEAR(At(table, 130.5, 30.5, 0.0), 8100.0, 1.0e-12);
        REQUIRE_NEAR(At(table, 130.5, 30.5, 900000.0), 8100.0, 1.0e-12);
    }

    // Depth alone, which is a radial model written in this format.
    Write("columns  depth  vp rho\n"
          "     0.0  8100.0 3300.0\n"
          " 24400.0  8110.0 3301.0\n"
          "220000.0  8300.0 3400.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 1);
        REQUIRE(table.AxisName(0) == "depth");
        REQUIRE_NEAR(Value(table, Coordinate(table, {{"depth", 24400.0}}),
                           "vp"), 8110.0, 1.0e-12);
    }

    // Every axis one point: the whole table is one number per field, and it is
    // what comes back from anywhere.
    Write("columns  lon lat depth  vp rho\n"
          "130.5 30.5 0.0  8100.0 3300.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE_EQ(static_cast<int>(table.Report().points), 1);
        REQUIRE_EQ(static_cast<int>(table.AxisValues(0).size()), 1);

        Geo::ColumnTableMiss miss;
        const double on = Value(
            table, Coordinate(table, {{"lon", 130.5}, {"lat", 30.5},
                                      {"depth", 0.0}}), "vp", &miss);
        REQUIRE_NEAR(on, 8100.0, 1.0e-12);
        REQUIRE_EQ(miss.axis, -1);

        const double off = Value(
            table, Coordinate(table, {{"lon", 140.0}, {"lat", 35.0},
                                      {"depth", 5000.0}}), "vp", &miss);
        REQUIRE_NEAR(off, 8100.0, 1.0e-12);
        REQUIRE_EQ(miss.axis, table.AxisIndex("lon"));
    }

    // One axis of length one, the others not: a single meridian of a model, and
    // the interpolation still has to run along the other two.
    Write("columns  lon lat depth  vp rho\n"
          "130.5 30.5      0.0  8100.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 3303.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.AxisCount(), 3);
        REQUIRE_EQ(static_cast<int>(table.AxisValues(0).size()), 1);
        REQUIRE_EQ(static_cast<int>(table.AxisValues(1).size()), 2);
        REQUIRE_NEAR(At(table, 130.5, 31.0, 50000.0), 8115.0, 1.0e-9);
    }
    std::printf("flat in one direction, in two, and in all three\n");
}

// =============================================================================
// Fields
// =============================================================================

/// Which value columns a file carries is the file's business; which of them a
/// band needs is the band's. Four combinations, each reported by FieldIndex.
void TestTheFieldsItAccepts() {
    Write(kAscending);
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.FieldCount(), 3);
        REQUIRE(table.FieldIndex("vp") >= 0);
        REQUIRE(table.FieldIndex("vs") >= 0);
        REQUIRE(table.FieldIndex("rho") >= 0);
        REQUIRE(table.FieldIndex("qmu") < 0);
    }

    Write("columns  lon lat depth  vp rho\n"
          "130.5 30.5 0.0  8100.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 3301.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.FieldCount(), 2);
        REQUIRE(table.FieldIndex("vs") < 0);
    }

    // Q rides along as two more names and nothing else.
    Write("columns  lon lat depth  vp vs rho qkappa qmu\n"
          "130.5 30.5 0.0  8100.0 4400.0 3300.0 57823.0 600.0\n"
          "131.5 30.5 0.0  8110.0 4401.0 3301.0 57823.0 601.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.FieldCount(), 5);
        REQUIRE_NEAR(At(table, 131.5, 30.5, 0.0, "qkappa"), 57823.0, 1.0e-12);
        REQUIRE_NEAR(At(table, 131.5, 30.5, 0.0, "qmu"), 601.0, 1.0e-12);
    }

    // qmu on its own: the shear attenuation of a model whose bulk attenuation
    // is left to the reference model.
    Write("columns  lon lat depth  vp vs rho qmu\n"
          "130.5 30.5 0.0  8100.0 4400.0 3300.0 600.0\n"
          "131.5 30.5 0.0  8110.0 4401.0 3301.0 601.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(table.FieldCount(), 4);
        REQUIRE(table.FieldIndex("qkappa") < 0);
        REQUIRE(table.FieldIndex("qmu") >= 0);
    }
    std::printf("vp vs rho, vp rho, both Qs and qmu alone\n");
}

/**
 * @brief A column name is refused rather than skipped.
 *
 * A typo and a parameter this reader does not implement yet look exactly alike
 * in a file -- `vsv` is both -- and the difference between skipping one and
 * skipping the other is a model that is silently isotropic.
 */
void TestTheFieldsItRefuses() {
    Write("columns  lon lat depth  vp vsv rho\n"
          "130.5 30.5 0.0  8100.0 4400.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 4401.0 3301.0\n");
    const std::string unknown = Refused(Format());
    REQUIRE(!unknown.empty());
    REQUIRE(Names(unknown, "vsv"));
    Say("unknown column:", unknown);

    Write("columns  lon lat depth  vp rho rho\n"
          "130.5 30.5 0.0  8100.0 3300.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 3301.0 3301.0\n");
    const std::string repeated = Refused(Format());
    REQUIRE(!repeated.empty());
    REQUIRE(Names(repeated, "rho"));
    Say("repeated column:", repeated);

    // Coordinates and nothing to put on them.
    Write("columns  lon lat depth\n"
          "130.5 30.5 0.0\n"
          "131.5 30.5 0.0\n");
    const std::string bare = Refused(Format());
    REQUIRE(!bare.empty());
    Say("no value columns:", bare);

    // A missing required field is named, because "this file will not do" is not
    // something anyone can act on and "rho" is.
    Write("columns  lon lat depth  vp vs\n"
          "130.5 30.5 0.0  8100.0 4400.0\n"
          "130.5 31.5 0.0  8120.0 4402.0\n"
          "131.5 30.5 0.0  8140.0 4404.0\n"
          "131.5 31.5 0.0  8160.0 4406.0\n");
    const std::string no_rho = Refused(RequiringFormat());
    REQUIRE(!no_rho.empty());
    REQUIRE(Names(no_rho, "rho"));
    Say("required rho absent:", no_rho);

    // The same rule is what refuses a file to a band that needs a modulus or a
    // Q it does not carry: the caller declares what it cannot do without.
    Geo::ColumnTableFormat elastic = RequiringFormat();
    elastic.required_fields = {"vp", "vs", "rho"};
    Write("columns  lon lat depth  vp rho\n"
          "130.5 30.5 0.0  8100.0 3300.0\n"
          "130.5 31.5 0.0  8120.0 3302.0\n"
          "131.5 30.5 0.0  8140.0 3304.0\n"
          "131.5 31.5 0.0  8160.0 3306.0\n");
    const std::string no_vs = Refused(elastic);
    REQUIRE(!no_vs.empty());
    REQUIRE(Names(no_vs, "vs"));
    Say("elastic band, no vs:", no_vs);

    Geo::ColumnTableFormat attenuating = RequiringFormat();
    attenuating.required_fields = {"vp", "rho", "qmu"};
    const std::string no_q = Refused(attenuating);
    REQUIRE(!no_q.empty());
    REQUIRE(Names(no_q, "qmu"));
    Say("attenuation, no Q column:", no_q);
}

// =============================================================================
// Lattice recovery
// =============================================================================

/// Sorting is what recovers the lattice, and it makes irregular spacing free.
/// Published models are almost never evenly spaced in depth, and rarely in
/// latitude once they have been cut out of a global inversion.
void TestTheLatticeItRecovers() {
    Write(kAscending);
    {
        const Geo::ColumnTable table(kPath, Format());
        const std::vector<double> lon = table.AxisValues(0);
        const std::vector<double> depth = table.AxisValues(2);
        REQUIRE_EQ(static_cast<int>(lon.size()), 2);
        REQUIRE_NEAR(lon[0], 130.5, 1.0e-12);
        REQUIRE_NEAR(lon[1], 131.5, 1.0e-12);
        REQUIRE_NEAR(depth[0], 0.0, 1.0e-12);
        REQUIRE_NEAR(depth[1], 100000.0, 1.0e-12);
    }

    // The depths of a published model, written out of order to make the point.
    Write("columns  lon depth  vp rho\n"
          "130.5 150000.0  8300.0 3400.0\n"
          "130.5  24400.0  8100.0 3300.0\n"
          "130.5 220000.0  8400.0 3450.0\n"
          "130.5  60000.0  8150.0 3320.0\n"
          "130.5  40000.0  8120.0 3310.0\n"
          "131.5  40000.0  8121.0 3311.0\n"
          "131.5 220000.0  8401.0 3451.0\n"
          "131.5  24400.0  8101.0 3301.0\n"
          "131.5 150000.0  8301.0 3401.0\n"
          "131.5  60000.0  8151.0 3321.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        const int axis = table.AxisIndex("depth");
        const std::vector<double>& depth = table.AxisValues(axis);
        REQUIRE_EQ(static_cast<int>(depth.size()), 5);
        const double want[5] = {24400.0, 40000.0, 60000.0, 150000.0, 220000.0};
        for (int k = 0; k < 5; k++) {
            REQUIRE_NEAR(depth[static_cast<std::size_t>(k)], want[k], 1.0e-9);
        }
        REQUIRE_NEAR(Value(table, Coordinate(table, {{"lon", 130.5},
                                                     {"depth", 150000.0}}),
                           "vp"), 8300.0, 1.0e-12);
    }

    // Irregular laterally as well, which a chunk cut on a mesh's own nodes is.
    Write("columns  lon lat  vp rho\n"
          "130.00 30.00  8100.0 3300.0\n"
          "130.00 30.25  8110.0 3301.0\n"
          "130.00 34.00  8120.0 3302.0\n"
          "131.50 30.00  8130.0 3303.0\n"
          "131.50 30.25  8140.0 3304.0\n"
          "131.50 34.00  8150.0 3305.0\n"
          "135.00 30.00  8160.0 3306.0\n"
          "135.00 30.25  8170.0 3307.0\n"
          "135.00 34.00  8180.0 3308.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(static_cast<int>(table.AxisValues(0).size()), 3);
        REQUIRE_EQ(static_cast<int>(table.AxisValues(1).size()), 3);
        REQUIRE_NEAR(table.AxisValues(0)[1], 131.5, 1.0e-12);
        REQUIRE_NEAR(table.AxisValues(1)[1], 30.25, 1.0e-12);
    }
    std::printf("even, irregular in depth, irregular laterally\n");
}

/**
 * @brief A lattice with a hole in it names the hole.
 *
 * "1 point missing of 19200" is not something anyone can act on, and it is
 * exactly what a reader that counts rather than sorts would say. The absent
 * combination in full is the message, because it is a line the user can look
 * for in their own file.
 */
void TestTheLatticeItRefuses() {
    // The same coordinates twice: two answers, no rule for choosing.
    Write("columns  lon lat  vp rho\n"
          "130.5 30.5  8100.0 3300.0\n"
          "130.5 30.5  8105.0 3301.0\n"
          "131.5 30.5  8110.0 3302.0\n"
          "130.5 31.5  8120.0 3303.0\n"
          "131.5 31.5  8130.0 3304.0\n");
    const std::string duplicated = Refused(Format());
    REQUIRE(!duplicated.empty());
    Say("duplicated coordinate:", duplicated);

    // Eight points declared by the three axes, seven written. The first absent
    // one, in axis order, is lon 20, lat 30, depth 1000.
    Write("columns  lon lat depth  vp rho\n"
          "10 30 1000  8100.0 3300.0\n"
          "10 30 2000  8110.0 3301.0\n"
          "10 40 1000  8120.0 3302.0\n"
          "10 40 2000  8130.0 3303.0\n"
          "20 30 2000  8150.0 3305.0\n"
          "20 40 1000  8160.0 3306.0\n"
          "20 40 2000  8170.0 3307.0\n");
    const std::string hole = Refused(Format());
    REQUIRE(!hole.empty());
    REQUIRE(Names(hole, "20"));
    REQUIRE(Names(hole, "30"));
    REQUIRE(Names(hole, "1000"));
    Say("missing lattice point:", hole);

    // No lattice at all: four points that share no coordinate with each other
    // declare a four by four grid and fill four of its sixteen places.
    Write("columns  lon lat  vp rho\n"
          "130.1 30.2  8100.0 3300.0\n"
          "131.7 30.9  8110.0 3301.0\n"
          "132.3 31.4  8120.0 3302.0\n"
          "133.8 30.1  8130.0 3303.0\n");
    const std::string scattered = Refused(Format());
    REQUIRE(!scattered.empty());
    Say("scattered points:", scattered);
}

/**
 * @brief Jitter is absorbed, a thousandth of a degree is not.
 *
 * A coordinate written out to six figures and one recomputed from a formula do
 * not agree bit for bit, and believing them makes every such pair a hole in the
 * lattice. A coordinate a thousandth of a degree from its neighbour is a
 * different place, and collapsing the two averages two levels of a model into
 * one. The tolerance is relative to the axis's own extent, which over these
 * sixteen degrees separates the two by four orders of magnitude.
 */
void TestJitterIsAbsorbedAndAThousandthIsNot() {
    Write("columns  lon lat  vp rho\n"
          "130 30  8100.0 3300.0\n"
          "130 31  8110.0 3301.0\n"
          "138 30  8120.0 3302.0\n"
          "138.000000001 31  8130.0 3303.0\n"
          "146 30  8140.0 3304.0\n"
          "146 31  8150.0 3305.0\n");
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE_EQ(static_cast<int>(table.AxisValues(0).size()), 3);
        REQUIRE_NEAR(table.AxisValues(0)[1], 138.0, 1.0e-6);
        REQUIRE_NEAR(At(table, 138.0, 31.0, 0.0), 8130.0, 1.0e-9);
    }

    Write("columns  lon lat  vp rho\n"
          "130 30  8100.0 3300.0\n"
          "130 31  8110.0 3301.0\n"
          "138 30  8120.0 3302.0\n"
          "138.001 31  8130.0 3303.0\n"
          "146 30  8140.0 3304.0\n"
          "146 31  8150.0 3305.0\n");
    const std::string apart = Refused(Format());
    REQUIRE(!apart.empty());
    REQUIRE(Names(apart, "138"));
    REQUIRE(Names(apart, "31"));
    Say("a thousandth of a degree:", apart);
}

// =============================================================================
// Notation
// =============================================================================

/// Fifteen files, one model. None of this can change what a file means, so
/// none of it is allowed to -- and the assertion is equality with the ascending
/// reading rather than the absence of a complaint.
void TestNotationCannotChangeTheMeaning() {
    Write(kAscending);
    const Geo::ColumnTable canonical(kPath, Format());

    // Sorted, whatever the file did.
    REQUIRE_NEAR(canonical.AxisValues(0)[0], 130.5, 1.0e-12);
    REQUIRE_NEAR(canonical.AxisValues(1)[0], 30.5, 1.0e-12);
    REQUIRE_NEAR(canonical.AxisValues(2)[0], 0.0, 1.0e-12);

    struct Notation {
        const char* what;
        const char* text;
    };
    const Notation written[] = {
        {"ascending", kAscending},
        {"shuffled", kShuffled},
        {"reversed", kReversed},
        {"permuted columns", kPermutedColumns},
        {"comments and blanks", kCommentsAndBlanks},
        {"trailing comments", kTrailingComments},
        {"tabs", kTabs},
        {"runs of spaces", kRunsOfSpaces},
        {"commas", kCommas},
        {"exponents", kExponents},
        {"carriage returns", kCarriageReturns},
        {"byte-order mark", kByteOrderMark},
        {"mark and CRLF", kByteOrderMarkAndCarriageReturns},
        {"no trailing newline", kNoTrailingNewline},
        {"header keys first", kKeysFirst},
        {"header keys last", kKeysLast},
    };
    for (const Notation& one : written) {
        Write(one.text);
        const Geo::ColumnTable table(kPath, Format());
        RequireSameModel(canonical, table);
        std::printf("  %-22s equal to the ascending file\n", one.what);
    }
}

// =============================================================================
// The header
// =============================================================================

/// A key the caller declared is handed back as it was written; one it did not
/// is a refusal naming it, since a typo must not be silent and a key this
/// reader does not implement yet looks exactly like one.
void TestTheHeader() {
    Write(kKeysFirst);
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE(table.HeaderValue("latitude") == "geocentric");
        REQUIRE(table.HeaderValue("datum") == "sea level");
        REQUIRE(table.HeaderValue("note").empty());
    }
    Write(kKeysLast);
    {
        const Geo::ColumnTable table(kPath, Format());
        REQUIRE(table.HeaderValue("latitude") == "geocentric");
        REQUIRE(table.HeaderValue("datum") == "sea level");
    }

    // Nothing says what the numbers are.
    Write("130.5 30.5 0.0  8100.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 3301.0\n");
    const std::string none = Refused(Format());
    REQUIRE(!none.empty());
    REQUIRE(Names(none, "columns"));
    Say("no columns line:", none);

    // Two of them say two things.
    Write("columns  lon lat depth  vp rho\n"
          "columns  lon lat depth  vp vs rho\n"
          "130.5 30.5 0.0  8100.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 3301.0\n");
    const std::string twice = Refused(Format());
    REQUIRE(!twice.empty());
    REQUIRE(Names(twice, "columns"));
    Say("two columns lines:", twice);

    Write("latitute geocentric\n"
          "columns  lon lat depth  vp rho\n"
          "130.5 30.5 0.0  8100.0 3300.0\n"
          "131.5 30.5 0.0  8110.0 3301.0\n");
    const std::string typo = Refused(Format());
    REQUIRE(!typo.empty());
    REQUIRE(Names(typo, "latitute"));
    Say("unknown header key:", typo);
}

// =============================================================================
// Values and damage
// =============================================================================

/// A number that is not one. Both spellings survive strtod and neither survives
/// an interpolation, so they are refused where the line they came from is still
/// known.
void TestValuesThatAreNotNumbers() {
    Write("columns  lon lat depth  vp vs rho\n"
          "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
          "131.5 31.5 100000.0  8170.0 4407.0 nan\n");
    const std::string not_a_number = Refused(Format());
    REQUIRE(!not_a_number.empty());
    REQUIRE(Names(not_a_number, "9"));
    Say("NaN on line 9:", not_a_number);

    Write("columns  lon lat depth  vp vs rho\n"
          "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
          "131.5 31.5 100000.0  inf 4407.0 3307.0\n");
    const std::string infinite = Refused(Format());
    REQUIRE(!infinite.empty());
    REQUIRE(Names(infinite, "9"));
    Say("infinity on line 9:", infinite);
}

/**
 * @brief Every kind of damage names the line it is on.
 *
 * A file of two and a half million rows is not a file anyone reads, so a
 * refusal that does not carry the line is a refusal the user cannot use. The
 * fixtures below all put the damage on line nine, and no other number in any of
 * them contains a nine.
 */
void TestDamagedFiles() {
    const std::string absent =
        RefusedAt("no_such_column_table.txt", Format());
    REQUIRE(!absent.empty());
    REQUIRE(Names(absent, "no_such_column_table.txt"));
    Say("absent file:", absent);

    Write("");
    const std::string empty = Refused(Format());
    REQUIRE(!empty.empty());
    Say("empty file:", empty);

    Write("# a header and good intentions\n"
          "columns  lon lat depth  vp vs rho\n");
    const std::string no_rows = Refused(Format());
    REQUIRE(!no_rows.empty());
    Say("no data rows:", no_rows);

    Write("columns  lon lat depth  vp vs rho\n"
          "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
          "131.5 31.5 100000.0  8170.0 4407.0\n");
    const std::string too_few = Refused(Format());
    REQUIRE(!too_few.empty());
    REQUIRE(Names(too_few, "9"));
    Say("too few values, line 9:", too_few);

    Write("columns  lon lat depth  vp vs rho\n"
          "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
          "131.5 31.5 100000.0  8170.0 4407.0 3307.0 2200.0\n");
    const std::string too_many = Refused(Format());
    REQUIRE(!too_many.empty());
    REQUIRE(Names(too_many, "9"));
    Say("too many values, line 9:", too_many);

    Write("columns  lon lat depth  vp vs rho\n"
          "130.5 30.5      0.0  8100.0 4400.0 3300.0\n"
          "130.5 30.5 100000.0  8110.0 4401.0 3301.0\n"
          "130.5 31.5      0.0  8120.0 4402.0 3302.0\n"
          "130.5 31.5 100000.0  8130.0 4403.0 3303.0\n"
          "131.5 30.5      0.0  8140.0 4404.0 3304.0\n"
          "131.5 30.5 100000.0  8150.0 4405.0 3305.0\n"
          "131.5 31.5      0.0  8160.0 4406.0 3306.0\n"
          "131.5 31.5 100000.0  8170.0 4407.0 three_thousand\n");
    const std::string token = Refused(Format());
    REQUIRE(!token.empty());
    REQUIRE(Names(token, "three_thousand"));
    REQUIRE(Names(token, "9"));
    Say("a token that is not a number:", token);

    // Someone's netCDF, handed over as it was downloaded. There is no line to
    // name here and nothing in it is text, so all that is asserted is that it
    // is refused rather than read as a header.
    const char bytes[] = {'\x89', 'H', 'D', 'F', '\r', '\n', '\x1a', '\n',
                          '\x00', '\x00', '\x00', '\xff', '\xfe', '\x00',
                          '\x08', '\x08', '\x00', '\x04'};
    Write(std::string(bytes, sizeof(bytes)));
    const std::string binary = Refused(Format());
    REQUIRE(!binary.empty());
    Say("a binary file:", binary);
}

// =============================================================================
// Interpolation
// =============================================================================

/// On a lattice point the file's own number comes back, not a blend of it with
/// its neighbours. This is what a transposed lattice cannot do.
void TestInterpolationOnALatticePoint() {
    Write(kAscending);
    const Geo::ColumnTable table(kPath, Format());

    const double lons[2] = {130.5, 131.5};
    const double lats[2] = {30.5, 31.5};
    const double depths[2] = {0.0, 100000.0};
    int i = 0;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            for (int c = 0; c < 2; c++) {
                Geo::ColumnTableMiss miss;
                const double vp = Value(
                    table, Coordinate(table, {{"lon", lons[a]},
                                              {"lat", lats[b]},
                                              {"depth", depths[c]}}),
                    "vp", &miss);
                REQUIRE_NEAR(vp, 8100.0 + 10.0 * i, 1.0e-12);
                REQUIRE_NEAR(At(table, lons[a], lats[b], depths[c], "vs"),
                             4400.0 + i, 1.0e-12);
                REQUIRE_NEAR(At(table, lons[a], lats[b], depths[c], "rho"),
                             3300.0 + i, 1.0e-12);
                REQUIRE_EQ(miss.axis, -1);
                i++;
            }
        }
    }
    std::printf("eight lattice points, eight stated values\n");
}

/// At the centre of a cell every corner weighs an eighth, so the reading is
/// their mean. A trilinear interpolation that has lost an axis, or weighted one
/// of them twice, does not land on it.
void TestInterpolationAtACellCentre() {
    Write(kAscending);
    const Geo::ColumnTable table(kPath, Format());

    // (8100 + 8110 + ... + 8170) / 8 = 8135, and the same offset on the others.
    const double vp = At(table, 131.0, 31.0, 50000.0, "vp");
    const double vs = At(table, 131.0, 31.0, 50000.0, "vs");
    const double rho = At(table, 131.0, 31.0, 50000.0, "rho");
    std::printf("cell centre: vp %.4f  vs %.4f  rho %.4f\n", vp, vs, rho);
    REQUIRE_NEAR(vp, 8135.0, 1.0e-9);
    REQUIRE_NEAR(vs, 4403.5, 1.0e-9);
    REQUIRE_NEAR(rho, 3303.5, 1.0e-9);

    // The centre of a face and the middle of an edge are the same statement one
    // and two axes down.
    REQUIRE_NEAR(At(table, 131.0, 31.0, 0.0), 8130.0, 1.0e-9);
    REQUIRE_NEAR(At(table, 131.0, 30.5, 0.0), 8120.0, 1.0e-9);
    REQUIRE_NEAR(At(table, 130.5, 30.5, 50000.0), 8105.0, 1.0e-9);
}

/// f(lon, lat, depth), the field a multilinear interpolation has to reproduce
/// exactly whatever the spacing.
double Linear(double lon, double lat, double depth) {
    return 1000.0 + 10.0 * lon - 7.0 * lat + 0.001 * depth;
}

/**
 * @brief A linear field, on axes spaced the way a published model is.
 *
 * Exactness on a lattice point only says the corners were stored; exactness
 * between them says the weights are the ones the spacing calls for. On an
 * irregular axis a reader that divides by a nominal step instead of by the
 * interval it is in still returns something reasonable everywhere, and it is
 * wrong everywhere but the knots.
 */
void TestALinearFieldIsReproducedExactly() {
    const double lons[3] = {130.0, 131.5, 135.0};
    const double lats[3] = {30.0, 30.25, 34.0};
    const double depths[3] = {0.0, 24400.0, 220000.0};

    std::string text = "columns  lon lat depth  vp rho\n";
    char row[192];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                std::snprintf(row, sizeof(row),
                              "%.17g %.17g %.17g %.17g %.17g\n", lons[i],
                              lats[j], depths[k],
                              Linear(lons[i], lats[j], depths[k]), 3300.0);
                text += row;
            }
        }
    }
    Write(text);
    const Geo::ColumnTable table(kPath, Format());
    REQUIRE_EQ(static_cast<int>(table.Report().points), 27);

    struct Where { double lon, lat, depth; };
    const Where asked[6] = {
        {130.0, 30.0, 0.0},          // a corner
        {131.5, 30.25, 24400.0},     // an interior knot
        {130.7, 30.1, 5000.0},       // the narrow cell
        {134.0, 33.0, 180000.0},     // the wide one
        {133.2, 31.9, 99999.0},      // across the join between them
        {132.75, 30.125, 12200.0},   // the centre of two different cells
    };
    for (const Where& w : asked) {
        const double got = At(table, w.lon, w.lat, w.depth);
        const double want = Linear(w.lon, w.lat, w.depth);
        REQUIRE_NEAR_REL(got, want, 1.0e-12);
    }
    std::printf("a linear field reproduced at six points on irregular axes\n");
}

/// The same statement with one axis, which is the shape a radial model has and
/// the shape that no amount of index arithmetic can permute.
void TestALinearFieldInDepthAlone() {
    Write("columns  depth  vp\n"
          "     0.0  8000.0\n"
          " 24400.0  8048.8\n"
          "220000.0  8440.0\n");
    const Geo::ColumnTable table(kPath, Format());
    REQUIRE_EQ(table.AxisCount(), 1);

    // vp = 8000 + 0.002 * depth, on knots two orders of magnitude apart.
    const double asked[5] = {0.0, 10000.0, 24400.0, 100000.0, 220000.0};
    for (const double depth : asked) {
        const double got =
            Value(table, Coordinate(table, {{"depth", depth}}), "vp");
        REQUIRE_NEAR_REL(got, 8000.0 + 0.002 * depth, 1.0e-12);
    }
    std::printf("a linear field in depth alone, across both intervals\n");
}

/**
 * @brief Outside, it clamps and says on which axis.
 *
 * Refusing here would be wrong for one caller and clamping silently wrong for
 * another: a point above the shallowest level of a model continues that level,
 * a point below the deepest one is a reflector nobody asked for. Which axis is
 * reported is not incidental either -- a point off the map has to hear that
 * rather than that it is also too deep, or the message sends the user looking
 * at their depth range.
 */
void TestOutsideTheLatticeItClampsAndSaysWhere() {
    Write(kAscending);
    const Geo::ColumnTable table(kPath, Format());
    const int lon = table.AxisIndex("lon");
    const int lat = table.AxisIndex("lat");
    const int depth = table.AxisIndex("depth");

    Geo::ColumnTableMiss miss;
    Value(table, Coordinate(table, {{"lon", 131.0}, {"lat", 31.0},
                                    {"depth", 50000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, -1);

    // West of the westernmost column, clamped onto it.
    const double west = Value(
        table, Coordinate(table, {{"lon", 129.0}, {"lat", 31.0},
                                  {"depth", 50000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, lon);
    REQUIRE(!miss.above);
    REQUIRE_NEAR(miss.coordinate, 129.0, 1.0e-12);
    REQUIRE_NEAR(miss.edge, 130.5, 1.0e-12);
    REQUIRE_NEAR(west, At(table, 130.5, 31.0, 50000.0), 1.0e-12);

    Value(table, Coordinate(table, {{"lon", 131.0}, {"lat", 33.0},
                                    {"depth", 50000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, lat);
    REQUIRE(miss.above);
    REQUIRE_NEAR(miss.edge, 31.5, 1.0e-12);

    // Above the shallowest level, which a mesh with relief routinely is: the
    // depth is negative and that is not an error.
    const double up = Value(
        table, Coordinate(table, {{"lon", 131.0}, {"lat", 31.0},
                                  {"depth", -4000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, depth);
    REQUIRE(!miss.above);
    REQUIRE_NEAR(miss.coordinate, -4000.0, 1.0e-12);
    REQUIRE_NEAR(miss.edge, 0.0, 1.0e-12);
    REQUIRE_NEAR(up, At(table, 131.0, 31.0, 0.0), 1.0e-12);

    // Below the deepest one, which the caller refuses -- but it is told, not
    // guessed, and it still gets a number to keep the evaluation defined.
    const double down = Value(
        table, Coordinate(table, {{"lon", 131.0}, {"lat", 31.0},
                                  {"depth", 200000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, depth);
    REQUIRE(miss.above);
    REQUIRE_NEAR(miss.edge, 100000.0, 1.0e-12);
    REQUIRE_NEAR(down, At(table, 131.0, 31.0, 100000.0), 1.0e-12);

    // Outside laterally and below the deepest level at once. The lateral axis
    // is declared first, so that is what is reported.
    Value(table, Coordinate(table, {{"lon", 129.0}, {"lat", 31.0},
                                    {"depth", 200000.0}}), "vp", &miss);
    REQUIRE_EQ(miss.axis, lon);
    REQUIRE_NEAR(miss.edge, 130.5, 1.0e-12);
    std::printf("clamped on each of three axes, and the first one reported\n");
}

// =============================================================================
// The report
// =============================================================================

/**
 * @brief What was loaded, stated so that a person can see it.
 *
 * The errors this format cannot detect are the ones where every number is
 * plausible and the labels are wrong, and a range per column is where a swapped
 * lon and lat becomes a latitude of 130 in front of somebody.
 */
void TestTheReport() {
    Write(kAscending);
    const Geo::ColumnTable table(kPath, Format());
    const Geo::ColumnTableReport& report = table.Report();

    REQUIRE(report.path == std::string(kPath));
    REQUIRE(table.Path() == std::string(kPath));
    REQUIRE_EQ(static_cast<int>(report.points), 8);

    REQUIRE_EQ(static_cast<int>(report.axes.size()), table.AxisCount());
    for (int k = 0; k < table.AxisCount(); k++) {
        const Geo::ColumnTableAxisReport& axis =
            report.axes[static_cast<std::size_t>(k)];
        REQUIRE(axis.name == table.AxisName(k));
        REQUIRE_EQ(axis.count, static_cast<int>(table.AxisValues(k).size()));
        REQUIRE_NEAR(axis.first, table.AxisValues(k).front(), 1.0e-12);
        REQUIRE_NEAR(axis.last, table.AxisValues(k).back(), 1.0e-12);
        REQUIRE(axis.first <= axis.last);
        std::printf("  %-6s %2d  %12.4f .. %12.4f\n", axis.name.c_str(),
                    axis.count, axis.first, axis.last);
    }
    REQUIRE_NEAR(report.axes[0].first, 130.5, 1.0e-12);
    REQUIRE_NEAR(report.axes[1].last, 31.5, 1.0e-12);
    REQUIRE_NEAR(report.axes[2].last, 100000.0, 1.0e-12);

    REQUIRE_EQ(static_cast<int>(report.fields.size()), table.FieldCount());
    const double least[3] = {8100.0, 4400.0, 3300.0};
    const double greatest[3] = {8170.0, 4407.0, 3307.0};
    for (int k = 0; k < table.FieldCount(); k++) {
        const Geo::ColumnTableFieldReport& field =
            report.fields[static_cast<std::size_t>(k)];
        REQUIRE(field.name == table.FieldName(k));
        REQUIRE_NEAR(field.min, least[k], 1.0e-12);
        REQUIRE_NEAR(field.max, greatest[k], 1.0e-12);
        std::printf("  %-6s     %12.4f .. %12.4f\n", field.name.c_str(),
                    field.min, field.max);
    }

    // The counts are the lattice, so a caller checking coverage can multiply
    // them out and get the number of rows the file had to carry.
    int points = 1;
    for (const Geo::ColumnTableAxisReport& axis : report.axes) {
        points *= axis.count;
    }
    REQUIRE_EQ(points, static_cast<int>(report.points));
}

/// A table rebuilt from another's image, over that table's values without a
/// copy, is the same model: the lattice, the header, the report and every
/// lookup, to the bit. The solver shares a model between the ranks of a node
/// this way, so a field lost from the image is a rank answering differently.
void TestTheImageRebuildsTheTable() {
    Write("latitude geocentric\n" +
          std::string(kAscending));
    const Geo::ColumnTable read(kPath, Format());
    auto held = std::make_shared<int>(0);
    const Geo::ColumnTable rebuilt(read.Image(), read.Values(), held);

    RequireSameModel(read, rebuilt);
    REQUIRE(rebuilt.Values() == read.Values());
    REQUIRE(rebuilt.PointCount() == read.PointCount());
    REQUIRE(rebuilt.HeaderValue("latitude") == "geocentric");
    REQUIRE(rebuilt.HeaderValue("note").empty());
    REQUIRE(rebuilt.Path() == read.Path());
    for (int k = 0; k < read.FieldCount(); k++) {
        REQUIRE(rebuilt.FieldName(k) == read.FieldName(k));
        REQUIRE(rebuilt.Report().fields[static_cast<std::size_t>(k)].max ==
                read.Report().fields[static_cast<std::size_t>(k)].max);
    }
    REQUIRE(rebuilt.Report().points == read.Report().points);
    REQUIRE(rebuilt.Report().axes.size() == read.Report().axes.size());

    // The table keeps what keeps its values alive, and lets go with it.
    REQUIRE_EQ(static_cast<int>(held.use_count()), 2);
    {
        Geo::ColumnTable moved(read.Image(), read.Values(), held);
        Geo::ColumnTable there(std::move(moved));
        REQUIRE(there.Values() == read.Values());
        REQUIRE_EQ(static_cast<int>(held.use_count()), 3);
    }
    REQUIRE_EQ(static_cast<int>(held.use_count()), 2);

    // A table that read its file keeps its values through a move: they are
    // its own buffer, and a moved vector keeps the buffer.
    Geo::ColumnTable own(kPath, Format());
    const double* values = own.Values();
    Geo::ColumnTable moved(std::move(own));
    REQUIRE(moved.Values() == values);
    RequireSameModel(read, moved);

    // A truncated image is refused rather than read past its end.
    std::vector<char> image = read.Image();
    image.resize(image.size() / 2);
    bool refused = false;
    try {
        Geo::ColumnTable broken(image, read.Values(), held);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    REQUIRE(refused);
}

}  // namespace

int main() {
    TestTheColumnsDecideTheSystem();
    TestTheTwoVerticalsAgree();
    TestCoordinatesThatFitNoSystem();
    TestDegenerateDimensions();
    TestTheFieldsItAccepts();
    TestTheFieldsItRefuses();
    TestTheLatticeItRecovers();
    TestTheLatticeItRefuses();
    TestJitterIsAbsorbedAndAThousandthIsNot();
    TestNotationCannotChangeTheMeaning();
    TestTheHeader();
    TestValuesThatAreNotNumbers();
    TestDamagedFiles();
    TestInterpolationOnALatticePoint();
    TestInterpolationAtACellCentre();
    TestALinearFieldIsReproducedExactly();
    TestALinearFieldInDepthAlone();
    TestOutsideTheLatticeItClampsAndSaysWhere();
    TestTheReport();
    TestTheImageRebuildsTheTable();
    std::remove(kPath);
    return 0;
}
