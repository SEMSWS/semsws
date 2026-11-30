// SPDX-License-Identifier: GPL-3.0-or-later
// material_by_attribute_test — the one table format that is not a lattice.
//
// `format: by_attribute` stays on its own reader on purpose: a row is a
// key/value pair and not a point, so a `ColumnTable` would interpolate between
// two unrelated materials for an attribute that is not in the file.
//
// Three refusals:
//
//   - a duplicated attribute;
//   - a row whose column count differs from the header's;
//   - values that are not a material -- the physics the grid readers refuse.
//
// A unit mistake is not among them, and that is deliberate. `vp` in km/s is
// warned about where a warning has somewhere to go; a guess about what the
// author meant may not reject a file.

#include "material/isotropic/IsotropicIO.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

const char* kPath = "material_by_attribute_test.txt";

void Write(const std::string& text) {
    std::ofstream out(kPath, std::ios::binary);
    out << text;
}

/// Why a file is refused, or empty when it loads. The reader refuses by
/// throwing std::invalid_argument (config/ConfigError.hpp).
std::string Refusal(const std::string& path, bool elastic, bool read_q) {
    std::vector<IsotropicBand> entries;
    try {
        ReadIsotropicAttributeMaterial(path, elastic, 3, entries, read_q);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

/// Whether an elastic file loads, with the Q columns wanted or not.
bool ReadsElastic(const std::string& text, bool read_q) {
    Write(text);
    return Refusal(kPath, /*elastic=*/true, read_q).empty();
}

bool ReadsAcoustic(const std::string& text, bool read_q) {
    Write(text);
    return Refusal(kPath, /*elastic=*/false, read_q).empty();
}

std::vector<IsotropicBand> ElasticEntries(
        const std::string& text, bool read_q) {
    Write(text);
    std::vector<IsotropicBand> entries;
    ReadIsotropicAttributeMaterial(kPath, /*elastic=*/true, 3, entries, read_q);
    return entries;
}

// The shape the two shipped examples are in: six columns, read both ways.
const char* kTwoLayers =
    "# attribute  vp  vs  rho  qkappa  qmu\n"
    "1  6000.0  3500.0  2700.0  9999.0  9999.0\n"
    "2  3000.0  2000.0  2200.0    50.0    50.0\n";

void TestTheShippedExamplesStillLoad() {
    // Both ways round, because the same file is read with attenuation on and
    // off and the two readings must agree about what is in it.
    for (bool read_q : {false, true}) {
        const auto entries = ElasticEntries(kTwoLayers, read_q);
        REQUIRE(entries.size() == 2u);
        REQUIRE(entries[0].attribute == 1);
        REQUIRE_NEAR(entries[0].vp, 6000.0, 1.0e-9);
        REQUIRE_NEAR(entries[1].vs, 2000.0, 1.0e-9);
    }

    // Q reaches the entry only when it is wanted; the unread row keeps the
    // "unspecified" default rather than a number nothing asked for.
    REQUIRE_NEAR(ElasticEntries(kTwoLayers, true)[1].Qmu, 50.0, 1.0e-9);
    REQUIRE(ElasticEntries(kTwoLayers, false)[1].Qmu == 0.0);

    // Rows in any order, comments and blank lines anywhere: the key is on the
    // row, so none of that can change what the file means.
    const auto shuffled = ElasticEntries(
        "\n# the second layer first\n"
        "2  3000.0  2000.0  2200.0    50.0    50.0\n"
        "\n"
        "1  6000.0  3500.0  2700.0  9999.0  9999.0\n", true);
    REQUIRE(shuffled.size() == 2u);
    REQUIRE(shuffled[0].attribute == 2);

    // The acoustic twin, without the shear column.
    REQUIRE(ReadsAcoustic("1  1500.0  1020.0  9999.0\n"
                          "2  1480.0  1000.0  9999.0\n", true));
    REQUIRE(ReadsAcoustic("1  1500.0  1020.0\n"
                          "2  1480.0  1000.0\n", false));
}

void TestAnAttributeGivenTwiceIsRefused() {
    // Two materials for one key. The builder's map took the last one, so which
    // of the two ran depended on the order of rows in a format whose whole
    // property is that row order does not matter.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0\n"
                          "2  3000.0  2000.0  2200.0\n"
                          "1  4000.0  2300.0  2400.0\n", false));

    // Including the case that looks harmless: the same numbers twice. It is
    // still a file that says one thing two ways, and the reader cannot tell
    // that from the case above without deciding that equal is intended.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0\n"
                          "1  6000.0  3500.0  2700.0\n", false));

    REQUIRE(!ReadsAcoustic("1  1500.0  1020.0\n"
                           "1  1480.0  1000.0\n", false));
}

void TestARowIsFourNumbersOrSix() {
    // Five: one Q column, which is neither form. Read without attenuation the
    // old count was 4, so this loaded and the fifth number went nowhere.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  9999.0\n", false));
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  9999.0\n", true));

    // Seven: a file carrying a column this reader does not know. Dropping it
    // in silence is how an anisotropic parameter or a second density becomes a
    // model nobody wrote.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  9999.0  9999.0  1.0\n",
                          false));

    // Three: a row short of its density, which the old count refused only
    // because 3 < 4 -- and would have accepted as `attribute vp vs` had the
    // form been one number wider.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0\n", false));

    // Attenuation on and no Q columns: nothing decides Q, so it is refused
    // rather than defaulted.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0\n", true));
    REQUIRE(!ReadsAcoustic("1  1500.0  1020.0\n", true));

    // And the acoustic shapes.
    REQUIRE(!ReadsAcoustic("1  1500.0  1020.0  9999.0  9999.0\n", false));
    REQUIRE(!ReadsAcoustic("1  1500.0\n", false));
}

void TestValuesThatAreNotAMaterial() {
    REQUIRE(!ReadsElastic("1  0.0  0.0  2700.0\n", false));
    REQUIRE(!ReadsElastic("1  -6000.0  3500.0  2700.0\n", false));
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  0.0\n", false));
    REQUIRE(!ReadsElastic("1  6000.0  -1.0  2700.0\n", false));

    // A negative bulk modulus is not a solid.
    REQUIRE(!ReadsElastic("1  3000.0  3500.0  2700.0\n", false));
    REQUIRE(!ReadsElastic("1  3300.0  3000.0  2700.0\n", false));   // 1.1 < 1.1547 in 3D
    REQUIRE(ReadsElastic("1  3500.0  3000.0  2700.0\n", false));    // lambda < 0, K > 0

    // Q of zero is a wave with no energy left before it has gone anywhere; a
    // model with no attenuation writes 9999. Checked on the row that carries
    // the columns, whether or not this reading wants them -- the same file is
    // read both ways.
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  9999.0  0.0\n", true));
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  9999.0  0.0\n", false));
    REQUIRE(!ReadsElastic("1  6000.0  3500.0  2700.0  -1.0  9999.0\n", true));
    REQUIRE(!ReadsAcoustic("1  1500.0  1020.0  0.0\n", true));

    // Water is a shear velocity of zero and is a material. Whether a band may
    // be fluid is the band's question, asked where the band is known.
    REQUIRE(ReadsElastic("1  1500.0  0.0  1020.0\n", false));

    // Soil shears at 50 to 150 m/s. It is not a unit mistake and is not
    // refused; refusing it once rejected a correct SI shallow model.
    REQUIRE(ReadsElastic("1  1800.0  80.0  1900.0\n", false));

    // Nor is a file that really is in km/s refused here. The by_attribute path
    // has no warning sink, and a refusal is not the answer to a guess.
    REQUIRE(ReadsElastic("1  6.0  3.5  2.7\n", false));
}

void TestAnEmptyFileAndAMissingOne() {
    REQUIRE(!ReadsElastic("# nothing but a comment\n", false));
    REQUIRE(!ReadsElastic("", false));
    Write("");
    REQUIRE(Refusal(kPath, true, false)
            == std::string("No attribute material data found in: ") + kPath);

    // The message the run stops with, unchanged from when the reader printed
    // it itself and returned false.
    const char* missing = "material_by_attribute_test_no_such_file.txt";
    REQUIRE(Refusal(missing, /*elastic=*/true, false)
            == std::string("Cannot open isotropic elastic attribute material file: ") + missing);
}

}  // namespace

/// A first line `columns ...` names the columns, in any order, as the
/// anisotropic table does; the same file read by position gives the same.
void TestNamedColumnsInAnyOrder() {
    const auto fixed = ElasticEntries(kTwoLayers, true);
    const auto named = ElasticEntries(
        "# the same two layers, columns named\n"
        "columns qmu rho attribute vs qkappa vp\n"
        "9999.0  2700.0  1  3500.0  9999.0  6000.0\n"
        "50.0    2200.0  2  2000.0    50.0  3000.0\n", true);
    REQUIRE(named.size() == fixed.size());
    for (size_t i = 0; i < named.size(); i++) {
        REQUIRE(named[i].attribute == fixed[i].attribute);
        REQUIRE(named[i].vp == fixed[i].vp);
        REQUIRE(named[i].vs == fixed[i].vs);
        REQUIRE(named[i].rho == fixed[i].rho);
        REQUIRE(named[i].Qkappa == fixed[i].Qkappa);
        REQUIRE(named[i].Qmu == fixed[i].Qmu);
    }
    // Without Q columns: fine without attenuation, refused with it.
    REQUIRE(ReadsElastic("columns attribute rho vp vs\n1 2700 6000 3500\n", false));
    REQUIRE(!ReadsElastic("columns attribute rho vp vs\n1 2700 6000 3500\n", true));
    // A fluid's table names no vs.
    REQUIRE(ReadsAcoustic("columns rho attribute vp\n1020 1 1500\n", false));
    // A name that is not a column of the table, one named twice, a required
    // one missing, half of the Q pair, a row of the wrong length.
    REQUIRE(!ReadsElastic("columns attribute vp vs rho density\n1 6000 3500 2700 1\n", false));
    REQUIRE(!ReadsElastic("columns attribute vp vp rho\n1 6000 3500 2700\n", false));
    REQUIRE(!ReadsElastic("columns attribute vp rho\n1 6000 2700\n", false));
    REQUIRE(!ReadsElastic("columns attribute vp vs rho qkappa\n1 6000 3500 2700 50\n", false));
    REQUIRE(!ReadsElastic("columns attribute vp vs rho\n1 6000 3500\n", false));
    REQUIRE(!ReadsAcoustic("columns attribute vp vs rho\n1 1500 0 1020\n", false));
}

int main() {
    TestTheShippedExamplesStillLoad();
    TestAnAttributeGivenTwiceIsRefused();
    TestARowIsFourNumbersOrSix();
    TestValuesThatAreNotAMaterial();
    TestAnEmptyFileAndAMissingOne();
    TestNamedColumnsInAnyOrder();
    std::remove(kPath);
    std::printf("material_by_attribute_test: all checks passed\n");
    return 0;
}
