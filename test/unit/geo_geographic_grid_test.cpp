// SPDX-License-Identifier: GPL-3.0-or-later
// geo_geographic_grid_test — a lattice of numbers read as a piece of the
// planet.
//
// Everything asserted here is a question the table underneath cannot answer and
// a wrong answer to which leaves the file loading, the run finishing and the
// seismograms plausible. Whether 190 and -170 are one meridian decides whether a
// model across the date line is one region or two with the Pacific interpolated
// through the hole between them. Whether an axis that stops at 89.5 stops at the
// pole decides whether the top of a global mesh is inside the model. Which of
// the two latitudes a file is drawn on moves it 21 km north or south, always the
// same way, and nothing in the numbers says which. So the assertions are that
// two spellings of one region agree at every probe point, that a value crossing
// the date line moves by a hundredth of what a broken seam would move it by, and
// that the geocentric reading differs from the geographic one by the 0.19
// degrees the ellipsoid says and in the direction it says.

#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeographicGrid.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

const char* kPath = "geographic_grid_test.txt";

void Write(const std::string& text) {
    std::ofstream out(kPath, std::ios::binary);
    out << text;
}

// =============================================================================
// Reading a grid the way a caller has to
// =============================================================================

/// A geographic latitude, which is what a map, a bulletin and a station file
/// carry and therefore what most of these probes are written in.
Geo::GeographicSample At(const Geo::GeographicGrid& grid, double lat_deg,
                         double lon_deg, double depth = 0.0) {
    return grid.At(Geo::Latitude::Geographic(lat_deg), lon_deg, depth);
}

/// The same probe in the frame a mesh node gives, since a direction from the
/// centre is geocentric and the conversion is the thing being tested twice.
Geo::GeographicSample AtGeocentric(const Geo::GeographicGrid& grid,
                                   double lat_deg, double lon_deg,
                                   double depth = 0.0) {
    return grid.At(Geo::Latitude::Geocentric(lat_deg), lon_deg, depth);
}

/// What a refusal said, or empty when the file was accepted. Only
/// std::invalid_argument is caught: refusing for another reason is refusing for
/// the wrong reason, and letting that one escape says so.
std::string Refused(const std::string& text,
                    const Geo::GeographicGridOptions& options =
                        Geo::GeographicGridOptions()) {
    Write(text);
    try {
        const Geo::GeographicGrid grid(kPath, options);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return std::string();
}

/**
 * @brief A band as the layer above states one.
 *
 * Named the way a refusal has to quote it, since the file is the same file for
 * every band that reads it and a message naming only the path tells a user with
 * five entries which one to look at with a probability of one in five. Elastic
 * and not attenuating unless a case says otherwise, that being what a band is
 * before anybody turns anything on.
 */
Geo::GeographicBandRequirement Band(bool elastic = true,
                                    bool attenuation = false) {
    Geo::GeographicBandRequirement band;
    band.band = "attribute 5";
    band.elastic = elastic;
    band.attenuation = attenuation;
    return band;
}

/// What a band's check said, or empty when the file will do for it. Narrow for
/// the same reason Refused is: refusing for another reason is refusing for the
/// wrong one.
std::string RefusedBand(const Geo::GeographicGrid& grid,
                        const Geo::GeographicBandRequirement& band) {
    try {
        grid.CheckBand(band);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return std::string();
}

bool Names(const std::string& message, const char* what) {
    return message.find(what) != std::string::npos;
}

bool AnyNames(const std::vector<std::string>& lines, const char* what) {
    for (const std::string& line : lines) {
        if (Names(line, what)) { return true; }
    }
    return false;
}

/// Report what was refused or warned about and what was said, so that a run of
/// this test reads as the catalogue of messages a user will actually meet.
void Say(const char* what, const std::string& message) {
    std::printf("  %-30s %s\n", what, message.c_str());
}

void SayEach(const char* what, const std::vector<std::string>& lines) {
    for (const std::string& line : lines) { Say(what, line); }
}

/**
 * @brief Two readings of one model, agreeing on everything a lookup returns.
 *
 * Equality rather than closeness: two spellings of a region are either the same
 * model or they are not, and a seam that is half a cell out still interpolates,
 * still returns velocities in the right range, and is wrong by a whole cell only
 * where somebody happens to look.
 */
void RequireSameSample(const Geo::GeographicSample& a,
                       const Geo::GeographicSample& b) {
    REQUIRE(a.vp == b.vp);
    REQUIRE(a.vs == b.vs);
    REQUIRE(a.rho == b.rho);
    REQUIRE(a.qkappa == b.qkappa);
    REQUIRE(a.qmu == b.qmu);
    REQUIRE_EQ(static_cast<int>(a.miss), static_cast<int>(b.miss));
}

// =============================================================================
// The fixtures
// =============================================================================

/// A chunk over Kyushu, three by three by two, with vp linear in all three
/// coordinates so that every reading between the knots is arithmetic anybody
/// can check: vp = 8000 + 100 (lon - 130) + 10 (lat - 30) + depth / 1000.
const char* kRegional =
    "columns  lon lat depth  vp vs rho\n"
    "130 30      0  8000.0 4400.0 3300.0\n"
    "130 30 100000  8100.0 4400.0 3300.0\n"
    "130 31      0  8010.0 4400.0 3300.0\n"
    "130 31 100000  8110.0 4400.0 3300.0\n"
    "130 32      0  8020.0 4400.0 3300.0\n"
    "130 32 100000  8120.0 4400.0 3300.0\n"
    "131 30      0  8100.0 4400.0 3300.0\n"
    "131 30 100000  8200.0 4400.0 3300.0\n"
    "131 31      0  8110.0 4400.0 3300.0\n"
    "131 31 100000  8210.0 4400.0 3300.0\n"
    "131 32      0  8120.0 4400.0 3300.0\n"
    "131 32 100000  8220.0 4400.0 3300.0\n"
    "132 30      0  8200.0 4400.0 3300.0\n"
    "132 30 100000  8300.0 4400.0 3300.0\n"
    "132 31      0  8210.0 4400.0 3300.0\n"
    "132 31 100000  8310.0 4400.0 3300.0\n"
    "132 32      0  8220.0 4400.0 3300.0\n"
    "132 32 100000  8320.0 4400.0 3300.0\n";

/// The same model to the metre, written in the spelling that does not depend on
/// anybody's surface. 6371000 is the reference radius itself, i.e. depth zero:
/// a model reaching its own datum exactly has to be accepted, since an
/// off-by-one there refuses every file that starts at sea level.
const char* kRegionalByRadius =
    "columns  lon lat radius  vp vs rho\n"
    "130 30 6371000  8000.0 4400.0 3300.0\n"
    "130 30 6271000  8100.0 4400.0 3300.0\n"
    "130 31 6371000  8010.0 4400.0 3300.0\n"
    "130 31 6271000  8110.0 4400.0 3300.0\n"
    "130 32 6371000  8020.0 4400.0 3300.0\n"
    "130 32 6271000  8120.0 4400.0 3300.0\n"
    "131 30 6371000  8100.0 4400.0 3300.0\n"
    "131 30 6271000  8200.0 4400.0 3300.0\n"
    "131 31 6371000  8110.0 4400.0 3300.0\n"
    "131 31 6271000  8210.0 4400.0 3300.0\n"
    "131 32 6371000  8120.0 4400.0 3300.0\n"
    "131 32 6271000  8220.0 4400.0 3300.0\n"
    "132 30 6371000  8200.0 4400.0 3300.0\n"
    "132 30 6271000  8300.0 4400.0 3300.0\n"
    "132 31 6371000  8210.0 4400.0 3300.0\n"
    "132 31 6271000  8310.0 4400.0 3300.0\n"
    "132 32 6371000  8220.0 4400.0 3300.0\n"
    "132 32 6271000  8320.0 4400.0 3300.0\n";

/// The same chunk carrying both quality factors, two orders of magnitude apart
/// the way a real pair is -- qkappa in the tens of thousands because the mantle
/// barely attenuates in compression, qmu in the hundreds because it does in
/// shear. Nothing but the size separates the two columns, so a reading that has
/// them the wrong way round is 57823 where 600 belongs and a model with almost
/// no shear attenuation anywhere.
const char* kRegionalWithQ =
    "columns  lon lat depth  vp vs rho qkappa qmu\n"
    "130 30      0  8000.0 4400.0 3300.0 57823.0 600.0\n"
    "130 30 100000  8100.0 4400.0 3300.0 57823.0 700.0\n"
    "130 31      0  8010.0 4400.0 3300.0 57823.0 600.0\n"
    "130 31 100000  8110.0 4400.0 3300.0 57823.0 700.0\n"
    "131 30      0  8100.0 4400.0 3300.0 57823.0 600.0\n"
    "131 30 100000  8200.0 4400.0 3300.0 57823.0 700.0\n"
    "131 31      0  8110.0 4400.0 3300.0 57823.0 600.0\n"
    "131 31 100000  8210.0 4400.0 3300.0 57823.0 700.0\n";

/// The same chunk with no shear velocity in it at all, which is what a model of
/// the outer core is and what a file written for an acoustic run looks like.
/// Nothing about it is wrong until a band that needs two moduli is given it.
const char* kRegionalWithoutVs =
    "columns  lon lat depth  vp rho\n"
    "130 30      0  8000.0 3300.0\n"
    "130 30 100000  8100.0 3300.0\n"
    "130 31      0  8010.0 3300.0\n"
    "130 31 100000  8110.0 3300.0\n"
    "131 30      0  8100.0 3300.0\n"
    "131 30 100000  8200.0 3300.0\n"
    "131 31      0  8110.0 3300.0\n"
    "131 31 100000  8210.0 3300.0\n";

/// Water over rock, written as one model: `vs` is nought in the top level and
/// 4400 in the one under it. A legitimate file -- the load takes it, and an
/// acoustic band reads it -- and a solid with no rigidity on an elastic one.
const char* kRegionalWithAnOceanOnTop =
    "columns  lon lat depth  vp vs rho\n"
    "130 30      0  1500.0    0.0 1020.0\n"
    "130 30 100000  8000.0 4400.0 3300.0\n"
    "130 31      0  1500.0    0.0 1020.0\n"
    "130 31 100000  8010.0 4400.0 3300.0\n"
    "131 30      0  1500.0    0.0 1020.0\n"
    "131 30 100000  8100.0 4400.0 3300.0\n"
    "131 31      0  1500.0    0.0 1020.0\n"
    "131 31 100000  8110.0 4400.0 3300.0\n";

/// Global on cell centres: four columns 90 degrees apart, so the span is 270
/// and one more step closes the circle. Latitude stops half a cell short of both
/// poles, which is where every global dataset drawn on cells stops, and vp is
/// linear in latitude alone -- vp = 8000 + (lat + 89.5).
const char* kGlobalCentres =
    "columns  lon lat  vp rho\n"
    "-135.0  -89.5  8000.0 3300.0\n"
    "-135.0  -45.0  8044.5 3300.0\n"
    "-135.0    0.0  8089.5 3300.0\n"
    "-135.0   45.0  8134.5 3300.0\n"
    "-135.0   89.5  8179.0 3300.0\n"
    " -45.0  -89.5  8000.0 3300.0\n"
    " -45.0  -45.0  8044.5 3300.0\n"
    " -45.0    0.0  8089.5 3300.0\n"
    " -45.0   45.0  8134.5 3300.0\n"
    " -45.0   89.5  8179.0 3300.0\n"
    "  45.0  -89.5  8000.0 3300.0\n"
    "  45.0  -45.0  8044.5 3300.0\n"
    "  45.0    0.0  8089.5 3300.0\n"
    "  45.0   45.0  8134.5 3300.0\n"
    "  45.0   89.5  8179.0 3300.0\n"
    " 135.0  -89.5  8000.0 3300.0\n"
    " 135.0  -45.0  8044.5 3300.0\n"
    " 135.0    0.0  8089.5 3300.0\n"
    " 135.0   45.0  8134.5 3300.0\n"
    " 135.0   89.5  8179.0 3300.0\n";

/// The same four columns with vp linear in longitude instead, so that the cell
/// straddling the date line has a slope to be measured across.
const char* kGlobalLongitude =
    "columns  lon lat  vp rho\n"
    "-135.0   30.0  8000.0 3300.0\n"
    "-135.0   40.0  8000.0 3300.0\n"
    " -45.0   30.0  8100.0 3300.0\n"
    " -45.0   40.0  8100.0 3300.0\n"
    "  45.0   30.0  8200.0 3300.0\n"
    "  45.0   40.0  8200.0 3300.0\n"
    " 135.0   30.0  8300.0 3300.0\n"
    " 135.0   40.0  8300.0 3300.0\n";

/// Three of the four columns. The span is 180 and one more step is 270, so the
/// remaining half of the planet is a hole in the map and not a seam.
const char* kThreeQuartersOfTheWay =
    "columns  lon lat  vp rho\n"
    "-135.0   30.0  8000.0 3300.0\n"
    "-135.0   40.0  8000.0 3300.0\n"
    " -45.0   30.0  8090.0 3300.0\n"
    " -45.0   40.0  8090.0 3300.0\n"
    "  45.0   30.0  8180.0 3300.0\n"
    "  45.0   40.0  8180.0 3300.0\n";

/// Global on cell edges, reaching the poles themselves. Every longitude at
/// latitude 90 is the same point on the ground, and here they all say so.
const char* kGlobalEdges =
    "columns  lon lat  vp rho\n"
    "-135.0  -90.0  8000.0 3300.0\n"
    "-135.0    0.0  8100.0 3300.0\n"
    "-135.0   90.0  8200.0 3300.0\n"
    " -45.0  -90.0  8000.0 3300.0\n"
    " -45.0    0.0  8100.0 3300.0\n"
    " -45.0   90.0  8200.0 3300.0\n"
    "  45.0  -90.0  8000.0 3300.0\n"
    "  45.0    0.0  8100.0 3300.0\n"
    "  45.0   90.0  8200.0 3300.0\n"
    " 135.0  -90.0  8000.0 3300.0\n"
    " 135.0    0.0  8100.0 3300.0\n"
    " 135.0   90.0  8200.0 3300.0\n";

/// The same file with the north pole given four different velocities. Nothing
/// about it is ambiguous -- the lattice is complete and every number is a
/// plausible mantle velocity -- so it is loaded, and the only thing that keeps
/// the user from believing a model with a 30 m/s discontinuity at a single point
/// is being told.
const char* kGlobalEdgesDisagreeing =
    "columns  lon lat  vp rho\n"
    "-135.0  -90.0  8000.0 3300.0\n"
    "-135.0    0.0  8100.0 3300.0\n"
    "-135.0   90.0  8200.0 3300.0\n"
    " -45.0  -90.0  8000.0 3300.0\n"
    " -45.0    0.0  8100.0 3300.0\n"
    " -45.0   90.0  8210.0 3300.0\n"
    "  45.0  -90.0  8000.0 3300.0\n"
    "  45.0    0.0  8100.0 3300.0\n"
    "  45.0   90.0  8220.0 3300.0\n"
    " 135.0  -90.0  8000.0 3300.0\n"
    " 135.0    0.0  8100.0 3300.0\n"
    " 135.0   90.0  8230.0 3300.0\n";

/// A region east of Japan written as one run past 180, the way a model cut out
/// of a global inversion usually comes.
const char* kAcrossTheDateLine =
    "columns  lon lat  vp rho\n"
    " 170.0   30.0  8000.0 3300.0\n"
    " 170.0   40.0  8000.0 3300.0\n"
    " 175.0   30.0  8050.0 3300.0\n"
    " 175.0   40.0  8050.0 3300.0\n"
    " 180.0   30.0  8100.0 3300.0\n"
    " 180.0   40.0  8100.0 3300.0\n"
    " 185.0   30.0  8150.0 3300.0\n"
    " 185.0   40.0  8150.0 3300.0\n"
    " 190.0   30.0  8200.0 3300.0\n"
    " 190.0   40.0  8200.0 3300.0\n";

/// The same region, same values, written the way a file folded into (-180, 180]
/// comes: two blocks at opposite ends of the number line. Folding and sorting is
/// all it takes to turn this into a 340 degree model of the Pacific with the
/// region it is actually about at its two edges.
const char* kAcrossTheDateLineSplit =
    "columns  lon lat  vp rho\n"
    " 170.0   30.0  8000.0 3300.0\n"
    " 170.0   40.0  8000.0 3300.0\n"
    " 175.0   30.0  8050.0 3300.0\n"
    " 175.0   40.0  8050.0 3300.0\n"
    " 180.0   30.0  8100.0 3300.0\n"
    " 180.0   40.0  8100.0 3300.0\n"
    "-175.0   30.0  8150.0 3300.0\n"
    "-175.0   40.0  8150.0 3300.0\n"
    "-170.0   30.0  8200.0 3300.0\n"
    "-170.0   40.0  8200.0 3300.0\n";

/// A region over the Greenwich meridian written on 0 ... 360, which is what
/// every netCDF grid and most published models use.
const char* kAcrossThePrimeMeridian =
    "columns  lon lat  vp rho\n"
    " 350.0   30.0  8000.0 3300.0\n"
    " 350.0   40.0  8000.0 3300.0\n"
    " 355.0   30.0  8050.0 3300.0\n"
    " 355.0   40.0  8050.0 3300.0\n"
    "   0.0   30.0  8100.0 3300.0\n"
    "   0.0   40.0  8100.0 3300.0\n"
    "   5.0   30.0  8150.0 3300.0\n"
    "   5.0   40.0  8150.0 3300.0\n"
    "  10.0   30.0  8200.0 3300.0\n"
    "  10.0   40.0  8200.0 3300.0\n";

/// Half of it on one convention and half on the other, which is what happens
/// when two files are concatenated. 350 and -10 are the same meridian carrying
/// two velocities, and nothing chooses between them.
const char* kMixedLongitudeConventions =
    "columns  lon lat  vp rho\n"
    " 350.0   30.0  8000.0 3300.0\n"
    " 350.0   40.0  8000.0 3300.0\n"
    " 355.0   30.0  8050.0 3300.0\n"
    " 355.0   40.0  8050.0 3300.0\n"
    "   0.0   30.0  8100.0 3300.0\n"
    "   0.0   40.0  8100.0 3300.0\n"
    "   5.0   30.0  8150.0 3300.0\n"
    "   5.0   40.0  8150.0 3300.0\n"
    " -10.0   30.0  8000.0 3300.0\n"
    " -10.0   40.0  8000.0 3300.0\n";

/// vp = 8000 + 100 (lat - 45), so a reading states the latitude it was taken at
/// to a hundredth of a degree. Three files of identical numbers follow, and the
/// only thing separating them is one header line.
const char* kOnGeographicLatitude =
    "latitude geographic\n"
    "columns  lon lat  vp rho\n"
    " 130.0   40.0  7500.0 3300.0\n"
    " 130.0   45.0  8000.0 3300.0\n"
    " 130.0   50.0  8500.0 3300.0\n"
    " 131.0   40.0  7500.0 3300.0\n"
    " 131.0   45.0  8000.0 3300.0\n"
    " 131.0   50.0  8500.0 3300.0\n";

const char* kOnGeocentricLatitude =
    "latitude geocentric\n"
    "columns  lon lat  vp rho\n"
    " 130.0   40.0  7500.0 3300.0\n"
    " 130.0   45.0  8000.0 3300.0\n"
    " 130.0   50.0  8500.0 3300.0\n"
    " 131.0   40.0  7500.0 3300.0\n"
    " 131.0   45.0  8000.0 3300.0\n"
    " 131.0   50.0  8500.0 3300.0\n";

const char* kOnUnstatedLatitude =
    "columns  lon lat  vp rho\n"
    " 130.0   40.0  7500.0 3300.0\n"
    " 130.0   45.0  8000.0 3300.0\n"
    " 130.0   50.0  8500.0 3300.0\n"
    " 131.0   40.0  7500.0 3300.0\n"
    " 131.0   45.0  8000.0 3300.0\n"
    " 131.0   50.0  8500.0 3300.0\n";

// =============================================================================
// Longitude: the seam, the gap and the two conventions
// =============================================================================

/**
 * @brief A grid closes on itself only when the missing cell is exactly one.
 *
 * The condition is span plus one step, not span alone, because a global grid on
 * cell centres never writes both ends of the circle -- 359 columns at one degree
 * span 358 and are still the whole planet. Getting it wrong the other way is
 * worse than a refusal: a regional model whose eastern edge is quietly joined to
 * its western one puts Japan next to Portugal and interpolates between them.
 */
void TestWrappingIsSpanPlusOneStep() {
    Write(kGlobalLongitude);
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(grid.WrapsInLongitude());
        // Neither of them is an edge of anything once the circle closes, so
        // they are a whole turn apart rather than the 270 degrees the four
        // columns themselves span.
        REQUIRE_NEAR(grid.EastEdge() - grid.WestEdge(), 360.0, 1.0e-9);

        // Every longitude on the planet is inside a grid that closes, including
        // the half of the seam cell that is beyond the easternmost column.
        const double asked[6] = {-179.9, -90.0, 0.0, 90.0, 179.9, 300.0};
        for (const double lon : asked) {
            const Geo::GeographicSample s = At(grid, 35.0, lon);
            REQUIRE_EQ(static_cast<int>(s.miss),
                       static_cast<int>(Geo::kGridInside));
            REQUIRE_BETWEEN(s.vp, 8000.0, 8300.0);
        }
    }

    Write(kThreeQuartersOfTheWay);
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(!grid.WrapsInLongitude());
        REQUIRE_NEAR(grid.WestEdge(), -135.0, 1.0e-9);
        REQUIRE_NEAR(grid.EastEdge(), 45.0, 1.0e-9);

        REQUIRE_EQ(static_cast<int>(At(grid, 35.0, -135.0).miss),
                   static_cast<int>(Geo::kGridInside));
        REQUIRE_EQ(static_cast<int>(At(grid, 35.0, 45.0).miss),
                   static_cast<int>(Geo::kGridInside));

        // The far half of the planet, which the grid says nothing about. -180
        // folds onto 180 and is in the same hole.
        const double outside[4] = {90.0, 135.0, 179.0, -180.0};
        for (const double lon : outside) {
            const Geo::GeographicSample s = At(grid, 35.0, lon);
            REQUIRE_EQ(static_cast<int>(s.miss),
                       static_cast<int>(Geo::kGridOutsideLaterally));
        }
        // Clamped onto the nearer edge rather than left undefined: the caller
        // refuses on the miss, and it must still have a number to refuse with.
        REQUIRE_NEAR(At(grid, 35.0, 90.0).vp, 8180.0, 1.0e-9);
    }
    std::printf("270 + 90 closes the circle, 180 + 90 leaves a hole in it\n");
}

/**
 * @brief One region across the date line, written both ways, is one model.
 *
 * Folding every longitude into (-180, 180] and sorting turns the second file
 * into two blocks at opposite ends of the axis with 340 degrees of Pacific
 * between them, and every probe in the middle of the region then reads a blend
 * of its two edges. Both files here have to answer identically at fifteen
 * points, including the four written in the other file's convention.
 */
void TestTheDateLineIsOneRegionWrittenTwoWays() {
    Write(kAcrossTheDateLine);
    const Geo::GeographicGrid east(kPath);
    Write(kAcrossTheDateLineSplit);
    const Geo::GeographicGrid split(kPath);

    // Both report the run, not the pair of normalised numbers: the east edge is
    // past 180 because that is where the region ends.
    REQUIRE_NEAR(east.WestEdge(), 170.0, 1.0e-9);
    REQUIRE_NEAR(east.EastEdge(), 190.0, 1.0e-9);
    REQUIRE_NEAR(split.WestEdge(), 170.0, 1.0e-9);
    REQUIRE_NEAR(split.EastEdge(), 190.0, 1.0e-9);
    REQUIRE(!east.WrapsInLongitude());
    REQUIRE(!split.WrapsInLongitude());

    // The frame those two edges are in, which anything quoting a point beside
    // them has to put the point in as well. A mesh hands over longitudes folded
    // into (-180, 180], so a point five degrees off this model's eastern end
    // arrives as -165: printed against a run ending at 190 it reads as a third
    // of the planet away from a model it is five degrees outside of.
    REQUIRE_NEAR(east.LongitudeOnItsRun(195.0), 195.0, 1.0e-9);
    REQUIRE_NEAR(east.LongitudeOnItsRun(-165.0), 195.0, 1.0e-9);
    REQUIRE_NEAR(east.LongitudeOnItsRun(-170.0), 190.0, 1.0e-9);
    REQUIRE_NEAR(split.LongitudeOnItsRun(-165.0), 195.0, 1.0e-9);
    REQUIRE_NEAR(split.LongitudeOnItsRun(180.0), 180.0, 1.0e-9);

    // West of the western edge is west of it, and not 355 degrees east of it:
    // the fold is onto the half turn either side of the run, since a message
    // about a point a few degrees short of a model has to read as one.
    REQUIRE_NEAR(east.LongitudeOnItsRun(165.0), 165.0, 1.0e-9);

    struct Probe {
        double lon;
        double vp;
    };
    const Probe asked[13] = {
        {170.0, 8000.0},    {172.5, 8025.0},  {175.0, 8050.0},
        {178.0, 8080.0},    {180.0, 8100.0},  {182.5, 8125.0},
        {185.0, 8150.0},    {187.5, 8175.0},  {190.0, 8200.0},
        {-175.0, 8150.0},   {-172.5, 8175.0}, {-170.0, 8200.0},
        {195.0, 8200.0},   // past the eastern end, clamped onto it
    };
    for (const Probe& p : asked) {
        const Geo::GeographicSample a = At(east, 35.0, p.lon);
        const Geo::GeographicSample b = At(split, 35.0, p.lon);
        RequireSameSample(a, b);
        REQUIRE_NEAR(a.vp, p.vp, 1.0e-9);
    }
    REQUIRE_EQ(static_cast<int>(At(east, 35.0, 195.0).miss),
               static_cast<int>(Geo::kGridOutsideLaterally));
    REQUIRE_EQ(static_cast<int>(At(east, 35.0, 180.0).miss),
               static_cast<int>(Geo::kGridInside));
    std::printf("170 .. 190 and 170 .. 180, -180 .. -170 agree at 13 probes\n");
}

/**
 * @brief 0 ... 360 is notation; the two conventions in one file are not.
 *
 * A longitude of 350 and one of -10 are the same meridian, so a file written on
 * either convention is the same model and a file written on both carries two
 * velocities for one place with nothing to choose between them. That is the one
 * longitude case that has to be refused rather than absorbed.
 */
void TestTheTwoLongitudeConventions() {
    Write(kAcrossThePrimeMeridian);
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE_NEAR(grid.WestEdge(), -10.0, 1.0e-9);
        REQUIRE_NEAR(grid.EastEdge(), 10.0, 1.0e-9);

        // The same meridian asked for both ways, and the value the file wrote
        // against 355 comes back for -5.
        REQUIRE_NEAR(At(grid, 35.0, 355.0).vp, 8050.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 35.0, -5.0).vp, 8050.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 35.0, 350.0).vp, 8000.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 35.0, -10.0).vp, 8000.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 35.0, 0.0).vp, 8100.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 35.0, 360.0).vp, 8100.0, 1.0e-9);

        // And a whole turn away from the region is still in the region.
        REQUIRE_NEAR(At(grid, 35.0, 5.0 - 720.0).vp, 8150.0, 1.0e-9);
        REQUIRE_EQ(static_cast<int>(At(grid, 35.0, -5.0).miss),
                   static_cast<int>(Geo::kGridInside));

        // Outside is still outside: the region is 20 degrees wide whichever
        // convention it is asked in.
        REQUIRE_EQ(static_cast<int>(At(grid, 35.0, 180.0).miss),
                   static_cast<int>(Geo::kGridOutsideLaterally));
    }

    Write(kRegional);
    {
        // The plain case, on -180 ... 180, and a probe a full turn away from it.
        const Geo::GeographicGrid grid(kPath);
        REQUIRE_NEAR(grid.WestEdge(), 130.0, 1.0e-9);
        REQUIRE_NEAR(grid.EastEdge(), 132.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 31.0, 131.0, 50000.0).vp, 8160.0, 1.0e-9);
        REQUIRE_NEAR(At(grid, 31.0, 131.0 - 360.0, 50000.0).vp, 8160.0, 1.0e-9);

        // A region nowhere near the date line has one frame and the fold leaves
        // it alone, whichever side of the region the point is on.
        REQUIRE_NEAR(grid.LongitudeOnItsRun(124.5), 124.5, 1.0e-9);
        REQUIRE_NEAR(grid.LongitudeOnItsRun(136.0), 136.0, 1.0e-9);
        REQUIRE_NEAR(grid.LongitudeOnItsRun(131.0 - 360.0), 131.0, 1.0e-9);
    }

    const std::string mixed = Refused(kMixedLongitudeConventions);
    REQUIRE(!mixed.empty());
    REQUIRE(Names(mixed, "350"));
    REQUIRE(Names(mixed, "-10"));
    Say("both conventions at once:", mixed);
}

// =============================================================================
// The poles
// =============================================================================

/**
 * @brief A global grid stops half a cell short of the pole and covers it anyway.
 *
 * Every global dataset drawn on cells ends at 89.5, and the top of a whole-Earth
 * mesh is at 90. Treating that half degree as outside the map refuses every
 * global model there is; treating the northern edge of a chunk the same way
 * accepts a model of somewhere else. The condition separating them is whether
 * the grid closes in longitude, which is the only thing that says the file was
 * meant to be the whole planet.
 */
void TestAGlobalGridOnCellCentresClampsAtThePoles() {
    Write(kGlobalCentres);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(grid.WrapsInLongitude());
    REQUIRE_NEAR(grid.NorthEdge().Geographic(), 89.5, 1.0e-9);
    REQUIRE_NEAR(grid.SouthEdge().Geographic(), -89.5, 1.0e-9);

    const double lons[4] = {-135.0, 0.0, 90.0, 179.0};
    for (const double lon : lons) {
        const Geo::GeographicSample north = At(grid, 90.0, lon);
        REQUIRE_EQ(static_cast<int>(north.miss),
                   static_cast<int>(Geo::kGridInside));
        REQUIRE_NEAR(north.vp, 8179.0, 1.0e-6);

        const Geo::GeographicSample south = At(grid, -90.0, lon);
        REQUIRE_EQ(static_cast<int>(south.miss),
                   static_cast<int>(Geo::kGridInside));
        REQUIRE_NEAR(south.vp, 8000.0, 1.0e-6);
    }

    // The half degree between the last row and the pole, which is where the
    // outermost elements of a whole-Earth mesh sit.
    REQUIRE_NEAR(At(grid, 89.9, 0.0).vp, 8179.0, 1.0e-6);
    REQUIRE_NEAR(At(grid, -89.9, 0.0).vp, 8000.0, 1.0e-6);
    std::printf("+-90 inside a grid that stops at +-89.5 and closes in lon\n");
}

/**
 * @brief On cell edges the pole is written 360 times, and it is one place.
 *
 * Nothing about a file that gives it 360 different velocities is ambiguous: the
 * lattice is complete, every number is a plausible mantle velocity, and the
 * model has a discontinuity at a single point that no output will ever show.
 * So it is loaded and said, which is the only thing that separates a user who
 * knows their file is like that from one who does not.
 */
void TestAGlobalGridOnCellEdgesWarnsWhenThePolesDisagree() {
    Write(kGlobalEdges);
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(grid.WrapsInLongitude());
        REQUIRE_NEAR(grid.NorthEdge().Geographic(), 90.0, 1.0e-9);
        REQUIRE_NEAR(grid.SouthEdge().Geographic(), -90.0, 1.0e-9);
        REQUIRE_EQ(static_cast<int>(grid.Warnings().size()), 0);

        // One value at the pole whichever meridian it is approached along.
        const double lons[4] = {-135.0, 0.0, 90.0, 179.0};
        for (const double lon : lons) {
            REQUIRE_NEAR(At(grid, 90.0, lon).vp, 8200.0, 1.0e-6);
            REQUIRE_NEAR(At(grid, -90.0, lon).vp, 8000.0, 1.0e-6);
        }
    }

    Write(kGlobalEdgesDisagreeing);
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(grid.Warnings().size() >= 1);
        REQUIRE(AnyNames(grid.Warnings(), "90"));
        SayEach("poles disagreeing:", grid.Warnings());

        // Warned about, not refused: the file still loads and still answers.
        REQUIRE_BETWEEN(At(grid, 90.0, 0.0).vp, 8200.0, 8230.0);
        // And the south pole, where the four values do agree, is not the
        // complaint -- a warning that fires on every global file is a warning
        // nobody reads.
        REQUIRE(!AnyNames(grid.Warnings(), "-90"));
    }
}

/**
 * @brief Near the pole a reading stays finite and stops changing.
 *
 * The meridians converge there and a lookup that divides by the width of a cell,
 * or that converts a latitude through a tangent, produces an infinity at exactly
 * the point a whole-Earth mesh has thousands of nodes. Nothing downstream checks
 * for it: an infinite velocity is a zero time step and a run that never starts,
 * or a NaN that spreads through the wavefield in silence.
 */
void TestInterpolationNearThePoles() {
    Write(kGlobalCentres);
    const Geo::GeographicGrid grid(kPath);

    const double lats[7] = {89.0, 89.4, 89.5, 89.6, 89.9, 89.999, 90.0};
    for (const double lat : lats) {
        for (int k = 0; k < 8; k++) {
            const double lon = -180.0 + 45.0 * k;
            const Geo::GeographicSample north = At(grid, lat, lon);
            const Geo::GeographicSample south = At(grid, -lat, lon);
            REQUIRE(std::isfinite(north.vp));
            REQUIRE(std::isfinite(south.vp));
            REQUIRE_BETWEEN(north.vp, 8000.0, 8179.0);
            REQUIRE_BETWEEN(south.vp, 8000.0, 8179.0);
        }
    }

    // Continuous across the last row: vp is linear in latitude at 1 m/s per
    // degree, so a tenth of a degree either side of 89.5 is a tenth of a metre
    // per second and a seam that has lost a cell is 44.5 of them.
    const double below = At(grid, 89.4, 0.0).vp;
    const double edge = At(grid, 89.5, 0.0).vp;
    const double above = At(grid, 89.6, 0.0).vp;
    std::printf("  89.4 %.6f  89.5 %.6f  89.6 %.6f  90 %.6f\n", below, edge,
                above, At(grid, 90.0, 0.0).vp);
    REQUIRE_NEAR(below, 8178.9, 1.0e-6);
    REQUIRE_NEAR(edge, 8179.0, 1.0e-6);
    REQUIRE_NEAR(above, 8179.0, 1.0e-6);
    REQUIRE(std::fabs(edge - below) < 0.11);

    // And the same in longitude at the pole, where every step is the same point.
    for (int k = 0; k < 16; k++) {
        REQUIRE_NEAR(At(grid, 90.0, -180.0 + 22.5 * k).vp, 8179.0, 1.0e-6);
    }
}

// =============================================================================
// Interpolation across the seam
// =============================================================================

/**
 * @brief The date line is inside a cell, not the end of the axis.
 *
 * A grid that closes has a cell between its easternmost and westernmost columns
 * like any other, and a probe on either side of 180 has to fall inside it. A
 * reader that clamps at the ends instead returns the eastern edge for 179.5 and
 * the western one for -179.5 -- both plausible velocities, and a discontinuity
 * of the whole model's range along a meridian through the Pacific.
 */
void TestInterpolationAcrossTheDateLine() {
    Write(kGlobalLongitude);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(grid.WrapsInLongitude());

    // The seam cell runs from 135 (8300) to 225, i.e. -135 (8000), so vp falls
    // by 300 m/s over 90 degrees of longitude.
    const double west = At(grid, 35.0, 179.5).vp;
    const double middle = At(grid, 35.0, 180.0).vp;
    const double east = At(grid, 35.0, -179.5).vp;
    std::printf("  179.5 %.6f   180 %.6f   -179.5 %.6f\n", west, middle, east);

    REQUIRE_NEAR(west, 8300.0 - 300.0 * 44.5 / 90.0, 1.0e-9);
    REQUIRE_NEAR(middle, 8150.0, 1.0e-9);
    REQUIRE_NEAR(east, 8300.0 - 300.0 * 45.5 / 90.0, 1.0e-9);

    // Bracketed and centred: one degree of longitude apart, the two readings
    // straddle the meridian between them and average to it exactly.
    REQUIRE(west > middle);
    REQUIRE(middle > east);
    REQUIRE_NEAR(0.5 * (west + east), middle, 1.0e-9);

    // A tenth of what the two columns themselves differ by, rather than the
    // 300 m/s a clamped seam would put here.
    REQUIRE(std::fabs(west - east) < 5.0);

    const double seam[4] = {179.5, 180.0, -179.5, -180.0};
    for (const double lon : seam) {
        REQUIRE_EQ(static_cast<int>(At(grid, 35.0, lon).miss),
                   static_cast<int>(Geo::kGridInside));
    }
}

// =============================================================================
// The two latitudes
// =============================================================================

/**
 * @brief Which latitude the file is drawn on moves it 21 km, always the same way.
 *
 * The two frames differ by 0.1914 degrees at latitude 45 on this repository's
 * hydrostatic flattening of 1/299.8, and the geocentric latitude is always the
 * one nearer the equator. vp here is 100 m/s per degree of latitude, so a
 * reading states the latitude it was taken at and the difference between the two
 * files is the conversion, in metres per second, with its sign.
 */
void TestTheTwoLatitudes() {
    const double geocentric_of_45 = Geo::GeographicToGeocentricLatitude(45.0);
    const double geographic_of_45 = Geo::GeocentricToGeographicLatitude(45.0);
    const double towards_equator = 45.0 - geocentric_of_45;
    const double away_from_it = geographic_of_45 - 45.0;
    std::printf("  latitude 45: geocentric %.6f, geographic %.6f, "
                "difference %.6f deg\n", geocentric_of_45, geographic_of_45,
                towards_equator);

    REQUIRE(geocentric_of_45 < 45.0);
    REQUIRE(geographic_of_45 > 45.0);
    REQUIRE_NEAR(towards_equator, 0.19143, 1.0e-4);
    REQUIRE_NEAR(away_from_it, 0.19143, 1.0e-4);

    Write(kOnGeographicLatitude);
    const Geo::GeographicGrid on_map(kPath);
    Write(kOnGeocentricLatitude);
    const Geo::GeographicGrid on_sphere(kPath);
    Write(kOnUnstatedLatitude);
    const Geo::GeographicGrid unstated(kPath);

    REQUIRE(!on_map.GeocentricLatitude());
    REQUIRE(on_sphere.GeocentricLatitude());
    // Every dataset drawn on a map is indexed geographically, so that is what a
    // file which says nothing has to mean.
    REQUIRE(!unstated.GeocentricLatitude());

    // A station's latitude, asked of both files. The geocentric file's rows are
    // 0.19 degrees of geographic latitude further south than they look, so the
    // reading is 19.14 m/s lower -- not merely different.
    const double map_reading = At(on_map, 45.0, 130.5).vp;
    const double sphere_reading = At(on_sphere, 45.0, 130.5).vp;
    REQUIRE_NEAR(map_reading, 8000.0, 1.0e-9);
    REQUIRE_NEAR(sphere_reading, 8000.0 - 100.0 * towards_equator, 1.0e-9);
    REQUIRE(sphere_reading < map_reading);
    REQUIRE_NEAR(map_reading - sphere_reading, 19.143, 1.0e-2);

    // The same probe in the frame a mesh node gives, where the sign reverses
    // because it is now the geographic file that is being converted.
    const double map_from_mesh = AtGeocentric(on_map, 45.0, 130.5).vp;
    const double sphere_from_mesh = AtGeocentric(on_sphere, 45.0, 130.5).vp;
    REQUIRE_NEAR(sphere_from_mesh, 8000.0, 1.0e-9);
    REQUIRE_NEAR(map_from_mesh, 8000.0 + 100.0 * away_from_it, 1.0e-9);
    REQUIRE(map_from_mesh > sphere_from_mesh);

    // Identical numbers with one header line between them, so a file that says
    // nothing reads exactly as one that says `geographic`.
    RequireSameSample(At(on_map, 45.0, 130.5), At(unstated, 45.0, 130.5));
    RequireSameSample(At(on_map, 47.0, 130.5), At(unstated, 47.0, 130.5));

    // The edges come back in the file's own convention, since that is what the
    // report prints and what a coverage refusal quotes.
    REQUIRE_NEAR(on_map.SouthEdge().Geographic(), 40.0, 1.0e-9);
    REQUIRE_NEAR(on_map.NorthEdge().Geographic(), 50.0, 1.0e-9);
    REQUIRE_NEAR(on_sphere.SouthEdge().Geocentric(), 40.0, 1.0e-9);
    REQUIRE_NEAR(on_sphere.NorthEdge().Geocentric(), 50.0, 1.0e-9);

    std::string unknown = Refused("latitude geodetic\n"
                                  "columns  lon lat  vp rho\n"
                                  "130 30  8000.0 3300.0\n"
                                  "130 31  8000.0 3300.0\n"
                                  "131 30  8000.0 3300.0\n"
                                  "131 31  8000.0 3300.0\n");
    REQUIRE(!unknown.empty());
    REQUIRE(Names(unknown, "geodetic"));
    Say("a latitude nobody declared:", unknown);
}

/**
 * @brief A latitude of 130.5 is a longitude that ended up in the wrong column.
 *
 * It is the one mislabelling of `columns` that a range can catch, and near the
 * equator over a small region it is the one that cannot -- so where it is
 * catchable the message has to say what it almost always is, and not merely that
 * a number is out of range.
 */
void TestLatitudeOutsideNinetyIsRefused() {
    const std::string swapped =
        Refused("columns  lon lat depth  vp rho\n"
                "30.5 130.5      0  8000.0 3300.0\n"
                "30.5 130.5 100000  8100.0 3300.0\n"
                "30.5 131.5      0  8010.0 3300.0\n"
                "30.5 131.5 100000  8110.0 3300.0\n"
                "31.5 130.5      0  8020.0 3300.0\n"
                "31.5 130.5 100000  8120.0 3300.0\n"
                "31.5 131.5      0  8030.0 3300.0\n"
                "31.5 131.5 100000  8130.0 3300.0\n");
    REQUIRE(!swapped.empty());
    REQUIRE(Names(swapped, "131.5"));   // the furthest of them out of range
    REQUIRE(Names(swapped, "lat"));
    REQUIRE(Names(swapped, "lon"));
    Say("a latitude of 131.5:", swapped);

    const std::string south =
        Refused("columns  lon lat  vp rho\n"
                "130 -90.5  8000.0 3300.0\n"
                "130 -30.0  8010.0 3300.0\n"
                "131 -90.5  8020.0 3300.0\n"
                "131 -30.0  8030.0 3300.0\n");
    REQUIRE(!south.empty());
    REQUIRE(Names(south, "-90.5"));
    Say("half a degree past the pole:", south);

    // And the pole itself is not past it, which an inequality written the wrong
    // way round would refuse -- taking every global grid on cell edges with it.
    Write(kGlobalEdges);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE_NEAR(grid.NorthEdge().Geographic(), 90.0, 1.0e-9);
}

// =============================================================================
// The vertical
// =============================================================================

/**
 * @brief depth and radius are one model, and the conversion is the query's.
 *
 * Rewriting the axis instead would make the two files two different lattices,
 * with the knots of one at radii the other never mentions and the interpolation
 * running the other way down the column. Every reading below is taken from both
 * files and compared to the bit, including the ones outside.
 */
void TestTheTwoVerticalsAreOneModel() {
    Write(kRegional);
    const Geo::GeographicGrid by_depth(kPath);
    Write(kRegionalByRadius);
    const Geo::GeographicGrid by_radius(kPath);

    REQUIRE(by_depth.HasVertical());
    REQUIRE(by_radius.HasVertical());
    REQUIRE(!by_depth.VerticalIsRadius());
    REQUIRE(by_radius.VerticalIsRadius());
    REQUIRE_NEAR(by_depth.SurfaceRadius(), Geo::kEarthRadius, 1.0e-9);

    REQUIRE_NEAR(by_depth.ShallowestDepth(), 0.0, 1.0e-6);
    REQUIRE_NEAR(by_depth.DeepestDepth(), 100000.0, 1.0e-6);
    REQUIRE_NEAR(by_radius.ShallowestDepth(), 0.0, 1.0e-6);
    REQUIRE_NEAR(by_radius.DeepestDepth(), 100000.0, 1.0e-6);

    const double lons[3] = {130.0, 131.25, 132.0};
    const double lats[3] = {30.0, 31.5, 32.0};
    const double depths[5] = {-4000.0, 0.0, 37500.0, 100000.0, 200000.0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 5; k++) {
                const Geo::GeographicSample a =
                    At(by_depth, lats[j], lons[i], depths[k]);
                const Geo::GeographicSample b =
                    At(by_radius, lats[j], lons[i], depths[k]);
                RequireSameSample(a, b);

                // And the same point reached by the radius the caller is
                // holding, rather than by a subtraction written at its own end.
                const Geo::GeographicSample c = by_radius.AtRadius(
                    Geo::Latitude::Geographic(lats[j]), lons[i],
                    Geo::kEarthRadius - depths[k]);
                RequireSameSample(a, c);
            }
        }
    }

    // The interior reading, which is arithmetic: 8000 + 100 (1.25) + 10 (1.5)
    // + 37.5.
    REQUIRE_NEAR(At(by_depth, 31.5, 131.25, 37500.0).vp, 8177.5, 1.0e-9);
    std::printf("depth and radius agree at 45 points, inside and outside\n");

    // A surface the model does not share with the Earth, which is exactly the
    // case that made `radius` the safer spelling: the depths follow the surface
    // the caller declared and nothing about the file changes.
    Geo::GeographicGridOptions options;
    options.surface_radius = 6300000.0;
    Write("columns  lon lat radius  vp rho\n"
          "130 30 6280000  8000.0 3300.0\n"
          "130 30 6200000  8100.0 3300.0\n"
          "131 30 6280000  8010.0 3300.0\n"
          "131 30 6200000  8110.0 3300.0\n");
    const Geo::GeographicGrid shifted(kPath, options);
    REQUIRE_NEAR(shifted.SurfaceRadius(), 6300000.0, 1.0e-9);
    REQUIRE_NEAR(shifted.ShallowestDepth(), 20000.0, 1.0e-6);
    REQUIRE_NEAR(shifted.DeepestDepth(), 100000.0, 1.0e-6);
    REQUIRE_NEAR(At(shifted, 30.0, 130.0, 20000.0).vp, 8000.0, 1.0e-9);
}

/// Neither spelling may leave the planet. A radius above the surface is a model
/// of the air and a depth past the centre is a model of the other side of it,
/// and both are one keystroke from a file that means something -- a radius
/// written where a depth belongs is exactly this.
void TestVerticalsOffThePlanetAreRefused() {
    const std::string high =
        Refused("columns  lon lat radius  vp rho\n"
                "130 30 6400000  8000.0 3300.0\n"
                "130 30 6271000  8100.0 3300.0\n"
                "131 30 6400000  8010.0 3300.0\n"
                "131 30 6271000  8110.0 3300.0\n");
    REQUIRE(!high.empty());
    REQUIRE(Names(high, "6400000"));
    Say("a radius above the surface:", high);

    const std::string through =
        Refused("columns  lon lat depth  vp rho\n"
                "130 30       0  8000.0 3300.0\n"
                "130 30 6500000  8100.0 3300.0\n"
                "131 30       0  8010.0 3300.0\n"
                "131 30 6500000  8110.0 3300.0\n");
    REQUIRE(!through.empty());
    REQUIRE(Names(through, "6500000"));
    Say("a depth past the centre:", through);

    // The same level written the other way. A radius of 6375000 and a depth of
    // -4000 are one statement, so the two spellings have to answer alike: one
    // of them refusing while the other loads would make them two models, which
    // is the one thing they may not be. Negative depth is what a *lookup* on a
    // mesh with relief carries and is clamped onto the shallowest level; it is
    // not a level a file may put there.
    const std::string air_by_radius =
        Refused("columns  lon lat radius  vp rho\n"
                "130 30 6375000  8200.0 3400.0\n"
                "130 30 6271000  8300.0 3500.0\n"
                "131 30 6375000  8210.0 3410.0\n"
                "131 30 6271000  8310.0 3510.0\n");
    const std::string air_by_depth =
        Refused("columns  lon lat depth  vp rho\n"
                "130 30   -4000  8200.0 3400.0\n"
                "130 30  100000  8300.0 3500.0\n"
                "131 30   -4000  8210.0 3410.0\n"
                "131 30  100000  8310.0 3510.0\n");
    REQUIRE(!air_by_radius.empty());
    REQUIRE(Names(air_by_radius, "6375000"));
    REQUIRE(!air_by_depth.empty());
    REQUIRE(Names(air_by_depth, "-4000"));
    Say("4 km up, as a radius:", air_by_radius);
    Say("4 km up, as a depth:", air_by_depth);

    // The surface itself is not above the surface, and a model that reaches its
    // own datum exactly is the ordinary case rather than the edge one.
    Write(kRegionalByRadius);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE_NEAR(grid.ShallowestDepth(), 0.0, 1.0e-6);

    // The same radius under a surface the caller declared lower, where it now
    // is above it. This is the silent shift the report exists to make visible,
    // so here it is a refusal rather than a shift.
    Geo::GeographicGridOptions options;
    options.surface_radius = 6300000.0;
    const std::string shifted = Refused(kRegionalByRadius, options);
    REQUIRE(!shifted.empty());
    REQUIRE(Names(shifted, "6371000"));
    Say("above a surface of 6300 km:", shifted);
}

/**
 * @brief Above the top is continued, below the bottom is a reflector.
 *
 * The two edges of the vertical axis are ruled differently and the caller can
 * only act on the difference if it is told which one it hit. Above the
 * shallowest level a mesh with 4 km of relief routinely reaches, and continuing
 * the topmost level introduces nothing; below the deepest one, continuing the
 * bottom level puts an interface where the file stops. Neither may be confused
 * with a point that is off the map, which is a third thing the caller refuses
 * for a third reason.
 */
void TestAboveTheTopAndBelowTheBottom() {
    Write(kRegional);
    const Geo::GeographicGrid grid(kPath);

    REQUIRE(grid.HasVs());
    REQUIRE(!grid.HasQkappa());
    REQUIRE(!grid.HasQmu());
    REQUIRE_NEAR(grid.ShallowestDepth(), 0.0, 1.0e-6);
    REQUIRE_NEAR(grid.DeepestDepth(), 100000.0, 1.0e-6);
    REQUIRE_NEAR(grid.SouthEdge().Geographic(), 30.0, 1.0e-9);
    REQUIRE_NEAR(grid.NorthEdge().Geographic(), 32.0, 1.0e-9);

    const Geo::GeographicSample inside = At(grid, 31.0, 131.0, 50000.0);
    REQUIRE_EQ(static_cast<int>(inside.miss),
               static_cast<int>(Geo::kGridInside));
    REQUIRE_NEAR(inside.vp, 8160.0, 1.0e-9);

    // Four kilometres above sea level, which a node on a mountain is. The depth
    // is negative and that is not the error -- running out of file is.
    const Geo::GeographicSample high = At(grid, 31.0, 131.0, -4000.0);
    REQUIRE_EQ(static_cast<int>(high.miss),
               static_cast<int>(Geo::kGridAboveShallowest));
    REQUIRE_NEAR(high.vp, At(grid, 31.0, 131.0, 0.0).vp, 1.0e-12);
    REQUIRE_NEAR(high.vp, 8110.0, 1.0e-9);

    const Geo::GeographicSample low = At(grid, 31.0, 131.0, 200000.0);
    REQUIRE_EQ(static_cast<int>(low.miss),
               static_cast<int>(Geo::kGridBelowDeepest));
    REQUIRE_NEAR(low.vp, At(grid, 31.0, 131.0, 100000.0).vp, 1.0e-12);
    REQUIRE_NEAR(low.vp, 8210.0, 1.0e-9);

    // Off the map, in each direction, at a depth the file does carry.
    const double outside[4][2] = {
        {31.0, 129.0}, {31.0, 140.0}, {29.0, 131.0}, {35.0, 131.0}};
    for (const double* where : outside) {
        const Geo::GeographicSample s =
            At(grid, where[0], where[1], 50000.0);
        REQUIRE_EQ(static_cast<int>(s.miss),
                   static_cast<int>(Geo::kGridOutsideLaterally));
        REQUIRE(std::isfinite(s.vp));
    }

    // Off the map and below the bottom at once. A caller told it is too deep
    // goes looking at its depth range, which is not what is wrong.
    const Geo::GeographicSample both = At(grid, 35.0, 140.0, 200000.0);
    REQUIRE_EQ(static_cast<int>(both.miss),
               static_cast<int>(Geo::kGridOutsideLaterally));

    // A file with no vertical column is constant with depth, so there is no
    // bottom to fall off and the centre of the Earth is inside it.
    Write(kGlobalCentres);
    const Geo::GeographicGrid flat(kPath);
    REQUIRE(!flat.HasVertical());
    REQUIRE_EQ(static_cast<int>(At(flat, 0.0, 0.0, 5000000.0).miss),
               static_cast<int>(Geo::kGridInside));
    REQUIRE_NEAR(At(flat, 0.0, 0.0, 5000000.0).vp,
                 At(flat, 0.0, 0.0, 0.0).vp, 1.0e-12);
    std::printf("clamped above, reported below, and neither is off the map\n");
}

// =============================================================================
// What the numbers have to be
// =============================================================================

/**
 * @brief The two unit mistakes a range catches, and the physics that has none.
 *
 * Units are fixed rather than declared, because a wrong `units` line is as easy
 * to write as wrong data and the range gives the better message. A velocity of
 * 8.1 is a mantle in km/s and a density of 3.37 is one in g/cm3; both load, both
 * run, and both produce a wavefield that is wrong by three orders of magnitude
 * in a way that looks like a bad source.
 */
void TestThePhysicsItRefuses() {
    // A unit mistake is warned about and not refused: sediment and soil have
    // shear velocities of 50 to 150 m/s, so `vs` is not tested at all, and
    // `vp` catches a file that really is in km/s.
    Write("columns  lon lat  vp vs rho\n"
          "130 30  8.1 4.4 3300.0\n"
          "130 31  8.1 4.4 3300.0\n"
          "131 30  8.1 4.4 3300.0\n"
          "131 31  8.1 4.4 3300.0\n");
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(AnyNames(grid.Warnings(), "km/s"));
        SayEach("vp of 8.1:", grid.Warnings());
    }

    Write("columns  lon lat  vp vs rho\n"
          "130 30  8100.0 4400.0 3.37\n"
          "130 31  8100.0 4400.0 3.37\n"
          "131 30  8100.0 4400.0 3.37\n"
          "131 31  8100.0 4400.0 3.37\n");
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(AnyNames(grid.Warnings(), "g/cm"));
        SayEach("rho of 3.37:", grid.Warnings());
    }

    // And a real shallow model.
    Write("columns  lon lat  vp vs rho\n"
          "130 30  1800.0 80.0 1900.0\n"
          "130 31  1800.0 80.0 1900.0\n"
          "131 30  1800.0 80.0 1900.0\n"
          "131 31  1800.0 80.0 1900.0\n");
    {
        const Geo::GeographicGrid grid(kPath);
        REQUIRE(!AnyNames(grid.Warnings(), "km/s"));
        SayEach("soil at vs 80:", grid.Warnings());
    }

    const std::string no_vp =
        Refused("columns  lon lat  vp rho\n"
                "130 30     0.0 3300.0\n"
                "130 31  8000.0 3300.0\n"
                "131 30  8000.0 3300.0\n"
                "131 31  8000.0 3300.0\n");
    REQUIRE(!no_vp.empty());
    REQUIRE(Names(no_vp, "vp"));
    Say("vp of zero:", no_vp);

    const std::string no_rho =
        Refused("columns  lon lat  vp rho\n"
                "130 30  8000.0 3300.0\n"
                "130 31  8000.0 3300.0\n"
                "131 30  8000.0 3300.0\n"
                "131 31  8000.0    0.0\n");
    REQUIRE(!no_rho.empty());
    REQUIRE(Names(no_rho, "rho"));
    Say("rho of zero:", no_rho);

    const std::string faster =
        Refused("columns  lon lat  vp vs rho\n"
                "130 30  8000.0 4400.0 3300.0\n"
                "130 31  8000.0 4400.0 3300.0\n"
                "131 30  8000.0 4400.0 3300.0\n"
                "131 31  4000.0 4400.0 3300.0\n");
    REQUIRE(!faster.empty());
    REQUIRE(Names(faster, "vs"));
    REQUIRE(Names(faster, "vp"));
    Say("vs faster than vp:", faster);

    const std::string dead_qmu =
        Refused("columns  lon lat  vp vs rho qmu\n"
                "130 30  8000.0 4400.0 3300.0 600.0\n"
                "130 31  8000.0 4400.0 3300.0 600.0\n"
                "131 30  8000.0 4400.0 3300.0 600.0\n"
                "131 31  8000.0 4400.0 3300.0   0.0\n");
    REQUIRE(!dead_qmu.empty());
    REQUIRE(Names(dead_qmu, "qmu"));
    Say("qmu of zero:", dead_qmu);

    const std::string dead_qkappa =
        Refused("columns  lon lat  vp vs rho qkappa\n"
                "130 30  8000.0 4400.0 3300.0 57823.0\n"
                "130 31  8000.0 4400.0 3300.0 57823.0\n"
                "131 30  8000.0 4400.0 3300.0 57823.0\n"
                "131 31  8000.0 4400.0 3300.0    -1.0\n");
    REQUIRE(!dead_qkappa.empty());
    REQUIRE(Names(dead_qkappa, "qkappa"));
    Say("qkappa of -1:", dead_qkappa);

    // No material exists without a velocity and a density, whatever band it is
    // put on, so those two are the file's business and are named here.
    const std::string bare =
        Refused("columns  lon lat  vp\n"
                "130 30  8000.0\n"
                "130 31  8000.0\n"
                "131 30  8000.0\n"
                "131 31  8000.0\n");
    REQUIRE(!bare.empty());
    REQUIRE(Names(bare, "rho"));
    Say("no rho column:", bare);

    // The refusal has to name the point it is about, and naming it correctly
    // is a claim about the walk and not about the test: the check reads the
    // lattice in the order the table stores it, so the coordinate it prints
    // comes from an odometer running alongside the values rather than from the
    // row itself. Put the one bad point in the middle of a 3x3, where every
    // neighbour is a different number in both axes, and a walk that has drifted
    // by even one point names a coordinate that is there and is not this one.
    const std::string interior =
        Refused("columns  lon lat  vp vs rho\n"
                "10 40  8000.0 4400.0 3300.0\n"
                "10 50  8000.0 4400.0 3300.0\n"
                "10 60  8000.0 4400.0 3300.0\n"
                "20 40  8000.0 4400.0 3300.0\n"
                "20 50  4000.0 4400.0 3300.0\n"
                "20 60  8000.0 4400.0 3300.0\n"
                "30 40  8000.0 4400.0 3300.0\n"
                "30 50  8000.0 4400.0 3300.0\n"
                "30 60  8000.0 4400.0 3300.0\n");
    REQUIRE(!interior.empty());
    REQUIRE(Names(interior, "lon 20"));
    REQUIRE(Names(interior, "lat 50"));
    Say("vs faster than vp in the middle:", interior);

    // A shear velocity of zero is water, not a mistake. Whether a band may be
    // fluid is the band's question and is asked where the band is known; here
    // it is a legitimate ocean layer and passes.
    Write("columns  lon lat  vp vs rho\n"
          "130 30  1500.0 0.0 1020.0\n"
          "130 31  1500.0 0.0 1020.0\n"
          "131 30  1500.0 0.0 1020.0\n"
          "131 31  1500.0 0.0 1020.0\n");
    const Geo::GeographicGrid ocean(kPath);
    REQUIRE(ocean.HasVs());
    REQUIRE_NEAR(At(ocean, 30.5, 130.5).vs, 0.0, 1.0e-12);
    REQUIRE_NEAR(At(ocean, 30.5, 130.5).vp, 1500.0, 1.0e-9);
}

/**
 * @brief The two quality factors are two columns, and they are not each other.
 *
 * Q rides along as two more names in `columns` and nothing else, which is what
 * makes a 3D attenuation model free -- and also what makes the one mistake
 * available here invisible. The columns differ in nothing but their name and
 * their size, both numbers are plausible quality factors, and a run with them
 * exchanged finishes and produces a wavefield: one that barely attenuates in
 * shear, where the mantle attenuates almost entirely in shear. So the assertion
 * is on the values themselves, taken from a file where the two are two orders
 * of magnitude apart and cannot be confused by arithmetic.
 */
void TestTheTwoQualityFactors() {
    Write(kRegionalWithQ);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(grid.HasVs());
    REQUIRE(grid.HasQkappa());
    REQUIRE(grid.HasQmu());

    // On a lattice point, the file's own numbers, each against its own name.
    const Geo::GeographicSample top = At(grid, 30.0, 130.0, 0.0);
    REQUIRE_NEAR(top.qkappa, 57823.0, 1.0e-9);
    REQUIRE_NEAR(top.qmu, 600.0, 1.0e-9);
    REQUIRE(top.qkappa > top.qmu);

    // And down the column, where only qmu varies -- so a swap is a qkappa that
    // moves with depth and a qmu that does not, as well as a wrong value.
    const Geo::GeographicSample deep = At(grid, 30.0, 130.0, 100000.0);
    REQUIRE_NEAR(deep.qkappa, 57823.0, 1.0e-9);
    REQUIRE_NEAR(deep.qmu, 700.0, 1.0e-9);

    const Geo::GeographicSample middle = At(grid, 30.5, 130.5, 50000.0);
    REQUIRE_NEAR(middle.qkappa, 57823.0, 1.0e-9);
    REQUIRE_NEAR(middle.qmu, 650.0, 1.0e-9);

    // The same reading through the radius the caller is holding, since that is
    // the call a coefficient makes and it must carry the same two columns.
    const Geo::GeographicSample by_radius = grid.AtRadius(
        Geo::Latitude::Geographic(30.0), 130.0, Geo::kEarthRadius);
    REQUIRE_NEAR(by_radius.qkappa, 57823.0, 1.0e-9);
    REQUIRE_NEAR(by_radius.qmu, 600.0, 1.0e-9);

    // A file carrying one of them carries one of them, and the other stays at
    // the zero the sample was built with rather than taking the first Q column
    // that happens to be there.
    Write("columns  lon lat  vp vs rho qmu\n"
          "130 30  8000.0 4400.0 3300.0 600.0\n"
          "130 31  8000.0 4400.0 3300.0 600.0\n"
          "131 30  8000.0 4400.0 3300.0 600.0\n"
          "131 31  8000.0 4400.0 3300.0 600.0\n");
    const Geo::GeographicGrid shear_only(kPath);
    REQUIRE(!shear_only.HasQkappa());
    REQUIRE(shear_only.HasQmu());
    REQUIRE_NEAR(At(shear_only, 30.5, 130.5).qmu, 600.0, 1.0e-9);
    REQUIRE_NEAR(At(shear_only, 30.5, 130.5).qkappa, 0.0, 1.0e-12);

    // And a file carrying neither leaves both alone.
    Write(kRegional);
    const Geo::GeographicGrid no_q(kPath);
    REQUIRE(!no_q.HasQkappa());
    REQUIRE(!no_q.HasQmu());
    REQUIRE_NEAR(At(no_q, 31.0, 131.0).qkappa, 0.0, 1.0e-12);
    REQUIRE_NEAR(At(no_q, 31.0, 131.0).qmu, 0.0, 1.0e-12);
    std::printf("qkappa 57823 and qmu 600 .. 700, each under its own name\n");
}

/**
 * @brief A depth range that stops at 700 is kilometres, and is not refused.
 *
 * 100 m is a legitimate depth and so is 700 m, so nothing here can be certain
 * and a refusal would be wrong. What is certain is that no published model has
 * ever been 700 m deep, so it is said and the file is loaded.
 */
void TestDepthInKilometresIsWarnedAboutOnly() {
    Write("columns  lon lat depth  vp rho\n"
          "130 30    0.0  8000.0 3300.0\n"
          "130 30  100.0  8100.0 3300.0\n"
          "130 30  700.0  8200.0 3300.0\n"
          "131 30    0.0  8000.0 3300.0\n"
          "131 30  100.0  8100.0 3300.0\n"
          "131 30  700.0  8200.0 3300.0\n");
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(grid.Warnings().size() >= 1);
    REQUIRE(AnyNames(grid.Warnings(), "700"));
    SayEach("a 700 m model:", grid.Warnings());

    REQUIRE_NEAR(grid.DeepestDepth(), 700.0, 1.0e-6);
    REQUIRE_NEAR(At(grid, 30.0, 130.0, 100.0).vp, 8100.0, 1.0e-9);

    // The same shape in metres says nothing, so the warning is about the range
    // and not about having a depth column.
    Write(kRegional);
    const Geo::GeographicGrid deep(kPath);
    REQUIRE(!AnyNames(deep.Warnings(), "700"));

    // The same mistake on the spelling the header recommends, where it is worse
    // and quieter: radii of 6371 and 6271 are a hundred-metre shell around the
    // centre of the planet, which is off every mesh there is rather than merely
    // shallow, and nothing else about the file is out of range.
    Write("columns  lon lat radius  vp rho\n"
          "130 30 6271.0  8100.0 3300.0\n"
          "130 30 6371.0  8000.0 3300.0\n"
          "131 30 6271.0  8110.0 3301.0\n"
          "131 30 6371.0  8010.0 3301.0\n");
    const Geo::GeographicGrid in_km(kPath);
    REQUIRE(in_km.Warnings().size() >= 1);
    REQUIRE(AnyNames(in_km.Warnings(), "6371"));
    SayEach("radii in kilometres:", in_km.Warnings());

    // And the same radii in metres are a model and say nothing.
    Write(kRegionalByRadius);
    const Geo::GeographicGrid in_metres(kPath);
    REQUIRE_EQ(static_cast<int>(in_metres.Warnings().size()), 0);
}

// =============================================================================
// What a band needs of the file
// =============================================================================

/**
 * @brief One modulus where a solid needs two.
 *
 * A file is not right or wrong on its own: `vp rho` is a complete model of a
 * fluid and half a model of a solid, and only the band knows which of the two it
 * is. Left unchecked the run does not fail -- it builds a solid out of whatever
 * the missing column defaults to, which is a shear velocity of nought
 * everywhere, and then propagates P waves through a mantle that carries no S.
 */
void TestAnElasticBandNeedsAShearVelocity() {
    Write(kRegionalWithoutVs);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(!grid.HasVs());

    const std::string refused = RefusedBand(grid, Band(true));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "vs"));
    REQUIRE(Names(refused, "shear modulus"));
    REQUIRE(Names(refused, kPath));
    Say("elastic band, no vs column:", refused);

    // The same file on the band it is a whole model of, which is the reason the
    // check belongs to the band and not to the load.
    REQUIRE_EQ(static_cast<int>(grid.CheckBand(Band(false)).size()), 0);

    // And a file that does carry the column passes the band that needs it,
    // which an assertion the wrong way round would refuse along with every
    // legitimate elastic model there is.
    Write(kRegional);
    const Geo::GeographicGrid with_vs(kPath);
    REQUIRE(with_vs.HasVs());
    REQUIRE_EQ(static_cast<int>(with_vs.CheckBand(Band(true)).size()), 0);
}

/**
 * @brief A shear velocity of nought is water, and water is not a solid band.
 *
 * The load accepts it, because an ocean layer is a real thing to write down and
 * the file cannot know what it will be asked to fill. On an elastic band it is a
 * solid with no rigidity: the shear modulus is zero over a whole layer, which is
 * a free surface in the middle of the model and a mass matrix that is singular
 * in the directions nothing holds. The fluid belongs on an acoustic band, where
 * the solver solves for a potential instead of pretending, and the message has
 * to say so and say where -- one fluid level in a file of a hundred thousand
 * rows is not something anybody finds from "the model is fluid somewhere".
 */
void TestAFluidBelongsOnAnAcousticBand() {
    Write(kRegionalWithAnOceanOnTop);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE(grid.HasVs());
    REQUIRE_NEAR(At(grid, 30.0, 130.0, 0.0).vs, 0.0, 1.0e-12);
    REQUIRE_NEAR(At(grid, 30.0, 130.0, 100000.0).vs, 4400.0, 1.0e-9);

    const std::string refused = RefusedBand(grid, Band(true));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "vs"));
    REQUIRE(Names(refused, "acoustic"));
    // The point itself, named axis by axis, so that it can be found in the file
    // with a text search.
    REQUIRE(Names(refused, "lon 130"));
    REQUIRE(Names(refused, "lat 30"));
    REQUIRE(Names(refused, "depth 0"));
    Say("a fluid level on a solid band:", refused);

    // The band it belongs on takes it without a word: `vs` is the column an
    // acoustic band never reads, and a file that carries one is warned about
    // rather than refused -- which is the next test.
    REQUIRE_EQ(static_cast<int>(grid.CheckBand(Band(false)).size()), 1);

    // A solid everywhere passes, so the refusal is about the nought and not
    // about having a `vs` column at all.
    Write(kRegional);
    const Geo::GeographicGrid solid(kPath);
    REQUIRE(RefusedBand(solid, Band(true)).empty());
}

/**
 * @brief Attenuation with nothing to attenuate by.
 *
 * Q is two more names in `columns` and nothing else, which is what makes a 3D
 * attenuation model free and what makes their absence quiet: a run that
 * attenuates against a file carrying neither has nothing deciding how much, and
 * the Zener units are built against whatever a missing column reads as. So both
 * are asked for where the physics is known, and the shear one only where there
 * is a shear wave to lose energy -- an acoustic band attenuates in the bulk
 * alone, and asking it for `qmu` would refuse every fluid model with an
 * attenuating run over it.
 */
void TestAttenuationNeedsItsQualityFactors() {
    Write(kRegional);
    const Geo::GeographicGrid none(kPath);
    REQUIRE(!none.HasQkappa());
    REQUIRE(!none.HasQmu());

    const std::string refused = RefusedBand(none, Band(true, true));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "qkappa"));
    REQUIRE(Names(refused, kPath));
    Say("attenuation, no Q column:", refused);

    // The bulk factor alone, which is a whole model for an acoustic band and
    // half of one for an elastic band.
    Write("columns  lon lat  vp vs rho qkappa\n"
          "130 30  8000.0 4400.0 3300.0 57823.0\n"
          "130 31  8010.0 4400.0 3300.0 57823.0\n"
          "131 30  8100.0 4400.0 3300.0 57823.0\n"
          "131 31  8110.0 4400.0 3300.0 57823.0\n");
    const Geo::GeographicGrid bulk_only(kPath);
    REQUIRE(bulk_only.HasQkappa());
    REQUIRE(!bulk_only.HasQmu());

    const std::string no_qmu = RefusedBand(bulk_only, Band(true, true));
    REQUIRE(!no_qmu.empty());
    REQUIRE(Names(no_qmu, "attribute 5"));
    REQUIRE(Names(no_qmu, "qmu"));
    Say("attenuation, no qmu column:", no_qmu);

    // The same file under an acoustic band, where the bulk factor is all there
    // is to ask for. Its `vs` column is the one warning it earns.
    const Geo::WarningLog acoustic = bulk_only.CheckBand(Band(false, true));
    REQUIRE_EQ(static_cast<int>(acoustic.size()), 1);
    REQUIRE(AnyNames(acoustic, "vs"));

    // And both columns satisfy both bands, which is what an assertion written
    // the wrong way round would refuse.
    Write(kRegionalWithQ);
    const Geo::GeographicGrid both(kPath);
    REQUIRE_EQ(static_cast<int>(both.CheckBand(Band(true, true)).size()), 0);
    REQUIRE_EQ(static_cast<int>(both.CheckBand(Band(false, true)).size()), 1);
}

/**
 * @brief A file that says more than the run needs is the lesser of the faults.
 *
 * A column nobody reads costs the run nothing and is not ambiguous, so it is
 * accepted -- but it is also the shape a real mistake takes: a file meant for
 * the attenuating band of a config given to the band above it, or an acoustic
 * entry pointed at the elastic model by one line of YAML. Saying it is the only
 * thing that separates the user who meant it from the one who did not, and the
 * message has to name the column, because "something in this file is unused" is
 * not a thing anybody can look for.
 */
void TestTheColumnsNobodyReadsAreWarnedAbout() {
    Write(kRegionalWithQ);
    const Geo::GeographicGrid grid(kPath);
    // The file loaded, and it had nothing of its own to say: everything below
    // is the band's, which is the whole reason it is not held on the grid.
    REQUIRE_EQ(static_cast<int>(grid.Warnings().size()), 0);
    REQUIRE(grid.HasVs());
    REQUIRE(grid.HasQkappa());
    REQUIRE(grid.HasQmu());

    const Geo::WarningLog acoustic = grid.CheckBand(Band(false, true));
    REQUIRE_EQ(static_cast<int>(acoustic.size()), 1);
    REQUIRE(AnyNames(acoustic, "vs"));
    REQUIRE(AnyNames(acoustic, "attribute 5"));
    SayEach("vs on an acoustic band:", acoustic);

    const Geo::WarningLog quiet = grid.CheckBand(Band(true, false));
    REQUIRE_EQ(static_cast<int>(quiet.size()), 1);
    REQUIRE(AnyNames(quiet, "qkappa"));
    REQUIRE(AnyNames(quiet, "qmu"));
    REQUIRE(AnyNames(quiet, "attribute 5"));
    SayEach("Q with attenuation off:", quiet);

    // Both at once, and still one sentence per fault rather than one per
    // column: a warning nobody finishes reading is a warning nobody reads.
    const Geo::WarningLog both = grid.CheckBand(Band(false, false));
    REQUIRE_EQ(static_cast<int>(both.size()), 2);
    REQUIRE(AnyNames(both, "vs"));
    REQUIRE(AnyNames(both, "qkappa"));
    SayEach("acoustic, not attenuating:", both);

    // The grid is const and five coefficients share it, so a band may not write
    // to it -- checking one band must leave the next one reading the same file.
    REQUIRE_EQ(static_cast<int>(grid.Warnings().size()), 0);
    REQUIRE_EQ(static_cast<int>(grid.CheckBand(Band(true, true)).size()), 0);

    // One column of the two, named on its own: a message listing both would
    // send the user looking for a `qkappa` column that is not there.
    Write("columns  lon lat  vp vs rho qmu\n"
          "130 30  8000.0 4400.0 3300.0 600.0\n"
          "130 31  8010.0 4400.0 3300.0 600.0\n"
          "131 30  8100.0 4400.0 3300.0 600.0\n"
          "131 31  8110.0 4400.0 3300.0 600.0\n");
    const Geo::GeographicGrid shear_only(kPath);
    const Geo::WarningLog one = shear_only.CheckBand(Band(true, false));
    REQUIRE_EQ(static_cast<int>(one.size()), 1);
    REQUIRE(AnyNames(one, "qmu"));
    REQUIRE(!AnyNames(one, "qkappa"));
    SayEach("qmu alone, attenuation off:", one);
}

/**
 * @brief A band deeper than its model, settled before the mesh is read.
 *
 * This is the ruling the format rests on. Continuing the deepest level downwards
 * puts an interface exactly where the file happens to stop, which is a reflector
 * nobody asked for and everybody would believe -- and unlike the lateral case it
 * is not a mesh-dependent accident but two numbers failing to reach each other,
 * so the user hears it while still looking at the config rather than at the
 * quadrature point that happened to be evaluated first. The message carries both
 * ranges because one of them alone says nothing about which end is wrong.
 */
void TestABandDeeperThanItsModelIsRefused() {
    Write(kRegional);
    const Geo::GeographicGrid grid(kPath);
    REQUIRE_NEAR(grid.ShallowestDepth(), 0.0, 1.0e-6);
    REQUIRE_NEAR(grid.DeepestDepth(), 100000.0, 1.0e-6);

    Geo::GeographicBandRequirement deep = Band();
    deep.shallowest_depth = 0.0;
    deep.deepest_depth = 400000.0;
    const std::string refused = RefusedBand(grid, deep);
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "400"));      // where the band reaches
    REQUIRE(Names(refused, "100"));      // where the model stops
    REQUIRE(Names(refused, "below sea level"));
    REQUIRE(Names(refused, kPath));
    Say("a band 400 km deep, a model 100:", refused);

    // Exactly to the bottom, which is the case an off-by-one would refuse --
    // and with it every file cut to the band it was made for.
    Geo::GeographicBandRequirement exact = Band();
    exact.shallowest_depth = 0.0;
    exact.deepest_depth = 100000.0;
    REQUIRE(exact.DepthStated());
    REQUIRE(RefusedBand(grid, exact).empty());

    // And to the bottom as a coordinate written out to six figures rather than
    // as the same bits: the levels of a real file are printed decimals, and a
    // comparison that believes them to the ulp refuses on the rounding.
    Geo::GeographicBandRequirement rounded = exact;
    rounded.deepest_depth = 100000.005;
    REQUIRE(RefusedBand(grid, rounded).empty());

    // A kilometre past it is a kilometre past it.
    Geo::GeographicBandRequirement over = exact;
    over.deepest_depth = 101000.0;
    REQUIRE(!RefusedBand(grid, over).empty());

    // Reaching above the shallowest level is the other ruling and not this one:
    // the level is continued upwards, which is what lets a mesh with relief read
    // a file that starts at sea level, so a band above the model is accepted.
    Write("columns  lon lat depth  vp vs rho\n"
          "130 30  24400  8000.0 4400.0 3300.0\n"
          "130 30 220000  8100.0 4500.0 3400.0\n"
          "131 30  24400  8010.0 4400.0 3300.0\n"
          "131 30 220000  8110.0 4500.0 3400.0\n");
    const Geo::GeographicGrid mantle(kPath);
    Geo::GeographicBandRequirement crust_down = Band();
    crust_down.shallowest_depth = 0.0;
    crust_down.deepest_depth = 220000.0;
    REQUIRE(RefusedBand(mantle, crust_down).empty());

    // A band that does not know its own extent leaves the range empty, and the
    // check it cannot do here is the one the coefficient still does at the
    // point. A band of no thickness is not a band, so nothing legitimate is
    // caught by reading the degenerate range as "not stated".
    Geo::GeographicBandRequirement unstated = Band();
    REQUIRE(!unstated.DepthStated());
    REQUIRE(RefusedBand(grid, unstated).empty());

    // A file with no vertical column is constant with depth, so there is no
    // bottom for a band to fall off and the deepest band in the world fits.
    Write(kGlobalCentres);
    const Geo::GeographicGrid flat(kPath);
    REQUIRE(!flat.HasVertical());
    Geo::GeographicBandRequirement whole_earth = Band(false);
    whole_earth.shallowest_depth = 0.0;
    whole_earth.deepest_depth = 6371000.0;
    REQUIRE(RefusedBand(flat, whole_earth).empty());
}

// =============================================================================
// The report
// =============================================================================

/**
 * @brief What was loaded, stated so that a person can see it.
 *
 * The errors this format cannot detect are the ones where every number is
 * plausible and only the labels are wrong: a lon and a lat swapped near the
 * equator, a model read against a surface it was not built on. Both are visible
 * in a range printed beside a datum and invisible everywhere else, which is why
 * this is printed on every run and not behind a flag.
 */
void TestTheReport() {
    Write(kRegional);
    const Geo::GeographicGrid grid(kPath);

    std::ostringstream out;
    Geo::WriteGeographicGridReport(out, grid);
    const std::string text = out.str();
    std::printf("%s", text.c_str());

    REQUIRE(!text.empty());
    REQUIRE(Names(text, kPath));
    REQUIRE(Names(text, "lon"));
    REQUIRE(Names(text, "lat"));
    REQUIRE(Names(text, "depth"));
    REQUIRE(Names(text, "vp"));
    REQUIRE(Names(text, "rho"));

    // The ranges, so that a latitude of 130 is in front of somebody.
    REQUIRE(Names(text, "130"));
    REQUIRE(Names(text, "132"));

    // The datum, which is the whole reason the report exists: depth, radius and
    // the surface the two are related by, printed together. Both readings, not
    // the surface alone -- a model built against 6371 km and read under a
    // config declaring something else shifts wholesale, and the shift shows in
    // the radii and not in the depths that were written down.
    REQUIRE(Names(text, "geographic"));
    REQUIRE(Names(text, "radius"));
    REQUIRE(Names(text, "6371"));    // the surface, and the shallowest radius
    REQUIRE(Names(text, "6271"));    // the deepest, which only the range gives
    REQUIRE(Names(text, "below sea level"));

    // The clamping, which is a ruling and not an accident: a mesh with relief
    // reaches above any file that starts at sea level, and a user who is not
    // told reads the continued level as a reading of their own model.
    REQUIRE(Names(text, "above the shallowest level"));

    // The same model in the other spelling, whose report is the same two
    // readings the other way up. This is the spelling the header recommends and
    // it is the one whose surface would otherwise never be printed beside a
    // radius anybody could check.
    Write(kRegionalByRadius);
    const Geo::GeographicGrid by_radius(kPath);
    std::ostringstream radius_out;
    Geo::WriteGeographicGridReport(radius_out, by_radius);
    const std::string radius_text = radius_out.str();
    std::printf("%s", radius_text.c_str());

    REQUIRE(by_radius.VerticalIsRadius());
    REQUIRE(Names(radius_text, "radius"));
    REQUIRE(Names(radius_text, "6371"));
    REQUIRE(Names(radius_text, "6271"));
    REQUIRE(Names(radius_text, "below sea level"));
    REQUIRE(Names(radius_text, "above the shallowest level"));

    Write(kOnGeocentricLatitude);
    const Geo::GeographicGrid on_sphere(kPath);
    std::ostringstream sphere_out;
    Geo::WriteGeographicGridReport(sphere_out, on_sphere);
    const std::string sphere_text = sphere_out.str();
    REQUIRE(Names(sphere_text, "geocentric"));
    // No vertical column, so there is nothing to clamp onto and the report says
    // what the model is instead of a range it does not have.
    REQUIRE(!on_sphere.HasVertical());
    REQUIRE(Names(sphere_text, "constant"));
    REQUIRE(!Names(sphere_text, "above the shallowest level"));

    // A warning is of no use held where nobody prints it.
    Write(kGlobalEdgesDisagreeing);
    const Geo::GeographicGrid disagreeing(kPath);
    std::ostringstream warned;
    Geo::WriteGeographicGridReport(warned, disagreeing);
    const std::string warned_text = warned.str();
    REQUIRE(disagreeing.Warnings().size() >= 1);
    REQUIRE(Names(warned_text, disagreeing.Warnings()[0].c_str()));

    // And on a grid that closes, what closing means for a lookup: every
    // longitude inside it, and the pole row standing for everything past the
    // outermost latitude. Neither is readable off the ranges above -- a lat
    // range ending at 90 and one ending at 89.5 print alike and behave alike
    // only because the grid wraps.
    REQUIRE(disagreeing.WrapsInLongitude());
    REQUIRE(Names(warned_text, "every longitude is inside the model"));
    REQUIRE(Names(warned_text, "takes the pole row"));

    // A regional grid closes on nothing, so it must not say that it does.
    Write(kRegional);
    const Geo::GeographicGrid chunk(kPath);
    std::ostringstream chunk_out;
    Geo::WriteGeographicGridReport(chunk_out, chunk);
    REQUIRE(!chunk.WrapsInLongitude());
    REQUIRE(!Names(chunk_out.str(), "every longitude is inside the model"));
}

/**
 * @brief A band's warnings under the same heading as the file's.
 *
 * They are about this file and are of no use in a second block further down the
 * log, where the reader has to work out which of three models they refer to --
 * and the call that prints them is the call that runs the check, so that
 * forgetting the report and forgetting the check are one mistake rather than
 * two.
 */
void TestTheReportCarriesABandsWarnings() {
    Write(kRegionalWithQ);
    const Geo::GeographicGrid grid(kPath);

    std::ostringstream plain_out;
    Geo::WriteGeographicGridReport(plain_out, grid);
    const std::string plain = plain_out.str();

    std::ostringstream with_band_out;
    Geo::WriteGeographicGridReport(with_band_out, grid,
                                   grid.CheckBand(Band(false, false)));
    const std::string with_band = with_band_out.str();
    std::printf("%s", with_band.c_str());

    // The same report, plus what the band had to say about the file. Everything
    // the two-argument call prints is still printed and in the same order: the
    // ranges and the datum are what the report is for, and a band's reading of
    // the file is an addition to it rather than a substitute.
    REQUIRE(with_band.size() > plain.size());
    REQUIRE_EQ(static_cast<int>(with_band.compare(0, plain.size(), plain)), 0);

    REQUIRE(Names(with_band, "warning"));
    REQUIRE(Names(with_band, "vs"));
    REQUIRE(Names(with_band, "qkappa"));
    REQUIRE(Names(with_band, "attribute 5"));

    // And the band that reads every column adds nothing, so a run whose config
    // and file agree prints the report it always printed.
    std::ostringstream fitting_out;
    Geo::WriteGeographicGridReport(fitting_out, grid,
                                   grid.CheckBand(Band(true, true)));
    REQUIRE_EQ(static_cast<int>(fitting_out.str().compare(plain)), 0);
}

}  // namespace

int main() {
    TestWrappingIsSpanPlusOneStep();
    TestTheDateLineIsOneRegionWrittenTwoWays();
    TestTheTwoLongitudeConventions();
    TestAGlobalGridOnCellCentresClampsAtThePoles();
    TestAGlobalGridOnCellEdgesWarnsWhenThePolesDisagree();
    TestInterpolationNearThePoles();
    TestInterpolationAcrossTheDateLine();
    TestTheTwoLatitudes();
    TestLatitudeOutsideNinetyIsRefused();
    TestTheTwoVerticalsAreOneModel();
    TestVerticalsOffThePlanetAreRefused();
    TestAboveTheTopAndBelowTheBottom();
    TestThePhysicsItRefuses();
    TestTheTwoQualityFactors();
    TestDepthInKilometresIsWarnedAboutOnly();
    TestAnElasticBandNeedsAShearVelocity();
    TestAFluidBelongsOnAnAcousticBand();
    TestAttenuationNeedsItsQualityFactors();
    TestTheColumnsNobodyReadsAreWarnedAbout();
    TestABandDeeperThanItsModelIsRefused();
    TestTheReport();
    TestTheReportCarriesABandsWarnings();
    std::remove(kPath);
    return 0;
}
