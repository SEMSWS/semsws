// SPDX-License-Identifier: GPL-3.0-or-later
// material_geographic_model_test — a user's own model, read at the quadrature
// points of a mesh.
//
// Nothing on this path fails loudly by itself. A lattice recovered with two of
// its axes exchanged loads, interpolates, and returns velocities in the right
// range. A latitude read in the frame the file was not written in moves every
// value 21 km towards the equator and returns velocities in the right range. A
// mesh that reaches past the edge of the box is handed the edge continued
// sideways, and returns velocities in the right range. Each of the three
// produces a wavefield of a plausible Earth, and none of them is the Earth the
// file describes.
//
// So what is asserted here is not that a lookup answers sensibly. It is that
// the model is reproduced to the last digit at *every* quadrature point of a
// whole mesh — a sweep, because a lattice one axis out is right along the
// diagonal and wrong everywhere else, and one probe point is exactly the thing
// that would not notice — and that wherever the mesh leaves the model the run
// stops and says where it was standing when it did.
//
// The expectation is never a number written down beside the file. It is the
// same function the file was generated from, evaluated at the place the
// quadrature point turned out to be: the file's fields are linear in longitude,
// latitude and depth, which multilinear interpolation reproduces exactly, so
// "the model at this point" is arithmetic rather than a table to look up. A
// test that compared against values chosen in advance for a point it assumed it
// had hit would be pinning the assumption and not the model.

#include "geo/EllipticityModel.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeographicGrid.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/GeographicModelCoefficient.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// The datum everything here shares: the mesh's shells are cut against it and
/// the file's depths are measured down from it. Stated once, because a model
/// read against a surface radius it was not written against shifts wholesale
/// and in silence, and that is the one error a test writing both halves itself
/// could arrange without noticing.
const double kSurface = Geo::kEarthRadius;

/// Where the regional chunks are centred [deg]. Geographic, which is what a map
/// states and what ChunkMeshOptions takes.
const double kCentreLat = 30.0;
const double kCentreLon = 130.0;

/// The solver order the quadrature rule belongs to.
const int kOrder = 4;

// =============================================================================
// Writing a model out
// =============================================================================

/**
 * @brief One field of a model, as a function of where it is.
 *
 * The file and the expectation come from one of these, which is the point: the
 * file is this function sampled on a lattice, and what a quadrature point
 * should read is this function at the quadrature point. Nothing is written down
 * twice, so nothing can be written down twice differently.
 */
using Sample = std::function<double(double lon_deg, double lat_deg,
                                    double depth)>;

/**
 * @brief A model file, before it is a file.
 *
 * The fixtures of the two geo tests are string literals, and are right to be:
 * what those files test is how the text is read. What these test is what a mesh
 * makes of the numbers, and a box wide enough to hold a mesh is eighty rows
 * nobody can check by eye. So the box is stated as its knots and the numbers
 * are generated from the field functions above.
 *
 * A null field is a column the file does not carry, which is how the four
 * band-dependent rulings get their fixtures: `vp rho` alone is a whole model of
 * a fluid and half a model of a solid.
 */
struct ModelFile {
    std::vector<double> lon;
    std::vector<double> lat;
    /// Empty writes no vertical column at all, i.e. a model constant with depth.
    std::vector<double> depth;

    Sample vp;
    Sample vs;
    Sample rho;
    Sample qkappa;
    Sample qmu;

    /// The file's own latitude convention, as its `latitude` key states it.
    bool geocentric = false;
};

void Write(const std::string& path, const ModelFile& model) {
    std::ostringstream text;
    // Seventeen digits, so that a level written out and read back is the same
    // double. A file rounded to six would make every "exactly" below a
    // statement about the rounding instead of about the reading.
    text << std::setprecision(17);

    if (model.geocentric) { text << "latitude geocentric\n"; }

    text << "columns  lon lat";
    if (!model.depth.empty()) { text << " depth"; }
    if (model.vp) { text << " vp"; }
    if (model.vs) { text << " vs"; }
    if (model.rho) { text << " rho"; }
    if (model.qkappa) { text << " qkappa"; }
    if (model.qmu) { text << " qmu"; }
    text << "\n";

    // One level of zero depth when there is no vertical column, so that the
    // field functions are called the same way either way.
    const std::vector<double> levels =
        model.depth.empty() ? std::vector<double>{0.0} : model.depth;

    for (const double lon : model.lon) {
        for (const double lat : model.lat) {
            for (const double depth : levels) {
                text << lon << ' ' << lat;
                if (!model.depth.empty()) { text << ' ' << depth; }
                if (model.vp) { text << ' ' << model.vp(lon, lat, depth); }
                if (model.vs) { text << ' ' << model.vs(lon, lat, depth); }
                if (model.rho) { text << ' ' << model.rho(lon, lat, depth); }
                if (model.qkappa) {
                    text << ' ' << model.qkappa(lon, lat, depth);
                }
                if (model.qmu) { text << ' ' << model.qmu(lon, lat, depth); }
                text << '\n';
            }
        }
    }

    std::ofstream out(path.c_str(), std::ios::binary);
    out << text.str();
}

/// @a surface_radius is the sea level the file's depths are measured down from,
/// which is the run's own and not a constant: it is defaulted here because
/// every case but one shares the mesh's, and named there because a model read
/// against a surface it was not written against shifts wholesale and in
/// silence.
std::shared_ptr<const Geo::GeographicGrid> Load(const ModelFile& model,
                                                const char* path,
                                                double surface_radius =
                                                    kSurface) {
    Write(path, model);
    Geo::GeographicGridOptions options;
    options.surface_radius = surface_radius;
    return std::make_shared<const Geo::GeographicGrid>(path, options);
}

// =============================================================================
// The models
// =============================================================================

/**
 * @brief A different gradient on every axis and on every field.
 *
 * This is what a sweep is measured against, and every coefficient in it is
 * doing a job. The three coordinate gradients differ by a factor of ten each,
 * so a lattice with its axes exchanged is not merely wrong but wrong by an
 * amount no rounding could produce. The five fields differ from each other, so
 * a coefficient reporting the wrong column reports a number from the wrong
 * thousand. And the latitude gradient is 10 m/s per degree, which turns the
 * 0.19 degrees between the two latitude frames into a couple of m/s -- far
 * above the 1e-9 the sweep is asserted to, so reading a map's latitude as a
 * direction from the centre cannot pass.
 *
 * Linear in each coordinate separately and with no cross terms, so multilinear
 * interpolation reproduces it exactly between the knots as well as on them.
 */
double GradedVp(double lon, double lat, double depth) {
    return 8000.0 + 100.0 * (lon - 130.0) + 10.0 * (lat - 30.0) + 0.005 * depth;
}
double GradedVs(double lon, double lat, double depth) {
    return 4400.0 + 50.0 * (lon - 130.0) + 5.0 * (lat - 30.0) + 0.002 * depth;
}
double GradedRho(double lon, double lat, double depth) {
    return 3300.0 + 20.0 * (lon - 130.0) + 2.0 * (lat - 30.0) + 0.001 * depth;
}
/// Two orders of magnitude apart, the way a real pair is: the mantle barely
/// attenuates in compression and does in shear. Nothing but the size separates
/// the two columns, so a reading with them the wrong way round is 57823 where
/// 600 belongs.
double GradedQkappa(double lon, double lat, double depth) {
    return 57823.0 + 10.0 * (lon - 130.0) + 1.0 * (lat - 30.0) +
           0.0005 * depth;
}
double GradedQmu(double lon, double lat, double depth) {
    return 600.0 + 2.0 * (lon - 130.0) + 0.5 * (lat - 30.0) + 0.001 * depth;
}

/// The box every regional fixture is cut from unless a case needs it narrower:
/// wide enough that a ten degree chunk over Kyushu is well inside it, so that
/// nothing in a sweep is a coverage question.
ModelFile Graded() {
    ModelFile model;
    model.lon = {110.0, 130.0, 150.0};
    model.lat = {10.0, 30.0, 50.0};
    model.depth = {0.0, 150000.0, 300000.0};
    model.vp = GradedVp;
    model.vs = GradedVs;
    model.rho = GradedRho;
    return model;
}

/// The value at a place, from the same functions the file was written from.
double Want(const Sample& field, const Geo::Latitude& lat, double lon_deg,
            double depth, bool geocentric = false) {
    return field(lon_deg, geocentric ? lat.Geocentric() : lat.Geographic(),
                 depth);
}

// =============================================================================
// The mesh, and where each of its quadrature points landed
// =============================================================================

/**
 * @brief The rule the material builder samples a coefficient on.
 *
 * Gauss-Lobatto and not Gauss-Legendre, and it matters here for the reason it
 * matters everywhere in this directory: Legendre points are interior, so they
 * never land on the top of an element and never reach the free surface, the
 * bottom of the model, or the edge of the box -- which is to say they never
 * meet any of the rulings this file is about.
 */
IntegrationRule GLLRule(int order) {
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    IntegrationRule ir_1d = gll.Get(Geometry::SEGMENT, 2 * order - 1);
    return IntegrationRule(ir_1d, ir_1d, ir_1d);
}

/// Where a quadrature point is on the planet, in the file's terms.
struct Place {
    Geo::Latitude lat = Geo::Latitude::Geocentric(0.0);
    double lon_deg = 0.0;
    double depth = 0.0;   ///< [m below sea level], negative above it
};

/**
 * @brief Crust1Coefficient's transform chain, written out a second time.
 *
 * Deliberately a second implementation and not a call into the first: the test
 * has to be able to say where it thinks the point is without asking the thing
 * it is testing. The one place it stops short of the coefficient is the
 * latitude, which stays typed -- the file decides which of the two frames it
 * wants, and a test that converted here would be asserting its own opinion of
 * the file's header.
 */
Place PlaceOf(ElementTransformation& T, const IntegrationPoint& ip,
              const Geo::EllipticityModel* ellipticity) {
    Vector xyz(3);
    T.Transform(ip, xyz);

    Geo::Point3 p{xyz(0), xyz(1), xyz(2)};
    if (ellipticity) { p = ellipticity->Remove(p); }

    const Geo::Spherical s = Geo::CartesianToSpherical(p);

    Place at;
    at.lat = Geo::Latitude::Geocentric(90.0 - s.theta * Geo::kRadToDeg);
    at.lon_deg = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
    at.depth = kSurface - Geo::Norm(p);
    return at;
}

using Visit = std::function<void(ElementTransformation&,
                                 const IntegrationPoint&, const Place&)>;

/// Every quadrature point of the mesh, in the order a builder would reach them.
void ForEachPoint(Mesh& mesh, const Geo::EllipticityModel* ellipticity,
                  const Visit& visit) {
    const IntegrationRule rule = GLLRule(kOrder);
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* T = mesh.GetElementTransformation(e);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            T->SetIntPoint(&ip);
            visit(*T, ip, PlaceOf(*T, ip, ellipticity));
        }
    }
}

/**
 * @brief A chunk over Kyushu, ten degrees across and 200 km deep in two bands.
 *
 * Two bands rather than one because two of the cases below need a mesh whose
 * halves can be given different models, and a mesh with an interface in it
 * costs the other cases nothing. Small on purpose: 8 elements at order 4 is a
 * thousand quadrature points, which is a sweep that runs in milliseconds and
 * still covers every corner, edge and face of the box.
 */
Mesh MakeChunk(const std::vector<double>& interfaces,
               const std::vector<int>& counts,
               double centre_lon_deg = kCentreLon) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 10.0;
    options.angular_width_eta_deg = 10.0;
    options.center_lat_deg = kCentreLat;
    options.center_lon_deg = centre_lon_deg;
    options.n_xi = 2;
    options.n_eta = 2;
    options.geometry_order = 2;
    return BuildChunkMesh(options,
                          RadialLayering::FromInterfaces(interfaces, counts));
}

/// The two-band chunk the cases share: 200 to 100 km is attribute 1, 100 km to
/// the surface is attribute 2, since FromInterfaces numbers its bands upward
/// from the bottom.
Mesh MakeChunk200kmAt(double centre_lon_deg) {
    return MakeChunk({kSurface - 200000.0, kSurface - 100000.0, kSurface},
                     {1, 1}, centre_lon_deg);
}

Mesh MakeChunk200km() { return MakeChunk200kmAt(kCentreLon); }

/**
 * @brief SPECFEM's taper, applied directly, to put relief on the free surface.
 *
 * RadialSurfaceFit does this and then repairs the mesh with TMOP against a real
 * surface. A test that needs nothing but quadrature points above and below sea
 * level needs the first half alone: the relief is shared out over the outermost
 * @a taper_depth metres so no single element swallows it, which is all that
 * keeps the elements valid, and the shape of the relief is arbitrary as long as
 * it goes both ways -- there are mountains and there is bathymetry, and the
 * ruling is about the first.
 *
 * One full period across the chunk, so the summit sits exactly on the chunk's
 * centre and its elevation is a number this test can state rather than search
 * for.
 */
void AddRelief(Mesh& mesh, double amplitude, double taper_depth) {
    GridFunction* x = mesh.GetNodes();
    REQUIRE(x != nullptr);

    const int n = x->FESpace()->GetNDofs();
    const double r_taper = kSurface - taper_depth;
    for (int i = 0; i < n; i++) {
        const Geo::Point3 p{(*x)(i), (*x)(i + n), (*x)(i + 2 * n)};
        const double r = Geo::Norm(p);
        if (r <= r_taper) { continue; }

        const Geo::Spherical s = Geo::CartesianToSpherical(p);
        const double lon = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
        const double elevation =
            amplitude * std::cos(2.0 * Geo::kPi * (lon - kCentreLon) / 10.0);
        const double gamma = (r - r_taper) / (kSurface - r_taper);
        const double moved = r + std::min(1.0, gamma) * elevation;

        (*x)(i) = static_cast<real_t>(p.x * moved / r);
        (*x)(i + n) = static_cast<real_t>(p.y * moved / r);
        (*x)(i + 2 * n) = static_cast<real_t>(p.z * moved / r);
    }
    mesh.NodesUpdated();
}

// =============================================================================
// Asking, and being refused
// =============================================================================

/**
 * @brief A band as the layer above states one.
 *
 * Named the way a refusal has to quote it: the file is the same file for every
 * band that reads it, so a message naming only the path tells a user with five
 * entries which one to look at with a probability of one in five. Elastic and
 * not attenuating unless a case says otherwise, that being what a band is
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

GeographicModelOptions Options(const Geo::GeographicBandRequirement& band,
                               const Geo::EllipticityModel* ellipticity =
                                   nullptr) {
    GeographicModelOptions options;
    options.band = band;
    if (ellipticity) {
        options.ellipticity =
            std::make_shared<const Geo::EllipticityModel>(*ellipticity);
    }
    return options;
}

/// What the constructor said, or empty when it built. Only
/// std::invalid_argument is caught: refusing for another reason is refusing for
/// the wrong reason, and letting that one escape says so.
std::string RefusedField(
    const std::shared_ptr<const Geo::GeographicGrid>& grid, RadialField field,
    const GeographicModelOptions& options) {
    try {
        GeographicModelCoefficient coefficient(grid, field, options);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return std::string();
}

/// The same, at a quadrature point.
std::string RefusedAt(GeographicModelCoefficient& coefficient,
                      ElementTransformation& T, const IntegrationPoint& ip) {
    try {
        coefficient.Eval(T, ip);
    } catch (const std::invalid_argument& e) {
        return std::string(e.what());
    }
    return std::string();
}

bool Names(const std::string& message, const char* what) {
    return message.find(what) != std::string::npos;
}

/**
 * @brief Whether a message quotes a number, whatever precision it chose.
 *
 * A refusal has to name the place it refused at, and the assertion that it does
 * cannot depend on how many decimals the message prints or whether it prints
 * metres or kilometres. So the number is looked for at every rounding from the
 * whole down to a thousandth, and the depths the cases below use are chosen so
 * that the kilometre spelling is a prefix of the metre one -- 137 km is 137000
 * m, and a message containing either contains "137".
 */
bool NamesNumber(const std::string& message, double value) {
    char buffer[64];
    for (int decimals = 0; decimals <= 3; decimals++) {
        std::snprintf(buffer, sizeof(buffer), "%.*f", decimals, value);
        if (Names(message, buffer)) { return true; }
    }
    return false;
}

/**
 * @brief The same, for a latitude, in either frame.
 *
 * Which of the two a refusal quotes is the message's business: the point is
 * geocentric because it is a direction from the centre, and the user reading the
 * message is looking at a map. Both are the same place and either identifies it,
 * so what is asserted is that the point was named and not which convention was
 * chosen to name it in -- an assertion on the convention would be this test
 * having an opinion about wording.
 */
bool NamesLatitude(const std::string& message, const Geo::Latitude& lat) {
    return NamesNumber(message, lat.Geographic()) ||
           NamesNumber(message, lat.Geocentric());
}

/// Report what was refused and what was said, so that a run of this test reads
/// as the catalogue of messages a user will actually meet.
void Say(const char* what, const std::string& message) {
    std::printf("  %-32s %s\n", what, message.c_str());
}

/**
 * @brief What a coefficient says at the one point of the mesh whose place is
 *        known in advance.
 *
 * The chunk is centred on 30 N 130 E with an even number of elements each way,
 * so the centre of the chunk is a node, and Gauss-Lobatto puts a quadrature
 * point on a node exactly. At the free surface that is a point whose latitude,
 * longitude and depth are 30, 130 and 0 to the micro-degree and to the
 * millimetre -- and asserting that it was *found* there is the part that would
 * fail if the chunk had been placed by geocentric latitude, which would put its
 * centre 21 km from where the config asked for it.
 */
double AtTheChunkCentre(Mesh& mesh, GeographicModelCoefficient& coefficient) {
    double value = 0.0;
    double best = 1.0e30;
    bool found = false;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        const double miss = std::fabs(at.lat.Geographic() - kCentreLat) +
                            std::fabs(at.lon_deg - kCentreLon) +
                            std::fabs(at.depth) / 1000.0;
        if (miss > best) { return; }
        best = miss;
        // A node's position is stored in real_t: to the micro-degree and the
        // millimetre in double, to some metres in single, where a unit in the
        // last place of an Earth radius is half a metre. Either is far inside
        // the 21 km the geocentric mistake would put it.
        const double earth = 6.371e6;
        const double metres = SemTestTol(1.0e-3 / earth) * earth;
        const double degrees =
            std::max(1.0e-9, metres / earth * 180.0 / 3.14159265358979323846);
        if (miss > std::max(1.0e-6, 2.0 * degrees + metres / 1000.0)) {
            return;
        }

        REQUIRE_NEAR(at.lat.Geographic(), kCentreLat, degrees);
        REQUIRE_NEAR(at.lon_deg, kCentreLon, degrees);
        REQUIRE_NEAR(at.depth, 0.0, metres);
        value = coefficient.Eval(T, ip);
        found = true;
    });
    REQUIRE(found);
    return value;
}

// =============================================================================
// A point whose latitude, longitude and depth are known in advance
// =============================================================================

/**
 * @brief The value the file states, at the place the file states it.
 *
 * 30 N, 130 E and depth zero are three knots of the file, so what the point at
 * the chunk's centre should read is not an interpolation between rows but a
 * row: 8000 m/s and 3300 kg/m3, written down. See AtTheChunkCentre for why
 * there is a quadrature point exactly there.
 *
 * The second half is the `latitude` key, which is the difference between this
 * coefficient and Crust1Coefficient and is worth its own reading: the same
 * eighteen rows under a header that says they are drawn on geocentric latitude
 * are a model 0.17 degrees further south, and the point that read a row now
 * lands between two.
 */
void TestAKnownPointReadsTheValueTheFileStates() {
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(Graded(), "material_geographic_model_known.txt");
    Mesh mesh = MakeChunk200km();

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));
    GeographicModelCoefficient rho(grid, RadialField::Density, Options(band));

    // The row of the file, not a reading near it.
    REQUIRE_NEAR(AtTheChunkCentre(mesh, vp), 8000.0, 1.0e-6);
    REQUIRE_NEAR(AtTheChunkCentre(mesh, rho), 3300.0, 1.0e-6);

    // The same numbers with one header line changed. The file now says its rows
    // are drawn on geocentric latitude, so the row that reads 30 is 0.18 degrees
    // of geographic latitude further south than it looks, and the mesh point
    // above lands between two of its rows instead of on one. The value moves by
    // the latitude gradient times that difference -- which is the whole content
    // of the `latitude` key, and is invisible in any other quantity.
    ModelFile geocentric = Graded();
    geocentric.geocentric = true;
    const std::shared_ptr<const Geo::GeographicGrid> other =
        Load(geocentric, "material_geographic_model_geocentric.txt");
    GeographicModelCoefficient vp_geocentric(other, RadialField::Vp,
                                             Options(band));

    const Geo::Latitude centre = Geo::Latitude::Geographic(kCentreLat);
    const double shift = 10.0 * (centre.Geographic() - centre.Geocentric());
    REQUIRE(std::fabs(shift) > 1.0);
    std::printf("  the two latitude frames at %g N are %.4f degrees and "
                "%.3f m/s apart\n",
                kCentreLat, centre.Geographic() - centre.Geocentric(), shift);

    REQUIRE_NEAR(AtTheChunkCentre(mesh, vp_geocentric), 8000.0 - shift,
                 SemTestTol(1.0e-6 / 8000.0) * 8000.0);
}

// =============================================================================
// The sweeps
// =============================================================================

/**
 * @brief One constant, at every quadrature point of the mesh, exactly.
 *
 * The single most important case in the file, and the cheapest to state: a
 * model with one value everywhere in it must come back as that value at every
 * point of a mesh inside it, five fields out of five, bit for bit. Everything
 * that can go wrong between a file and a quadrature point either shows up here
 * or does not exist, because there is no interpolation to hide behind and no
 * gradient to absorb a displacement -- a point read at the wrong place still
 * reads 8000, and a point read *outside* the model does not, because outside is
 * a refusal.
 *
 * The box is deliberately not square -- three longitudes, four latitudes, two
 * levels -- which is what makes it a check on the lattice and not only on the
 * plumbing. A lattice recovered with its first two axes exchanged puts the
 * latitude axis over 110 to 150, which the load refuses outright as a latitude
 * outside +-90, and puts the longitude axis over 10 to 40, which every point of
 * a chunk at 130 E is outside of. Either way this test stops.
 */
void TestAConstantFileIsExactAtEveryPoint() {
    ModelFile model;
    model.lon = {110.0, 130.0, 150.0};
    model.lat = {10.0, 20.0, 30.0, 40.0};
    model.depth = {0.0, 300000.0};
    model.vp = [](double, double, double) { return 8000.0; };
    model.vs = [](double, double, double) { return 4400.0; };
    model.rho = [](double, double, double) { return 3300.0; };
    model.qkappa = [](double, double, double) { return 57823.0; };
    model.qmu = [](double, double, double) { return 600.0; };

    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_constant.txt");
    Mesh mesh = MakeChunk200km();

    Geo::GeographicBandRequirement band = Band(true, true);
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;

    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));
    GeographicModelCoefficient vs(grid, RadialField::Vs, Options(band));
    GeographicModelCoefficient rho(grid, RadialField::Density, Options(band));
    GeographicModelCoefficient qkappa(grid, RadialField::Qkappa,
                                      Options(band));
    GeographicModelCoefficient qmu(grid, RadialField::Qmu, Options(band));

    // To the last digit of the interpolation's own arithmetic, which is not the
    // same as bit for bit: the eight corners of a cell are summed with weights
    // that come to one only to round-off, so a constant model comes back as
    // 3299.9999999999995 at some points and 3300 at others. A tolerance of 1e-14
    // is four orders above that and eleven below anything a misplaced point
    // could produce, since the model is one value everywhere and a reading from
    // the wrong place is not a reading of a different number -- it is a
    // refusal, or a lattice that never loaded.
    int points = 0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place&) {
        REQUIRE_NEAR_REL(vp.Eval(T, ip), 8000.0, 1.0e-14);
        REQUIRE_NEAR_REL(vs.Eval(T, ip), 4400.0, 1.0e-14);
        REQUIRE_NEAR_REL(rho.Eval(T, ip), 3300.0, 1.0e-14);
        REQUIRE_NEAR_REL(qkappa.Eval(T, ip), 57823.0, 1.0e-14);
        REQUIRE_NEAR_REL(qmu.Eval(T, ip), 600.0, 1.0e-14);
        points++;
    });
    std::printf("  a constant model, exact at %d points\n", points);
    REQUIRE(points > 500);
}

/**
 * @brief The same sweep with a gradient on every axis, which is what tells the
 *        axes apart.
 *
 * A constant model cannot say whether longitude went in where latitude was
 * meant, only that the point was somewhere in the box. This one can: the three
 * coordinate gradients are a factor of ten apart, so any exchange of two of
 * them moves the answer by hundreds of m/s, and the five fields carry different
 * gradients again, so a coefficient reporting the wrong column is out by
 * thousands. Held to 1e-9 relative, which is the arithmetic of the
 * interpolation and nothing physical -- a linear field on a lattice is
 * reproduced exactly, so any real error is orders of magnitude above this and a
 * looser bound would be an invitation.
 */
void TestAGradedFileIsExactAtEveryPoint() {
    ModelFile model = Graded();
    model.qkappa = GradedQkappa;
    model.qmu = GradedQmu;
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_graded.txt");
    Mesh mesh = MakeChunk200km();

    Geo::GeographicBandRequirement band = Band(true, true);
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;

    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));
    GeographicModelCoefficient vs(grid, RadialField::Vs, Options(band));
    GeographicModelCoefficient rho(grid, RadialField::Density, Options(band));
    GeographicModelCoefficient qkappa(grid, RadialField::Qkappa,
                                      Options(band));
    GeographicModelCoefficient qmu(grid, RadialField::Qmu, Options(band));

    double worst = 0.0;
    double lat_min = 90.0, lat_max = -90.0;
    double lon_min = 360.0, lon_max = -360.0;
    int points = 0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        const auto check = [&](double got, const Sample& field) {
            const double want = Want(field, at.lat, at.lon_deg, at.depth);
            worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
        };
        check(vp.Eval(T, ip), GradedVp);
        check(vs.Eval(T, ip), GradedVs);
        check(rho.Eval(T, ip), GradedRho);
        check(qkappa.Eval(T, ip), GradedQkappa);
        check(qmu.Eval(T, ip), GradedQmu);

        lat_min = std::min(lat_min, at.lat.Geographic());
        lat_max = std::max(lat_max, at.lat.Geographic());
        lon_min = std::min(lon_min, at.lon_deg);
        lon_max = std::max(lon_max, at.lon_deg);
        points++;
    });

    std::printf("  %d points over lat %.2f..%.2f, lon %.2f..%.2f, "
                "worst error %.2e\n",
                points, lat_min, lat_max, lon_min, lon_max, worst);
    REQUIRE(points > 500);
    REQUIRE(worst < SemTestTol(1.0e-9));

    // The sweep is only a sweep if the mesh has laterally been somewhere: a
    // chunk collapsed to its centre would pass everything above and prove
    // nothing about longitude at all.
    REQUIRE(lat_max - lat_min > 8.0);
    REQUIRE(lon_max - lon_min > 8.0);
}

// =============================================================================
// The spheroid
// =============================================================================

/**
 * @brief The pole of a spheroidal mesh is at depth zero, not at 14 km.
 *
 * A shell of the mesh is a sphere in the frame the mesh was built in, and the
 * stretch onto the spheroid then moves the free surface 14 km *inwards* at the
 * pole and 7 km outwards at the equator. Depth is measured after that stretch
 * is taken back out, which is what makes a constant depth in the file a
 * spheroidal shell in the mesh without the file carrying a correction of its
 * own -- and a coefficient told nothing about the ellipticity reads the polar
 * surface at 14 km depth, which on a file whose levels are 20 km apart is most
 * of a level.
 *
 * So the assertion is on the magnitude and not on a difference existing: the
 * corrected reading is the file's surface value, the uncorrected one is the
 * file's value 14 km down, and the gap between them is the file's own gradient
 * over exactly that distance. A spherical mesh built from the same layering is
 * the control -- there the pole *is* at 6371 km, and both readings agree.
 */
void TestTheNorthPoleIsAtDepthZeroOnASpheroid() {
    ModelFile model;
    model.lon = {-135.0, -45.0, 45.0, 135.0};   // 270 plus one step closes
    model.lat = {-90.0, 0.0, 90.0};
    model.depth = {0.0, 400000.0};
    // Depth alone, so the two poles' 360 values agree and the reading is a
    // statement about the radius and about nothing else.
    model.vp = [](double, double, double depth) {
        return 8000.0 + 0.005 * depth;
    };
    model.rho = [](double, double, double) { return 3300.0; };

    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_global.txt");
    REQUIRE_EQ(static_cast<int>(grid->Warnings().size()), 0);

    const Geo::PremModel prem;
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {SuggestCubeRadius(prem), Geo::kPremRICB, Geo::kPremRCMB,
         Geo::kPremRMoho, prem.SurfaceRadius()},
        {2, 2, 3, 1}, &prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 4;

    // Acoustic, because the file above carries a compressional velocity and a
    // density and nothing else: what is being read here is the vertical datum,
    // and a `vs` column added to satisfy a band would be a column no assertion
    // in this case ever looks at.
    Geo::GeographicBandRequirement band = Band(false);
    band.shallowest_depth = 0.0;
    band.deepest_depth = 400000.0;

    const Geo::EllipticityModel spheroid(prem);
    double polar_value[2] = {0.0, 0.0};
    double polar_raw[2] = {0.0, 0.0};
    double polar_depth[2] = {0.0, 0.0};

    for (int elliptic = 0; elliptic < 2; elliptic++) {
        Mesh mesh = BuildGlobalMesh(options, layering,
                                    elliptic ? &spheroid : nullptr);

        // The coefficient that knows how the mesh was built, and the one that
        // does not. On the spherical mesh the two are the same statement, which
        // is what makes it the control.
        GeographicModelCoefficient corrected(
            grid, RadialField::Vp, Options(band, elliptic ? &spheroid : nullptr));
        GeographicModelCoefficient uncorrected(grid, RadialField::Vp,
                                               Options(band));

        // The pole is a vertex of the cube the six chunks are welded on, so a
        // Gauss-Lobatto point lands on it exactly. Only the surface layer is
        // evaluated: the model is 400 km deep and the mesh is the whole planet,
        // so asking it anywhere else is the refusal two cases below.
        bool found = false;
        double best = 1.0e30;
        ForEachPoint(mesh, elliptic ? &spheroid : nullptr,
                     [&](ElementTransformation& T, const IntegrationPoint& ip,
                         const Place& at) {
            const double miss = 90.0 - at.lat.Geocentric() +
                                std::fabs(at.depth) / 1000.0;
            if (miss > best) { return; }
            best = miss;
            // Degrees plus kilometres; lifted to a position's rounding at
            // the surface when real_t is float.
            if (miss > SemTestTol(1.0e-6 / 6371.0) * 6371.0) { return; }

            Vector xyz(3);
            T.Transform(ip, xyz);
            const Geo::Point3 physical{xyz(0), xyz(1), xyz(2)};

            polar_depth[elliptic] = kSurface - Geo::Norm(physical);
            polar_value[elliptic] = corrected.Eval(T, ip);
            polar_raw[elliptic] = uncorrected.Eval(T, ip);

            // Un-stretched, this is the shell the mesher built, whatever the
            // physical radius is.
            REQUIRE_NEAR(at.depth, 0.0, SemTestTol(1.0e-3 / kSurface) * kSurface);
            REQUIRE_NEAR(polar_value[elliptic], 8000.0,
                         SemTestTol(1.0e-6 / 8000.0) * 8000.0);

            // And told nothing, it is the file read at the physical radius,
            // which is the error stated as a formula rather than as a symptom.
            REQUIRE_NEAR(polar_raw[elliptic],
                         8000.0 + 0.005 * polar_depth[elliptic],
                         SemTestTol(1.0e-6 / 8000.0) * 8000.0);
            found = true;
        });
        REQUIRE(found);
    }

    std::printf("  the north pole sits %.1f m below the reference sphere on "
                "the spheroid and %.1f m on the sphere\n",
                polar_depth[1], polar_depth[0]);

    // The spheroid's pole, in physical space, is 14 km inside the sphere's.
    REQUIRE_BETWEEN(polar_depth[1], 13000.0, 15000.0);
    REQUIRE_NEAR(polar_depth[0], 0.0, 1.0e-3);

    // 1e-6 m/s, or the rounding of 8000 m/s when real_t is float.
    const double kVpTol = SemTestTol(1.0e-6 / 8000.0) * 8000.0;

    // Corrected, the two meshes read the same file the same way -- which is the
    // property the correction exists for and the one an ellipticity applied
    // twice, or with the wrong sign, would break.
    REQUIRE_NEAR(polar_value[1], polar_value[0], kVpTol);
    REQUIRE_NEAR(polar_raw[0], polar_value[0], kVpTol);

    // And the amount at stake, as a magnitude rather than as an inequality: the
    // file's own gradient over those 14 km, which is 71 m/s here and would be a
    // whole level of a model whose levels are 20 km apart.
    const double at_stake = polar_raw[1] - polar_value[1];
    std::printf("  ignoring the ellipticity there costs %.1f m/s\n", at_stake);
    REQUIRE_NEAR(at_stake, 0.005 * (polar_depth[1] - polar_depth[0]), kVpTol);
    REQUIRE_BETWEEN(at_stake, 65.0, 75.0);
}

// =============================================================================
// Relief
// =============================================================================

/**
 * @brief Above sea level is a place, and a file that starts at sea level covers
 *        it.
 *
 * The mesher writes relief as an offset outward from the reference shell, so a
 * node on a 3 km summit is at depth -3000, and every model anybody publishes
 * starts at zero. Refusing there would refuse every topographic mesh against
 * every real file; continuing the topmost level upwards adds no discontinuity
 * to anything, since the level is what the model says about the ground.
 *
 * Clamping and extrapolating are only distinguishable on a file with a gradient
 * in depth, which is why this one has one: continued, the summit reads the
 * surface level; extrapolated, it reads 15 m/s more.
 */
void TestReliefReachesAboveSeaLevelAndClamps() {
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(Graded(), "material_geographic_model_relief.txt");
    REQUIRE_NEAR(grid->ShallowestDepth(), 0.0, 1.0e-6);

    Mesh mesh = MakeChunk200km();
    AddRelief(mesh, 3000.0, 100000.0);

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    int above_sea_level = 0;
    double highest = 0.0;
    double worst = 0.0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        // Never a refusal. This is the case that would stop a topographic run
        // dead at its first quadrature point.
        const double got = vp.Eval(T, ip);

        // Clamped onto the shallowest level, not continued past it.
        const double depth = std::max(0.0, at.depth);
        const double want = Want(GradedVp, at.lat, at.lon_deg, depth);
        worst = std::max(worst, std::fabs(got - want) / std::fabs(want));

        if (at.depth < 0.0) { above_sea_level++; }
        highest = std::min(highest, at.depth);
    });

    std::printf("  %d points above sea level, the highest at %.1f m depth, "
                "worst error %.2e\n", above_sea_level, highest, worst);
    REQUIRE(above_sea_level > 0);
    REQUIRE_NEAR(highest, -3000.0, 1.0);
    REQUIRE(worst < SemTestTol(1.0e-9));
}

/**
 * @brief Sea level is the model's own, not 6371 km.
 *
 * `radius` is the safer of the two spellings a file may be written in precisely
 * because this is settable: a run whose RadialModel1D declares another surface
 * radius measures every depth in every file it reads down from that one, and a
 * coefficient holding the constant instead reads the whole model shifted by the
 * difference. Nothing about the result looks wrong -- a mantle 21 km out is a
 * mantle -- so the only thing that catches it is a case where the two numbers
 * differ, and every other case in this file shares one number for the mesh and
 * the model on purpose.
 *
 * Twenty-one kilometres because it is the number this whole layer is arranged
 * around: what the flattening comes to on the ground, and about one level of a
 * file whose levels are 20 km apart. The depth gradient turns it into 105 m/s,
 * which is ten million times the tolerance the sweep is asserted to.
 */
void TestSeaLevelIsTheModelsOwn() {
    const double shift = 21000.0;
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(Graded(), "material_geographic_model_datum.txt",
             kSurface - shift);
    REQUIRE_NEAR(grid->SurfaceRadius(), kSurface - shift, 1.0e-6);

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    Mesh mesh = MakeChunk200km();
    int clamped = 0;
    double worst = 0.0;
    double apart = 0.0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        // PlaceOf measures from the mesh's own surface, which is where this
        // model's sea level is not: the same point is 21 km shallower in the
        // file's terms, and the outermost 21 km of the mesh is above the file
        // altogether and clamped onto its top level.
        const double depth = std::max(0.0, at.depth - shift);
        const double got = vp.Eval(T, ip);
        const double want = Want(GradedVp, at.lat, at.lon_deg, depth);
        worst = std::max(worst, std::fabs(got - want) / std::fabs(want));

        // What the same point would read against 6371 km, which is what makes
        // this a test and not a restatement of the arithmetic.
        apart = std::max(apart,
                         std::fabs(got - Want(GradedVp, at.lat, at.lon_deg,
                                              at.depth)));
        if (at.depth < shift) { clamped++; }
    });

    std::printf("  a model whose sea level is %.0f km below the mesh's reads "
                "%.1f m/s from it, %d points clamped, worst error %.2e\n",
                shift / 1000.0, apart, clamped, worst);
    REQUIRE(clamped > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));
    REQUIRE_NEAR(apart, 105.0, 1.0);
}

// =============================================================================
// Coverage
// =============================================================================

/**
 * @brief A band deeper than its model, refused before the mesh is touched.
 *
 * Continuing the deepest level downwards puts an interface exactly where the
 * file happens to stop, which is a reflector nobody asked for and everybody
 * would believe. Unlike the lateral case this is not a mesh-dependent accident
 * -- it is two numbers failing to reach each other -- so the coefficient refuses
 * to be built at all, whether or not the caller remembered to run CheckBand
 * first, and the message carries both ranges because either alone says nothing
 * about which end is wrong.
 */
void TestABandDeeperThanItsModelIsRefusedAtConstruction() {
    ModelFile model = Graded();
    model.depth = {0.0, 137000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_shallow.txt");
    REQUIRE_NEAR(grid->DeepestDepth(), 137000.0, 1.0e-6);

    Geo::GeographicBandRequirement deep = Band();
    deep.shallowest_depth = 0.0;
    deep.deepest_depth = 402000.0;

    const std::string refused =
        RefusedField(grid, RadialField::Vp, Options(deep));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(NamesNumber(refused, 402.0));   // where the band reaches
    REQUIRE(NamesNumber(refused, 137.0));   // where the model stops
    REQUIRE(Names(refused, "material_geographic_model_shallow.txt"));
    Say("a band 402 km deep, a model 137:", refused);

    // Every field of that band, not only the first one the builder happens to
    // ask for: the band is what cannot be filled, so which column is being
    // asked for makes no difference to it, and a check run once at the top of a
    // factory would pass four of the five.
    REQUIRE(!RefusedField(grid, RadialField::Vs, Options(deep)).empty());
    REQUIRE(!RefusedField(grid, RadialField::Density, Options(deep)).empty());
}

/**
 * @brief A model spanning its band exactly is accepted, at every point of it.
 *
 * The case an off-by-one would refuse, and with it every file ever cut to the
 * band it was made for -- which is why it is written down deliberately rather
 * than left to follow from the case above. It is also the case that decides
 * what the deepest ruling is a ruling about, because a mesh does not lie on the
 * shells it was cut at: a quadratic face through nodes on a sphere sags inside
 * it between them, by a metre and a half for the five degree elements here and
 * as the fourth power of the angle for wider ones. So a band cut at exactly the
 * depth the file stops at -- which is what the refusal above tells the user to
 * do -- has most of its deepest layer of quadrature points a metre past the
 * model, and a coefficient that refused a point for being past the file by a
 * metre would refuse the config its own message asked for.
 *
 * What is asserted is therefore both halves: nothing anywhere in the band is
 * refused, and the points inside the file are still read from it rather than
 * from an edge held over a whole band, which is what a coefficient that bought
 * the first half by giving up on the ruling would do.
 */
void TestAModelSpanningItsBandExactlyIsAccepted() {
    ModelFile model = Graded();
    model.depth = {0.0, 100000.0, 200000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_exact.txt");

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    REQUIRE(band.DepthStated());
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(band)).empty());

    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    // Which points the file itself stops short of is the grid's own reading and
    // is asked rather than second-guessed: a test deciding it from a bare depth
    // would be deciding it a metre out, and the count is what says the sag
    // really does reach past the file and the case is being exercised at all.
    int on_the_level = 0;
    int past_it = 0;
    double deepest = 0.0;
    double worst = 0.0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        deepest = std::max(deepest, at.depth);
        if (grid->At(at.lat, at.lon_deg, at.depth).miss ==
            Geo::kGridBelowDeepest) {
            past_it++;
        }

        // Held at the deepest level over the sag and read from the file
        // everywhere else, which is one expression and not two branches
        // precisely because the boundary is what is in question.
        const double got = vp.Eval(T, ip);
        const double want = Want(GradedVp, at.lat, at.lon_deg,
                                 std::min(at.depth, 200000.0));
        worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
        if (at.depth > 199999.0) { on_the_level++; }
    });

    std::printf("  %d points on the model's deepest level and %d past it by "
                "the sag, the deepest at %.3f m, worst error %.2e\n",
                on_the_level, past_it, deepest, worst);

    // The point of the case: the last level is read, not refused, and the
    // deepest layer of the mesh is where the two rulings meet.
    REQUIRE(on_the_level > 0);
    REQUIRE(past_it > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));

    // And the sag is the sag and not a mesh built somewhere else.
    REQUIRE_BETWEEN(deepest, 200000.0, 200010.0);
}

/**
 * @brief A mesh deeper than the band it was given, refused naming both ranges.
 *
 * The sag above is a metre; this is the other side of the same ruling, and the
 * distance between them is what the slack is for. The band states 100 km, the
 * file covers it, and the elements handed to the coefficient reach 200 -- an
 * attribute holding elements the band's own range does not describe, which is a
 * mesh that does not match the config rather than a model that does not match
 * the mesh. The load cannot see it: both numbers it was given are consistent.
 *
 * So the message has to separate the two, because the fixes are opposite ones:
 * this user has to look at their mesh, and the user whose band stated nothing
 * has to look at their config. Both ranges are named and in the order the band
 * states them, since a range printed backwards reads as a different fault.
 */
void TestAMeshDeeperThanItsBandNamesBothRanges() {
    ModelFile model = Graded();
    model.depth = {0.0, 137000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_deep_mesh.txt");

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 100000.0;
    REQUIRE(band.DepthStated());

    // Nothing is wrong at the load: the file covers every metre the band says
    // it occupies.
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(band)).empty());

    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    std::string refused;
    int stopped = 0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        if (at.depth < 138000.0) { return; }
        const std::string said = RefusedAt(vp, T, ip);
        REQUIRE(!said.empty());
        if (refused.empty()) { refused = said; }
        stopped++;
    });

    REQUIRE(stopped > 0);
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(NamesNumber(refused, 137.0));   // where the model stops
    REQUIRE(NamesNumber(refused, 100.0));   // what the band said it was
    REQUIRE(Names(refused, "0 .. 100"));    // and in the order it said it
    REQUIRE(Names(refused, "the mesh that reaches past the band"));
    Say("a mesh past the band it was given:", refused);
}

/**
 * @brief A model ending above its band is clamped, not refused.
 *
 * The other end of the same axis and the opposite ruling: a file that starts at
 * 50 km says nothing about the crust above it, and continuing its topmost level
 * upwards is what a mantle model handed a mesh that reaches the surface has to
 * do. Refusing here would be refusing the ordinary case -- published upper
 * mantle models begin at the Moho -- and the check that it is a clamp and not an
 * extrapolation is again the depth gradient.
 */
void TestAModelEndingAboveItsBandIsClamped() {
    ModelFile model = Graded();
    model.depth = {50000.0, 300000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_deep_only.txt");
    REQUIRE_NEAR(grid->ShallowestDepth(), 50000.0, 1.0e-6);

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(band)).empty());

    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    int clamped = 0;
    double worst = 0.0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        const double got = vp.Eval(T, ip);
        const double depth = std::max(50000.0, at.depth);
        const double want = Want(GradedVp, at.lat, at.lon_deg, depth);
        worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
        if (at.depth < 50000.0) { clamped++; }
    });

    std::printf("  %d points above the model's top level, worst error %.2e\n",
                clamped, worst);
    REQUIRE(clamped > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));
}

/**
 * @brief Below the deepest level, refused at the point.
 *
 * The check above settles this at load whenever the band states its extent, and
 * a caller that does not know its band's extent leaves the range empty. This is
 * the backstop for that caller: the coefficient is built, the sweep answers
 * every point down to the bottom of the model, and the first point past it
 * stops the run. Refusing from inside Eval is against this layer's habit, and
 * the alternative here is a reflector at the depth the file ran out.
 */
void TestBelowTheDeepestLevelIsRefusedAtThePoint() {
    ModelFile model = Graded();
    model.depth = {0.0, 137000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_bottom.txt");

    // The band that does not know how deep it goes, so nothing can be settled
    // at the load.
    const Geo::GeographicBandRequirement band = Band();
    REQUIRE(!band.DepthStated());
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(band)).empty());

    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    // Every point, and not only up to the first refusal: half of this ruling is
    // that the points above the bottom are still answered, and a coefficient
    // that refused the whole band would satisfy the other half on its own.
    std::string refused;
    double refused_depth = 0.0;
    int answered = 0;
    int stopped = 0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        // Which side of the bottom a point falls on is the grid's ruling and is
        // asked rather than restated -- the mesh sags a metre and a half inside
        // the shell it was cut at, so a test deciding it from a bare depth
        // would be deciding it a metre out.
        const Geo::GeographicSample sample =
            grid->At(at.lat, at.lon_deg, at.depth);
        if (sample.miss == Geo::kGridBelowDeepest) {
            const std::string said = RefusedAt(vp, T, ip);
            REQUIRE(!said.empty());
            if (refused.empty()) {
                refused = said;
                refused_depth = at.depth;
            }
            stopped++;
            return;
        }
        // At the free surface a float position can round a fraction of a
        // metre outward, which the grid rules "above" and clamps: still an
        // answer, and nothing a double build ever sees.
        REQUIRE(sample.miss == Geo::kGridInside ||
                (sample.miss == Geo::kGridAboveShallowest &&
                 at.depth > -SemTestTol(0.0) * kSurface));
        const double want = Want(GradedVp, at.lat, at.lon_deg, at.depth);
        REQUIRE_NEAR_REL(vp.Eval(T, ip), want, SemTestTol(1.0e-9));
        answered++;
    });

    REQUIRE(answered > 0);
    REQUIRE(stopped > 0);
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "depth"));
    REQUIRE(NamesNumber(refused, 137.0));

    // Where the mesh actually reached, which is the number the sentence exists
    // to put beside the one above: without it a message quoting the radius, or
    // the band's range, or nothing at all where the depth belongs satisfies
    // every other assertion here and tells the user only what they already
    // knew, which is what their file says.
    REQUIRE(NamesNumber(refused, refused_depth / 1000.0));

    // And it is this arm of the ruling and not the other one. A band that
    // stated its range would have had the arithmetic done at the load, so a
    // message telling this user that their mesh reaches past their band would
    // be sending them to look at a range they never wrote.
    REQUIRE(Names(refused, "stated no depth range"));
    std::printf("  answered %d points and refused %d, the first at %.0f m\n",
                answered, stopped, refused_depth);
    Say("a point below the deepest level:", refused);
}

/**
 * @brief Outside the box laterally, refused at the first point that is, named.
 *
 * The coverage failure a plausible-looking wavefield hides best. Continuing the
 * edge sideways fills half a mesh with the values of a boundary and produces a
 * seismogram nobody would question, so there is no fallback: the run stops. The
 * message has to carry the latitude and longitude, because "the mesh is outside
 * the model" is not something anybody can act on -- what they need is which
 * corner of which chunk, so they can widen the file or narrow the mesh.
 *
 * Whether the mesh reaches outside cannot be settled before the mesh exists,
 * which is why this one alone is left to Eval while the depth ruling is
 * settled at the load.
 */
void TestAPointOutsideTheModelIsRefusedNamingIt() {
    // Four degrees of model under ten degrees of mesh. The corners are outside
    // by degrees, not by rounding.
    ModelFile model = Graded();
    model.lon = {128.0, 130.0, 132.0};
    model.lat = {28.0, 30.0, 32.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_narrow.txt");

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;
    // Nothing about the file is wrong, and the load cannot know: a four degree
    // model is exactly right for a four degree mesh.
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(band)).empty());

    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    std::string refused;
    Place outside;
    int answered = 0;
    int stopped = 0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        // Which points are outside is the grid's own ruling, asked here rather
        // than restated: a test that decided it for itself would be asserting
        // its own reading of the edges against the coefficient's.
        const Geo::GeographicSample sample =
            grid->At(at.lat, at.lon_deg, at.depth);
        if (sample.miss == Geo::kGridOutsideLaterally) {
            const std::string said = RefusedAt(vp, T, ip);
            REQUIRE(!said.empty());
            if (refused.empty()) {
                refused = said;
                outside = at;
            }
            stopped++;
            return;
        }
        // Inside the box the model is read, edge cells included: a coefficient
        // that played safe by refusing a margin would pass every assertion
        // about the refusal and quietly cost the user the outer cell of every
        // model they ever wrote.
        REQUIRE(sample.miss == Geo::kGridInside);
        REQUIRE_NEAR_REL(vp.Eval(T, ip), sample.vp, SemTestTol(1.0e-12));
        answered++;
    });

    REQUIRE(answered > 0);
    REQUIRE(stopped > 0);
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "lat"));
    REQUIRE(Names(refused, "lon"));
    REQUIRE(NamesLatitude(refused, outside.lat));
    REQUIRE(NamesNumber(refused, outside.lon_deg));
    std::printf("  answered %d points and refused %d, the first at lat %.4f, "
                "lon %.4f\n", answered, stopped, outside.lat.Geographic(),
                outside.lon_deg);
    Say("a point off the map:", refused);

    // The same mesh inside a box that holds it is not refused anywhere, so the
    // refusal is about the coverage and not about the chunk's corners being
    // difficult.
    const std::shared_ptr<const Geo::GeographicGrid> wide =
        Load(Graded(), "material_geographic_model_wide.txt");
    GeographicModelCoefficient covered(wide, RadialField::Vp, Options(band));
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        const double want = Want(GradedVp, at.lat, at.lon_deg, at.depth);
        REQUIRE_NEAR_REL(covered.Eval(T, ip), want, SemTestTol(1.0e-9));
    });
}

/**
 * @brief The point and the model's edges, on one run.
 *
 * A model across the date line is one model written in two halves, and
 * GeographicGrid reports its edges as the run they make -- 170 .. 190, whether
 * the file wrote 185 or -175. A mesh point arrives normalised into
 * (-180, 180], so a point off the eastern edge of such a model is a negative
 * number, and a message quoting the two beside each other says the mesh reaches
 * -173 while the model spans 175 .. 185: the point is placed a third of the
 * planet from a model it is a degree outside of, and the user is told to widen
 * a file that is a degree short.
 *
 * The corner of the chunk west of the model prints the same either way, which
 * is why the point this asserts on is the easternmost one outside and not the
 * first: half the outside points cannot tell the two frames apart.
 */
void TestAPointPastADateLineModelIsNamedOnItsRun() {
    // One model over the date line, written as a file naturally would be: the
    // eastern half in negative longitudes. Wide in latitude, so that every
    // point outside it is outside in longitude and the message is about the
    // axis this case is about.
    ModelFile model;
    model.lon = {175.0, 180.0, -175.0};
    model.lat = {20.0, 30.0, 40.0};
    model.depth = {0.0, 300000.0};

    // No gradient in longitude, unlike every other fixture here: what this case
    // asserts is a sentence rather than a value, and a field written as a
    // function of a longitude that runs past 180 in one half of the file and
    // under -175 in the other would be a fixture needing the very frame that is
    // in question.
    model.vp = [](double, double lat, double depth) {
        return 8000.0 + 10.0 * (lat - 30.0) + 0.005 * depth;
    };
    model.vs = [](double, double lat, double depth) {
        return 4400.0 + 5.0 * (lat - 30.0) + 0.002 * depth;
    };
    model.rho = [](double, double lat, double depth) {
        return 3300.0 + 2.0 * (lat - 30.0) + 0.001 * depth;
    };
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_dateline.txt");
    REQUIRE_NEAR(grid->WestEdge(), 175.0, 1.0e-9);
    REQUIRE_NEAR(grid->EastEdge(), 185.0, 1.0e-9);

    Geo::GeographicBandRequirement band = Band();
    band.shallowest_depth = 0.0;
    band.deepest_depth = 200000.0;

    Mesh mesh = MakeChunk200kmAt(180.0);
    GeographicModelCoefficient vp(grid, RadialField::Vp, Options(band));

    std::string refused;
    double furthest = 0.0;
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        if (grid->At(at.lat, at.lon_deg, at.depth).miss !=
            Geo::kGridOutsideLaterally) {
            return;
        }
        // How far east of the western edge the point is, which is the frame the
        // edges are in. Written out here rather than asked of the grid, so that
        // what the message says is compared against a second opinion.
        const double east =
            std::fmod(at.lon_deg - grid->WestEdge() + 720.0, 360.0);
        if (east > 180.0 || east < furthest) { return; }
        furthest = east;
        refused = RefusedAt(vp, T, ip);
    });

    // A chunk ten degrees wide bulges past its nominal edges at the corners, so
    // there are points beyond an eastern edge that is ten degrees east of the
    // western one, and they are the ones the two frames disagree about.
    REQUIRE(furthest > 10.0);
    const double on_the_run = grid->WestEdge() + furthest;
    REQUIRE(on_the_run > 180.0);
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(NamesNumber(refused, on_the_run));

    // And not the same place written the other way. Both numbers name the point
    // and neither is wrong on its own; what is wrong is one of them printed
    // beside edges written in the other, which no reader can be expected to
    // undo in their head.
    REQUIRE(!NamesNumber(refused, Geo::NormalizeLongitude(on_the_run)));
    std::printf("  the mesh reaches %.4f east, i.e. %.4f normalised, against a "
                "model spanning %.0f .. %.0f\n", on_the_run,
                Geo::NormalizeLongitude(on_the_run), grid->WestEdge(),
                grid->EastEdge());
    Say("a point past the date line:", refused);
}

// =============================================================================
// One file, several bands; several files, one band each
// =============================================================================

/// Which band an element belongs to, by the attribute the layering wrote on it:
/// FromInterfaces numbers upward from the bottom, so 1 is the deep band and 2
/// the shallow one, and the centre radius is asserted against that rather than
/// assumed from it.
int BandOfElement(Mesh& mesh, int e) {
    ElementTransformation* T = mesh.GetElementTransformation(e);
    const IntegrationPoint& centre =
        Geometries.GetCenter(mesh.GetElementGeometry(e));
    T->SetIntPoint(&centre);
    Vector p(3);
    T->Transform(centre, p);
    const double r = std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));
    const int attribute = T->Attribute;
    REQUIRE_EQ(attribute, r < kSurface - 100000.0 ? 1 : 2);
    return attribute;
}

/**
 * @brief One file, read by two bands of different depths.
 *
 * The ordinary case for a model that spans an interface the mesh has to respect:
 * the file knows nothing about bands, and two of them read it with two
 * requirements. They share the grid rather than each loading it -- a one degree
 * global model at forty levels is 117 MB of text, and a run that reads it once
 * per band per field reads it ten times -- so what is asserted is that both
 * bands answer from the same object and that each answers for its own elements.
 */
void TestOneFileFillsSeveralBands() {
    ModelFile model = Graded();
    // Deeper than the mesh, because a curved element sags a metre and a half
    // inside the shell it was cut at and this case is about the bands rather
    // than about that boundary -- which is the case above.
    model.depth = {0.0, 100000.0, 300000.0};
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_two_bands.txt");

    Geo::GeographicBandRequirement lower = Band();
    lower.band = "attribute 1";
    lower.shallowest_depth = 100000.0;
    lower.deepest_depth = 200000.0;

    Geo::GeographicBandRequirement upper = Band();
    upper.band = "attribute 2";
    upper.shallowest_depth = 0.0;
    upper.deepest_depth = 100000.0;

    GeographicModelCoefficient deep(grid, RadialField::Vp, Options(lower));
    GeographicModelCoefficient shallow(grid, RadialField::Vp, Options(upper));
    REQUIRE(grid.use_count() >= 3);   // the two bands and this one

    Mesh mesh = MakeChunk200km();
    const IntegrationRule rule = GLLRule(kOrder);
    int seen[2] = {0, 0};
    double worst = 0.0;
    for (int e = 0; e < mesh.GetNE(); e++) {
        const int band = BandOfElement(mesh, e);
        GeographicModelCoefficient& vp = band == 1 ? deep : shallow;
        ElementTransformation* T = mesh.GetElementTransformation(e);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            T->SetIntPoint(&ip);
            const Place at = PlaceOf(*T, ip, nullptr);
            const double want = Want(GradedVp, at.lat, at.lon_deg, at.depth);
            const double got = vp.Eval(*T, ip);
            worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
            seen[band - 1]++;
        }
    }
    std::printf("  one file, %d points on the deep band and %d on the "
                "shallow, worst error %.2e\n", seen[0], seen[1], worst);
    REQUIRE(seen[0] > 0);
    REQUIRE(seen[1] > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));
}

/**
 * @brief Two files, one band each, and of different physics.
 *
 * A whole-Earth run has a fluid outer core under a solid mantle, and nothing
 * says the two come from one inversion. So the bands are independent: separate
 * files, separate requirements, and one of them acoustic -- which means its file
 * legitimately has no `vs` column at all, and the elastic band above it
 * legitimately demands one. Getting the two the wrong way round is a config
 * mistake this arrangement makes impossible to miss, since each coefficient
 * carries the band it was built for.
 */
void TestSeveralFilesFillSeparateBands() {
    ModelFile fluid = Graded();
    fluid.depth = {100000.0, 300000.0};
    fluid.vs = nullptr;
    fluid.vp = [](double lon, double, double depth) {
        return 5000.0 + 10.0 * (lon - 130.0) + 0.001 * depth;
    };
    const std::shared_ptr<const Geo::GeographicGrid> below =
        Load(fluid, "material_geographic_model_below.txt");
    REQUIRE(!below->HasVs());

    ModelFile solid = Graded();
    solid.depth = {0.0, 150000.0};
    const std::shared_ptr<const Geo::GeographicGrid> above =
        Load(solid, "material_geographic_model_above.txt");
    REQUIRE(above->HasVs());

    Geo::GeographicBandRequirement acoustic = Band(false);
    acoustic.band = "attribute 1";
    acoustic.shallowest_depth = 100000.0;
    acoustic.deepest_depth = 200000.0;

    Geo::GeographicBandRequirement elastic = Band(true);
    elastic.band = "attribute 2";
    elastic.shallowest_depth = 0.0;
    elastic.deepest_depth = 100000.0;

    GeographicModelCoefficient deep(below, RadialField::Vp, Options(acoustic));
    GeographicModelCoefficient shallow(above, RadialField::Vs,
                                       Options(elastic));

    Mesh mesh = MakeChunk200km();
    const IntegrationRule rule = GLLRule(kOrder);
    int seen[2] = {0, 0};
    double worst = 0.0;
    for (int e = 0; e < mesh.GetNE(); e++) {
        const int band = BandOfElement(mesh, e);
        ElementTransformation* T = mesh.GetElementTransformation(e);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            T->SetIntPoint(&ip);
            const Place at = PlaceOf(*T, ip, nullptr);
            const double want =
                band == 1
                    ? 5000.0 + 10.0 * (at.lon_deg - 130.0) + 0.001 * at.depth
                    : Want(GradedVs, at.lat, at.lon_deg, at.depth);
            const double got = band == 1 ? deep.Eval(*T, ip)
                                         : shallow.Eval(*T, ip);
            worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
            seen[band - 1]++;
        }
    }
    std::printf("  two files, %d points on the fluid band and %d on the "
                "solid, worst error %.2e\n", seen[0], seen[1], worst);
    REQUIRE(seen[0] > 0);
    REQUIRE(seen[1] > 0);
    REQUIRE(worst < SemTestTol(1.0e-9));

    // Each file is a whole model of its own band and half a model of the other
    // one's, which is the fact that makes the band and not the file the thing
    // that decides.
    REQUIRE(!RefusedField(below, RadialField::Vp, Options(elastic)).empty());
}

// =============================================================================
// What the band asks of the file
// =============================================================================

/**
 * @brief One modulus where a solid needs two.
 *
 * The rulings of GeographicGrid::CheckBand, asserted a second time here because
 * the coefficient runs the check itself rather than trusting that its caller
 * did. A coefficient that cannot serve its band must not be constructible: left
 * to the builder, a missing `vs` column is a shear velocity of nought over a
 * whole band, which is a free surface in the middle of the model and a P wave
 * arriving through a mantle that carries no S.
 */
void TestAnElasticBandNeedsAShearVelocity() {
    ModelFile model = Graded();
    model.vs = nullptr;
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_no_vs.txt");
    REQUIRE(!grid->HasVs());

    const std::string refused =
        RefusedField(grid, RadialField::Vp, Options(Band(true)));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "vs"));
    REQUIRE(Names(refused, "shear modulus"));
    Say("elastic band, no vs column:", refused);

    // The same file on the band it is a whole model of, which is why the check
    // belongs to the band and not to the load.
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(Band(false))).empty());

    // And a file that carries the column passes the band that needs it, which
    // an assertion written the wrong way round would refuse along with every
    // legitimate elastic model there is.
    const std::shared_ptr<const Geo::GeographicGrid> with_vs =
        Load(Graded(), "material_geographic_model_with_vs.txt");
    REQUIRE(RefusedField(with_vs, RadialField::Vs, Options(Band(true)))
                .empty());
}

/**
 * @brief A shear velocity of nought is water, and water is not a solid band.
 *
 * The load accepts it, because an ocean layer is a real thing to write down and
 * the file cannot know what it will be asked to fill. On an elastic band it is a
 * solid with no rigidity, and the message has to say where -- one fluid level in
 * a file of a hundred thousand rows is not something anybody finds from "the
 * model is fluid somewhere".
 */
void TestAFluidBelongsOnAnAcousticBand() {
    ModelFile model = Graded();
    model.vp = [](double, double, double depth) {
        return depth <= 0.0 ? 1500.0 : 8000.0;
    };
    model.vs = [](double, double, double depth) {
        return depth <= 0.0 ? 0.0 : 4400.0;
    };
    model.rho = [](double, double, double depth) {
        return depth <= 0.0 ? 1020.0 : 3300.0;
    };
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_ocean.txt");

    const std::string refused =
        RefusedField(grid, RadialField::Vs, Options(Band(true)));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "vs"));
    REQUIRE(Names(refused, "acoustic"));
    Say("a fluid level on a solid band:", refused);

    // The band it belongs on takes it, and takes it for every field.
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(Band(false))).empty());
    REQUIRE(RefusedField(grid, RadialField::Density, Options(Band(false)))
                .empty());
}

/**
 * @brief Attenuation with nothing to attenuate by.
 *
 * Q is two more names in `columns` and nothing else, which is what makes a 3D
 * attenuation model free and what makes its absence quiet: the Zener units
 * would be built against whatever a missing column reads as. Both factors are
 * asked for where the physics is known, and the shear one only where there is a
 * shear wave to lose energy -- an acoustic band attenuates in the bulk alone.
 */
void TestAttenuationNeedsItsQualityFactors() {
    const std::shared_ptr<const Geo::GeographicGrid> none =
        Load(Graded(), "material_geographic_model_no_q.txt");
    REQUIRE(!none->HasQkappa());

    const std::string refused =
        RefusedField(none, RadialField::Qkappa, Options(Band(true, true)));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "attribute 5"));
    REQUIRE(Names(refused, "qkappa"));
    Say("attenuation, no Q column:", refused);

    // The bulk factor alone: a whole model for an acoustic band and half of one
    // for an elastic band.
    ModelFile bulk = Graded();
    bulk.qkappa = GradedQkappa;
    const std::shared_ptr<const Geo::GeographicGrid> bulk_only =
        Load(bulk, "material_geographic_model_qkappa.txt");

    const std::string no_qmu =
        RefusedField(bulk_only, RadialField::Qkappa, Options(Band(true, true)));
    REQUIRE(!no_qmu.empty());
    REQUIRE(Names(no_qmu, "attribute 5"));
    REQUIRE(Names(no_qmu, "qmu"));
    Say("attenuation, no qmu column:", no_qmu);

    // The same file under an acoustic band, where the bulk factor is all there
    // is to ask for.
    REQUIRE(RefusedField(bulk_only, RadialField::Qkappa,
                         Options(Band(false, true)))
                .empty());

    // And both columns satisfy both bands, which is what an assertion written
    // the wrong way round would refuse.
    ModelFile both = Graded();
    both.qkappa = GradedQkappa;
    both.qmu = GradedQmu;
    const std::shared_ptr<const Geo::GeographicGrid> attenuating =
        Load(both, "material_geographic_model_q.txt");
    REQUIRE(RefusedField(attenuating, RadialField::Qmu,
                         Options(Band(true, true)))
                .empty());
    REQUIRE(RefusedField(attenuating, RadialField::Qkappa,
                         Options(Band(false, true)))
                .empty());
}

/**
 * @brief A column nobody reads is a warning, and a warning is not the
 *        coefficient's to raise.
 *
 * `vs` on an acoustic band and Q columns under a run that does not attenuate are
 * files that say more than the run needs, which is not the same fault as a file
 * that says nothing about what it needs: they are accepted. The coefficient is
 * built and the warnings are dropped on the floor here on purpose -- they belong
 * to the load report, which is printed once per band, and five coefficients
 * repeating them is a warning nobody reads.
 */
void TestTheColumnsNobodyReadsAreStillBuilt() {
    ModelFile model = Graded();
    model.qkappa = GradedQkappa;
    model.qmu = GradedQmu;
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_spare.txt");
    REQUIRE_EQ(static_cast<int>(grid->Warnings().size()), 0);

    // A `vs` column an acoustic band will never read.
    REQUIRE_EQ(static_cast<int>(grid->CheckBand(Band(false, true)).size()), 1);
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(Band(false, true)))
                .empty());

    // Q columns a run without attenuation will never read.
    REQUIRE_EQ(static_cast<int>(grid->CheckBand(Band(true, false)).size()), 1);
    REQUIRE(RefusedField(grid, RadialField::Vs, Options(Band(true, false)))
                .empty());

    // Building the coefficients left nothing behind on the grid, which five of
    // them share and none of them may write to.
    REQUIRE_EQ(static_cast<int>(grid->Warnings().size()), 0);

    // And they answer. A warning that quietly became a refusal would show up
    // here and nowhere else.
    Mesh mesh = MakeChunk200km();
    GeographicModelCoefficient vp(grid, RadialField::Vp,
                                 Options(Band(false, true)));
    ForEachPoint(mesh, nullptr, [&](ElementTransformation& T,
                                    const IntegrationPoint& ip,
                                    const Place& at) {
        REQUIRE_NEAR_REL(vp.Eval(T, ip),
                         Want(GradedVp, at.lat, at.lon_deg, at.depth),
                         SemTestTol(1.0e-9));
    });
}

/**
 * @brief A field with no column of its own, on a band that is otherwise happy.
 *
 * Separate from the band's own rulings and not covered by them: an acoustic band
 * asks nothing about `vs`, and a run that does not attenuate asks nothing about
 * `qmu`, so CheckBand passes both files -- and a coefficient built to report a
 * column the file does not carry would report the zero the sample was
 * initialised with, for every point of the band. There is nothing to fall back
 * to here, so it refuses, naming the column.
 */
void TestAFieldWithNoColumnIsRefused() {
    ModelFile model = Graded();
    model.vs = nullptr;
    const std::shared_ptr<const Geo::GeographicGrid> grid =
        Load(model, "material_geographic_model_field.txt");
    REQUIRE_EQ(static_cast<int>(grid->CheckBand(Band(false)).size()), 0);

    const std::string refused =
        RefusedField(grid, RadialField::Vs, Options(Band(false)));
    REQUIRE(!refused.empty());
    REQUIRE(Names(refused, "vs"));
    REQUIRE(Names(refused, "material_geographic_model_field.txt"));
    Say("a field with no column:", refused);

    // The fields it does carry are built from the same file and the same band.
    REQUIRE(RefusedField(grid, RadialField::Vp, Options(Band(false))).empty());
    REQUIRE(RefusedField(grid, RadialField::Density, Options(Band(false)))
                .empty());

    // The same, on the quality factors a run that does not attenuate only
    // warns about.
    ModelFile shear = Graded();
    shear.qmu = GradedQmu;
    const std::shared_ptr<const Geo::GeographicGrid> qmu_only =
        Load(shear, "material_geographic_model_qmu.txt");
    REQUIRE(!qmu_only->HasQkappa());

    const std::string no_qkappa =
        RefusedField(qmu_only, RadialField::Qkappa, Options(Band(true, false)));
    REQUIRE(!no_qkappa.empty());
    REQUIRE(Names(no_qkappa, "qkappa"));
    Say("qkappa with no qkappa column:", no_qkappa);
    REQUIRE(RefusedField(qmu_only, RadialField::Qmu, Options(Band(true, false)))
                .empty());
}

}  // namespace

int main() {
    TestAKnownPointReadsTheValueTheFileStates();
    TestAConstantFileIsExactAtEveryPoint();
    TestAGradedFileIsExactAtEveryPoint();
    TestTheNorthPoleIsAtDepthZeroOnASpheroid();
    TestReliefReachesAboveSeaLevelAndClamps();
    TestSeaLevelIsTheModelsOwn();
    TestABandDeeperThanItsModelIsRefusedAtConstruction();
    TestAModelSpanningItsBandExactlyIsAccepted();
    TestAMeshDeeperThanItsBandNamesBothRanges();
    TestAModelEndingAboveItsBandIsClamped();
    TestBelowTheDeepestLevelIsRefusedAtThePoint();
    TestAPointOutsideTheModelIsRefusedNamingIt();
    TestAPointPastADateLineModelIsNamedOnItsRun();
    TestOneFileFillsSeveralBands();
    TestSeveralFilesFillSeparateBands();
    TestAnElasticBandNeedsAShearVelocity();
    TestAFluidBelongsOnAnAcousticBand();
    TestAttenuationNeedsItsQualityFactors();
    TestTheColumnsNobodyReadsAreStillBuilt();
    TestAFieldWithNoColumnIsRefused();
    return 0;
}
