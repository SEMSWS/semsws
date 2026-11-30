// SPDX-License-Identifier: GPL-3.0-or-later
// material_geographic_config_test — a config that names a gridded model, and
// the band that has to end up holding it.
//
// The refusals of this format are covered twice over: the file's own reading in
// geo_column_table_test, the sphere in geo_geographic_grid_test, the coverage
// rulings in material_geographic_model_test, and the config surface in
// config_validation_test. All four would stay green with the mode wired to
// nothing at all.
//
// That is not a hypothetical. Both mixed builders open with
//
//     if (entry.mode != "radial_1d" && entry.mode != "crust1") { continue; }
//
// and a mode not named there is not refused: it falls through to the constant
// branch at the bottom of the fill loop and takes the entry's `vp`, `vs` and
// `rho`, which a mode that carries a path never sets. Elastic gets a band of
// zeros; acoustic stores 1/rho and gets a band of infinities. Nothing prints,
// and the run finishes. `by_attribute_mixed` has been through this once
// already -- see the preamble of material_mixed_radial_test, whose whole
// reason for existing is the same silence one mode earlier.
//
// So what is asserted here is arrival: the numbers in the file, at the
// quadrature points of a band that asked for them, on both sides of the
// physics and by both routes into the builder. A test that stopped at "the
// config parsed" would pass with the guard exactly as it was.
//
// The expectation is never written down beside the file. The file's fields are
// linear in longitude, latitude and depth, which multilinear interpolation
// reproduces exactly, so what a point should read is the same arithmetic the
// file was generated from evaluated where the point turned out to be.

#include "config/ConfigTypes.hpp"
#include "geo/EllipticityModel.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/GeographicModelCoefficient.hpp"
#include "material/MaterialUtils.hpp"
#include "material/isotropic/IsotropicInput.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

/// The solver order. Two is the smallest that puts a quadrature point strictly
/// inside an element as well as on its corners, and the sweeps below run over
/// every point of the mesh, so there is nothing to buy by making it larger.
constexpr int kOrder = 2;

/// Where the chunk sits [deg]. Geographic, which is what a map states and what
/// ChunkMeshOptions takes.
const double kCentreLat = 30.0;
const double kCentreLon = 130.0;

const char* kModel = "material_geographic_config_test_model.txt";
const char* kNoShear = "material_geographic_config_test_fluid.txt";
const char* kWithQ = "material_geographic_config_test_q.txt";
const char* kFluidCell = "material_geographic_config_test_zero_vs.txt";

// =============================================================================
// The model, as arithmetic and then as a file
// =============================================================================

// A different gradient on each axis and on each field, so that a band filled
// from the wrong column, from the wrong axis, or from nothing at all is wrong
// by more than any rounding could account for. The depth gradients are what
// make the "not a constant" assertions below worth making: a band 100 km thick
// moves 400 m/s across itself, which is the difference between reading the
// model and collapsing it to one number.
double ModelVp(double lon, double lat, double depth) {
    return 7000.0 + 20.0 * (lon - 130.0) + 4.0 * (lat - 30.0) + 0.004 * depth;
}
double ModelVs(double lon, double lat, double depth) {
    return 3900.0 + 10.0 * (lon - 130.0) + 2.0 * (lat - 30.0) + 0.002 * depth;
}
double ModelRho(double lon, double lat, double depth) {
    return 3200.0 + 5.0 * (lon - 130.0) + 1.0 * (lat - 30.0) + 0.001 * depth;
}

// Two orders of magnitude apart, which is what the mantle's own pair looks like
// -- PREM gives it a Qmu of 143 and a Qkappa of 57823 -- and what makes the two
// impossible to confuse. A run that took its bulk Q for its shear Q would lose
// its energy in the wrong modulus and produce a wavefield nobody could tell
// from a correct one by looking.
double ModelQkappa(double lon, double lat, double depth) {
    return 57000.0 + 100.0 * (lon - 130.0) + 20.0 * (lat - 30.0) + 0.01 * depth;
}
double ModelQmu(double lon, double lat, double depth) {
    return 150.0 + 2.0 * (lon - 130.0) + 0.5 * (lat - 30.0) + 0.0001 * depth;
}

/// The knots. Wide enough that a ten degree chunk over Kyushu is well inside
/// the box, so that nothing below is accidentally a coverage question --
/// coverage is material_geographic_model_test's subject and not this file's.
const double kLon[] = {110.0, 130.0, 150.0};
const double kLat[] = {10.0, 30.0, 50.0};
const double kDepth[] = {0.0, 100000.0, 200000.0, 300000.0};

/// @a with_shear false writes the same model without its `vs` column, which is
/// a whole model of a fluid and half a model of a solid. That asymmetry is the
/// one thing about a file that depends on the band reading it.
void Write(const std::string& path, bool with_shear) {
    std::ofstream out(path.c_str());
    // Seventeen digits, so a value written out and read back is the same
    // double and "exactly" below is a statement about the reading rather than
    // about the rounding.
    out.precision(17);
    out << "columns  lon lat depth vp";
    if (with_shear) { out << " vs"; }
    out << " rho\n";
    for (const double lon : kLon) {
        for (const double lat : kLat) {
            for (const double depth : kDepth) {
                out << lon << ' ' << lat << ' ' << depth
                    << ' ' << ModelVp(lon, lat, depth);
                if (with_shear) { out << ' ' << ModelVs(lon, lat, depth); }
                out << ' ' << ModelRho(lon, lat, depth) << '\n';
            }
        }
    }
}

/// The same model with both Q columns, which is all a three-dimensional
/// attenuation model is: two more names in `columns` and two more numbers a
/// row.
void WriteWithQ(const std::string& path) {
    std::ofstream out(path.c_str());
    out.precision(17);
    out << "columns  lon lat depth vp vs rho qkappa qmu\n";
    for (const double lon : kLon) {
        for (const double lat : kLat) {
            for (const double depth : kDepth) {
                out << lon << ' ' << lat << ' ' << depth
                    << ' ' << ModelVp(lon, lat, depth)
                    << ' ' << ModelVs(lon, lat, depth)
                    << ' ' << ModelRho(lon, lat, depth)
                    << ' ' << ModelQkappa(lon, lat, depth)
                    << ' ' << ModelQmu(lon, lat, depth) << '\n';
            }
        }
    }
}

/// The same model again with one cell of fluid in it -- a `vs` of nought at a
/// single corner, which is what an ocean layer or a magma body written into a
/// box of solid looks like. A file with a `vs` column is a complete model of a
/// solid everywhere the column is positive and no model of one here, and that
/// is a ruling only the band's own physics can make: on an acoustic band the
/// same row is not read at all.
void WriteWithAFluidCell(const std::string& path) {
    std::ofstream out(path.c_str());
    out.precision(17);
    out << "columns  lon lat depth vp vs rho\n";
    for (const double lon : kLon) {
        for (const double lat : kLat) {
            for (const double depth : kDepth) {
                const bool fluid = (lon == kLon[0] && lat == kLat[0] &&
                                    depth == kDepth[0]);
                out << lon << ' ' << lat << ' ' << depth
                    << ' ' << ModelVp(lon, lat, depth)
                    << ' ' << (fluid ? 0.0 : ModelVs(lon, lat, depth))
                    << ' ' << ModelRho(lon, lat, depth) << '\n';
            }
        }
    }
}

// =============================================================================
// The mesh, and where each of its quadrature points landed
// =============================================================================

/// Two bands over Kyushu, 200 to 100 km deep and 100 km to the surface. Two
/// because half the cases here are about one band taking the model while its
/// neighbour does not, and a mesh with an interface in it costs the rest
/// nothing.
mfem::Mesh MakeTwoBandChunk(const Geo::EllipticityModel* spheroid = nullptr) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 10.0;
    options.angular_width_eta_deg = 10.0;
    options.center_lat_deg = kCentreLat;
    options.center_lon_deg = kCentreLon;
    options.n_xi = 2;
    options.n_eta = 2;
    options.geometry_order = 2;

    const double surface = Geo::kEarthRadius;
    return BuildChunkMesh(
        options, RadialLayering::FromInterfaces(
                     {surface - 200000.0, surface - 100000.0, surface},
                     {1, 1}),
        spheroid);
}

/// The rule the builders sample a coefficient on. Gauss-Lobatto and not
/// Gauss-Legendre, because Legendre points are interior and would never land on
/// the top of an element, the free surface, or the edge of anything.
mfem::IntegrationRule GLLRule() {
    mfem::IntegrationRules gll(0, mfem::Quadrature1D::GaussLobatto);
    return gll.Get(mfem::Geometry::CUBE, 2 * (kOrder + 1) - 3);
}

/// Where a quadrature point is, in the file's terms.
///
/// Written out here rather than obtained from the coefficient, deliberately:
/// the test has to be able to say where it thinks the point is without asking
/// the thing under test where it thinks it is. Which includes taking the
/// spheroidal stretch back out where the mesh carries one -- @a spheroid null
/// on a mesh built round, which is most of the cases below.
struct Place {
    double lon_deg = 0.0;
    double lat_deg = 0.0;   ///< geographic, which is the file's own convention
    double depth = 0.0;     ///< [m below sea level]
};

Place PlaceOf(mfem::ElementTransformation& T,
              const mfem::IntegrationPoint& ip,
              const Geo::EllipticityModel* spheroid = nullptr) {
    mfem::Vector xyz(3);
    T.Transform(ip, xyz);

    Geo::Point3 p{xyz(0), xyz(1), xyz(2)};
    if (spheroid) { p = spheroid->Remove(p); }
    const Geo::Spherical s = Geo::CartesianToSpherical(p);
    const Geo::Latitude lat =
        Geo::Latitude::Geocentric(90.0 - s.theta * Geo::kRadToDeg);

    Place at;
    at.lon_deg = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
    at.lat_deg = lat.Geographic();
    at.depth = Geo::kEarthRadius - Geo::Norm(p);
    return at;
}

/// What a sweep of one band found, so that a case can say both "these are the
/// file's numbers" and "these are not one number".
struct Sweep {
    int points = 0;
    double worst = 0.0;   ///< largest relative miss over the band
    double lo = 1.0e30;
    double hi = -1.0e30;  ///< the range of one field, to catch a flat fill
};

void Record(Sweep& sweep, double got, double want) {
    sweep.points++;
    sweep.worst = std::max(sweep.worst, std::fabs(got - want) / std::fabs(want));
    sweep.lo = std::min(sweep.lo, got);
    sweep.hi = std::max(sweep.hi, got);
}

/// The file's numbers, to the last digit, and varying inside the band. The
/// second half is what separates a band that read the model from a band that
/// was handed one value for itself -- including the zero the silent-skip guard
/// would have left.
/// A refusal has to be findable. The message is the whole of what a user acts
/// on, and one that names neither the file nor the numbers that disagree is a
/// refusal they can only answer by guessing -- so what a case asserts is the
/// words it would have to contain to be worth printing.
void RequireNames(const char* what, const std::string& said,
                  const std::vector<std::string>& parts) {
    for (const std::string& part : parts) {
        if (said.find(part) != std::string::npos) { continue; }
        ::sem_test::Fail(__FILE__, __LINE__,
                         (std::string(what) + ": expected a message naming \""
                          + part + "\", got \"" + said + "\"").c_str());
    }
}

void RequireTheModelArrived(const char* what, const Sweep& sweep,
                            double spread) {
    std::printf("%s: %d points, %.1f .. %.1f, worst %.2e\n", what,
                sweep.points, sweep.lo, sweep.hi, sweep.worst);
    REQUIRE(sweep.points > 0);
    REQUIRE(sweep.worst < SemTestTol(1.0e-9));
    REQUIRE(sweep.hi - sweep.lo > spread);
}

// =============================================================================
// The two mixed inputs
// =============================================================================

IsotropicBand Entry(int attribute, const std::string& mode,
                    const std::string& model) {
    IsotropicBand entry;
    entry.attribute = attribute;
    entry.mode = mode;
    entry.radial_model = "prem";
    entry.radial_ellipticity = false;
    entry.geographic_model_file = model;
    return entry;
}

/// One geographic model over the whole material.
IsotropicInput Whole(const std::string& model, bool ellipticity = false) {
    IsotropicInput data;
    data.whole = true;
    data.bands = {Entry(0, "geographic_grid", model)};
    data.bands[0].radial_ellipticity = ellipticity;
    return data;
}

/// The space and rule every case builds against, kept together because a
/// material is meaningless without the pair it was sampled on.
struct Domain {
    mfem::Mesh serial;
    std::unique_ptr<mfem::ParMesh> mesh;
    mfem::H1_FECollection fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    mfem::IntegrationRule ir;

    explicit Domain(const Geo::EllipticityModel* spheroid = nullptr)
        : serial(MakeTwoBandChunk(spheroid)),
          fec(kOrder, 3, mfem::BasisType::GaussLobatto),
          ir(GLLRule()) {
        mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
        fes = std::make_unique<mfem::ParFiniteElementSpace>(
            mesh.get(), &fec, 1, mfem::Ordering::byNODES);
    }
};

// =============================================================================
// The cases
// =============================================================================

/**
 * An elastic band asks for the model and gets it, and its neighbour does not.
 *
 * This is the guard. With `geographic_grid` missing from it, attribute 2 falls
 * to the constant branch and rho is nought at every one of its points, which
 * is what the sweep would report.
 */
void TestAnElasticBandTakesTheModel() {
    Domain d;
    const int ngll = kOrder + 1;

    IsotropicInput data;
    data.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kModel),
    };

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* lambda = material->Lambda().GetData();
    const real_t* mu = material->Mu().GetData();
    const real_t* rho = material->Rho().GetData();

    Sweep density, shear;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            const auto want = VelocityToLame(
                ModelVp(at.lon_deg, at.lat_deg, at.depth),
                ModelVs(at.lon_deg, at.lat_deg, at.depth),
                ModelRho(at.lon_deg, at.lat_deg, at.depth));
            const int flat = e * ngll * ngll * ngll + q;
            Record(density, rho[flat],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
            Record(shear, mu[flat], want.second);
            // Both moduli, because mu alone would not notice a vp read from
            // the vs column: they share rho and vs and differ only in vp.
            REQUIRE_REL(lambda[flat], want.first, SemTestTol(1.0e-9));
        }
    }
    RequireTheModelArrived("elastic rho", density, 1.0);
    RequireTheModelArrived("elastic mu", shear, 1.0e9);

    // The neighbouring band still holds PREM, which the model's numbers are
    // nowhere near: a fill that leaked across the interface would show up as a
    // density under 3200 or over 3400 nowhere in this file's range.
    Sweep neighbour;
    const Geo::PremModel prem;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 1) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            const double r = Geo::kEarthRadius - at.depth;
            Record(neighbour, rho[e * ngll * ngll * ngll + q], prem.At(r).rho);
        }
    }
    RequireTheModelArrived("radial_1d rho", neighbour, 1.0);
}

/**
 * The same on an acoustic band, which is not the same code.
 *
 * A fluid has no shear to attenuate and no shear modulus to store, so the
 * acoustic builder asks the file for two columns where the elastic one asks
 * for three -- and it stores the reciprocal of the density, which turns the
 * guard's zero into an infinity rather than into a nought. A NaN wavefield
 * rather than a dead one, and no more visible.
 */
void TestAnAcousticBandTakesTheModel() {
    Domain d;
    const int ngll = kOrder + 1;

    IsotropicInput data;
    data.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kModel),
    };

    std::unique_ptr<IsotropicAcousticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* kappa = material->Kappa().GetData();
    const real_t* inv_rho = material->InvRho().GetData();

    Sweep bulk, density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            const double want_vp = ModelVp(at.lon_deg, at.lat_deg, at.depth);
            const double want_rho = ModelRho(at.lon_deg, at.lat_deg, at.depth);
            const int flat = e * ngll * ngll * ngll + q;
            Record(bulk, kappa[flat], VelocityToKappa(want_vp, want_rho));
            Record(density, 1.0 / inv_rho[flat], want_rho);
        }
    }
    RequireTheModelArrived("acoustic kappa", bulk, 1.0e9);
    RequireTheModelArrived("acoustic rho", density, 1.0);
}

/**
 * Two bands naming one file.
 *
 * This is the case the mixed builder holds a cache for, and the only place it
 * departs from crust1, which re-reads its tables for every crustal band. At
 * 2.3 MB that is a few milliseconds; at the 117 MB a one-degree global model
 * costs it is the run. Both halves are asserted: that a second band naming the
 * same path is handed the same object, which is what "read once" means here,
 * and that two bands reading one file both end up with the right numbers --
 * because a cache that returned the first band's grid to everyone would pass
 * the first assertion on its own.
 */
void TestTwoBandsShareOneFile() {
    Domain d;
    const int ngll = kOrder + 1;

    IsotropicInput data;
    data.bands = {
        Entry(1, "geographic_grid", kModel),
        Entry(2, "geographic_grid", kModel),
    };

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* rho = material->Rho().GetData();
    Sweep whole;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(whole, rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("two bands, one file", whole, 1.0);

    // What the builder holds while it does that. One object for one path, and
    // a second path is a second read -- the key is the path as the caller
    // resolved it and nothing else.
    GeographicModelCache models(MPI_COMM_WORLD);
    const double surface = Geo::PremModel().SurfaceRadius();
    auto first = models.Open(kModel, surface);
    auto again = models.Open(kModel, surface);
    REQUIRE(first.get() == again.get());
    auto other = models.Open(kNoShear, surface);
    REQUIRE(other.get() != first.get());

    // And the promise that makes sharing sound rather than merely cheap: one
    // path is one model. `depth` is measured down from the run's own surface
    // radius, so a second band asking for the same file against a different
    // one is asking for a model shifted wholesale, and handing back the first
    // grid without looking would keep the promise by declining to check it.
    //
    // The message is checked and not only the refusal. Two bands disagreeing
    // about a surface radius is not something a user can see by looking at
    // either of them: what they have to be told is which file it was and which
    // two radii it was read against, and a refusal that says a file was read
    // twice leaves them to find both by guessing.
    bool refused = false;
    try {
        models.Open(kModel, surface - 20000.0);
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("refused: %s\n", e.what());
        RequireNames("two radii", e.what(), {kModel, "6371", "6351"});
    }
    REQUIRE(refused);
}

/**
 * A band whose physics needs a column the file has not.
 *
 * Whether the band carries a shear modulus is not in the config and never will
 * be -- it is which builder is running -- so the same file is a whole model on
 * one side and half a model on the other, and this is the case that says so.
 * The refusal has to name the band as well as the column: the file is the same
 * file for every band that reads it, and a message quoting only the path sends
 * a user with five entries to the right one once in five.
 */
void TestAnElasticBandNeedsTheShearColumn() {
    Domain d;

    IsotropicInput elastic;
    elastic.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kNoShear),
    };

    std::string said;
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(elastic, *d.fes, d.ir);
    } catch (const std::invalid_argument& e) {
        said = e.what();
    }
    if (said.find("vs") == std::string::npos ||
        said.find("attribute 2") == std::string::npos) {
        ::sem_test::Fail(__FILE__, __LINE__,
                         ("expected a refusal naming `vs` and attribute 2, got \""
                          + said + "\"").c_str());
    }

    // The same file on an acoustic band is a complete model, and asking it for
    // the third column would be the mirror of the same mistake.
    IsotropicInput acoustic;
    acoustic.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kNoShear),
    };
    REQUIRE(BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(acoustic, *d.fes, d.ir) != nullptr);

    // A `vs` column that is there and is nought somewhere in it, which is the
    // half of the same ruling the missing column does not reach. A file with no
    // shear column at all is refused by the coefficient's own constructor as
    // well as by the band check, and either refusal names the column and the
    // band -- so the case above passes whatever the band was told its physics
    // is. This one does not: a fluid cell inside a box of solid is refused by
    // the band check alone, and an elastic band that had been described as
    // acoustic would take it and come out with no rigidity where the cell is.
    IsotropicInput fluid_cell;
    fluid_cell.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kFluidCell),
    };
    said.clear();
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(fluid_cell, *d.fes, d.ir);
    } catch (const std::invalid_argument& e) {
        said = e.what();
    }
    RequireNames("a fluid cell on a solid band", said, {"vs", "attribute 2"});

    // The whole-material route says the same thing about the same file and
    // assembles its own requirement to say it with, so it is its own case. It
    // names no band -- one model over everything is not an attribute -- which
    // is why only the column is asked for here.
    IsotropicInput flat = Whole(kFluidCell);
    said.clear();
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(flat, *d.fes, d.ir);
    } catch (const std::invalid_argument& e) {
        said = e.what();
    }
    RequireNames("a fluid cell under a whole solid material", said, {"vs"});

    // And is a model of a fluid, which is what the same file is on the other
    // side of the physics: nothing there reads the column.
    IsotropicInput fluid_band;
    fluid_band.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kFluidCell),
    };
    REQUIRE(BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(fluid_band, *d.fes, d.ir) != nullptr);
}

/**
 * One model over the whole material, which is the other route in.
 *
 * `format:` and `mode:` reach different builder functions -- one fills the
 * bands it was given entries for and the other fills everything -- and a
 * format wired only into the first would look entirely correct from every case
 * above.
 */
void TestTheWholeMaterialTakesOneModel() {
    Domain d;
    const int ngll = kOrder + 1;

    IsotropicInput data = Whole(kModel);

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* rho = material->Rho().GetData();
    Sweep both_bands;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(both_bands, rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("whole material", both_bands, 1.0);

    // And the acoustic side of the same route, which reads two columns of the
    // three and builds its material from the coefficients rather than filling
    // views by hand.
    IsotropicInput fluid = Whole(kNoShear);

    std::unique_ptr<IsotropicAcousticMaterial3D> acoustic =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(fluid, *d.fes, d.ir);
    REQUIRE(acoustic != nullptr);

    const real_t* inv_rho = acoustic->InvRho().GetData();
    Sweep fluid_density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(fluid_density, 1.0 / inv_rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("whole material, acoustic", fluid_density, 1.0);
}

/**
 * The step between a config and an input, which every case above skips.
 *
 * They all hand the builder an input assembled here. What assembles one in a
 * run is the loader, and it is a mode dispatch of its own with the same shape
 * as the builder's: an entry whose mode it does not name keeps the `constant`
 * its field defaults to, and a `constant` entry that carries a path and no
 * numbers is a band of zeroes -- the silence of the guard below it, one layer
 * earlier and just as quiet. Nothing in the suite ran either loader before
 * this case.
 */
void TestTheLoaderCarriesTheEntry() {
    Domain d;
    const int ngll = kOrder + 1;

    // As LoadAttributeMixedFromYaml leaves it: `model` resolved into
    // `grid_file`, which is the field the two grid modes share, and the frame
    // model left at its default because there is no key to name it with.
    AttributeMaterialEntry deep;
    deep.attribute = 1;
    deep.mode = "radial_1d";
    AttributeMaterialEntry band;
    band.attribute = 2;
    band.mode = "geographic_grid";
    band.grid_file = kModel;

    MaterialConfig config;
    config.material_type = "isotropic_elastic";
    config.format = "by_attribute_mixed";
    config.attribute_entries = {deep, band};

    const IsotropicInput data =
        LoadIsotropicInput(config, /*elastic=*/true, 3, MPI_COMM_WORLD);
    REQUIRE(!data.whole);
    REQUIRE_EQ(static_cast<int>(data.bands.size()), 2);
    const IsotropicBand& carried = data.bands[1];
    REQUIRE(carried.mode == "geographic_grid");
    REQUIRE(carried.geographic_model_file == std::string(kModel));

    // And through the builder, because the three assertions above are about
    // fields and the question is whether the band ends up holding the model.
    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* rho = material->Rho().GetData();
    Sweep density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(density, rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("elastic, through the loader", density, 1.0);

    // And as a fluid, through the same loader.
    MaterialConfig fluid = config;
    fluid.material_type = "isotropic_acoustic";
    const IsotropicInput sound =
        LoadIsotropicInput(fluid, /*elastic=*/false, 3, MPI_COMM_WORLD);
    REQUIRE_EQ(static_cast<int>(sound.bands.size()), 2);
    REQUIRE(sound.bands[1].mode == "geographic_grid");
    REQUIRE(sound.bands[1].geographic_model_file == std::string(kModel));

    std::unique_ptr<IsotropicAcousticMaterial3D> acoustic =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(sound, *d.fes, d.ir);
    REQUIRE(acoustic != nullptr);
    const real_t* inv_rho = acoustic->InvRho().GetData();
    Sweep fluid_density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(fluid_density, 1.0 / inv_rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("acoustic, through the loader", fluid_density, 1.0);

    // The whole-material route through the same loader, where the file is
    // `material.model` rather than an entry's and the frame comes off the
    // material instead of off the band.
    MaterialConfig flat;
    flat.material_type = "isotropic_elastic";
    flat.format = "geographic_grid";
    flat.material_file = kModel;
    const IsotropicInput whole =
        LoadIsotropicInput(flat, /*elastic=*/true, 3, MPI_COMM_WORLD);
    REQUIRE(whole.whole);
    REQUIRE(whole.bands[0].geographic_model_file == std::string(kModel));

    flat.material_type = "isotropic_acoustic";
    const IsotropicInput whole_fluid =
        LoadIsotropicInput(flat, /*elastic=*/false, 3, MPI_COMM_WORLD);
    REQUIRE(whole_fluid.whole);
    REQUIRE(whole_fluid.bands[0].geographic_model_file == std::string(kModel));
}

/**
 * A mesh cut from one 1D model, filled from a geographic one.
 *
 * `model` is the file, so there is no key left to name the model a geographic
 * band is framed in and it is the default whatever the mesh was cut from. A
 * mesh built from `prem_one_crust` -- which `mesh.model` accepts and an example
 * in the tree uses -- records its crustal band as `crust`, and PREM has no
 * layer of that name: it cuts the crust in two. The bundle refuses a recorded
 * name its model has not, so before this the crustal band of every such mesh
 * ended the run, quoting advice its own config surface has no key to follow.
 *
 * And it ended it over a name that decides nothing the band reads. The 1D model
 * is the frame here and not a source of values -- surface radius, the
 * ellipticity spline, the layer table the band's depth range is read off -- and
 * the first two are the same in both models. All that is lost when the third
 * does not resolve is the early depth message, which is what a mesh carrying no
 * layer record loses too and is already ruled not to be a failure.
 *
 * So both halves are asserted: the run starts, and the band holds the file's
 * own numbers rather than something the fallback invented.
 */
void TestAMeshCutFromAnotherModel() {
    Domain d;
    const int ngll = kOrder + 1;

    // The mesher's record, as a whole-Earth config cut from `prem_one_crust`
    // would carry it: the deep band names a layer both models have, the
    // shallow one names the layer only that model has.
    const std::vector<std::string> layers = {"lvz_220_80", "crust"};

    IsotropicInput data;
    data.layer_of_attribute = layers;
    IsotropicBand deep =
        Entry(1, "radial_1d", "");
    deep.radial_model = "prem_one_crust";   // the mesh's own model, named
    data.bands =
        std::vector<IsotropicBand>{
            deep,
            Entry(2, "geographic_grid", kModel),   // and the default
        };

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    const real_t* rho = material->Rho().GetData();
    Sweep density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(density, rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("a band the frame does not name", density, 1.0);

    // The whole-material route, where the layer table is not merely
    // unresolvable but unread: one model over everything names no band, so the
    // requirement never indexes the table at all and the run ended over a
    // check on something nothing was going to look at.
    IsotropicInput whole = Whole(kModel);
    whole.layer_of_attribute = layers;
    REQUIRE(BuildIsotropicMaterial<IsotropicElasticMaterial3D>(whole, *d.fes, d.ir) != nullptr);

    IsotropicInput fluid = Whole(kNoShear);
    fluid.layer_of_attribute = layers;
    REQUIRE(BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(fluid, *d.fes, d.ir) != nullptr);

    // What is still refused, because it is still the mistake the check exists
    // for: a radial band takes its values from the model, and a mesh cut from
    // one model and filled from another is two structures disagreeing about
    // where the band is. Only the geographic frame is forgiving.
    IsotropicInput radial;
    radial.layer_of_attribute = layers;
    radial.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "radial_1d", ""),      // 'prem', against 'crust'
    };
    std::string said;
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(radial, *d.fes, d.ir);
    } catch (const std::invalid_argument& e) {
        said = e.what();
    }
    RequireNames("a radial band on a mesh cut elsewhere", said,
                 {"crust", "prem"});
}

/**
 * The spheroid the mesh was stretched onto, reaching the model.
 *
 * A shell of a stretched mesh is a sphere in the frame it was built in, and the
 * stretch then moves every point of it by up to 14 km. Depth is measured after
 * that is taken back out, which is what makes a constant depth in a file a
 * spheroidal shell in the mesh without the file carrying a correction of its
 * own -- and a coefficient told nothing about the stretch reads a shell that
 * the mesh has put somewhere else, silently, everywhere at once.
 *
 * Which the builder is the only thing that can tell it. The coefficient's use
 * of what it is handed is covered where the coefficient is; what is covered
 * here is the handing over, on a mesh actually built round the spheroid rather
 * than one told it was. The same case on a spherical mesh is not a weaker
 * version of this one -- there the two readings agree and it asserts nothing.
 */
void TestTheSpheroidReachesTheModel() {
    const Geo::EllipticityModel spheroid{Geo::PremModel()};
    Domain d(&spheroid);
    const int ngll = kOrder + 1;

    IsotropicInput data;
    IsotropicBand deep = Entry(1, "radial_1d", "");
    deep.radial_ellipticity = true;
    IsotropicBand band =
        Entry(2, "geographic_grid", kModel);
    band.radial_ellipticity = true;   // as ApplyMeshRecord sets it, from the mesh
    data.bands =
        std::vector<IsotropicBand>{deep, band};

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);

    // Both readings of every point: the model where the un-stretching says the
    // point is, and the model where it physically is. The first is what the
    // band must hold; the second is what it would hold with the spheroid
    // dropped on the way in, and the gap between them is what the case is
    // worth -- printed, so that a chunk placed somewhere the two nearly agree
    // could never pass by being unable to tell them apart.
    const real_t* rho = material->Rho().GetData();
    Sweep density;
    double at_stake = 0.0;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip, &spheroid);
            const Place physical = PlaceOf(*Tr, ip);
            const double want = ModelRho(at.lon_deg, at.lat_deg, at.depth);
            const double other = ModelRho(physical.lon_deg, physical.lat_deg,
                                          physical.depth);
            at_stake = std::max(at_stake, std::fabs(want - other));
            Record(density, rho[e * ngll * ngll * ngll + q], want);
        }
    }
    std::printf("  ignoring the stretch there costs %.3f kg/m3\n", at_stake);
    RequireTheModelArrived("on a spheroidal mesh", density, 1.0);
    // Reading it at the physical radius is wrong by far more than the tolerance
    // the sweep just held to, so passing it is a statement and not an accident
    // of a chunk placed where the two agree.
    REQUIRE(at_stake > 1.0);

    // And the whole-material route, which builds its own bundle rather than
    // taking the band's.
    IsotropicInput whole = Whole(kModel, /*ellipticity=*/true);

    std::unique_ptr<IsotropicElasticMaterial3D> flat =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(whole, *d.fes, d.ir);
    REQUIRE(flat != nullptr);
    const real_t* flat_rho = flat->Rho().GetData();
    Sweep everywhere;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip, &spheroid);
            Record(everywhere, flat_rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("whole material on a spheroid", everywhere, 1.0);

    // The acoustic side of the same, which stores the reciprocal.
    IsotropicInput sound = Whole(kNoShear, /*ellipticity=*/true);

    std::unique_ptr<IsotropicAcousticMaterial3D> acoustic =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(sound, *d.fes, d.ir);
    REQUIRE(acoustic != nullptr);
    const real_t* inv_rho = acoustic->InvRho().GetData();
    Sweep fluid_density;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip, &spheroid);
            Record(fluid_density, 1.0 / inv_rho[e * ngll * ngll * ngll + q],
                   ModelRho(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("acoustic on a spheroid", fluid_density, 1.0);
}

/**
 * A file that carries its own Q, which is all a 3D attenuation model is.
 *
 * Two more names in `columns` and two more numbers a row, and the plan says it
 * rides along for free. Free is a claim about the code and not about the
 * result: the two Q coefficients are built where the velocities are, and being
 * built is not being read -- the acoustic mixed loop built one and never
 * evaluated it until this branch, so its bands reached the solver with whatever
 * the field was allocated holding.
 *
 * The two are asserted apart rather than together, and the file's own numbers
 * are two orders of magnitude apart to make that possible. A run that took its
 * bulk Q for its shear Q loses its energy in the wrong modulus, which changes
 * the waveform and nothing else anyone would look at.
 */
void TestTheFileCarriesItsOwnQ() {
    Domain d;
    const int ngll = kOrder + 1;

    AttenuationConfig attenuation;
    attenuation.enabled = true;
    attenuation.f0 = 1.0;
    attenuation.n_units = 3;

    IsotropicInput data;
    data.attenuation = attenuation;
    data.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kWithQ),
    };

    std::unique_ptr<IsotropicElasticMaterial3D> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(data, *d.fes, d.ir);
    REQUIRE(material != nullptr);
    REQUIRE(material->HasAttenuation());

    const real_t* qkappa = material->Qkappa().GetData();
    const real_t* qmu = material->Qmu().GetData();
    Sweep bulk, shear;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            const int flat = e * ngll * ngll * ngll + q;
            Record(bulk, qkappa[flat],
                   ModelQkappa(at.lon_deg, at.lat_deg, at.depth));
            Record(shear, qmu[flat],
                   ModelQmu(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("elastic qkappa", bulk, 1.0);
    RequireTheModelArrived("elastic qmu", shear, 1.0);

    // The acoustic band takes the bulk column and only that one: a fluid has no
    // shear to attenuate, and asking the file for a `qmu` it need not carry
    // would refuse every model of one.
    IsotropicInput sound;
    sound.attenuation = attenuation;
    sound.bands = {
        Entry(1, "radial_1d", ""),
        Entry(2, "geographic_grid", kWithQ),
    };

    std::unique_ptr<IsotropicAcousticMaterial3D> acoustic =
        BuildIsotropicMaterial<IsotropicAcousticMaterial3D>(sound, *d.fes, d.ir);
    REQUIRE(acoustic != nullptr);
    REQUIRE(acoustic->HasAttenuation());

    const real_t* fluid_q = acoustic->Qkappa().GetData();
    Sweep fluid_bulk;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        if (d.mesh->GetAttribute(e) != 2) { continue; }
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            Record(fluid_bulk, fluid_q[e * ngll * ngll * ngll + q],
                   ModelQkappa(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("acoustic qkappa", fluid_bulk, 1.0);

    // And the whole-material route.
    IsotropicInput whole = Whole(kWithQ);
    whole.attenuation = attenuation;

    std::unique_ptr<IsotropicElasticMaterial3D> flat =
        BuildIsotropicMaterial<IsotropicElasticMaterial3D>(whole, *d.fes, d.ir);
    REQUIRE(flat != nullptr);
    REQUIRE(flat->HasAttenuation());

    const real_t* flat_qkappa = flat->Qkappa().GetData();
    const real_t* flat_qmu = flat->Qmu().GetData();
    Sweep flat_bulk, flat_shear;
    for (int e = 0; e < d.mesh->GetNE(); e++) {
        mfem::ElementTransformation* Tr = d.fes->GetElementTransformation(e);
        for (int q = 0; q < d.ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = d.ir.IntPoint(q);
            Tr->SetIntPoint(&ip);
            const Place at = PlaceOf(*Tr, ip);
            const int flat_idx = e * ngll * ngll * ngll + q;
            Record(flat_bulk, flat_qkappa[flat_idx],
                   ModelQkappa(at.lon_deg, at.lat_deg, at.depth));
            Record(flat_shear, flat_qmu[flat_idx],
                   ModelQmu(at.lon_deg, at.lat_deg, at.depth));
        }
    }
    RequireTheModelArrived("whole material qkappa", flat_bulk, 1.0);
    RequireTheModelArrived("whole material qmu", flat_shear, 1.0);
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    Write(kModel, /*with_shear=*/true);
    Write(kNoShear, /*with_shear=*/false);
    WriteWithQ(kWithQ);
    WriteWithAFluidCell(kFluidCell);

    TestAnElasticBandTakesTheModel();
    TestAnAcousticBandTakesTheModel();
    TestTwoBandsShareOneFile();
    TestAnElasticBandNeedsTheShearColumn();
    TestTheWholeMaterialTakesOneModel();
    TestTheLoaderCarriesTheEntry();
    TestAMeshCutFromAnotherModel();
    TestTheSpheroidReachesTheModel();
    TestTheFileCarriesItsOwnQ();

    std::remove(kModel);
    std::remove(kNoShear);
    std::remove(kWithQ);
    std::remove(kFluidCell);
    std::printf("material_geographic_config_test: ok\n");
    return 0;
}
