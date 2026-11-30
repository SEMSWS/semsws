// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeographicModelCoefficient.cpp
 * @brief Reading a user's own model where the solver asks
 */

#include "material/GeographicModelCoefficient.hpp"

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SEM {

using namespace mfem;

namespace {

/// Enough digits to say where a point is and no more. A coordinate quoted in a
/// refusal by ColumnTable is a number in the file and has to be findable with a
/// text search; this one is where a quadrature point landed, which is in no
/// file, and six figures already place it to within a metre.
const int kMessageDigits = 6;

std::string Number(double value) {
    std::ostringstream oss;
    oss << std::setprecision(kMessageDigits) << value;
    return oss.str();
}

/// A depth in kilometres, as GeographicGrid::CheckBand prints one. The two
/// refusals are about the same pair of numbers and a user may well see both, so
/// they are worth being comparable at a glance.
std::string Km(double depth) { return Number(depth / 1000.0); }

/// How a message names the band, the same way CheckBand's refusals name it: a
/// caller that left the name out still gets a sentence that reads.
std::string Named(const Geo::GeographicBandRequirement& band) {
    return band.band.empty() ? std::string("this band") : band.band;
}

/// The column a field reads, spelled as the file spells it.
const char* ColumnOf(RadialField field) {
    switch (field) {
        case RadialField::Vp: return "vp";
        case RadialField::Vs: return "vs";
        case RadialField::Density: return "rho";
        case RadialField::Qkappa: return "qkappa";
        default: return "qmu";
    }
}

/// Whether the file carries it. `vp` and `rho` are required of every file the
/// grid accepts, so only three of the five can be absent.
bool HasColumn(const Geo::GeographicGrid& grid, RadialField field) {
    switch (field) {
        case RadialField::Vs: return grid.HasVs();
        case RadialField::Qkappa: return grid.HasQkappa();
        case RadialField::Qmu: return grid.HasQmu();
        default: return true;
    }
}

/**
 * @brief A latitude as the file writes it.
 *
 * A refusal quotes the point beside the model's own edges, and the edges come
 * back in the file's convention because that is the only one they exist in. A
 * point printed in the other convention sits 0.19 degrees from where the same
 * point would be written in the file -- 21 km, always towards the equator --
 * and a reader comparing the two numbers has no way of seeing why.
 */
double AsWritten(const Geo::GeographicGrid& grid, Geo::Latitude lat) {
    return grid.GeocentricLatitude() ? lat.Geocentric() : lat.Geographic();
}

/// Which convention that was, said out loud beside every latitude it applies
/// to. The file states it in one key and the report prints it once; a refusal
/// arriving on its own out of an assembly loop has neither in front of it.
const char* Convention(const Geo::GeographicGrid& grid) {
    return grid.GeocentricLatitude() ? "geocentric" : "geographic";
}

/// How far past the deepest level a quadrature point may be and still be read
/// as on it, as a fraction of the model's own depth range. See below.
const double kDeepestLevelSlack = 1.0e-3;

/// How far two surface radii may differ and still be the same datum [m]. They
/// come from two RadialModel1D objects built from a name, so two bands naming
/// one model give bit-identical numbers and two bands naming different models
/// are kilometres apart; there is nothing in between for a looser figure to
/// catch or a tighter one to miss.
const double kSurfaceRadiusSlack = 1.0e-3;

/**
 * @brief Whether a point past the deepest level is the mesh's own sag rather
 *        than the mesh reaching past the model.
 *
 * The elements are cut at shells and do not lie on them. A face curved through
 * nodes on a sphere sags inside it between them -- a metre and a half for the
 * five degree elements of a regional chunk, and as the fourth power of the
 * angle for wider ones -- so the bottom of a band is not one depth but a band
 * of depths a metre or two thick straddling the shell it was cut at. A band cut
 * at exactly the depth the file stops at, which is what the refusal below tells
 * the user to do, therefore has most of its deepest layer of quadrature points
 * a metre past the model, and refusing those refuses every file ever cut to the
 * band it was made for. That is the off-by-one this ruling exists to avoid
 * rather than to commit.
 *
 * So the line is drawn where holding the level stops being invisible, that
 * being what the ruling is about: the deepest level is refused for putting an
 * interface exactly where the file happens to stop, and a thousandth of the
 * range the file is drawn on is not a distance an interface can be put over --
 * it is a fraction of one of the file's own cells, inside which it says nothing
 * but a straight line anyway. What the refusal is for is orders of magnitude
 * the other side of it: a band 63 km past a model of 137 km, not 137 m past it.
 */
bool OnTheDeepestLevel(const Geo::GeographicGrid& grid, double depth) {
    const double deepest = grid.DeepestDepth();
    const double span = deepest - grid.ShallowestDepth();
    // The shape GeographicGrid::At gives its own slack, so that a model written
    // on one level is not a model of no thickness and so of no slack.
    const double slack =
        kDeepestLevelSlack * (span > 0.0 ? span : std::fabs(deepest));
    return depth <= deepest + slack;
}

}  // namespace

GeographicModelCoefficient::GeographicModelCoefficient(
    std::shared_ptr<const Geo::GeographicGrid> grid, RadialField field,
    GeographicModelOptions options)
    : grid_(std::move(grid)), field_(field), options_(std::move(options)) {
    if (!grid_) {
        throw std::invalid_argument("GeographicModelCoefficient: no model");
    }

    // The band's own refusals, run again and their warnings dropped. Cheap --
    // one pass over the lattice at worst, once per field of one band, against a
    // file that took seconds to read -- and it is what makes a coefficient that
    // cannot serve its band impossible to hold rather than merely impossible to
    // obtain from a caller that remembered the check.
    grid_->CheckBand(options_.band);

    // What the band's physics implies is settled above; this is the residue.
    // GeographicSample leaves a field the file does not carry at zero, so a
    // coefficient over an absent column answers nought at every point of the
    // mesh -- a velocity of nothing, or a Q of nothing, arriving at the solver
    // with nobody having said a word. The five fields are asked for by name, so
    // the name is what the refusal quotes.
    if (!HasColumn(*grid_, field_)) {
        std::ostringstream oss;
        oss << grid_->Path() << ": " << Named(options_.band) << " reads its `"
            << ColumnOf(field_)
            << "` from this file, which has no such column; add the column, or "
               "give the band a material that does not read it";
        throw std::invalid_argument(oss.str());
    }

    const RadialField all[5] = {RadialField::Vp, RadialField::Vs,
                                RadialField::Density, RadialField::Qkappa,
                                RadialField::Qmu};
    for (int f = 0; f < 5; f++) {
        columns_[f] = grid_->FieldIndex(ColumnOf(all[f]));
    }
}

real_t GeographicModelCoefficient::Eval(ElementTransformation& T,
                                        const IntegrationPoint& ip) {
    return Sample(T, ip)[field_];
}

ModelValues GeographicModelCoefficient::Sample(ElementTransformation& T,
                                               const IntegrationPoint& ip) {
    Vector x(3);
    T.Transform(ip, x);
    const double xyz[3] = {x(0), x(1), x(2)};
    double value[32];
    ValuesAt(xyz, value);
    real_t out[5];
    for (int f = 0; f < 5; f++) {
        out[f] = static_cast<real_t>(columns_[f] >= 0 ? value[columns_[f]] : 0.0);
    }
    return {out[0], out[1], out[2], out[3], out[4]};
}

void GeographicModelCoefficient::ValuesAt(const double xyz[3], double* out) const {
    // The model is a function of the radius the mesh's shells were built at,
    // not of the physical radius, and the file carries no ellipticity
    // correction of its own precisely so that this is the one place the
    // spheroid is taken out. On a spheroidal mesh the two radii differ by up to
    // 14 km, which is most of a level in a file whose levels are 20 km apart.
    Geo::Point3 p{xyz[0], xyz[1], xyz[2]};
    if (options_.ellipticity) { p = options_.ellipticity->Remove(p); }
    const double radius = Geo::Norm(p);

    // A mesh node is a direction from the centre and so gives a geocentric
    // latitude. Where Crust1Coefficient converts it to the geographic
    // convention here -- CRUST1.0 is drawn on a map and can be nothing else --
    // a user's file is drawn on whichever convention its author used and says
    // so in its `latitude` key, so the latitude is handed over typed and the
    // grid converts to what the file wants. Nothing on this side knows which of
    // the two that is, which is the only way of never getting it wrong.
    const Geo::Spherical s = Geo::CartesianToSpherical(p);
    const Geo::Latitude lat =
        Geo::Latitude::Geocentric(90.0 - s.theta * Geo::kRadToDeg);
    const double lon = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);

    const Geo::GeographicMiss miss =
        grid_->Values(lat, lon, grid_->SurfaceRadius() - radius, out);

    // The datum is the grid's own, so that a model whose surface is not
    // 6371 km is read against it; the same depth is the one a message quotes
    // and the one the deepest ruling is drawn at.
    const double depth = grid_->SurfaceRadius() - radius;
    if (miss == Geo::kGridOutsideLaterally ||
        (miss == Geo::kGridBelowDeepest && !OnTheDeepestLevel(*grid_, depth))) {
        Refuse(miss, lat, lon, depth);
    }
}

void GeographicModelCoefficient::Refuse(Geo::GeographicMiss miss,
                                        Geo::Latitude lat, double lon_deg,
                                        double depth) const {
    // Nobody is going to attach a debugger to an assembly loop on 128 ranks to
    // find out which point this was, so the sentence carries everything the
    // decision needed: where the point is, where the model ends, and what to do
    // about the two not reaching each other.

    // The point's longitude in the frame the model's edges are quoted in. It
    // arrives normalised, and a model that crosses the date line has a run that
    // reaches past 180: a point five degrees off such a model's eastern edge is
    // -165 beside a model spanning 170 .. 190, and the user is told to widen by
    // a third of the planet a model that is five degrees short. Same fault as
    // the latitude above and the same fix.
    const double lon_run = grid_->LongitudeOnItsRun(lon_deg);

    std::ostringstream oss;
    oss << grid_->Path() << ": " << Named(options_.band);

    if (miss == Geo::kGridOutsideLaterally) {
        oss << " reaches (lon " << Number(lon_run) << ", lat "
            << Number(AsWritten(*grid_, lat)) << " " << Convention(*grid_)
            << ") and the model spans lon " << Number(grid_->WestEdge())
            << " .. " << Number(grid_->EastEdge()) << " and lat "
            << Number(AsWritten(*grid_, grid_->SouthEdge())) << " .. "
            << Number(AsWritten(*grid_, grid_->NorthEdge())) << ". A point "
            << "outside the model laterally would take the value of whichever "
               "edge it is beyond, continued sideways, and half a mesh filled "
               "with the values of a boundary radiates a wavefield that looks "
               "entirely plausible and is a model of nowhere. Give the band a "
               "model that covers the mesh, or cut the mesh to the model";
    } else {
        const double reach = grid_->DeepestDepth();
        oss << " reaches " << Km(depth) << " km below sea level at (lon "
            << Number(lon_run) << ", lat " << Number(AsWritten(*grid_, lat))
            << " " << Convention(*grid_) << ") and the model spans "
            << Km(grid_->ShallowestDepth()) << " .. " << Km(reach)
            << " km below sea level. Continuing the deepest level puts an "
               "interface exactly where the file happens to stop, and that is a "
               "reflector nobody asked for and everybody would believe; cut the "
               "band at "
            << Km(reach) << " km and give what is under it a model of its own.";

        // Which of the two it is matters to the user, because the fixes are not
        // the same. A band that stated its range had that range checked against
        // the model before the mesh was touched, so arriving here means the
        // elements are deeper than the band said it was -- a mesh question. A
        // band that stated none never had the arithmetic done at all.
        if (options_.band.DepthStated()) {
            oss << " The band was given as " << Km(options_.band.shallowest_depth)
                << " .. " << Km(options_.band.deepest_depth)
                << " km below sea level, which the model does cover, so it is "
                   "the mesh that reaches past the band rather than the band "
                   "that reaches past the model: the attribute holds elements "
                   "the band's own range does not describe";
        } else {
            oss << " The band stated no depth range of its own. A band that "
                   "states one has this checked at the load, where it is two "
                   "numbers failing to reach each other in front of a user "
                   "still looking at the config, rather than one quadrature "
                   "point in the middle of an assembly loop";
        }
    }

    throw std::invalid_argument(oss.str());
}

Geo::GeographicBandRequirement MakeGeographicBandRequirement(
    const RadialModelBundle& bundle, int attribute, bool elastic,
    bool attenuation) {
    Geo::GeographicBandRequirement band;
    band.elastic = elastic;
    band.attenuation = attenuation;

    // Attributes are numbered from one, so nought is what a caller with no band
    // to name passes: the whole-material route, where one model fills
    // everything and there is no attribute the refusal could send anyone to.
    // The name is then left empty, which the messages already read as "this
    // band", and no depth range is stated because the material's range is the
    // mesh's and the mesh has not been read yet.
    if (attribute >= 1) {
        std::ostringstream oss;
        oss << "attribute " << attribute;
        band.band = oss.str();
    }

    // The band's own depth range, from the mesher's record of which of the
    // model's layers this attribute is. Everything else about the requirement
    // is the run's physics; this is the one part that is a fact about the mesh,
    // and it is what turns a model too shallow for its band from a refusal at
    // whichever quadrature point happened to come first into two numbers
    // failing to reach each other in front of a user still looking at the
    // config.
    //
    // Left unstated whenever the record is absent, does not reach this
    // attribute, or names a layer this model does not have. None of the three
    // is a failure: a mesh built before the record existed is legitimate, and
    // all that is lost is the early message. The coefficient still refuses at
    // the point.
    const int layer = RecordedLayer(bundle.layer_of_attribute, attribute);
    if (!bundle.model || layer < 0 ||
        layer >= static_cast<int>(bundle.model->Layers().size())) {
        return band;
    }

    // The model's own surface radius and not the Earth's, because that is the
    // radius the grid was opened against and the two ranges are compared
    // against each other.
    const Geo::RadialLayer& l = bundle.model->Layers()[layer];
    const double surface = bundle.model->SurfaceRadius();
    band.shallowest_depth = surface - l.r_top;
    band.deepest_depth = surface - l.r_bottom;
    return band;
}

RadialModelBundle MakeGeographicFrame(const std::string& model_name,
                                      bool ellipticity,
                                      const std::vector<std::string>& layers) {
    std::unique_ptr<Geo::RadialModel1D> named =
        Geo::MakeRadialModel(model_name);
    if (!named) {
        // An unknown name is still an unknown name. Make says so, and a second
        // wording of the same refusal is how the two start disagreeing.
        return RadialModelBundle::Make(model_name, ellipticity, layers);
    }

    // Built here only to be read: a layer table is a dozen rows, while the
    // expensive half of a bundle is the Radau integration behind the
    // ellipticity, and that happens inside Make and once.
    std::vector<std::string> known = layers;
    for (std::string& name : known) {
        bool has = false;
        for (const Geo::RadialLayer& layer : named->Layers()) {
            if (layer.name == name) { has = true; break; }
        }
        // An empty name is already how "this attribute is no band of the
        // model" is spelled, so a name the model has not arrives where a mesh
        // that recorded nothing arrives, rather than at a refusal.
        if (!has) { name.clear(); }
    }
    return RadialModelBundle::Make(model_name, ellipticity, known);
}

namespace {

/// The window a node's tables share, freed with the last of them. Freeing is
/// collective over the node, so it is skipped while an exception unwinds --
/// the rank is on its way to the abort in main, and a rank waiting here for
/// the others would hold that abort up for good -- and after MPI_Finalize.
struct SharedWindow {
    MPI_Win win = MPI_WIN_NULL;
    ~SharedWindow() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (win != MPI_WIN_NULL && !finalized && std::uncaught_exceptions() == 0) {
            MPI_Win_free(&win);
        }
    }
};

Geo::ColumnTable ReadSharedTable(MPI_Comm comm, const std::string& path,
                                 const Geo::ColumnTableFormat& format) {
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int rank = 0;
    MPI_Comm_rank(node, &rank);

    // The reading rank's table lives only until its values are in the window:
    // the point of the exercise is that no rank holds a second copy.
    std::unique_ptr<Geo::ColumnTable> read;
    std::vector<char> image;
    std::string refusal;
    unsigned long long counts[3] = {0, 0, 0};   // failed, image bytes, values
    if (rank == 0) {
        try {
            read = std::make_unique<Geo::ColumnTable>(path, format);
            image = read->Image();
            counts[1] = image.size();
            counts[2] = read->PointCount() *
                        static_cast<std::size_t>(read->FieldCount());
        } catch (const std::exception& err) {
            refusal = err.what();
            counts[0] = 1;
            counts[1] = refusal.size();
        }
    }
    MPI_Bcast(counts, 3, MPI_UNSIGNED_LONG_LONG, 0, node);
    if (counts[0] != 0) {
        refusal.resize(counts[1]);
        MPI_Bcast(&refusal[0], static_cast<int>(counts[1]), MPI_CHAR, 0, node);
        MPI_Comm_free(&node);
        throw std::invalid_argument(refusal);
    }
    image.resize(counts[1]);
    MPI_Bcast(image.data(), static_cast<int>(counts[1]), MPI_CHAR, 0, node);

    auto window = std::make_shared<SharedWindow>();
    double* base = nullptr;
    const MPI_Aint bytes =
        rank == 0 ? static_cast<MPI_Aint>(counts[2] * sizeof(double)) : 0;
    MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)), MPI_INFO_NULL,
                            node, &base, &window->win);
    MPI_Aint size = 0;
    int unit = 0;
    MPI_Win_shared_query(window->win, 0, &size, &unit, &base);
    MPI_Win_fence(0, window->win);
    if (rank == 0) {
        std::copy(read->Values(), read->Values() + counts[2], base);
        read.reset();
    }
    MPI_Win_fence(0, window->win);
    MPI_Comm_free(&node);
    return Geo::ColumnTable(image, base, window);
}

}  // namespace

Geo::ColumnTableSource ReadOncePerNode(MPI_Comm comm) {
    return [comm](const std::string& path, const Geo::ColumnTableFormat& format) {
        return ReadSharedTable(comm, path, format);
    };
}

std::shared_ptr<const Geo::GeographicGrid> GeographicModelCache::Open(
    const std::string& path, double surface_radius) {
    auto it = by_path_.find(path);
    if (it != by_path_.end()) {
        const double held = it->second->SurfaceRadius();
        if (std::fabs(held - surface_radius) > kSurfaceRadiusSlack) {
            std::ostringstream oss;
            oss << path << ": read against a surface radius of "
                << Km(held) << " km by one band and " << Km(surface_radius)
                << " km by another. `depth` in a model file is measured down "
                   "from the run's own surface radius, so one file read "
                   "against two of them is two different models, shifted "
                   "wholesale and in silence -- the bands reading it name "
                   "different 1D models, and they have to name one";
            throw std::invalid_argument(oss.str());
        }
        return it->second;
    }

    Geo::GeographicGridOptions options;
    options.surface_radius = surface_radius;
    options.source = ReadOncePerNode(comm_);
    auto grid = std::make_shared<const Geo::GeographicGrid>(path, options);
    by_path_.emplace(path, grid);
    return grid;
}

std::shared_ptr<const Geo::Crust1Model> GeographicModelCache::Crust1(
    const std::string& directory, const Geo::Crust1ModelOptions& options) {
    const auto key = std::make_pair(directory, options.min_sediment_thickness);
    auto it = crust1_.find(key);
    if (it != crust1_.end()) { return it->second; }

    static_assert(sizeof(Geo::Crust1Cell) ==
                      4 * Geo::kCrust1Entries * sizeof(double),
                  "a cell crosses MPI as plain doubles");
    const std::size_t cells =
        static_cast<std::size_t>(Geo::Crust1Model::kNumLat) * Geo::Crust1Model::kNumLon;
    const int values = static_cast<int>(cells) * 4 * Geo::kCrust1Entries;

    // The comm's first rank reads; a refusal there reaches every rank.
    int rank = 0;
    MPI_Comm_rank(comm_, &rank);
    std::unique_ptr<Geo::Crust1Model> read;
    std::string refusal;
    unsigned long long refusal_size = 0;
    if (rank == 0) {
        try {
            read = std::make_unique<Geo::Crust1Model>(directory, options);
        } catch (const std::exception& err) {
            refusal = err.what();
            refusal_size = std::max<std::size_t>(refusal.size(), 1);
            refusal.resize(refusal_size);
        }
    }
    MPI_Bcast(&refusal_size, 1, MPI_UNSIGNED_LONG_LONG, 0, comm_);
    if (refusal_size != 0) {
        refusal.resize(refusal_size);
        MPI_Bcast(&refusal[0], static_cast<int>(refusal_size), MPI_CHAR, 0, comm_);
        throw std::runtime_error(refusal);
    }

    // One copy of the cells a node, in a shared window: the node's first rank
    // allocates it, the reader fills its own node's, and the first ranks of
    // the nodes pass the cells on between them. The comm's rank 0 is its
    // node's first rank (the split keeps the order).
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int node_rank = 0;
    MPI_Comm_rank(node, &node_rank);
    MPI_Comm leaders = MPI_COMM_NULL;
    MPI_Comm_split(comm_, node_rank == 0 ? 0 : MPI_UNDEFINED, rank, &leaders);

    auto window = std::make_shared<SharedWindow>();
    double* base = nullptr;
    const MPI_Aint bytes =
        node_rank == 0 ? static_cast<MPI_Aint>(values * sizeof(double)) : 0;
    MPI_Win_allocate_shared(bytes, static_cast<int>(sizeof(double)), MPI_INFO_NULL,
                            node, &base, &window->win);
    MPI_Aint size = 0;
    int unit = 0;
    MPI_Win_shared_query(window->win, 0, &size, &unit, &base);
    MPI_Win_fence(0, window->win);
    if (rank == 0) {
        std::memcpy(base, read->Cells(), cells * sizeof(Geo::Crust1Cell));
        read.reset();
    }
    if (leaders != MPI_COMM_NULL) {
        MPI_Bcast(base, values, MPI_DOUBLE, 0, leaders);
        MPI_Comm_free(&leaders);
    }
    MPI_Win_fence(0, window->win);
    MPI_Comm_free(&node);

    auto crust = std::make_shared<const Geo::Crust1Model>(
        reinterpret_cast<const Geo::Crust1Cell*>(base), window, directory);
    crust1_.emplace(key, crust);
    return crust;
}

}  // namespace SEM
