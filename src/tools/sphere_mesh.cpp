// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file sphere_mesh.cpp
 * @brief One mesher for a chunk and for the whole Earth
 *
 * A chunk and a ball are the same cubed-sphere map restricted to one face or to
 * six, and every stage but the assembler is already the same function. So the
 * stages are written once and the domain is an argument:
 *
 *     model -> interfaces and bands -> doubling plan -> cubic re-cut
 *           -> assemble -> topography -> measure -> write
 *
 * Not here: TMOP mesh optimisation (it made the built meshes worse) and the
 * greedy doubling rule (superseded by the shortest-path solve).
 */

#include "geo/ChunkMap.hpp"
#include "geo/Crust1Model.hpp"
#include "geo/DataPath.hpp"
#include "geo/Crust1Surface.hpp"
#include "geo/EllipticityModel.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/LayeredModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/DoublingPlanner.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/GmtGrid.hpp"
#include "mesher/sphere/GriddedSurface.hpp"
#include "mesher/sphere/InterfaceSmoothing.hpp"
#include "mesher/sphere/ReferenceBlock.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "mesher/sphere/RadialSurfaceFit.hpp"
#include "config/YamlConfig.hpp"
#include "material/Crust1Coefficient.hpp"
#include "util/ElementMetrics.hpp"
#include "util/MeshPartWriter.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <set>
#include <string>

using namespace mfem;
using namespace SEM;
using namespace mesher::sphere;

namespace {

/**
 * @brief The latitude and longitude a surface covers, in geocentric degrees.
 *
 * `lon_max` may exceed 180 and `lon_min` may fall below -180: a chunk over the
 * date line is a narrow box that happens to be written across the seam, and
 * clamping it into (-180, 180] would make it the whole planet. Anything walking
 * it puts each sample through `Geo::NormalizeLongitude` before asking a model
 * about it.
 */
struct SurfaceBox {
    double lat_min = 90.0, lat_max = -90.0;
    double lon_min = 180.0, lon_max = -180.0;
};

/**
 * @brief Accumulate a longitude into a box, across the seam if need be.
 *
 * `atan2` returns (-180, 180], so a chunk straddling the date line gives two
 * clusters, one near each end, and plain min/max over them reports the whole
 * globe. Every consumer of that box takes it at its word: the doubling planner
 * sized a Tonga chunk against the slowest crust anywhere on Earth, and the
 * interface-smoothing search -- whose entire purpose is that one bad cell
 * should not set the width for the planet -- was decided by the Peru-Chile
 * margin.
 *
 * So the samples are folded to within half a turn of the first one, and the
 * box is allowed to run past +-180.
 */
void Widen(SurfaceBox& box, double lat, double lon, bool& seeded,
           double& reference) {
    box.lat_min = std::min(box.lat_min, lat);
    box.lat_max = std::max(box.lat_max, lat);
    if (!seeded) {
        reference = lon;
        seeded = true;
    }
    const double folded = reference + Geo::NormalizeLongitude(lon - reference);
    box.lon_min = std::min(box.lon_min, folded);
    box.lon_max = std::max(box.lon_max, folded);
}

SurfaceBox FreeSurfaceBox(Mesh& mesh, const Geo::EllipticityModel* ellipticity) {
    SurfaceBox box;
    const GridFunction& x = *mesh.GetNodes();
    const int n = x.FESpace()->GetNDofs();
    bool seeded = false;
    double reference = 0.0;
    for (int d = 0; d < n; d++) {
        Geo::Point3 p{x(d), x(d + n), x(d + 2 * n)};
        if (ellipticity != nullptr) { p = ellipticity->Remove(p); }
        const double r = Geo::Norm(p);
        if (r <= 0.0) { continue; }
        const double lat = std::asin(p.z / r) * Geo::kRadToDeg;
        const double lon = std::atan2(p.y, p.x) * Geo::kRadToDeg;
        Widen(box, lat, lon, seeded, reference);
    }
    return box;
}

/**
 * @brief The same layering with one interface moved, keeping every count.
 *
 * A fit looks for the shell at its surface's nominal radius, so the band
 * boundary has to be laid there rather than at the 1D model's. PREM's Moho is
 * 24.40 km down and CRUST1.0's area-weighted mean is 21.42; three kilometres
 * out is not a shell the fit can find.
 */
RadialLayering MoveInterface(const RadialLayering& layering,
                             const Geo::RadialModel1D& model, double from,
                             double to) {
    std::vector<double> interfaces;
    std::vector<int> counts;
    const std::vector<RadialBand>& bands = layering.Bands();
    interfaces.push_back(bands.front().r_bottom);
    for (const RadialBand& band : bands) {
        interfaces.push_back(std::fabs(band.r_top - from) < 1.0 ? to
                                                                : band.r_top);
        counts.push_back(band.n_elements);
    }
    for (std::size_t i = 1; i < interfaces.size(); i++) {
        if (interfaces[i] <= interfaces[i - 1]) {
            std::ostringstream oss;
            oss << "moving the interface at " << from / 1000.0 << " km to "
                << to / 1000.0 << " would put it past its neighbour at "
                << interfaces[i - 1] / 1000.0 << " km";
            throw std::invalid_argument(oss.str());
        }
    }
    return RadialLayering::FromInterfaces(interfaces, counts, &model);
}

/**
 * @brief Drop doublings whose transition windows would merge.
 *
 * WithCubicElements cuts each doubling a window one coarse lateral cell either
 * side of its radius, and merges any two that overlap into a single element --
 * which is right, since two windows sharing elements cannot each be a
 * transition. The planner does not know that is coming: its search is over
 * levels and radii, with no state for where the last halving went, so it can
 * choose two radii close enough to share a window and then both land on the one
 * element the merge leaves behind.
 *
 * That is exactly what CRUST1.0 does to a whole Earth. Its slowest crust is 440
 * m/s against PREM's 3200, which multiplies the shallow element counts and
 * moves every radius the planner sized against: the plan goes from 814.3,
 * 2727.2 and 4943.3 km to 1974.3, 2727.2 and 4943.3, and the first two merge
 * into one element spanning the whole outer core.
 *
 * Dropping one is safe in the direction that matters -- the mesh comes out
 * finer, never invalid -- and the inner one is kept because dropping it would
 * leave everything below it at twice the lateral count, where dropping the
 * outer one only affects the gap between the two.
 */
std::vector<double> DropMergingDoublings(std::vector<double> radii,
                                         double width_xi, double width_eta,
                                         int n_xi, int n_eta,
                                         std::vector<double>* dropped) {
    std::sort(radii.begin(), radii.end());
    // The window half-width at a radius, with the counts in force below it --
    // the same quantity WithCubicElements uses to cut the window.
    auto HalfWindow = [&](double r, int level) {
        const int lx = std::max(1, n_xi >> level);
        const int le = std::max(1, n_eta >> level);
        return r * std::max(width_xi / lx, width_eta / le);
    };

    std::vector<double> kept;
    for (std::size_t i = 0; i < radii.size(); i++) {
        // Level counted from the outside: the outermost doubling has the
        // surface counts above it.
        const int level = static_cast<int>(radii.size() - i);
        if (!kept.empty()) {
            const double gap = radii[i] - kept.back();
            const double reach = HalfWindow(radii[i], level) +
                                 HalfWindow(kept.back(), level + 1);
            if (gap < reach) {
                if (dropped != nullptr) { dropped->push_back(radii[i]); }
                continue;
            }
        }
        kept.push_back(radii[i]);
    }
    return kept;
}

/**
 * @brief The lat/lon box a chunk covers, before it is built.
 *
 * The planner needs it: a chunk over Japan resolved against the slowest crust
 * anywhere on Earth is built for a basin it does not contain, and it costs 344
 * elements a side against 208 -- 1.7 million against 379 thousand. The mesh
 * does not exist yet at that point, so the boundary is walked in the chunk's
 * own coordinates and mapped through the same rotation the mesher will use.
 *
 * Only the boundary, because a gnomonic chunk is convex on the sphere and its
 * extremes in latitude and longitude lie on its edges.
 */
SurfaceBox ChunkFootprint(const ChunkMeshOptions& options, double margin_deg) {
    const double half_xi = 0.5 * options.angular_width_xi_deg * Geo::kDegToRad;
    const double half_eta = 0.5 * options.angular_width_eta_deg * Geo::kDegToRad;
    const double lat_geocentric =
        options.geocentric_latitude
            ? options.center_lat_deg
            : Geo::GeographicToGeocentricLatitude(options.center_lat_deg);
    const Geo::Rotation3 rotation = Geo::Rotation3::Euler(
        lat_geocentric, options.center_lon_deg, options.azimuth_deg);

    SurfaceBox box;
    bool seeded = false;
    double reference = options.center_lon_deg;
    const int n = 64;
    for (int side = 0; side < 4; side++) {
        for (int k = 0; k <= n; k++) {
            const double t = -1.0 + 2.0 * k / n;
            const double xi = side < 2 ? t * half_xi
                                       : (side == 2 ? -half_xi : half_xi);
            const double eta = side < 2 ? (side == 0 ? -half_eta : half_eta)
                                        : t * half_eta;
            Geo::Point3 p = Geo::ChunkToCartesian(options.chunk, xi, eta, 1.0);
            p = rotation.Apply(p);
            const double r = Geo::Norm(p);
            const double lat = std::asin(p.z / r) * Geo::kRadToDeg;
            const double lon = std::atan2(p.y, p.x) * Geo::kRadToDeg;
            // Seeded with the chunk's own centre, so the fold is around where
            // the chunk is rather than around whichever corner came first.
            seeded = true;
            Widen(box, lat, lon, seeded, reference);
        }
    }
    box.lat_min -= margin_deg;
    box.lat_max += margin_deg;
    box.lon_min -= margin_deg;
    box.lon_max += margin_deg;
    return box;
}

/// The worst points per wavelength of a layering's regular shells, as the run
/// will measure them on the built mesh: an element's size is the larger of its
/// lateral cell at its centre radius and its radial extent, and its velocity
/// the least over its GLL radii. The doubling planner sizes against the
/// layering it was given; the cubic re-count that follows moves the element
/// boundaries, and an element can then straddle a slower radius than any the
/// plan sampled.
double LayeringWorstPpw(const RadialLayering& layering, const ShellVelocitySource& source,
                        const std::vector<double>& radii, double width_xi,
                        double width_eta, int n_xi, int n_eta, int order,
                        double max_freq) {
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& ir = gll.Get(Geometry::SEGMENT, 2 * order - 1);
    double worst = std::numeric_limits<double>::max();
    for (const RadialBand& band : layering.Bands()) {
        const double dr = band.Thickness() / band.n_elements;
        for (int k = 0; k < band.n_elements; k++) {
            const double r_in = band.r_bottom + k * dr;
            const double r_c = r_in + 0.5 * dr;
            double v = std::numeric_limits<double>::max();
            for (int q = 0; q < ir.GetNPoints(); q++) {
                const double t = std::min(std::max(double(ir.IntPoint(q).x), 1e-6), 1.0 - 1e-6);
                v = std::min(v, source.MinVelocity(r_in + t * dr));
            }
            int halvings = 0;
            for (double r : radii) { if (r > r_c) { halvings++; } }
            const double lateral = r_c * std::max(width_xi / (n_xi >> halvings),
                                                  width_eta / (n_eta >> halvings));
            const double h = std::max(lateral, dr);
            worst = std::min(worst, (order + 1) * v / (max_freq * h));
        }
    }
    return worst;
}

/// Points per wavelength of a built mesh, measured as the solver measures
/// them, through the same ElementPpw: an element's size is the largest
/// singular value of its Jacobian at its centre, GetElementSize(e, 2), and its
/// velocity the least the source gives over its GLL points' radii.
/// The planner sizes elements by r * width / n, which is the cell's nominal
/// arc; a sheared or stretched cell is longer than that.
struct MeshResolution {
    double worst_ppw = std::numeric_limits<double>::max();
    int below = 0;            ///< elements under the target
    double h = 0.0, v = 0.0, radius = 0.0;
};

MeshResolution MeasureResolution(Mesh& mesh, const ShellVelocitySource& source,
                                 int order, double max_freq, double ppw) {
    MeshResolution out;
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    Vector x(3);
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* T = mesh.GetElementTransformation(e);
        const IntegrationRule& ir = gll.Get(mesh.GetElementGeometry(e), 2 * order - 1);
        double v = std::numeric_limits<double>::max(), r_at = 0.0;
        for (int q = 0; q < ir.GetNPoints(); q++) {
            T->Transform(ir.IntPoint(q), x);
            const double r = x.Norml2();
            const double vq = source.MinVelocity(r);
            if (vq < v) { v = vq; r_at = r; }
        }
        const double p = ElementPpw(mesh, e, order, v, max_freq);
        if (p < ppw * (1.0 - 1e-9)) { out.below++; }
        if (p < out.worst_ppw) {
            out.worst_ppw = p;
            out.h = mesh.GetElementSize(e, 2);
            out.v = v;
            out.radius = r_at;
        }
    }
    return out;
}

/**
 * @brief The attribute numbers a material config has to name.
 *
 * They come from the model's layers and the mesh's radial range, so they are
 * neither chosen nor guessable: a whole Earth on PREM has twelve, a chunk that
 * stops above the core has its attribute 1 on the model's third layer. A run
 * states them by hand -- `material.fluid.attributes: [2]`, and one line per
 * band in the mixed material file -- and this is where those numbers come from.
 *
 * Sub-bands cut for element shape share an attribute with the band they were
 * cut from, so a material is one number and never a range.
 */
void PrintMaterialRegions(const RadialLayering& layering) {
    const std::vector<RadialBand>& bands = layering.Bands();
    std::printf("\nMaterial regions\n");
    std::printf("  %-10s %-24s %14s %14s\n", "attribute", "layer",
                "bottom [km]", "top [km]");
    for (std::size_t b = 0; b < bands.size(); b++) {
        if (b > 0 && bands[b].attribute == bands[b - 1].attribute) {
            continue;  // the same material, cut again for shape
        }
        std::size_t last = b;
        while (last + 1 < bands.size() &&
               bands[last + 1].attribute == bands[b].attribute) {
            last++;
        }
        std::printf("  %-10d %-24s %14.2f %14.2f\n",
                    bands[b].attribute, bands[b].name.c_str(),
                    bands[b].r_bottom / 1000.0, bands[last].r_top / 1000.0);
    }
}

}  // namespace

const char* const kUsage =
    "Usage: sphere_mesh [options]            a chunk or a whole Earth\n"
    "       sphere_mesh --config run.yaml    the mesh a run's own config names\n"
    "\n"
    "What to build\n"
    "  -x, --domain <chunk|ball>    one face of the cubed sphere rotated onto a\n"
    "                               centre, or all six plus the central block\n"
    "                               (default chunk)\n"
    "  -o, --output <file>          mesh file to write (default mesh.mesh); the\n"
    "                               plan goes beside it as <file>.plan\n"
    "  -m, --model <name|file>      1D model: prem, prem_one_crust, or a YAML file\n"
    "                               of layers (geo/LayeredModel.hpp). Constant\n"
    "                               layers are spheres the layering lands element\n"
    "                               boundaries on exactly\n"
    "  -crust1, --crust1-dir <dir>  plan against CRUST1.0 instead of the 1D\n"
    "                               model's crust, where the resolution is decided\n"
    "                               and the two disagree by a factor of seven.\n"
    "                               `crust1` finds it where scripts/fetch_crust1.sh\n"
    "                               puts it; anything else is its directory\n"
    "  -topo, --topography <grd>    netCDF-classic elevation grid (ETOPO1, GEBCO),\n"
    "                               read through a Gaussian whose width comes from\n"
    "                               the mesh\n"
    "\n"
    "Resolution\n"
    "  -f, --max-frequency <Hz>     highest frequency to resolve (default 0.02)\n"
    "  -ppw, --points-per-wavelength <n>  required of the wave field (default 5)\n"
    "  -O, --order <n>              SEM order the mesh is meant to be solved at\n"
    "                               (default 4). Sets h = (N+1) v_min / (f ppw) and\n"
    "                               the memory estimate; it is not in the mesh\n"
    "  -gorder, --geometry-order <n>  degree of the element shape (default 2).\n"
    "                               Two is enough for a sphere -- a 625 km edge\n"
    "                               sits 1.16 m off it, against 7674 m at one --\n"
    "                               and higher works against the quadrature. Relief\n"
    "                               is the one case that pays: on ETOPO1 at 16\n"
    "                               lateral elements two keeps 40.6% of the\n"
    "                               elevation range, four keeps 43.8%\n"
    "\n"
    "Where (a chunk)\n"
    "  -lat, --latitude <deg>       centre, geographic latitude (default 0)\n"
    "  -lon, --longitude <deg>      centre longitude (default 0)\n"
    "  -az, --azimuth <deg>         rotation about the centre; the axis -walong and\n"
    "                               -nalong refer to (default 0)\n"
    "  -walong, --width-along <deg> angular width along that axis (default 20)\n"
    "  -wacross, --width-across <deg>  the same across it (default 20)\n"
    "  -box, --geo-box <lat0,lat1,lon0,lon1>  cover a geographic box instead of\n"
    "                               naming a centre and widths, which it cannot be\n"
    "                               given with. A chunk is bounded by great circles\n"
    "                               and a box by parallels, so the box is covered,\n"
    "                               never matched; the overhang is reported\n"
    "  -boxm, --box-margin <deg>    extra width around a covered box (default 0)\n"
    "  -d, --depth <km>             chunk depth (default 500). A wave arriving at\n"
    "                               the far edge turns at about 25 km per degree\n"
    "                               of width; much shallower loses it\n"
    "  -c, --cube-radius <km>       a ball's central block corner radius; zero\n"
    "                               picks half the inner core boundary (default 0)\n"
    "\n"
    "Element counts\n"
    "  -nalong, --n-along <n>       lateral elements along one edge at the free\n"
    "                               surface; zero lets the doubling solver choose\n"
    "  -nacross, --n-across <n>     the same across it. Give one and the other\n"
    "                               follows from the width ratio, so the elements\n"
    "                               come out square\n"
    "  -dbmargin, --doubling-margin <x>  plan for a model this fraction slower\n"
    "                               than the one given (default 1)\n"
    "  -db, --doubling-radii <km,...>  radii, from the centre, at which the lateral\n"
    "                               resolution doubles going outward; overrides\n"
    "                               the solver. Commas or spaces in quotes\n"
    "\n"
    "Surfaces\n"
    "  -moho, --moho-from-crust     put the Moho on the crustal model's own surface\n"
    "                               instead of a sphere. Needs -crust1 (`-crust1\n"
    "                               crust1` for the fetched copy). Off, a crust\n"
    "                               still sizes the elements but the band boundary\n"
    "                               stays at the 1D model's\n"
    "  -no-moho, --no-moho-from-crust\n"
    "  -taper, --taper-depth <km>   spread the surface relief over this depth\n"
    "                               (default 220); the radial strain is relief over\n"
    "                               this, so widening it is the free way to fit\n"
    "  -toponodes, --topography-nodes <n>  geometry nodes the shortest surviving\n"
    "                               relief feature must span (default 5)\n"
    "  -e, --ellipticity            stretch the mesh onto the spheroid (default)\n"
    "  -no-e, --no-ellipticity\n"
    "\n"
    "Running\n"
    "  -planonly, --plan-only       print and write the plan and stop; it costs\n"
    "                               milliseconds, and the mesh can cost more memory\n"
    "                               than the machine has\n"
    "  -no-planonly, --no-plan-only\n"
    "  -vtu, --vtu <base>           also write <base>.vtu\n"
    "  -config, --config <yaml>     read the mesh from the run's own YAML:\n"
    "                               mesh.type cubed_sphere, the geometry from\n"
    "                               mesh.cubed_sphere and the order, model,\n"
    "                               ellipticity, frequency and CRUST1.0 from where\n"
    "                               the solver reads them. Only -planonly and -vtu\n"
    "                               may be given with it\n"
    "  -h, --help                   this text\n";

static int Main(int argc, char* argv[]) {
    // ---- the whole option surface ----------------------------------------
    std::string config_file;
    std::string domain = "chunk";
    std::string out_file = "mesh.mesh";
    std::string vtu_file;
    std::string model_name = Geo::kDefaultRadialModel;
    std::string crust1_dir;
    std::string topo_file;

    double max_freq = 0.02;
    double ppw = 5.0;
    int order = 4;
    int geometry_order = 2;

    double width_along = 20.0, width_across = 20.0;
    double centre_lat = 0.0, centre_lon = 0.0, azimuth = 0.0;
    double depth_km = 500.0;      // chunk; 25 km per degree of the 20-degree default
    double cube_km = 0.0;         // ball; zero picks half the inner core

    int n_along = 0, n_across = 0;  // zero lets the planner choose
    double doubling_margin = 1.0;
    std::vector<double> doubling_radii_km;  // radius from the centre, both domains
    std::vector<double> geo_box;            // lat_min lat_max lon_min lon_max
    double box_margin = 0.0;

    bool moho_from_crust = false;

    double taper_km = 220.0;
    double topo_nodes = 5.0;

    bool ellipticity_on = true;
    bool plan_only = false;

    // The single-dash spellings are the ones the tests, the examples and the
    // manual use; the double-dash ones are the shared convention.
    ToolArgs args("sphere_mesh", argc, argv);
    args.Usage(kUsage);
    // How to run the mesher. A config may be given with these.
    args.Add({"--config", "-config"}, config_file);
    args.Add({"-vtu", "--vtu"}, vtu_file);
    args.Flag({"-planonly", "--plan-only"}, plan_only, true);
    args.Flag({"-no-planonly", "--no-plan-only"}, plan_only, false);
    // What the mesh is. A config states all of these itself.
    args.Add({"-x", "--domain"}, domain);
    args.Add({"-o", "--output"}, out_file);
    args.Add({"-m", "--model"}, model_name);
    args.Add({"-crust1", "--crust1-dir"}, crust1_dir);
    args.Add({"-topo", "--topography"}, topo_file);
    args.Add({"-f", "--max-frequency"}, max_freq);
    args.Add({"-ppw", "--points-per-wavelength"}, ppw);
    args.Add({"-O", "--order"}, order);
    args.Add({"-gorder", "--geometry-order"}, geometry_order);
    args.Add({"-walong", "--width-along"}, width_along);
    args.Add({"-wacross", "--width-across"}, width_across);
    args.Add({"-lat", "--latitude"}, centre_lat);
    args.Add({"-lon", "--longitude"}, centre_lon);
    args.Add({"-az", "--azimuth"}, azimuth);
    args.Add({"-d", "--depth"}, depth_km);
    args.Add({"-c", "--cube-radius"}, cube_km);
    args.Add({"-box", "--geo-box"}, geo_box);
    args.Add({"-boxm", "--box-margin"}, box_margin);
    args.Add({"-nalong", "--n-along"}, n_along);
    args.Add({"-nacross", "--n-across"}, n_across);
    args.Add({"-dbmargin", "--doubling-margin"}, doubling_margin);
    args.Add({"-db", "--doubling-radii"}, doubling_radii_km);
    args.Flag({"-moho", "--moho-from-crust"}, moho_from_crust, true);
    args.Flag({"-no-moho", "--no-moho-from-crust"}, moho_from_crust, false);
    args.Add({"-taper", "--taper-depth"}, taper_km);
    args.Add({"-toponodes", "--topography-nodes"}, topo_nodes);
    args.Flag({"-e", "--ellipticity"}, ellipticity_on, true);
    args.Flag({"-no-e", "--no-ellipticity"}, ellipticity_on, false);
    if (!args.Parse()) { return args.ExitCode(); }

    // Every option that says what the mesh is, by its first name.
    static const char* const kDescribesAMesh[] = {
        "-x", "-o", "-m", "-crust1", "-topo", "-f", "-ppw", "-O", "-gorder",
        "-walong", "-wacross", "-lat", "-lon", "-az", "-d", "-c", "-box",
        "-boxm", "-nalong", "-nacross", "-dbmargin", "-db", "-moho", "-no-moho",
        "-taper", "-toponodes", "-e", "-no-e"};

    if (!config_file.empty()) {
        // The config states what to build. The command line may still say how
        // to run the mesher -- write a VTU as well, stop after the plan -- but
        // not what the mesh is, because then two files would have to agree and
        // the point of reading one is that they cannot disagree.
        for (const char* name : kDescribesAMesh) {
            if (args.Given(name)) {
                return args.Fail(std::string(name) + " describes a mesh, and " +
                                 config_file + " already does. Put it in "
                                 "mesh.cubed_sphere, or drop --config and give "
                                 "the whole geometry on the command line");
            }
        }

        std::unique_ptr<YamlConfig> config;
        try {
            // A mesh is built from `simulation` and `mesh`. Requiring the
            // rest would mean a file that describes a mesh had to carry a
            // material and a source list to be read at all, and the workflow
            // is mesh, then partition, then solve -- three steps in which the
            // mesh's path is not the same one twice.
            config.reset(new YamlConfig(config_file, YamlConfig::Scope::Mesh));
        } catch (const std::exception& e) {
            std::cerr << "sphere_mesh: cannot read " << config_file << ": "
                      << e.what() << "\n";
            return 1;
        }
        if (!config->IsValid()) {
            std::cerr << "sphere_mesh: " << config->GetValidationError() << "\n";
            return 1;
        }
        if (config->GetMeshType() != "cubed_sphere") {
            std::cerr << "sphere_mesh: " << config_file << " has mesh.type = "
                      << config->GetMeshType()
                      << "; this tool builds mesh.type = cubed_sphere\n";
            return 1;
        }

        const CubedSphereConfig cs = config->GetCubedSphereConfig();

        // Geometry, from the section that holds only geometry.
        domain = cs.domain;
        topo_file = cs.topography;
        moho_from_crust = (cs.moho == "crust1");
        geometry_order = cs.geometry_order;
        width_along = cs.width_along_deg;
        width_across = cs.width_across_deg;
        centre_lat = cs.center_lat_deg;
        centre_lon = cs.center_lon_deg;
        azimuth = cs.azimuth_deg;
        depth_km = cs.depth / 1000.0;
        cube_km = cs.cube_radius / 1000.0;
        box_margin = cs.box_margin_deg;
        n_along = cs.n_along;
        n_across = cs.n_across;
        doubling_margin = cs.doubling_margin;
        taper_km = cs.taper_depth / 1000.0;
        topo_nodes = cs.topography_nodes;
        geo_box.assign(cs.box_deg.begin(), cs.box_deg.end());
        doubling_radii_km.clear();
        for (const double r : cs.doubling_radii) {
            doubling_radii_km.push_back(r / 1000.0);
        }

        // And the five that are not geometry, from where the run reads them.
        out_file = config->GetMeshFile();
        model_name = config->GetMeshModel();
        crust1_dir = config->GetCrust1Config().directory;
        ellipticity_on = config->GetMeshEllipticity();
        order = config->GetOrder();
        max_freq = config->GetMaxFreq();
        ppw = config->GetPPW();
    }

    if (!geo_box.empty()) {
        // -box already gives the centre and the widths.
        for (const char* name : {"-lat", "-lon", "-walong", "-wacross"}) {
            if (args.Given(name)) {
                return args.Fail(std::string("-box gives the centre and the "
                                             "widths, and ") + name +
                                 " gives one of them too; give one or the other");
            }
        }
        if (geo_box.size() != 4) {
            return args.Fail("-box takes four numbers: lat_min lat_max lon_min "
                             "lon_max");
        }
        if (geo_box[0] >= geo_box[1] || geo_box[2] >= geo_box[3]) {
            std::ostringstream oss;
            oss << "-box wants lat_min lat_max lon_min lon_max, ascending in "
                   "each pair; got " << geo_box[0] << " " << geo_box[1] << " "
                << geo_box[2] << " " << geo_box[3];
            return args.Fail(oss.str());
        }
        Geo::GeoBox box;
        box.lat_min_deg = geo_box[0];
        box.lat_max_deg = geo_box[1];
        box.lon_min_deg = geo_box[2];
        box.lon_max_deg = geo_box[3];
        const Geo::ChunkCover cover =
            Geo::CoverGeoBox(box, box_margin, azimuth);
        centre_lat = cover.center_lat_deg;
        centre_lon = cover.center_lon_deg;
        width_along = cover.angular_width_xi_deg;
        width_across = cover.angular_width_eta_deg;
        std::printf("Covering box %.2f..%.2f N, %.2f..%.2f E\n"
                    "  centre %.3f N %.3f E, widths %.3f x %.3f deg, "
                    "overhang %.1f%%\n",
                    box.lat_min_deg, box.lat_max_deg, box.lon_min_deg,
                    box.lon_max_deg, centre_lat, centre_lon, width_along,
                    width_across, cover.overhang * 100.0);
        if (cover.shortfall > 1.0e-3) {
            std::fprintf(stderr,
                         "\n%.1f%% of that box is outside the chunk. One face "
                         "of a cubed sphere reaches 90 degrees and no more, so "
                         "a box wider than that\n  cannot be covered -- the "
                         "overhang above reads 0.0%% precisely because the "
                         "chunk ends up entirely inside the box.\n"
                         "  Split the region, or use -x ball.\n",
                         cover.shortfall * 100.0);
            return 1;
        }
    }

    if (n_along < 0 || n_across < 0) {
        return args.Fail("-nalong and -nacross take a positive count, or "
                         "nothing at all to let the solve choose; a negative "
                         "one was being read as 'choose'");
    }

    const bool ball = domain == "ball";
    if (!ball && domain != "chunk") {
        return args.Fail("-x takes chunk or ball, not '" + domain + "'");
    }

    // An option the domain cannot use is reported, not dropped silently.
    auto ignored = [&](const char* what,
                       std::initializer_list<const char*> names) {
        for (const char* name : names) {
            if (args.Given(name)) {
                std::printf("note: %s does not apply to -x %s and is ignored\n",
                            what, domain.c_str());
                return;
            }
        }
    };
    if (ball) {
        ignored("-walong/-wacross", {"-walong", "-wacross"});
        ignored("-lat/-lon/-az", {"-lat", "-lon", "-az"});
        ignored("-box", {"-box"});
        ignored("-d", {"-d"});
    } else {
        ignored("-c", {"-c"});
    }

    // Check every number before anything is planned or written.
    {
        std::string why;
        if (order < 1) { why = "-O takes an order of at least 1"; }
        else if (geometry_order < 1) {
            why = "-gorder takes a geometry order of at least 1";
        } else if (!(max_freq > 0.0)) { why = "-f takes a positive frequency"; }
        else if (!(ppw > 0.0)) { why = "-ppw takes a positive number"; }
        else if (!ball && !(width_along > 0.0 && width_along < 180.0 &&
                            width_across > 0.0 && width_across < 180.0)) {
            std::ostringstream oss;
            oss << "-walong and -wacross take a width in (0, 180) degrees; got "
                << width_along << " x " << width_across;
            why = oss.str();
        } else if (!ball && !(depth_km > 0.0)) { why = "-d takes a positive depth"; }
        else if (!(doubling_margin > 0.0)) {
            why = "-dbmargin takes a positive fraction";
        } else if (!(taper_km > 0.0)) { why = "-taper takes a positive depth"; }
        else if (!(topo_nodes > 0.0)) {
            why = "-toponodes takes a positive number of nodes";
        } else if (box_margin < 0.0) { why = "-boxm takes a margin of zero or more"; }
        else if (moho_from_crust && crust1_dir.empty()) {
            // Named, not taken by default: the crust that carries the Moho also
            // sizes every element, so it is a choice the command has to state.
            why = "-moho (mesh.cubed_sphere.moho: crust1) puts the Moho on "
                  "CRUST1.0's surface, and no CRUST1.0 was given: add -crust1 "
                  "crust1, or -crust1 <directory> (in a config, material.crust1: "
                  "{enabled: true, directory: crust1})";
        }
        else if (std::filesystem::is_directory(out_file)) {
            why = "-o names a directory, " + out_file +
                  "; give the mesh file's own name";
        }
        if (!why.empty()) { return args.Fail(why); }
    }

    try {
        // A built-in name, or a file. Anything unrecognised is tried as a
        // file, so a mistyped name arrives as a missing file and the message
        // says both.
        std::unique_ptr<Geo::RadialModel1D> model =
            Geo::MakeRadialModelOrFile(model_name);
        // A grid that cannot be opened is worth saying before anything else is
        // computed, not after the plan has been written and the mesh built.
        if (!topo_file.empty()) {
            std::ifstream probe(topo_file, std::ios::binary);
            if (!probe) {
                std::cerr << "cannot open the topography grid " << topo_file
                          << "\n";
                return 1;
            }
        }
        if (cube_km < 0.0) {
            std::cerr << "-c takes a positive radius, or zero to pick half the "
                         "inner core boundary; got " << cube_km << " km\n";
            return 1;
        }

        const double r_top = model->SurfaceRadius();
        const double r_bottom =
            ball ? (cube_km > 0.0 ? cube_km * 1000.0 : SuggestCubeRadius(*model))
                 : r_top - depth_km * 1000.0;
        if (ball) { width_along = width_across = 90.0; }

        // A wave arriving at the far edge of a chunk turns at roughly 25 km
        // per degree of separation, so a domain much shallower than that has
        // no structure where the arrival it was built for actually goes. This
        // is a rule of thumb rather than a ray trace, so it warns and does not
        // refuse -- but it warns, because nothing else in the tool relates the
        // two numbers and a user reading the defaults would not either.
        if (!ball) {
            const double span = std::max(width_along, width_across);
            const double wanted_km = 25.0 * span;
            if (depth_km < wanted_km) {
                std::printf("note: %.0f km deep under %.1f degrees of width. A "
                            "direct arrival at that separation turns near "
                            "%.0f km, so the deepest paths leave the domain\n",
                            depth_km, span, wanted_km);
            }
        }

        std::unique_ptr<Geo::EllipticityModel> spheroid;
        if (ellipticity_on) {
            spheroid.reset(new Geo::EllipticityModel(*model));
        }

        ResolutionTarget target;
        target.max_freq = max_freq;
        target.ppw = ppw;
        target.order = order;

        // The crust is read before the layering when CRUST1.0 is in play,
        // because the band boundary has to be laid at the mean of the surface
        // that will be fitted to it and not at the 1D model's. PREM puts the
        // Moho 24.40 km down; CRUST1.0's area-weighted mean is 21.42, and a
        // fit looks for the shell at its own nominal radius -- three kilometres
        // out is no shell at all.
        // `crust1` is a name, found where scripts/fetch_crust1.sh puts it.
        std::string crust_path = crust1_dir;
        if (crust_path == "crust1") { crust_path = Geo::BundledCrust1(); }

        std::shared_ptr<const Geo::Crust1Model> crust;
        std::unique_ptr<Geo::Crust1MohoSurface> moho_nominal;
        if (!crust_path.empty()) {
            crust = std::make_shared<const Geo::Crust1Model>(crust_path);
            if (moho_from_crust) {
                moho_nominal.reset(
                    new Geo::Crust1MohoSurface(crust, r_top, 0.0));
            } else {
                // Sizing by the crust and moving the Moho are separate choices.
                std::printf("crust sizes the elements; the Moho stays at the "
                            "1D model's %.2f km depth (-moho puts it on the "
                            "crust's own surface)\n",
                            (r_top - model->MohoRadius()) / 1000.0);
            }
        }

        RadialLayering layering =
            RadialLayering::FromModel(*model, r_bottom, r_top, target);
        if (moho_nominal) {
            layering = MoveInterface(layering, *model,
                                     model->MohoRadius(),
                                     moho_nominal->NominalRadius());
        }

        // ---- doubling: one solve, one meaning for -db --------------------
        std::vector<double> radii;
        for (const double r_km : doubling_radii_km) {
            radii.push_back(r_km * 1000.0);
        }

        DoublingPlanOptions plan_options;
        plan_options.angular_width_xi = width_along * Geo::kDegToRad;
        plan_options.angular_width_eta = width_across * Geo::kDegToRad;
        plan_options.faces = ball ? 6 : 1;
        plan_options.velocity_margin = doubling_margin;

        // What the mesher will actually build for a candidate, so the search
        // minimises that rather than its own per-step price. It is the same
        // walk this file does below to report the count -- one derivation, so
        // the plan cannot describe a mesh the builder would not produce.
        //
        // The two numbers are structurally different, not merely off by a
        // factor: `WithCubicElements` re-cuts the layering against the
        // candidate's own counts and radii, so the number of radial shells
        // depends on the plan being judged, and `PlanBoxLayers` grows a
        // chunk's transition over a run of shells and replaces the run with
        // one layer. On examples/regional's Japan chunk the plan with a
        // doubling builds 18480 elements and the plan without builds 22572, at
        // the same 1.3824 s time step.
        {
            const RadialLayering base = layering;
            const double w_xi = width_along * Geo::kDegToRad;
            const double w_eta = width_across * Geo::kDegToRad;
            const bool is_ball = ball;
            const int geom = geometry_order;
            plan_options.built_elements =
                [base, w_xi, w_eta, is_ball, geom](
                    int surf_xi, int surf_eta,
                    const std::vector<double>& want) -> long long {
                    // Dropped here too: a plan whose windows merge is not the
                    // plan that gets built, so pricing it as if it were would
                    // credit it with a doubling it loses.
                    std::vector<double> use = DropMergingDoublings(
                        want, w_xi, w_eta, surf_xi, surf_eta, nullptr);
                    std::sort(use.begin(), use.end());
                    const RadialLayering cut = base.WithCubicElements(
                        w_xi, w_eta, surf_xi, surf_eta, use);
                    if (is_ball) {
                        GlobalMeshOptions g;
                        g.n_lateral = surf_xi;
                        g.geometry_order = geom;
                        g.doubling_radii = use;
                        return GlobalMeshElementCount(g, cut);
                    }
                    ChunkMeshOptions c;
                    c.angular_width_xi_deg = w_xi * Geo::kRadToDeg;
                    c.angular_width_eta_deg = w_eta * Geo::kRadToDeg;
                    c.n_xi = surf_xi;
                    c.n_eta = surf_eta;
                    c.geometry_order = geom;
                    c.doubling_radii = use;
                    const BoxLayerPlan box = PlanBoxLayers(c, cut);
                    const int shift = static_cast<int>(use.size());
                    return ReferenceBlockElementCount(surf_xi >> shift,
                                                  surf_eta >> shift,
                                                  box.layers);
                };
        }

        std::unique_ptr<ShellVelocitySource> source;
        if (crust) {
            Crust1VelocitySource* crust_source =
                new Crust1VelocitySource(crust, *model);
            if (!ball) {
                // The chunk's own footprint, with room for the fit to move a
                // node past the edge the plan was made at.
                ChunkMeshOptions where;
                where.angular_width_xi_deg = width_along;
                where.angular_width_eta_deg = width_across;
                where.center_lat_deg = centre_lat;
                where.center_lon_deg = centre_lon;
                where.azimuth_deg = azimuth;
                const SurfaceBox foot = ChunkFootprint(where, 2.0);
                crust_source->RestrictTo(foot.lat_min, foot.lat_max,
                                         foot.lon_min, foot.lon_max);
                std::printf("crust read over %.1f..%.1f N, %.1f..%.1f E\n",
                            foot.lat_min, foot.lat_max, foot.lon_min,
                            foot.lon_max);
            }
            source.reset(crust_source);
        } else {
            source.reset(new RadialVelocitySource(*model));
        }

        // One count given: the other follows from the width ratio (square
        // elements).
        if (n_along > 0 && n_across <= 0) {
            n_across = std::max(1, static_cast<int>(std::lround(
                                    n_along * width_across / width_along)));
        } else if (n_across > 0 && n_along <= 0) {
            n_along = std::max(1, static_cast<int>(std::lround(
                                   n_across * width_along / width_across)));
        }

        // Automatic counts are checked against the layering the mesh will be
        // built on, element by element as the run measures them, and planned
        // again with less velocity headroom until they meet the target.
        const bool auto_counts = radii.empty() && n_along <= 0 && n_across <= 0;
        const RadialLayering base_layering = layering;
        DoublingPlan plan;
        for (int attempt = 0;; attempt++) {
        if (radii.empty()) {
            if (n_along > 0) { plan_options.force_lateral_xi = n_along; }
            if (n_across > 0) { plan_options.force_lateral_eta = n_across; }
            plan = PlanDoubling(*source, layering, target, plan_options);
            n_along = plan.surface_lateral_xi;
            n_across = plan.surface_lateral_eta;
            radii = plan.radii;
            // The plan's own time step is kept and reported.
        } else if (n_along <= 0 || n_across <= 0) {
            std::cerr << "-db needs -nalong: an explicit doubling list does not say "
                         "how many lateral elements to start from\n";
            return 1;
        }

        // Two doublings whose windows would merge cannot both be built; drop
        // the outer of such a pair before anything is sized against them.
        {
            std::vector<double> dropped;
            radii = DropMergingDoublings(radii, width_along * Geo::kDegToRad,
                                         width_across * Geo::kDegToRad,
                                         n_along, n_across, &dropped);
            for (double r : dropped) {
                std::printf("note: dropping the doubling at %.1f km; its "
                            "transition would share elements with the one "
                            "below it\n", r / 1000.0);
            }
            // And take them out of the plan, so the table describes the mesh
            // rather than the search that preceded it.
            if (!dropped.empty()) {
                plan.radii = radii;
                std::vector<PlannedDoubling> keep;
                for (const PlannedDoubling& d : plan.doublings) {
                    bool gone = false;
                    for (double r : dropped) {
                        if (std::fabs(d.radius - r) < 1.0) { gone = true; }
                    }
                    if (!gone) { keep.push_back(d); }
                }
                plan.doublings = keep;
            }
        }

        layering = base_layering.WithCubicElements(
            width_along * Geo::kDegToRad, width_across * Geo::kDegToRad,
            n_along, n_across, radii);
        if (!auto_counts) { break; }
        double worst = LayeringWorstPpw(
            layering, *source, radii, width_along * Geo::kDegToRad,
            width_across * Geo::kDegToRad, n_along, n_across, order, max_freq);
        // A chunk costs seconds to build, so its count is checked on the mesh
        // itself, cell shapes and doubling blocks included. A ball is checked
        // on its layering only; the mesh it builds is measured below.
        if (!ball && worst >= ppw * (1.0 - 1e-9)) {
            ChunkMeshOptions trial;
            trial.angular_width_xi_deg = width_along;
            trial.angular_width_eta_deg = width_across;
            trial.center_lat_deg = centre_lat;
            trial.center_lon_deg = centre_lon;
            trial.azimuth_deg = azimuth;
            trial.n_xi = n_along;
            trial.n_eta = n_across;
            trial.geometry_order = geometry_order;
            trial.doubling_radii = radii;
            Mesh built_trial = BuildChunkMesh(trial, layering, spheroid.get());
            worst = std::min(worst, MeasureResolution(built_trial, *source, order,
                                                      max_freq, ppw).worst_ppw);
        }
        if (worst >= ppw * (1.0 - 1e-9) || attempt == 4) { break; }
        // Plan again for a model this much slower, so the planner looks for
        // the cheapest mesh that meets it: raising the counts with the
        // doublings kept moves in steps of the doubling granularity, and on
        // the regional example cost a third more elements where a plan with
        // one doubling fewer cost a quarter.
        std::printf("note: %.4g points per wavelength on the mesh as the run "
                    "measures it, under %.3g; planning again with %.4g of the "
                    "velocity\n", worst, ppw,
                    plan_options.velocity_margin * worst / ppw);
        plan_options.velocity_margin *= worst / ppw;
        radii.clear();
        n_along = n_across = 0;
        }

        // Cubic sizing before the plan is written, so the plan describes the
        // layering the mesh is built on. It was the other way round, and the
        // plan file then reported a *negative* saving.
        ChunkMeshOptions chunk;
        chunk.angular_width_xi_deg = width_along;
        chunk.angular_width_eta_deg = width_across;
        chunk.center_lat_deg = centre_lat;
        chunk.center_lon_deg = centre_lon;
        chunk.azimuth_deg = azimuth;
        chunk.n_xi = n_along;
        chunk.n_eta = n_across;
        chunk.geometry_order = geometry_order;
        chunk.doubling_radii = radii;

        GlobalMeshOptions global;
        global.n_lateral = n_along;
        global.geometry_order = geometry_order;
        global.doubling_radii = radii;

        const int before_cubic = base_layering.TotalElements();
        // Count what the builder will actually produce: PlanBoxLayers grows
        // a chunk's transition over a run of doublings and replaces the run
        // with one layer. A ball marks one shell per doubling, so the walk is
        // exact there.
        chunk.doubling_radii = radii;
        global.doubling_radii = radii;
        // On the explicit path nothing was solved, so the plan carries only
        // what the caller said. Say which radii those were rather than leaving
        // the table blank.
        if (plan.source_name.empty()) {
            plan.surface_lateral_xi = n_along;
            plan.surface_lateral_eta = n_across;
            std::printf("\nDoubling radii given: ");
            for (std::size_t i = 0; i < radii.size(); i++) {
                std::printf("%s%.1f km", i ? ", " : "", radii[i] / 1000.0);
            }
            std::printf("\n");
        }
        if (ball) {
            plan.elements = GlobalMeshElementCount(global, layering);
            plan.elements_uniform = 6LL * n_along * n_across *
                                    layering.TotalElements();
        } else {
            const BoxLayerPlan box = PlanBoxLayers(chunk, layering);
            const int shift = static_cast<int>(radii.size());
            plan.elements = ReferenceBlockElementCount(n_along >> shift,
                                                   n_across >> shift,
                                                   box.layers);
            plan.elements_uniform = static_cast<long long>(n_along) * n_across *
                                    layering.TotalElements();
        }

        // What the mesh was built from, as opposed to what it was built to
        // resolve. The run that reads this mesh has to repeat two of these in
        // its own config and cannot recover either from the mesh file, so they
        // travel with it and are checked rather than trusted.
        MeshProvenance built;
        built.recorded = true;
        built.model = model_name;
        built.ellipticity = ellipticity_on;
        built.order = order;
        built.geometry_order = geometry_order;
        built.domain = domain;
        built.topography = topo_file;
        built.crust1 = crust_path;

        // Which of the model's layers each attribute is. The layering is in
        // front of us here and nowhere downstream, so writing it is the whole
        // of the answer; deriving it later from an element's centre radius is
        // a guess that changes with the element. By name, so that a material
        // naming another model is refused rather than silently read against
        // the wrong table.
        {
            const std::vector<RadialBand>& bands = layering.Bands();
            int highest = 0;
            for (const RadialBand& b : bands) {
                highest = std::max(highest, b.attribute);
            }
            built.layer_of_attribute.assign(highest, std::string());
            for (const RadialBand& b : bands) {
                const double mid = 0.5 * (b.r_bottom + b.r_top);
                built.layer_of_attribute[b.attribute - 1] =
                    model->Layers()[model->LayerIndex(mid)].name;
            }
        }

        const std::string plan_path = PlanPathForMesh(out_file);
        WriteDoublingPlan(plan_path, plan, target, plan_options, built);
        std::printf("\n%s", FormatDoublingPlan(plan).c_str());
        std::printf("  radial elements       %d -> %d (sized for cubic elements)\n",
                    before_cubic, layering.TotalElements());
        // An element count is not a quantity anyone can act on. What decides
        // whether a plan can be built here is bytes, and that is the one limit
        // this tool cannot infer. Nothing here caps the plan, so it follows
        // the model wherever that goes and the size is the user's to judge.
        //
        // Peak memory: 18 MB fixed plus, per element, about 2.5 kB of
        // topology and 3 g^3 sizeof(real_t) of node coordinates at geometry
        // order g.
        const long long g = geometry_order;
        const long long bytes_per_element =
            2560 + 3LL * g * g * g * static_cast<long long>(sizeof(real_t));
        const double gib =
            (18.0e6 + static_cast<double>(bytes_per_element) * plan.elements) /
            (1024.0 * 1024.0 * 1024.0);
        std::printf("  memory to build       %.2f GB at geometry order %d "
                    "(%lld B/element; this tool cannot check it)\n",
                    gib, geometry_order, bytes_per_element);
        std::printf("wrote %s\n", plan_path.c_str());
        if (plan_only) {
            // The regions a material file has to name; known before any
            // mesh is built.
            PrintMaterialRegions(layering);
            return 0;
        }


        // ---- assemble ----------------------------------------------------

        Mesh mesh = ball ? BuildGlobalMesh(global, layering, spheroid.get())
                         : BuildChunkMesh(chunk, layering, spheroid.get());

        // What the free surface was built to be. Replaced below when it is
        // fitted to relief.
        std::unique_ptr<RadialSurface> surface_target(
            new SphericalSurface(r_top));

        // The free surface, checked against the mesh rather than assumed. Its
        // number is MFEM's on a chunk -- inherited from the reference box
        // through the map -- and this tool's on a ball, and it is not
        // recorded: the mesh carries the name itself and keeps it through
        // partitioning, and a run resolves it against the parent mesh, which
        // has the names even when a ParSubMesh does not.
        {
            if (!mesh.bdr_attribute_sets.AttributeSetExists("free_surface")) {
                std::fprintf(stderr, "the mesh names no 'free_surface' "
                             "boundary\n");
                return 1;
            }
        }

        // The mesh as built, kept for every fit below: which nodes are on a
        // shell and how much relief each takes refer to the designed mesh, not
        // to the one an earlier fit left. See SurfaceFitOptions::reference_nodes.
        const Vector as_built(*mesh.GetNodes());

        // ---- topography ---------------------------------------------------
        if (!topo_file.empty()) {
            double mean_width = 0.0, node_spacing = 0.0;
            const double sigma_m =
                TopographyFilterWidth(mesh, topo_nodes, r_top, spheroid.get(),
                                      &mean_width, &node_spacing);
            const double sigma_deg =
                sigma_m / Geo::kEarthRadius * Geo::kRadToDeg;

            const SurfaceBox box = FreeSurfaceBox(mesh, spheroid.get());
            const double margin = 6.0 * sigma_deg + 0.5;

            // Longitude as the box has it, past 180 when the chunk crosses
            // the date line: the reader serves that from the far side of the
            // file. Clamped to +-179.9 here, it read only the western half,
            // and every node east of 180 took the western edge's value.
            GmtGridRequest q;
            q.lat_min = std::max(-89.9, box.lat_min - margin);
            q.lat_max = std::min(89.9, box.lat_max + margin);
            q.lon_min = box.lon_min - margin;
            q.lon_max = box.lon_max + margin;
            q.reduction = GridReduction::kGaussian;
            q.sigma_deg = sigma_deg;
            q.cell_deg = 0.5 * sigma_deg;
            q.nominal_radius = r_top;

            GmtGridReport grid_report;
            GriddedSurface relief = ReadGmtGrid(topo_file, q, grid_report);
            // Kept for the report below: what the surface was built to is
            // what the surface has to be measured against, and a sphere is
            // only the right answer when nothing was fitted.
            surface_target.reset(new GriddedSurface(relief));
            std::printf("\n%s", FormatGmtGridReport(grid_report).c_str());
            std::printf("  element width   %.2f km at geometry order %d\n"
                        "  node spacing    %.2f km  (the largest gap, since "
                        "GLL nodes cluster at the ends)\n"
                        "  filter sigma    %.2f km  (%.1f nodes per relief "
                        "wavelength, %.0f%% residual)\n",
                        mean_width / 1000.0, geometry_order,
                        node_spacing / 1000.0, sigma_m / 1000.0,
                        topo_nodes, 100.0 * kFilterResidual);

            SurfaceFitOptions fit;
            fit.ellipticity = spheroid.get();
            fit.taper_depth = taper_km * 1000.0;
            fit.reference_nodes = &as_built;
            const SurfaceFitReport f = FitMeshToSurface(mesh, relief, fit);
            std::printf("\nSurface\n");
            std::printf("  fitted nodes    %d\n", f.fitted_nodes);
            std::printf("  fit error max   %.3f -> %.3f m  (spherical -> "
                        "tapered)\n",
                        f.fit_error_max_before, f.fit_error_max_after);
            std::printf("  inverted after  %d\n", f.inverted_after);
        }

        // ---- the Moho, where CRUST1.0 puts it ------------------------------
        // Guarded on the surface rather than on the crust: a crustal model
        // sizes the elements whether or not the interface moves onto it, and
        // this whole block is about moving the interface. Guarding on `crust`
        // is what segfaulted the moment the two were separated.
        if (moho_nominal) {
            // There is no floor under the crustal thickness, and that is a
            // decision rather than an omission. Clamping it is the obvious way
            // to buy back the time step -- a 10 km floor touches 1.9 per cent
            // of the sphere and takes dt from 0.30 of PREM's to 0.41, and a 12
            // km floor reaches 0.49 but rewrites 32.5 per cent of it -- and the
            // answer is that the mesh should carry the crust the data has.
            // Anyone adding a floor here is changing what is being simulated to
            // make it cheaper, which is a choice for whoever is running it and
            // not for the mesher.
            //
            // Room for the fit: the crust as CRUST1.0 has it, divided among the
            // radial elements above the Moho. That is the thickness the
            // interface has to tilt inside, and where it runs out -- 7.4 km of
            // crust over two elements is 3.7 km each -- is what sets the width.
            int crust_elements = 0;
            for (const RadialBand& band : layering.Bands()) {
                if (band.r_bottom >= moho_nominal->NominalRadius() - 1.0) {
                    crust_elements += band.n_elements;
                }
            }
            crust_elements = std::max(1, crust_elements);

            // One surface per width, kept. Building costs 24 ms and the search
            // asks for tens of thousands of points at each width it tries, so a
            // surface per query is out -- and so is a cache of one, because the
            // step that measures what was removed asks for the chosen width and
            // for zero alternately, which makes a single slot thrash and turned
            // a whole Earth from seconds into more than ten minutes. The search
            // visits about sixteen widths, so the map stays small.
            std::map<double, std::unique_ptr<Geo::Crust1MohoSurface>> built;
            const auto sample = [&](double lat, double lon, double sigma) {
                std::unique_ptr<Geo::Crust1MohoSurface>& surface = built[sigma];
                if (!surface) {
                    surface.reset(new Geo::Crust1MohoSurface(crust, r_top, sigma));
                }
                return surface->RadiusAtGeographic(lat, lon) - r_top;
            };
            const auto room = [&](double lat, double lon) {
                return (crust->SolidSurfaceElevation(lat, lon) -
                        crust->MohoElevation(lat, lon)) / crust_elements;
            };

            const double r_moho = moho_nominal->NominalRadius();
            InterfaceSmoothingOptions search;
            search.radius = r_moho;
            if (!ball) {
                const SurfaceBox box = FreeSurfaceBox(mesh, spheroid.get());
                const double margin = 2.0;
                search.lat_min_deg = box.lat_min - margin;
                search.lat_max_deg = box.lat_max + margin;
                search.lon_min_deg = box.lon_min - margin;
                search.lon_max_deg = box.lon_max + margin;
            }

            // The binding lateral extent at the Moho: the larger of the two
            // axes, since that is the distance the interface has to cross
            // inside one element. No doubling sits this shallow, so the counts
            // here are the surface ones.
            const double moho_width = std::max(
                r_moho * width_along * Geo::kDegToRad / n_along,
                r_moho * width_across * Geo::kDegToRad / n_across);
            // The same product the free surface measures, from the planned
            // width rather than a built mesh because there is no mesh yet.
            search.node_spacing =
                WidestNodeGap(geometry_order) * moho_width;
            search.points_per_wavelength = topo_nodes;
            const InterfaceSmoothingReport w = SolveInterfaceSmoothing(
                sample, room, moho_width, search);

            std::printf("\nMoho (CRUST1.0)\n");
            std::printf("  band boundary   %.3f km  (PREM %.3f, moved to the "
                        "area-weighted mean)\n",
                        moho_nominal->NominalRadius() / 1e3,
                        model->MohoRadius() / 1e3);
            std::printf("  element width   %.2f km, %d element(s) of crust "
                        "above it\n", moho_width / 1e3, crust_elements);
            std::printf("  node spacing    %.2f km  (the largest gap, as at "
                        "the surface)\n", search.node_spacing / 1e3);
            std::printf("  filter sigma    %.2f km  (%.1f nodes per "
                        "wavelength, against %.1f for the surface; %s)\n",
                        w.sigma / 1e3, w.nodes_per_wavelength, topo_nodes,
                        w.room_decided ? "raised to fit the crust"
                                       : "the geometry decided, as at the "
                                         "surface");
            std::printf("  removed         %.3f km rms, %.3f km worst at "
                        "%.1f N %.1f E\n", w.removed_rms / 1e3,
                        w.removed_max / 1e3, w.removed_max_lat_deg,
                        w.removed_max_lon_deg);
            if (!w.honoured) {
                std::fprintf(stderr,
                             "\nrefusing: the Moho cannot be followed at this "
                             "element width. %.2f%% of the area still asks the "
                             "interface to move %.2f km\n  inside %.2f km of "
                             "room, worst at %.1f N %.1f E. Give the crust more "
                             "radial elements, or mesh it coarser.\n",
                             100.0 * w.unfollowable_fraction,
                             w.worst_relief / 1e3, w.worst_room / 1e3,
                             w.worst_lat_deg, w.worst_lon_deg);
                return 1;
            }
            std::printf("  worst relief    %.3f km in %.3f km of room at "
                        "%.1f N %.1f E\n", w.worst_relief / 1e3,
                        w.worst_room / 1e3, w.worst_lat_deg, w.worst_lon_deg);

            const Geo::Crust1MohoSurface moho(crust, r_top, w.sigma);
            SurfaceFitOptions fit;
            fit.ellipticity = spheroid.get();
            // Two-sided: the free surface has already been placed, and a
            // one-sided taper reaches full strength at the shell and stays
            // there, carrying the crust and the surface with it.
            fit.taper_above = r_top - moho_nominal->NominalRadius();
            fit.taper_depth = taper_km * 1000.0;
            fit.reference_nodes = &as_built;
            const SurfaceFitReport f = FitMeshToSurface(mesh, moho, fit);
            std::printf("  fit error max   %.3f -> %.3f m\n",
                        f.fit_error_max_before, f.fit_error_max_after);
            std::printf("  inverted after  %d\n", f.inverted_after);
        }

        // ---- layer bottoms that came from a grid ---------------------------
        // The same machinery as the Moho, run once per interface from the
        // outside in: an inner one fitted first would be moved again by the
        // taper of an outer one.
        {
            const Geo::LayeredModel* layered =
                dynamic_cast<const Geo::LayeredModel*>(model.get());
            const std::vector<Geo::GriddedBottom> gridded =
                layered ? layered->Gridded() : std::vector<Geo::GriddedBottom>();
            for (const Geo::GriddedBottom& bottom : gridded) {
                // Room: the thinner of the two elements meeting there, from the
                // layering. Constant, because these layers are.
                double room_m = 0.0;
                for (std::size_t b = 0; b + 1 < layering.Bands().size(); b++) {
                    const RadialBand& below = layering.Bands()[b];
                    const RadialBand& above = layering.Bands()[b + 1];
                    if (std::fabs(below.r_top - bottom.nominal_radius) > 1.0) {
                        continue;
                    }
                    room_m = std::min(below.Thickness() / below.n_elements,
                                      above.Thickness() / above.n_elements);
                }
                if (!(room_m > 0.0)) {
                    std::cerr << "the layering has no boundary at "
                              << bottom.nominal_radius / 1000.0
                              << " km for the grid on " << bottom.layer << "\n";
                    return 1;
                }

                const double r_i = bottom.nominal_radius;
                const double width_i = std::max(
                    r_i * width_along * Geo::kDegToRad / n_along,
                    r_i * width_across * Geo::kDegToRad / n_across);

                InterfaceSmoothingOptions search;
                search.radius = r_i;
                const SurfaceBox box = FreeSurfaceBox(mesh, spheroid.get());
                const double margin = 2.0;
                search.lat_min_deg = box.lat_min - margin;
                search.lat_max_deg = box.lat_max + margin;
                search.lon_min_deg = box.lon_min - margin;
                search.lon_max_deg = box.lon_max + margin;

                // One read per width, kept: a single slot thrashes, because the
                // pass that measures what was removed asks for the chosen width
                // and for zero alternately.
                std::map<double, std::unique_ptr<GriddedSurface>> read;
                const auto grid_at = [&](double sigma) -> GriddedSurface& {
                    std::unique_ptr<GriddedSurface>& g = read[sigma];
                    if (!g) {
                        GmtGridRequest q;
                        q.lat_min = search.lat_min_deg;
                        q.lat_max = search.lat_max_deg;
                        q.lon_min = search.lon_min_deg;
                        q.lon_max = search.lon_max_deg;
                        q.nominal_radius = r_i;
                        // One output lattice for every width, set by the mesh:
                        // the node spacing is the element divided by the order.
                        // Letting it follow sigma instead makes the read at
                        // zero a different field from the read at the chosen
                        // width, and then "what the smoothing removed" measures
                        // the change of lattice as well as the smoothing.
                        q.cell_deg = width_i / order / r_i * Geo::kRadToDeg;
                        q.reduction = sigma > 0.0 ? GridReduction::kGaussian
                                                  : GridReduction::kArea;
                        q.sigma_deg = sigma / r_i * Geo::kRadToDeg;
                        GmtGridReport ignored;
                        g.reset(new GriddedSurface(
                            ReadGmtGrid(bottom.path, q, ignored)));
                    }
                    return *g;
                };
                const auto sample = [&](double lat, double lon,
                                        double sigma) -> double {
                    // The search walks in the frame the data is drawn in.
                    return grid_at(sigma).RadiusAt(
                               Geo::Latitude::Geographic(lat), lon) - r_i;
                };
                const auto room = [&](double, double) { return room_m; };

                search.node_spacing =
                    WidestNodeGap(geometry_order) * width_i;
                search.points_per_wavelength = topo_nodes;
                const InterfaceSmoothingReport w =
                    SolveInterfaceSmoothing(sample, room, width_i, search);

                std::printf("\nInterface %s (%s)\n", bottom.layer.c_str(),
                            bottom.path.c_str());
                std::printf("  band boundary   %.3f km\n", r_i / 1e3);
                std::printf("  element width   %.2f km, room %.3f km\n",
                            width_i / 1e3, room_m / 1e3);
                std::printf("  node spacing    %.2f km\n",
                            search.node_spacing / 1e3);
                std::printf("  filter sigma    %.2f km  (%.1f nodes per "
                            "wavelength; %s)\n", w.sigma / 1e3,
                            w.nodes_per_wavelength,
                            w.room_decided ? "raised to fit the band"
                                           : "the geometry decided, as at "
                                             "the surface");
                std::printf("  removed         %.3f km rms, %.3f km worst at "
                            "%.1f N %.1f E\n", w.removed_rms / 1e3,
                            w.removed_max / 1e3, w.removed_max_lat_deg,
                            w.removed_max_lon_deg);
                if (!w.honoured) {
                    std::fprintf(stderr,
                                 "\nrefusing: %s cannot be followed at this "
                                 "element width. %.2f%% of the area asks it to "
                                 "move %.2f km\n  inside %.2f km of room, "
                                 "worst at %.1f N %.1f E.\n",
                                 bottom.layer.c_str(),
                                 100.0 * w.unfollowable_fraction,
                                 w.worst_relief / 1e3, w.worst_room / 1e3,
                                 w.worst_lat_deg, w.worst_lon_deg);
                    return 1;
                }

                SurfaceFitOptions fit;
                fit.ellipticity = spheroid.get();
                fit.taper_above = r_top - r_i;
                fit.taper_depth = taper_km * 1000.0;
                fit.reference_nodes = &as_built;
                const SurfaceFitReport f =
                    FitMeshToSurface(mesh, grid_at(w.sigma), fit);
                std::printf("  fitted nodes    %d\n", f.fitted_nodes);
                std::printf("  fit error max   %.3f -> %.3f m\n",
                            f.fit_error_max_before, f.fit_error_max_after);
                std::printf("  inverted after  %d\n", f.inverted_after);
            }
        }

        // ---- internal interfaces ------------------------------------------
        // Nothing is fitted here, and that is the answer rather than an
        // omission: every discontinuity of a 1D model is a level set of radius,
        // the layering cuts the radial axis at each one before handing out
        // elements, and ellipticity is an exact radial rescale. So the mesh
        // honours them by construction. What is worth doing is checking that it
        // did -- a lost band leaves no interface at all, which is how both of
        // the layering bugs that produced inverted elements first showed.
        {
            const std::vector<InterfaceReport> found =
                InspectInterfaces(mesh, spheroid.get());

            // What the layering asked for: a boundary between consecutive bands
            // of different material. Sub-bands cut for shape share an
            // attribute, so they do not appear.
            struct Expected { double radius; int below, above; const char* name; };
            std::vector<Expected> expected;
            const std::vector<RadialBand>& bands = layering.Bands();
            for (std::size_t b = 0; b + 1 < bands.size(); b++) {
                if (bands[b].attribute == bands[b + 1].attribute) { continue; }
                expected.push_back({bands[b].r_top, bands[b].attribute,
                                    bands[b + 1].attribute,
                                    bands[b + 1].name.c_str()});
            }

            PrintMaterialRegions(layering);

            std::printf("\nInternal interfaces\n");
            std::printf("  %-22s %10s %8s %10s %10s\n", "boundary below",
                        "asked [km]", "faces", "offset[m]", "spread[km]");
            int missing = 0;
            for (const Expected& e : expected) {
                const InterfaceReport* got = nullptr;
                for (const InterfaceReport& r : found) {
                    if (r.attribute_below == std::min(e.below, e.above) &&
                        r.attribute_above == std::max(e.below, e.above)) {
                        got = &r;
                        break;
                    }
                }
                if (got == nullptr) {
                    std::printf("  %-22s %10.2f %8s\n", e.name,
                                e.radius / 1e3, "MISSING");
                    missing++;
                    continue;
                }
                // Offset from what was asked reads the near side, since the
                // taper stretches an interface outward from its lower edge.
                const double offset =
                    std::min(std::fabs(got->min_radius - e.radius),
                             std::fabs(got->max_radius - e.radius));
                std::printf("  %-22s %10.2f %8d %10.3f %10.3f\n", e.name,
                            e.radius / 1e3, got->faces, offset,
                            got->Spread() / 1e3);
            }
            if (missing > 0) {
                std::cerr << "\nrefusing to write a mesh that has lost "
                          << missing << " material interface(s): the layering "
                             "asked for a boundary there and no element face "
                             "carries it\n";
                return 1;
            }
        }

        // ---- measure ------------------------------------------------------
        // Always at every quadrature point. The cheap pass reported zero
        // inverted elements on a mesh with 1674 of them, and on the 90 degree
        // chunk that produced 5056 it reported a positive minimum Jacobian and
        // wrote the file. It was an option because it costs: 7.4 seconds
        // against 2.9 on a 19264-element ball. That is a one-off at mesh
        // generation, weighed against shipping a folded mesh into a run that
        // lasts hours.
        const ChunkMeshQuality q = InspectChunkMesh(mesh, /*full=*/true);
        std::printf("\nMesh\n");
        std::printf("  elements            %d\n", mesh.GetNE());
        // Read back off the mesh rather than echoed from the request, so the
        // line describes the file that was written. It said `order` until the
        // two were separated, which was the solution order and never appeared
        // in the mesh at all.
        std::printf("  geometry order      %d\n",
                    mesh.GetNodes()
                        ? mesh.GetNodes()->FESpace()->GetMaxElementOrder()
                        : 1);
        std::printf("  radius range        %.3f .. %.3f km\n",
                    q.min_radius / 1e3, q.max_radius / 1e3);
        std::printf("  min |J|             %.6g\n", q.min_jacobian);
        std::printf("  inverted elements   %d", q.inverted_elements);
        if (q.inverted_points > 0) {
            std::printf("  (at %d quadrature points)", q.inverted_points);
        }
        std::printf("\n");
        std::printf("  max aspect ratio    %.3f\n", q.max_aspect_ratio);
        std::printf("  max skew from 90deg %.3f deg\n",
                    q.max_skew_deviation * Geo::kRadToDeg);
        std::printf("  radial x lateral    %.2f .. %.2f km  x  %.2f .. %.2f km\n",
                    q.min_radial_size / 1e3, q.max_radial_size / 1e3,
                    q.min_lateral_size / 1e3, q.max_lateral_size / 1e3);
        if (q.taller_than_wide > 0) {
            // RegSEM's test. An element taller than it is wide loses the
            // lateral resolution it paid for -- points per wavelength reads the
            // longest dimension -- without winning back a time step, which
            // reads the shortest.
            std::printf("  WARNING             %d of %d (%.1f%%) are taller "
                        "than wide, ratio %.2f; raise the radial count or lower "
                        "the lateral one\n",
                        q.taller_than_wide, q.n_elements,
                        100.0 * q.taller_than_wide / std::max(1, q.n_elements),
                        q.RadialToLateral());
        }
        std::printf("  time step set by    %.3f km at %.1f N %.1f E, "
                    "%.1f km radius\n",
                    q.smallest_size / 1e3, q.smallest_lat_deg,
                    q.smallest_lon_deg, q.smallest_radius / 1e3);
        std::printf("                      %d of %d elements are within 10%% "
                    "of it (%.3f%%)\n", q.near_smallest, q.n_elements,
                    100.0 * q.near_smallest / std::max(1, q.n_elements));
        std::printf("  ellipticity         %s\n", ellipticity_on ? "on" : "off");
        {
            const MeshResolution res =
                MeasureResolution(mesh, *source, order, max_freq, ppw);
            std::printf("  points/wavelength   %.3f worst (target %.3g), as the run "
                        "measures them: h %.2f km, v %.1f m/s at %.1f km radius\n",
                        res.worst_ppw, ppw, res.h / 1e3, res.v, res.radius / 1e3);
            if (res.below > 0) {
                std::printf("  NOT resolved        %d of %d elements are under the "
                            "target\n", res.below, mesh.GetNE());
            }
        }

        // What the surface is between its nodes, as opposed to at them. The
        // fit above drives the residual at the nodes to zero and a face of
        // this degree sags in between, so the mesh's surface is this far from
        // the one it was built to. It matters for what is measured against
        // sea level: an ocean's depth, and a station placed at zero depth.
        {
            double sag_lat = 0.0, sag_lon = 0.0, sag_mean = 0.0;
            const double sag = SurfaceSagFromTarget(
                mesh, *surface_target, spheroid.get(),
                mesh.bdr_attribute_sets.GetAttributeSet("free_surface")[0],
                &sag_lat, &sag_lon, &sag_mean);
            if (sag < 0.0) {
                std::printf("  surface between     not measured: no boundary "
                            "carries the free surface\n");
            } else {
                std::printf("  surface between     %.2f m mean, %.2f m worst "
                            "at %.1f N %.1f E\n"
                            "  its nodes           from the shape it was "
                            "built to, at geometry order %d;\n"
                            "                      an ocean's min_depth has "
                            "to clear it\n",
                            sag_mean, sag, sag_lat, sag_lon, geometry_order);
            }
        }

        if (q.inverted_elements > 0) {
            std::cerr << "\nrefusing to write a mesh with inverted elements\n";
            return 1;
        }

        // Checked, because Print reports nothing: a path that could not be
        // opened printed "wrote" and exited 0 with no mesh beside the plan.
        std::ofstream out(out_file);
        if (!out) {
            throw std::runtime_error("cannot write " + out_file);
        }
        out.precision(SEM::kMeshDigits);
        mesh.Print(out);
        out.close();
        if (!out) {
            throw std::runtime_error("writing " + out_file + " failed");
        }
        std::printf("\nwrote %s\n", out_file.c_str());

        if (!vtu_file.empty()) {
            // PrintVTU reports nothing when it cannot write, so it announced a
            // file into a directory that did not exist. Ask first.
            const std::string vtu_path = vtu_file + ".vtu";
            std::ofstream probe(vtu_path, std::ios::binary);
            if (!probe) {
                std::cerr << "cannot write " << vtu_path << "\n";
                return 1;
            }
            probe.close();
            mesh.PrintVTU(vtu_file, VTKFormat::BINARY, /*high_order=*/true);
            std::printf("wrote %s.vtu\n", vtu_file.c_str());
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
