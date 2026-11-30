// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file model_grid.cpp
 * @brief A built-in model, written out as a geographic_grid file
 *
 * The solver can read a model two ways: as a name (`radial_1d: prem`,
 * `mode: crust1`), which evaluates the library at every quadrature point, or
 * as a file of numbers on a lattice (`format: geographic_grid`), which
 * interpolates. The two paths share nothing below the material factory, so the
 * only way to know they agree is to run the same model down both — and that
 * needs the built-in model as a file.
 *
 * Writing that file by hand means transcribing PREM's coefficients or
 * CRUST1.0's tables into whatever wrote it, and a comparison against a
 * transcription is a comparison against the transcription. So the library is
 * asked instead: this tool calls exactly what the coefficients call, in the
 * same order, and prints the answers.
 *
 *   model_grid -m prem -lon "130 140 3" -lat "30 40 3" -z "0 300 13" -o prem.grid
 *   model_grid -m prem -c crust1 -no-stretch \
 *                 -lon "130.5 139.5 10" -lat "30.5 39.5 10" -z "0 60 13" -o crust.grid
 *
 * ---- What the file is, and is not ----------------------------------------
 *
 * It is the model at the lattice points and a trilinear interpolation of it
 * everywhere else. PREM is a cubic inside each layer and CRUST1.0 interpolates
 * its boundaries separately from its properties, so neither is its own linear
 * interpolant: the file reproduces the library exactly at the nodes and to
 * O(h^2) between them. Two consequences worth knowing before comparing
 * waveforms rather than values:
 *
 *   - A discontinuity cannot be reproduced at all. The file carries one value
 *     per lattice point and a jump has two, so the best available is a level
 *     just above and a level just below with a steep ramp between them. That
 *     is what -eps builds, and the ramp does not go away by refining. Where
 *     the discontinuities are the boundaries of a mesh band -- which is where
 *     a mesher puts them -- write one file per band with -layer instead: the
 *     jump is then a boundary between two files rather than a ramp inside one,
 *     and each file holds its own side of it exactly.
 *   - The stretch (see -stretch) maps the *mesh's* crust onto the real one, so
 *     a file written with it on is a file for one mesh. -no-stretch makes the
 *     stretch the identity on both sides, which is what a comparison of the
 *     crust rather than of an interpolated stretch wants.
 *
 * ---- The frame ------------------------------------------------------------
 *
 * Unstretched, always, and there is deliberately no option. The coefficient
 * removes ellipticity from a mesh point before taking its radius, so a
 * constant-depth level in the file is already a spheroidal shell once it is
 * read; a file corrected in advance is corrected twice. See the datum block of
 * geo/GeographicGrid.hpp.
 *
 * Latitudes are geographic — the convention CRUST1.0 and every other dataset
 * drawn on a map is indexed by — and the file says so, so that the reader
 * converts once and the tool never does.
 */

#include "geo/GeoConstants.hpp"
#include "geo/ColumnTable.hpp"
#include "geo/Crust1Model.hpp"
#include "geo/DataPath.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/LayeredModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/Crust1Coefficient.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mfem;
using namespace SEM;

namespace {

/// How many times the lattice tolerance two levels have to be apart before
/// this is willing to write them. ColumnTable folds coordinates closer than
/// kColumnTableTolerance of the axis extent into one knot, which would put the
/// two sides of a discontinuity back on top of each other without a word.
constexpr double kMarginFactor = 100.0;

/// Fraction of the depth range a level is moved off a discontinuity by, when
/// -eps is left at zero. Relative and not absolute because the tolerance it
/// has to clear is relative: one metre is comfortable over 300 km and is
/// swallowed whole over 6371.
constexpr double kOffsetFraction = 1.0e-5;

/// ...with a floor, so that a file of a few hundred metres still separates.
constexpr double kOffsetFloor = 1.0;

std::string Number(double x) {
    std::ostringstream oss;
    oss << x;
    return oss.str();
}

[[noreturn]] void Fail(const std::string& message) {
    throw std::invalid_argument(message);
}

/// "first last count" -> the axis it describes, scaled into SI.
std::vector<double> LinearAxis(const std::vector<double>& spec, double scale,
                               const char* option) {
    if (spec.size() != 3) {
        Fail(std::string(option) + " takes three numbers, 'first last count', "
             "and was given " + Number(spec.size()));
    }
    const double first = spec[0] * scale;
    const double last = spec[1] * scale;
    // A count is a whole number. Rounding one that is not was choosing for
    // the user: "130 140 2.6" made three points, a third more than written.
    if (spec[2] != std::floor(spec[2])) {
        Fail(std::string(option) + " asks for " + Number(spec[2]) +
             " points; the count is the third number and has to be whole");
    }
    const long count = std::lround(spec[2]);
    if (count < 1) {
        Fail(std::string(option) + " asks for " + Number(count) +
             " points; a lattice needs at least one");
    }
    if (count > 1 && first == last) {
        Fail(std::string(option) + " asks for " + Number(count) +
             " points between " + Number(spec[0]) + " and " + Number(spec[1]) +
             ", which is the same place " + Number(count) + " times");
    }

    std::vector<double> axis;
    axis.reserve(static_cast<std::size_t>(count));
    if (count == 1) {
        axis.push_back(first);
        return axis;
    }
    for (long i = 0; i < count; i++) {
        axis.push_back(first + (last - first) * static_cast<double>(i) /
                                   static_cast<double>(count - 1));
    }

    // Ascending, as the explicit form already is. The file itself does not
    // care -- `ColumnTable` sorts the rows -- but everything between here and
    // it assumes ascending: the range is `back() - front()`, so a descending
    // axis makes it negative, the discontinuity separation's range test then
    // accepts every discontinuity as out of range and moves no level off a
    // jump, and the lattice-fold check is guarded on a positive extent and is
    // skipped with it. Both are the safeguards this tool exists to apply, and
    // `-z "400 0 41"` -- the natural way to write a depth axis -- turned both
    // off without a word.
    std::sort(axis.begin(), axis.end());
    return axis;
}

/// A quoted list of numbers, scaled into SI, sorted, with exact repeats gone.
std::vector<double> ExplicitAxis(const std::vector<double>& spec,
                                 double scale, const char* option) {
    if (spec.empty()) {
        Fail(std::string(option) + " was given no numbers");
    }
    std::vector<double> axis;
    axis.reserve(spec.size());
    for (const double v : spec) { axis.push_back(v * scale); }
    std::sort(axis.begin(), axis.end());
    axis.erase(std::unique(axis.begin(), axis.end()), axis.end());
    return axis;
}

/**
 * @brief Put a level either side of every discontinuity, or refuse to.
 *
 * A level landing exactly on a discontinuity has two right answers and the
 * file has room for one: RadialModel1D::At returns the value from below, while
 * the solver's own radial coefficient asks the layer the *element* belongs to
 * and so gets the value from above on the elements sitting on top of it. A
 * file that picked a side would disagree with the solver on one of them, and
 * quietly.
 *
 * So a generated level list gets a level `offset` either side of every
 * discontinuity strictly inside its range -- replacing a level that landed on
 * one -- which is the steep ramp the header describes, the best one file can
 * hold. Only splitting a level that landed on one, as this did, left every
 * other discontinuity ramped across a whole level spacing in silence: -z
 * "0 100 3" spread PREM's Moho over 50 km. An explicit list is refused when a
 * level is on one, with both candidate values named, because the user chose
 * those levels and choosing a side for them is not this tool's to do; between
 * its levels it is left as chosen.
 */
void SeparateDiscontinuities(std::vector<double>& depths,
                             const Geo::RadialModel1D& model, double surface,
                             double offset, bool explicit_levels) {
    const std::vector<double> radii = model.Discontinuities();
    for (std::size_t d = 0; d < radii.size(); d++) {
        const double depth = surface - radii[d];
        if (depth < depths.front() - offset ||
            depth > depths.back() + offset) {
            continue;
        }

        bool on_it = false;
        for (std::size_t i = 0; i < depths.size(); i++) {
            if (std::fabs(depths[i] - depth) <= offset) { on_it = true; }
        }
        const bool inside = depth > depths.front() && depth < depths.back();
        if (!on_it && (explicit_levels || !inside)) { continue; }

        if (explicit_levels) {
            const Geo::RadialProperties above = model.At(radii[d] + offset);
            const Geo::RadialProperties below = model.At(radii[d] - offset);
            std::ostringstream oss;
            oss << "the level at depth " << depth / 1000.0
                << " km is on the discontinuity at radius "
                << radii[d] / 1000.0 << " km, where the model has two values: "
                << "vp " << above.vp << " m/s above it and " << below.vp
                << " m/s below. A lattice point holds one, and choosing a "
                   "side here would disagree with the solver on the elements "
                   "the other side of it. Move the level, or drop -zl and let "
                   "-z place a level either side";
            Fail(oss.str());
        }

        std::vector<double> kept;
        kept.reserve(depths.size() + 2);
        for (std::size_t i = 0; i < depths.size(); i++) {
            if (std::fabs(depths[i] - depth) > offset) {
                kept.push_back(depths[i]);
            }
        }
        kept.push_back(depth - offset);
        kept.push_back(depth + offset);
        std::sort(kept.begin(), kept.end());
        depths.swap(kept);
    }
}

/// The levels, and the discontinuities they straddle, as header comments.
void WriteLevelComment(std::ostream& out, const std::vector<double>& depths) {
    out << "# " << depths.size() << " levels, depth in km:";
    for (std::size_t i = 0; i < depths.size(); i++) {
        if (i % 8 == 0) { out << "\n#  "; }
        out << ' ' << depths[i] / 1000.0;
    }
    out << "\n";
}

}  // namespace

const char* const kUsage =
    "Usage: model_grid -lon <w,e,n> -lat <s,n,n> (-z <top,bottom,n> | -zl <km,...>)\n"
    "                  [options]\n"
    "\n"
    "Writes a model as a geographic_grid file: the library evaluated at the\n"
    "lattice points, exactly as the solver's coefficients evaluate it.\n"
    "Lists take commas or blanks: -lon \"130 140 3\" and -lon 130,140,3 agree.\n"
    "\n"
    "The model\n"
    "  -m, --model <name|file>      1D model: prem, prem_one_crust, or a YAML file\n"
    "                               of layers. The whole model on its own, and the\n"
    "                               fallback below the Moho and for Q with -c\n"
    "  -layer, --layer <name>       one layer of the 1D model, evaluated as that\n"
    "                               layer everywhere: the file for one band of a\n"
    "                               mesh. Without -z, the levels are the layer's\n"
    "                               own two boundaries\n"
    "  -c, --crust1 <crust1|dir>    lay CRUST1.0 over the 1D model. `crust1` finds\n"
    "                               it where scripts/fetch_crust1.sh downloads it\n"
    "                               (it is not shipped); anything else is the\n"
    "                               directory holding crust1.bnds and its siblings\n"
    "\n"
    "The lattice\n"
    "  -lon, --longitudes <w,e,n>   longitude axis, first, last, count [deg].\n"
    "                               CRUST1.0's cells are centred on the half\n"
    "                               degree, so -179.5, -178.5, ... reads the data\n"
    "  -lat, --latitudes <s,n,n>    latitude axis [deg], geographic\n"
    "  -z, --depths <top,bottom,n>  depth axis [km] below sea level. Every\n"
    "                               discontinuity inside it gets a level -eps\n"
    "                               either side, the steepest ramp one file holds;\n"
    "                               use -layer for a band's own file\n"
    "  -zl, --depth-levels <km,...> explicit depth levels; overrides -z. A level on\n"
    "                               a discontinuity is refused\n"
    "  -eps, --discontinuity-offset <m>  how far a level is moved off a\n"
    "                               discontinuity; zero picks 1e-5 of the depth\n"
    "                               range with a one metre floor\n"
    "\n"
    "The file\n"
    "  -o, --output <file>          file to write; `-` is standard output (default)\n"
    "  -v, --vertical <depth|radius>  which vertical the file is written in\n"
    "  -lc, --latitude <geographic|geocentric>  which latitude it is written in;\n"
    "                               -lat is geographic either way\n"
    "  -vs, --shear / -no-vs, --no-shear  write the vs column (default on). A fluid\n"
    "                               level needs -no-vs and an acoustic band\n"
    "  -q, --attenuation / -no-q, --no-attenuation  write qkappa and qmu, always\n"
    "                               from the 1D model (default off)\n"
    "  -p, --precision <digits>     significant digits (default 17, a double that\n"
    "                               reads back unchanged)\n"
    "\n"
    "CRUST1.0 only\n"
    "  -stretch, --stretch / -no-stretch, --no-stretch  map the mesh's crust onto\n"
    "                               CRUST1.0's, as material.crust1.stretch does\n"
    "                               (default on); on, the file is for one mesh\n"
    "  -moho, --moho-radius <km>    the mesh's Moho radius the stretch is anchored\n"
    "                               on; zero takes the 1D model's\n"
    "  -surf, --surface-radius <km> the mesh's free surface radius; zero takes the\n"
    "                               1D model's\n"
    "  -sed, --min-sediment <m>     sediment thinner than this takes the upper\n"
    "                               crust's properties; match\n"
    "                               material.crust1.min_sediment_thickness\n"
    "  -h, --help                   this text\n";

static int Main(int argc, char* argv[]) {
    std::string model_name = Geo::kDefaultRadialModel;
    std::string layer_name;
    std::string crust1_dir;
    std::string out_file = "-";
    std::string vertical = "depth";
    std::string latitude_key = "geographic";

    std::vector<double> lon_spec, lat_spec, depth_spec, depth_levels;
    double moho_km = 0.0;
    double surface_km = 0.0;
    double min_sediment = Geo::kDefaultCrust1MinSediment;
    double offset_m = 0.0;
    int precision = 17;
    bool stretch = true;
    bool emit_vs = true;
    bool emit_q = false;

    ToolArgs args("model_grid", argc, argv);
    args.Usage(kUsage);
    args.Add({"-m", "--model"}, model_name);
    args.Add({"-layer", "--layer"}, layer_name);
    args.Add({"-c", "--crust1"}, crust1_dir);
    args.Add({"-o", "--output"}, out_file);
    args.Add({"-lon", "--longitudes"}, lon_spec);
    args.Add({"-lat", "--latitudes"}, lat_spec);
    args.Add({"-z", "--depths"}, depth_spec);
    args.Add({"-zl", "--depth-levels"}, depth_levels);
    args.Add({"-v", "--vertical"}, vertical);
    args.Add({"-lc", "--latitude"}, latitude_key);
    args.Flag({"-vs", "--shear"}, emit_vs, true);
    args.Flag({"-no-vs", "--no-shear"}, emit_vs, false);
    args.Flag({"-q", "--attenuation"}, emit_q, true);
    args.Flag({"-no-q", "--no-attenuation"}, emit_q, false);
    args.Flag({"-stretch", "--stretch"}, stretch, true);
    args.Flag({"-no-stretch", "--no-stretch"}, stretch, false);
    args.Add({"-moho", "--moho-radius"}, moho_km);
    args.Add({"-surf", "--surface-radius"}, surface_km);
    args.Add({"-sed", "--min-sediment"}, min_sediment);
    args.Add({"-eps", "--discontinuity-offset"}, offset_m);
    args.Add({"-p", "--precision"}, precision);
    if (!args.Parse()) { return args.ExitCode(); }

    const bool crust_on = !crust1_dir.empty();
    if (!crust_on) {
        // An option describing a crust, with no crust in play, is two answers
        // to one question -- the same reason sphere_mesh refuses mesh options
        // beside --config.
        for (const char* name :
             {"-stretch", "-no-stretch", "-moho", "-surf", "-sed"}) {
            if (args.Given(name)) {
                return args.Fail(std::string(name) + " describes a crustal "
                                 "model, and none was asked for. Add -c "
                                 "crust1, or drop it");
            }
        }
    }

    // A built-in name or a file of layers, read as sphere_mesh and the run
    // read it; anything unrecognised is tried as a file, so a mistyped name
    // arrives as a missing file and the message says both.
    std::unique_ptr<Geo::RadialModel1D> model =
        Geo::MakeRadialModelOrFile(model_name);

    std::string written_path;
    try {
        if (vertical != "depth" && vertical != "radius") {
            Fail("-v " + vertical + " is neither `depth` nor `radius`");
        }
        const bool as_radius = vertical == "radius";

        if (latitude_key != "geographic" && latitude_key != "geocentric") {
            Fail("-lc " + latitude_key +
                 " is neither `geographic` nor `geocentric`");
        }
        const bool write_geocentric = latitude_key == "geocentric";

        if (precision < 1 || precision > 40) {
            Fail("-p " + Number(precision) + " is not a number of digits");
        }

        // ---- The lattice ---------------------------------------------------

        if (lon_spec.empty() || lat_spec.empty()) {
            Fail("a lattice needs -lon and -lat, each a quoted "
                 "'first last count'");
        }
        // ---- The layer, when one was named ---------------------------------

        int layer_index = -1;
        if (!layer_name.empty()) {
            const std::vector<Geo::RadialLayer>& layers = model->Layers();
            for (std::size_t i = 0; i < layers.size(); i++) {
                if (layers[i].name == layer_name) {
                    layer_index = static_cast<int>(i);
                }
            }
            if (layer_index < 0) {
                std::string names;
                for (std::size_t i = 0; i < layers.size(); i++) {
                    names += (i == 0 ? "" : ", ") + layers[i].name;
                }
                Fail("-layer " + layer_name + " is not a layer of " +
                     model->Name() + ", which has: " + names);
            }
        }

        if (depth_spec.empty() && depth_levels.empty() &&
            layer_index < 0) {
            Fail("a lattice needs -z 'shallowest deepest count' [km], or -zl "
                 "with the levels themselves");
        }

        const std::vector<double> lons = LinearAxis(lon_spec, 1.0, "-lon");
        const std::vector<double> lats = LinearAxis(lat_spec, 1.0, "-lat");

        const bool explicit_levels = !depth_levels.empty();
        std::vector<double> depths;
        if (explicit_levels) {
            depths = ExplicitAxis(depth_levels, 1000.0, "-zl");
        } else if (!depth_spec.empty()) {
            depths = LinearAxis(depth_spec, 1000.0, "-z");
        } else {
            // -layer on its own. The layer's own two boundaries, which is the
            // range its band occupies and the range the reader checks the band
            // against.
            const Geo::RadialLayer& l = model->Layers()[layer_index];
            depths.push_back(model->SurfaceRadius() - l.r_top);
            depths.push_back(model->SurfaceRadius() - l.r_bottom);
        }

        for (std::size_t i = 0; i < lats.size(); i++) {
            if (lats[i] < -90.0 || lats[i] > 90.0) {
                Fail("the latitude " + Number(lats[i]) + " is off the planet");
            }
        }

        const double surface = model->SurfaceRadius();

        // Negative depth is refused by the reader on both spellings, because a
        // level at depth -4000 and a level at radius 6375000 are one model and
        // one of them loading would make the two spellings two models. Relief
        // above the shallowest level is a lookup's problem and is clamped
        // there; it is not a reason for the file's own levels to leave the
        // ground.
        bool clamped = false;
        for (std::size_t i = 0; i < depths.size(); i++) {
            if (depths[i] < 0.0) { depths[i] = 0.0; clamped = true; }
            if (depths[i] > surface) {
                Fail("the level at depth " + Number(depths[i] / 1000.0) +
                     " km is past the centre of a planet whose surface is at " +
                     Number(surface / 1000.0) + " km");
            }
        }
        if (clamped) {
            std::sort(depths.begin(), depths.end());
            depths.erase(std::unique(depths.begin(), depths.end()),
                         depths.end());
            std::cerr << "model_grid: levels above sea level were moved "
                         "onto it; the file may not carry a model of the "
                         "air, and a lookup above the shallowest level is "
                         "clamped onto it anyway\n";
        }

        const double range = depths.back() - depths.front();
        const double offset =
            offset_m > 0.0 ? static_cast<double>(offset_m)
                           : std::max(kOffsetFloor, kOffsetFraction * range);

        if (layer_index < 0) {
            SeparateDiscontinuities(depths, *model, surface, offset,
                                    explicit_levels);
        } else {
            // Named layer: the two discontinuities that bound it are exactly
            // where its levels belong, and AtLayer answers on them. What is
            // refused instead is a level outside the layer, which AtLayer
            // holds at the edge -- a file that quietly repeated its boundary
            // value over a range the band does not occupy.
            const Geo::RadialLayer& l = model->Layers()[layer_index];
            const double shallowest = surface - l.r_top;
            const double deepest = surface - l.r_bottom;
            // The same slack GeographicGrid::CheckBand allows itself when it
            // compares a band's range against the file's, so a level this
            // accepts is a level that check accepts too.
            const double slack = Geo::kColumnTableTolerance *
                                 std::max(std::fabs(deepest), 1.0);
            for (std::size_t i = 0; i < depths.size(); i++) {
                if (depths[i] < shallowest - slack ||
                    depths[i] > deepest + slack) {
                    Fail("the level at depth " + Number(depths[i] / 1000.0) +
                         " km is outside the layer '" + l.name +
                         "', which spans " + Number(shallowest / 1000.0) +
                         " .. " + Number(deepest / 1000.0) +
                         " km below sea level. A level outside its layer takes "
                         "the value at the edge, which is the layer stated over "
                         "a range it does not occupy; give that range a file of "
                         "its own");
                }
            }
        }

        // The margin the lattice tolerance has to clear, asserted rather than
        // assumed: two levels closer than kColumnTableTolerance of the axis
        // extent are folded into one knot on load, which would put the two
        // sides of a discontinuity back on top of each other in silence.
        const double extent = depths.back() - depths.front();
        if (extent > 0.0) {
            const double floor_gap =
                kMarginFactor * Geo::kColumnTableTolerance * extent;
            for (std::size_t i = 1; i < depths.size(); i++) {
                const double gap = depths[i] - depths[i - 1];
                if (gap < floor_gap) {
                    Fail("the levels at " + Number(depths[i - 1] / 1000.0) +
                         " and " + Number(depths[i] / 1000.0) + " km are " +
                         Number(gap) + " m apart over a range of " +
                         Number(extent / 1000.0) + " km, which the reader "
                         "folds into one level. Give -eps at least " +
                         Number(floor_gap) + " m, or a shorter depth range");
                }
            }
        }

        // A fluid level and a vs column cannot both be in one file: the reader
        // refuses a vs of zero on an elastic band, and rightly, since the
        // fluid belongs on an acoustic one. Said here, naming the layer,
        // rather than at load, naming a band the user has not written yet.
        if (emit_vs) {
            for (std::size_t i = 0; i < depths.size(); i++) {
                const double r = surface - depths[i];
                const int at = layer_index >= 0 ? layer_index
                                                : model->LayerIndex(r);
                if (model->AtLayer(r, at).vs <= 0.0) {
                    Fail("the level at depth " + Number(depths[i] / 1000.0) +
                         " km is inside the model's '" +
                         model->Layers()[at].name +
                         "', which is fluid, and a file whose vs is zero "
                         "anywhere is refused on an elastic band. Write this "
                         "range with -no-vs and read it on an acoustic band");
                }
            }
        }

        // ---- The crust -----------------------------------------------------

        std::unique_ptr<Geo::Crust1Model> crust;
        std::string crust_path;
        double moho_radius = 0.0;
        double mesh_surface = 0.0;
        if (crust_on) {
            crust_path = crust1_dir == "crust1" ? Geo::BundledCrust1()
                                                : crust1_dir;
            Geo::Crust1ModelOptions options;
            options.min_sediment_thickness = static_cast<double>(min_sediment);
            crust.reset(new Geo::Crust1Model(crust_path, options));

            moho_radius = moho_km > 0.0
                              ? static_cast<double>(moho_km) * 1000.0
                              : model->MohoRadius();
            mesh_surface = surface_km > 0.0
                               ? static_cast<double>(surface_km) * 1000.0
                               : surface;
            if (!(moho_radius < mesh_surface)) {
                Fail("the Moho radius " + Number(moho_radius / 1000.0) +
                     " km is not below the surface radius " +
                     Number(mesh_surface / 1000.0) +
                     " km, so there is no crust to fill");
            }
        }

        // ---- Write -----------------------------------------------------

        const bool to_stdout = out_file == "-";
        std::ofstream file;
        if (!to_stdout) {
            file.open(out_file);
            if (!file) { Fail("cannot write " + out_file); }
            written_path = out_file;
        }
        std::ostream& out = to_stdout ? std::cout : file;
        out << std::setprecision(precision);

        const long long rows = static_cast<long long>(depths.size()) *
                               static_cast<long long>(lats.size()) *
                               static_cast<long long>(lons.size());

        out << "# model_grid  model " << model->Name();
        if (layer_index >= 0) { out << "  layer " << layer_name; }
        if (crust_on) { out << "  crust1 " << crust_path; }
        out << "\n";
        if (layer_index >= 0) {
            const Geo::RadialLayer& l = model->Layers()[layer_index];
            out << "# one layer, evaluated as itself on its own two "
                   "discontinuities: " << (surface - l.r_top) / 1000.0
                << " .. " << (surface - l.r_bottom) / 1000.0
                << " km below sea level. This is the file for the band a mesh "
                   "cut there, and for no other band\n";
        }
        if (crust_on) {
            out << "# " << (stretch ? "stretch on" : "stretch off")
                << "  mesh moho " << moho_radius / 1000.0
                << " km  mesh surface " << mesh_surface / 1000.0
                << " km  min sediment " << min_sediment << " m\n";
            if (stretch) {
                out << "# the depth axis is mapped through that mesh's crust, "
                       "so this file is for that mesh\n";
            }
        }
        out << "# " << (as_radius ? "radius is from the centre"
                                  : "depth is below sea level")
            << ", against the model's surface radius " << surface << " m\n";
        out << "# no ellipticity: the file is in the unstretched frame, by "
               "design, and the reader un-stretches the mesh before it looks\n";
        WriteLevelComment(out, depths);
        out << "# " << depths.size() << " levels x " << lats.size()
            << " lat x " << lons.size() << " lon = " << rows << " rows\n";

        out << "latitude  " << (write_geocentric ? "geocentric" : "geographic")
            << "\n";
        out << "columns  lon lat " << (as_radius ? "radius" : "depth")
            << "  vp";
        if (emit_vs) { out << " vs"; }
        out << " rho";
        if (emit_q) { out << " qkappa qmu"; }
        out << "\n";

        // Depth outermost and longitude fastest, purely so a person can read
        // the file down a column. The reader recovers the lattice by sorting,
        // so row order carries no meaning at all.
        for (std::size_t k = 0; k < depths.size(); k++) {
            const double depth = depths[k];
            const double r = surface - depth;
            const double vertical_value = as_radius ? r : depth;
            // AtLayer when a layer was named, and it is not the same call at
            // the ends: At takes the side below a discontinuity, and the two
            // bands that meet there both need the value on their own side.
            const Geo::RadialProperties radial =
                layer_index >= 0 ? model->AtLayer(r, layer_index)
                                 : model->At(r);
            const int level_layer =
                layer_index >= 0 ? layer_index : model->LayerIndex(r);

            for (std::size_t j = 0; j < lats.size(); j++) {
                // CRUST1.0 is indexed geographically and -lat is geographic,
                // so it goes across untouched; the conversion, if any, is on
                // the way into the file and the reader undoes exactly it.
                const double lat = lats[j];
                const double lat_out =
                    write_geocentric ? Geo::GeographicToGeocentricLatitude(lat)
                                     : lat;

                for (std::size_t i = 0; i < lons.size(); i++) {
                    const double lon = lons[i];

                    double vp = radial.vp;
                    double vs = radial.vs;
                    double rho = radial.rho;

                    // The solver's own two calls: crust or not by the layer
                    // the level is in, as a band is, and the stretched lookup. A
                    // point the crust has no answer for keeps the 1D model.
                    if (crust_on && IsCrustal(*model, level_layer, r,
                                              moho_radius)) {
                        const Geo::Crust1Sample sample = Crust1AtRadius(
                            *crust, lat, lon, r, surface, moho_radius,
                            mesh_surface, stretch);
                        if (sample.found) {
                            vp = sample.vp;
                            vs = sample.vs;
                            rho = sample.rho;
                        }
                    }

                    if (emit_vs && vs <= 0.0) {
                        Fail("vp " + Number(vp) + " with vs " + Number(vs) +
                             " at lon " + Number(lon) + ", lat " +
                             Number(lat) + ", depth " +
                             Number(depth / 1000.0) +
                             " km: a file whose vs is zero anywhere is refused "
                             "on an elastic band. Write this range with -no-vs "
                             "and read it on an acoustic band");
                    }

                    out << lon << ' ' << lat_out << ' ' << vertical_value
                        << ' ' << vp;
                    if (emit_vs) { out << ' ' << vs; }
                    out << ' ' << rho;
                    if (emit_q) {
                        out << ' ' << radial.qkappa << ' ' << radial.qmu;
                    }
                    out << '\n';
                }
            }
        }

        if (!to_stdout) {
            file.close();
            std::printf("wrote %s: %lld rows\n", out_file.c_str(), rows);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        if (!written_path.empty()) { std::remove(written_path.c_str()); }
        return 1;
    }
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
