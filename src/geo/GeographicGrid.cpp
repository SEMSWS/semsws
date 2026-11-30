// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeographicGrid.cpp
 * @brief The spherical reading of a column table
 */

#include "geo/GeographicGrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace SEM {
namespace Geo {

namespace {

/// The most value columns a lookup holds: the isotropic five, or an anisotropic
/// solid's 21 parameters and rho. A lookup runs once per quadrature point of a
/// mesh, so the buffers it fills are stack arrays rather than an allocation.
const int kFields = 32;

/// A model whose deepest level is within this of sea level [m] is warned about
/// and not refused: a basin model a few hundred metres deep is a real thing to
/// write, and depths in kilometres are only the commoner reading of it.
const double kShallowestFile = 1000.0;

/// How close to +-90 a latitude has to be to be the pole itself [deg]. A grid
/// on cell centres stops half a degree short and a grid on cell edges lands on
/// it exactly, so nothing legitimate falls between the two.
const double kPoleExactly = 1e-9;

/// How far the values around a pole may differ before they are worth a line in
/// the report, relative to the value itself.
const double kPoleAgreement = 1e-6;

/// Enough digits that a coordinate quoted in a refusal can be found in the file
/// with a text search; six turns a radius of 6371000 into 6.371e+06.
const int kMessageDigits = 12;

/// The report is read rather than searched, and a velocity to twelve figures is
/// a column of noise.
const int kReportDigits = 6;

[[noreturn]] void Invalid(const std::string& path, const std::string& what) {
    throw std::invalid_argument(path + ": " + what);
}

std::string Number(double value) {
    std::ostringstream oss;
    oss << std::setprecision(kMessageDigits) << value;
    return oss.str();
}

/// How far east of @a west a longitude lies, in [0, 360). Every question about
/// where a point is with respect to the grid is asked in this frame, so that
/// 190 and -170 stop being two numbers before anything is compared.
double EastOf(double lon_deg, double west) {
    double east = std::fmod(lon_deg - west, 360.0);
    if (east < 0.0) { east += 360.0; }
    return east;
}

/**
 * @brief Whether a point past the outermost latitude is still in the model.
 *
 * The pole belongs to every meridian at once, so a grid can only contain it by
 * going all the way round -- and then a grid that stops at 89.5 is a grid whose
 * last row is the cell the pole sits in, and clamping onto it is reading the
 * model rather than continuing it. A grid that does not wrap has a real edge
 * there, and so does a zonal band that wraps but stops at latitude 40: without
 * the one-cell test the band would be smeared over the fifty degrees between
 * itself and the pole without a word said.
 */
bool ReachesPole(const std::vector<double>& lat, bool wraps, bool north,
                 double slack) {
    if (!wraps) { return false; }
    const std::size_t n = lat.size();
    const double gap = north ? 90.0 - lat[n - 1] : lat[0] + 90.0;
    const double step =
        n > 1 ? (north ? lat[n - 1] - lat[n - 2] : lat[1] - lat[0]) : 0.0;
    return gap <= step + slack;
}

/**
 * @brief The names a model file may use.
 *
 * `depth` and `radius` are two coordinate systems rather than one system with
 * four axes, and that is what refuses a file carrying both: a row stating its
 * depth beside its radius states a surface radius as well, and nothing here can
 * tell which of the three the user meant. `vp` and `rho` may not be left out
 * because no material can be built without them; which of the rest a band needs
 * is the band's business and is checked where the band is known.
 */
ColumnTableFormat GridFormat(const GeographicGridOptions& options) {
    ColumnTableFormat format;

    ColumnTableSystem depth;
    depth.axes.push_back("lon");
    depth.axes.push_back("lat");
    depth.axes.push_back("depth");
    depth.required.push_back("lon");
    depth.required.push_back("lat");

    // Lateral before vertical, which is the order a miss is reported in: a
    // point off the map has to hear that rather than that it is also too deep.
    ColumnTableSystem radius = depth;
    radius.axes[2] = "radius";

    format.systems.push_back(depth);
    format.systems.push_back(radius);

    if (options.fields.empty()) {
        format.fields = {"vp", "vs", "rho", "qkappa", "qmu"};
        format.required_fields = {"vp", "rho"};
    } else {
        format.fields = options.fields;
        format.required_fields = options.required_fields;
    }

    format.keys.push_back("latitude");
    format.tolerance = options.coordinate_tolerance;
    return format;
}


/**
 * @brief The first lattice point at which `vs` is nought, in stored order, or
 *        the point count when there is none.
 *
 * A shear velocity of zero is water, which is a model and not a mistake -- until
 * the band it is asked to fill is a solid one, where it is a solid with no
 * rigidity. The point is named for the reason a missing lattice point is: a file
 * that is fluid in its ocean layer and solid in the thousand rows underneath it
 * is one the user has to be able to find the ocean layer in, and "the model is
 * fluid somewhere" is not something anybody can act on.
 */
std::size_t FirstFluidPoint(const ColumnTable& table, int vs_field) {
    std::size_t point = 0;
    while (point < table.PointCount() && table.PointValues(point)[vs_field] > 0.0) {
        point++;
    }
    return point;
}

/// How a message names the band. A caller that left the name out still gets a
/// sentence that reads, because a refusal is worth printing whether or not the
/// thing it is about was named.
std::string Named(const GeographicBandRequirement& band) {
    return band.band.empty() ? std::string("this band") : band.band;
}

/// A depth in kilometres, which is the unit a band's range and a model's are
/// worth comparing in: two numbers in metres with five zeroes each are two
/// numbers nobody reads the difference between.
std::string Km(double depth) { return Number(depth / 1000.0); }

/**
 * @brief Whether a grid that lands on a pole says one thing there.
 *
 * A pole is one point and a row of a lattice is 360 of them, so a file drawn on
 * cell edges states the value at the north pole once per meridian and there is
 * nothing to stop those disagreeing. Interpolation near the pole then depends
 * on which meridian a mesh node happens to sit under, which is a model of
 * nothing -- but the disagreement is usually a rounding of the same number, so
 * it is reported and not refused.
 */
void CheckPoles(const ColumnTable& table, std::vector<std::string>& warning) {
    const int lon_axis = table.AxisIndex("lon");
    const int lat_axis = table.AxisIndex("lat");
    const std::vector<double>& lon = table.AxisValues(lon_axis);
    const std::vector<double>& lat = table.AxisValues(lat_axis);
    if (lon.size() < 2) { return; }

    int vertical_axis = -1;
    for (int a = 0; a < table.AxisCount(); a++) {
        if (a != lon_axis && a != lat_axis) { vertical_axis = a; }
    }
    const std::size_t levels =
        vertical_axis < 0 ? 1 : table.AxisValues(vertical_axis).size();

    const int fields = table.FieldCount();
    for (int end = 0; end < 2; end++) {
        const double pole = end == 0 ? -90.0 : 90.0;
        const double row = end == 0 ? lat.front() : lat.back();
        if (std::fabs(row - pole) > kPoleExactly) { continue; }

        double coordinate[3];
        double reference[kFields];
        double sample[kFields];
        coordinate[lat_axis] = row;
        bool agree = true;
        for (std::size_t k = 0; k < levels && agree; k++) {
            if (vertical_axis >= 0) {
                coordinate[vertical_axis] = table.AxisValues(vertical_axis)[k];
            }
            coordinate[lon_axis] = lon[0];
            table.ValueAt(coordinate, reference);
            for (std::size_t i = 1; i < lon.size() && agree; i++) {
                coordinate[lon_axis] = lon[i];
                table.ValueAt(coordinate, sample);
                for (int f = 0; f < fields; f++) {
                    const double scale =
                        std::max(std::fabs(reference[f]), 1.0);
                    if (std::fabs(sample[f] - reference[f]) >
                        kPoleAgreement * scale) {
                        agree = false;
                    }
                }
            }
        }
        if (agree) { continue; }

        std::ostringstream oss;
        oss << "the " << lon.size() << " values at latitude " << Number(row)
            << " are not all the same, and a pole is one point; a lookup there "
               "reads whichever meridian it happens to fall under";
        warning.push_back(oss.str());
    }
}

}  // namespace

GeographicGrid::GeographicGrid(const std::string& path,
                               const GeographicGridOptions& options)
    : table_(options.source ? options.source(path, GridFormat(options))
                            : ColumnTable(path, GridFormat(options))) {
    if (table_.FieldCount() > kFields) {
        Invalid(path, "the file has " + std::to_string(table_.FieldCount()) +
                          " value columns; a lookup holds at most " +
                          std::to_string(kFields));
    }
    tolerance_ = options.coordinate_tolerance;
    surface_radius_ = options.surface_radius;

    // `lon` and `lat` are required of both systems, so the table has them.
    lon_axis_ = table_.AxisIndex("lon");
    lat_axis_ = table_.AxisIndex("lat");
    vertical_axis_ = table_.AxisIndex("depth");
    if (vertical_axis_ < 0) {
        vertical_axis_ = table_.AxisIndex("radius");
        vertical_is_radius_ = vertical_axis_ >= 0;
    }

    vp_field_ = table_.FieldIndex("vp");
    vs_field_ = table_.FieldIndex("vs");
    rho_field_ = table_.FieldIndex("rho");
    qkappa_field_ = table_.FieldIndex("qkappa");
    qmu_field_ = table_.FieldIndex("qmu");

    const std::string& latitude = table_.HeaderValue("latitude");
    if (latitude == "geocentric") {
        geocentric_latitude_ = true;
    } else if (!latitude.empty() && latitude != "geographic") {
        // Every dataset drawn on a map is indexed geographically and that is
        // what the default is; a model resampled from a mesh is not, and the
        // two are 21 km apart at latitude 45. A third spelling is a typo, and
        // reading it as the default puts the model where it is not.
        Invalid(path, "`latitude " + latitude +
                          "` is neither `geographic` nor `geocentric`");
    }

    const double lon_slack = tolerance_ * 360.0;
    const double lat_slack = tolerance_ * 180.0;

    // ---- The lateral extent ------------------------------------------------

    const std::vector<double>& lat_knot = table_.AxisValues(lat_axis_);
    if (lat_knot.front() < -90.0 - lat_slack ||
        lat_knot.back() > 90.0 + lat_slack) {
        const double outside =
            lat_knot.front() < -90.0 ? lat_knot.front() : lat_knot.back();
        Invalid(path, "the latitude " + Number(outside) +
                          " is outside +-90 degrees; are the `lon` and `lat` "
                          "columns the wrong way round?");
    }

    // The file's longitudes as one ascending run rather than as a set. Folded
    // into (-180, 180] they are a set of meridians and nothing more; sorted as
    // they stand, a region across the date line comes back as two blocks at
    // opposite ends of the axis with the whole Pacific between them, and an
    // interpolation over that hole is a model of an ocean nobody surveyed.
    const std::vector<double>& lon_knot = table_.AxisValues(lon_axis_);
    const std::size_t lons = lon_knot.size();
    std::vector<double> folded(lons);
    std::vector<std::size_t> order(lons);
    for (std::size_t i = 0; i < lons; i++) {
        folded[i] = NormalizeLongitude(lon_knot[i]);
        order[i] = i;
    }
    const double* by = folded.data();
    std::sort(order.begin(), order.end(),
              [by](std::size_t a, std::size_t b) { return by[a] < by[b]; });

    for (std::size_t k = 1; k < lons; k++) {
        if (folded[order[k]] - folded[order[k - 1]] > lon_slack) { continue; }
        // 350 beside -10, and 180 beside -180. The table saw two coordinates
        // because they are two numbers; on a sphere they are one meridian with
        // two rows of model on it and nothing to decide between them.
        Invalid(path, "the longitudes " + Number(lon_knot[order[k - 1]]) +
                          " and " + Number(lon_knot[order[k]]) +
                          " are the same meridian; a file writes its "
                          "longitudes on 0..360 or on -180..180, and the date "
                          "line only once");
    }

    // Cut at the widest gap between neighbours and unwrap eastward from there.
    // A tie is left where the meridians themselves start: on a grid that goes
    // the whole way round every gap is the same, and no cut is more the edge of
    // it than another, so the run begins at the westernmost meridian rather
    // than wherever the search happened to stop.
    std::size_t start = 0;
    double widest = 0.0;
    if (lons > 1) {
        widest = 360.0 - (folded[order[lons - 1]] - folded[order[0]]);
        for (std::size_t k = 0; k + 1 < lons; k++) {
            const double gap = folded[order[k + 1]] - folded[order[k]];
            if (gap > widest) {
                widest = gap;
                start = k + 1;
            }
        }
    }

    lon_run_.resize(lons);
    lon_of_run_.resize(lons);
    for (std::size_t j = 0; j < lons; j++) {
        const std::size_t i = order[(start + j) % lons];
        double value = folded[i];
        if (j > 0 && value <= lon_run_[j - 1]) { value += 360.0; }
        lon_run_[j] = value;
        lon_of_run_[j] = lon_knot[i];
    }

    lon_west_ = lon_run_.front();
    const double extent = lon_run_.back() - lon_run_.front();
    if (lons > 1) {
        // The gap that was cut is the one cell that would join the two ends, or
        // it is the outside of a regional grid. Which of the two it is decides
        // whether a longitude anywhere on the planet is inside the model, and
        // with it whether the poles are clamped or refused.
        const double step = std::max(lon_run_[1] - lon_run_[0],
                                     lon_run_[lons - 1] - lon_run_[lons - 2]);
        wraps_ = widest <= step + lon_slack;
    }
    lon_span_ = wraps_ ? 360.0 : extent;

    // ---- The vertical ------------------------------------------------------

    if (vertical_axis_ >= 0) {
        const std::vector<double>& knot = table_.AxisValues(vertical_axis_);
        if (vertical_is_radius_) {
            if (knot.back() > surface_radius_) {
                Invalid(path, "the radius " + Number(knot.back()) +
                                  " m is above the surface at " +
                                  Number(surface_radius_) +
                                  " m; a model of the air is not one");
            }
            if (knot.front() < 0.0) {
                Invalid(path, "the radius " + Number(knot.front()) +
                                  " m is past the centre of the planet");
            }
        } else {
            if (knot.back() > surface_radius_) {
                Invalid(path, "the depth " + Number(knot.back()) +
                                  " m below sea level is past the centre of a "
                                  "planet whose surface is at " +
                                  Number(surface_radius_) + " m");
            }
            // The mirror of the radius above the surface, and the same file:
            // a level at depth -4000 and a level at radius 6375000 are one
            // model, so one of them refusing and the other loading would make
            // the two spellings two models, which is the one thing they may
            // not be. Relief is why a *lookup* arrives above the shallowest
            // level and is clamped onto it; it is not a reason for the file's
            // own levels to leave the ground.
            if (knot.front() < 0.0) {
                Invalid(path, "the depth " + Number(knot.front()) +
                                  " m below sea level is above the surface "
                                  "at " + Number(surface_radius_) +
                                  " m; a model of the air is not one");
            }
        }

        // Depth in kilometres is warned about and not refused, because 700 m
        // below sea level is a legitimate depth and a basin model is written at
        // exactly this scale. A radius in kilometres is the same mistake on the
        // other spelling, where it is a shell twenty metres thick around the
        // centre of the planet rather than a model of anything.
        std::ostringstream oss;
        if (!vertical_is_radius_ && DeepestDepth() <= kShallowestFile) {
            oss << "the deepest level is " << Number(DeepestDepth())
                << " m below sea level; if the depths are kilometres they are "
                   "a thousand times too small";
            warnings_.push_back(oss.str());
        } else if (vertical_is_radius_ &&
                   knot.back() <= 0.01 * surface_radius_) {
            oss << "the largest radius is " << Number(knot.back())
                << " m against a surface at " << Number(surface_radius_)
                << " m; if the radii are kilometres they are a thousand times "
                   "too small";
            warnings_.push_back(oss.str());
        }
    }

    CheckMaterialPoints(table_, 3);
    AppendUnitWarnings(table_, warnings_);
    CheckPoles(table_, warnings_);
}

GeographicMiss GeographicGrid::Values(Latitude lat, double lon_deg, double depth,
                                      double* value) const {
    GeographicMiss miss = kGridInside;
    bool lateral = false;

    // ---- Longitude ---------------------------------------------------------

    // Asked in the run's own frame, so that 190 and -170 are one place before
    // anything is compared, and answered by two lookups on the meridians either
    // side rather than by one on the table's axis: the two ends of a run that
    // crosses the date line are not neighbours in the table, and on a grid that
    // goes the whole way round the cell that joins them is not in it at all.
    const std::size_t lons = lon_run_.size();
    const double east = lon_west_ + EastOf(lon_deg, lon_west_);
    const double lon_slack = tolerance_ * 360.0;

    std::size_t west_knot = 0;
    std::size_t east_knot = 0;
    double part = 0.0;

    if (lons == 1) {
        const double past = east - lon_run_[0];
        lateral = std::min(past, 360.0 - past) > lon_slack;
    } else if (east <= lon_run_.back()) {
        const std::size_t above =
            std::upper_bound(lon_run_.begin(), lon_run_.end(), east) -
            lon_run_.begin();
        east_knot = above < lons ? above : lons - 1;
        west_knot = east_knot - 1;
        part = (east - lon_run_[west_knot]) /
               (lon_run_[east_knot] - lon_run_[west_knot]);
    } else {
        const double past_east = east - lon_run_.back();
        const double before_west = lon_run_.front() + 360.0 - east;
        if (wraps_) {
            // The one cell the file leaves out, because writing it would write
            // the westernmost column twice. Continuous across it by
            // construction: at 179.5 it is the last column, at -179.5 the
            // first, and between them the two are blended.
            west_knot = lons - 1;
            east_knot = 0;
            part = past_east / (past_east + before_west);
        } else if (past_east <= before_west) {
            west_knot = lons - 1;
            east_knot = lons - 1;
            lateral = past_east > lon_slack;
        } else {
            lateral = before_west > lon_slack;
        }
    }

    // ---- Latitude ----------------------------------------------------------

    const double lat_deg =
        geocentric_latitude_ ? lat.Geocentric() : lat.Geographic();
    const std::vector<double>& lat_knot = table_.AxisValues(lat_axis_);
    const double lat_slack = tolerance_ * 180.0;
    if (lat_deg < lat_knot.front() - lat_slack) {
        lateral = lateral || !ReachesPole(lat_knot, wraps_, false, lat_slack);
    } else if (lat_deg > lat_knot.back() + lat_slack) {
        lateral = lateral || !ReachesPole(lat_knot, wraps_, true, lat_slack);
    }

    // ---- The vertical ------------------------------------------------------

    double vertical = 0.0;
    if (vertical_axis_ >= 0) {
        const std::vector<double>& knot = table_.AxisValues(vertical_axis_);
        vertical = vertical_is_radius_ ? surface_radius_ - depth : depth;

        const double span = knot.back() - knot.front();
        const double slack =
            tolerance_ * (span > 0.0 ? span : std::fabs(knot.back()));
        if (vertical < knot.front() - slack) {
            miss = vertical_is_radius_ ? kGridBelowDeepest
                                       : kGridAboveShallowest;
        } else if (vertical > knot.back() + slack) {
            miss = vertical_is_radius_ ? kGridAboveShallowest
                                       : kGridBelowDeepest;
        }
    }

    // Laterally first: a point off the map has to hear that rather than that it
    // is also below the deepest level, because the two owe the user opposite
    // things and only the first of them is a refusal wherever it happens.
    if (lateral) { miss = kGridOutsideLaterally; }

    // ---- The lookup --------------------------------------------------------

    double coordinate[3];
    double lower[kFields];
    double upper[kFields];

    coordinate[lat_axis_] = lat_deg;
    if (vertical_axis_ >= 0) { coordinate[vertical_axis_] = vertical; }

    coordinate[lon_axis_] = lon_of_run_[west_knot];
    table_.ValueAt(coordinate, lower);
    if (part > 0.0) {
        coordinate[lon_axis_] = lon_of_run_[east_knot];
        table_.ValueAt(coordinate, upper);
    }

    const int fields = table_.FieldCount();
    for (int f = 0; f < fields; f++) {
        value[f] = part > 0.0 ? (1.0 - part) * lower[f] + part * upper[f]
                              : lower[f];
    }

    return miss;
}

GeographicSample GeographicGrid::At(Latitude lat, double lon_deg,
                                    double depth) const {
    double value[kFields];
    GeographicSample out;
    out.miss = Values(lat, lon_deg, depth, value);
    out.vp = vp_field_ >= 0 ? value[vp_field_] : 0.0;
    out.rho = rho_field_ >= 0 ? value[rho_field_] : 0.0;
    if (vs_field_ >= 0) { out.vs = value[vs_field_]; }
    if (qkappa_field_ >= 0) { out.qkappa = value[qkappa_field_]; }
    if (qmu_field_ >= 0) { out.qmu = value[qmu_field_]; }
    return out;
}

GeographicSample GeographicGrid::AtRadius(Latitude lat, double lon_deg,
                                          double r) const {
    return At(lat, lon_deg, surface_radius_ - r);
}

WarningLog GeographicGrid::CheckBand(
    const GeographicBandRequirement& band) const {
    const std::string& path = Path();
    const std::string who = Named(band);
    WarningLog warning;

    // ---- The shear modulus -------------------------------------------------

    if (band.elastic) {
        if (!HasVs()) {
            Invalid(path, who +
                              " is elastic and this file has no `vs` column, so "
                              "nothing decides its shear modulus; add the "
                              "column, or give the band an acoustic material if "
                              "what it holds is fluid");
        }
        const std::size_t fluid = FirstFluidPoint(table_, vs_field_);
        if (fluid < table_.PointCount()) {
            Invalid(path, "`vs` is nought at " + table_.PointName(fluid) +
                              " and " + who +
                              " is elastic; a solid with no rigidity is a fluid "
                              "written as a solid, and it belongs on an "
                              "acoustic band, where the solver solves for a "
                              "potential rather than carrying a shear wave that "
                              "is not there");
        }
    } else if (HasVs()) {
        // Surprising and not ambiguous, which is the whole difference between a
        // warning and a refusal here: the run is the same run without the
        // column, and a user who wrote it meant something by it.
        warning.push_back("the file has a `vs` column and " + who +
                          " is acoustic, so nothing reads it");
    }

    // ---- The two quality factors -------------------------------------------

    if (band.attenuation) {
        if (!HasQkappa()) {
            Invalid(path, who +
                              " attenuates and this file has no `qkappa` "
                              "column, so nothing decides its bulk Q; add the "
                              "column, or turn the attenuation off");
        }
        // Bulk only on an acoustic band, so the shear factor is asked for only
        // where there is a shear wave to attenuate.
        if (band.elastic && !HasQmu()) {
            Invalid(path, who +
                              " attenuates and has a shear modulus, and this "
                              "file has no `qmu` column, so nothing decides its "
                              "shear Q -- which is where a mantle loses almost "
                              "all of its energy; add the column, or turn the "
                              "attenuation off");
        }
    } else if (HasQkappa() || HasQmu()) {
        // One sentence naming whichever of the two is there, rather than one
        // warning per column: the fault is the same fault, and a user sent
        // looking for a `qkappa` column that the file does not carry is a user
        // reading the wrong file.
        const bool pair = HasQkappa() && HasQmu();
        const std::string column =
            pair ? "`qkappa` and `qmu` columns"
                 : (HasQkappa() ? "a `qkappa` column" : "a `qmu` column");
        warning.push_back("the file has " + column + " and " + who +
                          " does not attenuate, so nothing reads " +
                          (pair ? "them" : "it"));
    }

    // ---- How deep the model goes -------------------------------------------

    // Shallower than the band is not the mirror of this and is not checked: a
    // point above the shallowest level takes that level, which is the ruling
    // that lets a mesh with relief read a file starting at sea level. Deeper is
    // the one the format rests on, and stating the band's own range is what
    // turns it from a refusal at whichever quadrature point happened to be
    // evaluated first into two numbers failing to reach each other while the
    // user is still looking at the config.
    if (band.DepthStated() && HasVertical()) {
        const double reach = DeepestDepth();
        const double slack = tolerance_ * std::max(std::fabs(reach), 1.0);
        if (band.deepest_depth > reach + slack) {
            Invalid(path, who + " spans " + Km(band.shallowest_depth) + " .. " +
                              Km(band.deepest_depth) +
                              " km below sea level and the model spans " +
                              Km(ShallowestDepth()) + " .. " + Km(reach) +
                              " km; a band deeper than its model would continue "
                              "the deepest level, and that is an interface "
                              "exactly where the file happens to stop. Cut the "
                              "band at " + Km(reach) +
                              " km and give what is under it a model of its "
                              "own");
        }
    }

    return warning;
}

double GeographicGrid::ShallowestDepth() const {
    if (vertical_axis_ < 0) { return 0.0; }
    const std::vector<double>& knot = table_.AxisValues(vertical_axis_);
    return vertical_is_radius_ ? surface_radius_ - knot.back() : knot.front();
}

double GeographicGrid::DeepestDepth() const {
    if (vertical_axis_ < 0) { return 0.0; }
    const std::vector<double>& knot = table_.AxisValues(vertical_axis_);
    return vertical_is_radius_ ? surface_radius_ - knot.front() : knot.back();
}

Latitude GeographicGrid::SouthEdge() const {
    const double deg = table_.AxisValues(lat_axis_).front();
    return geocentric_latitude_ ? Latitude::Geocentric(deg)
                                : Latitude::Geographic(deg);
}

Latitude GeographicGrid::NorthEdge() const {
    const double deg = table_.AxisValues(lat_axis_).back();
    return geocentric_latitude_ ? Latitude::Geocentric(deg)
                                : Latitude::Geographic(deg);
}

double GeographicGrid::LongitudeOnItsRun(double lon_deg) const {
    const double east = EastOf(lon_deg, lon_west_);
    return lon_west_ + (east > 180.0 ? east - 360.0 : east);
}

namespace {

/// One line of the report: a name, a range, and what the range is in.
void Row(std::ostream& out, const std::string& name, double least,
         double greatest, const std::string& note) {
    std::ostringstream low;
    std::ostringstream high;
    low << std::setprecision(kReportDigits) << least;
    high << std::setprecision(kReportDigits) << greatest;

    out << "  " << std::left << std::setw(8) << name << std::right
        << std::setw(10) << low.str() << " .. " << std::setw(10) << high.str();
    if (!note.empty()) { out << "  " << note; }
    out << "\n";
}

std::string UnitOf(const std::string& field) {
    if (field == "vp" || field == "vs") { return "m/s"; }
    if (field == "rho") { return "kg/m3"; }
    return "";
}

}  // namespace

void WriteGeographicGridReport(std::ostream& out, const GeographicGrid& grid) {
    const ColumnTableReport& report = grid.Table().Report();

    out << report.path << ": ";
    for (std::size_t a = 0; a < report.axes.size(); a++) {
        if (a != 0) { out << " x "; }
        out << report.axes[a].count << " " << report.axes[a].name;
    }
    out << " = " << report.points << " points\n";

    // The longitudes as the run they were read as, not as the two numbers the
    // file happens to write: a region across the date line reports 170 .. 190
    // whichever of the two ways it was written, which is the only reading under
    // which the two are visibly the same model.
    Row(out, "lon", grid.WestEdge(), grid.EastEdge(),
        grid.WrapsInLongitude() ? "wraps" : "");
    // The latitudes as the file wrote them, with the convention it wrote them
    // in beside them: converting them here would print numbers that are in the
    // file nowhere, and the two conventions are 0.19 degrees apart.
    if (grid.GeocentricLatitude()) {
        Row(out, "lat", grid.SouthEdge().Geocentric(),
            grid.NorthEdge().Geocentric(), "geocentric");
    } else {
        Row(out, "lat", grid.SouthEdge().Geographic(),
            grid.NorthEdge().Geographic(), "geographic");
    }

    // Both spellings print both, shallowest first, together with the surface
    // they are measured from: a file built against 6371 km and read under a
    // model that declares something else shifts wholesale and in silence, and
    // this is where it stops being silent.
    if (grid.HasVertical()) {
        const double shallow = grid.ShallowestDepth();
        const double deep = grid.DeepestDepth();
        const double surface = grid.SurfaceRadius();
        std::ostringstream oss;
        oss << std::setprecision(kReportDigits);
        if (grid.VerticalIsRadius()) {
            Row(out, "radius", (surface - shallow) / 1000.0,
                (surface - deep) / 1000.0, "km");
            oss << "            (depth " << shallow / 1000.0 << " .. "
                << deep / 1000.0 << " km below sea level, surface "
                << surface / 1000.0 << " km)\n";
        } else {
            Row(out, "depth", shallow / 1000.0, deep / 1000.0,
                "km below sea level");
            oss << "            (radius " << (surface - shallow) / 1000.0
                << " .. " << (surface - deep) / 1000.0 << " km, surface "
                << surface / 1000.0 << " km)\n";
        }
        out << oss.str();
    } else {
        out << "            (no vertical column, so the model is constant "
               "with depth)\n";
    }

    for (std::size_t f = 0; f < report.fields.size(); f++) {
        Row(out, report.fields[f].name, report.fields[f].min,
            report.fields[f].max, UnitOf(report.fields[f].name));
    }

    if (grid.WrapsInLongitude()) {
        out << "  every longitude is inside the model, and a point past the "
               "outermost latitude takes the pole row\n";
    }
    // The clamping is a ruling rather than an accident, so it is stated where
    // the ranges above are: a mesh with relief reaches above the shallowest
    // level of any file that starts at sea level, and the alternative to
    // continuing that level is refusing every topographic run there is.
    if (grid.HasVertical()) {
        std::ostringstream oss;
        oss << std::setprecision(kReportDigits);
        oss << "  a point above the shallowest level, "
            << grid.ShallowestDepth() / 1000.0
            << " km below sea level, takes that level\n";
        out << oss.str();
    }
    const WarningLog& warning = grid.Warnings();
    for (std::size_t i = 0; i < warning.size(); i++) {
        out << "  warning: " << warning[i] << "\n";
    }
}

void WriteGeographicGridReport(std::ostream& out, const GeographicGrid& grid,
                               const WarningLog& band_warnings) {
    WriteGeographicGridReport(out, grid);
    // Under the same heading and in the same form as the file's own, because a
    // user reading them cannot be expected to care which of the two noticed:
    // both are things about this file that will not stop the run and that
    // nobody would find by looking at the output.
    for (std::size_t i = 0; i < band_warnings.size(); i++) {
        out << "  warning: " << band_warnings[i] << "\n";
    }
}

}  // namespace Geo
}  // namespace SEM
