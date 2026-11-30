// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeographicGrid.hpp
 * @brief The spherical reading of a column table: lon, lat and a vertical
 *
 * `ColumnTable` sorts numbers into a lattice and knows nothing else. This is
 * what those numbers mean when the columns are called `lon`, `lat` and `depth`
 * or `radius`, and it is a separate class because every question it answers is
 * one a table cannot: whether 190 and -170 are the same meridian, whether an
 * axis that stops at 89.5 stops at the pole, which of the two latitudes a
 * published model is drawn on, and where the top of the model is.
 *
 * ---- The datum -----------------------------------------------------------
 *
 * `depth` is measured from sea level -- the reference sphere of the model's
 * `SurfaceRadius()`, 6371 km unless a model says otherwise -- in the
 * unstretched frame:
 *
 *     depth = SurfaceRadius() - r,   r taken after EllipticityModel::Remove
 *
 * with three consequences. The file carries *no* ellipticity correction: the
 * mesh point is un-stretched before its depth is taken, so a constant-depth
 * layer becomes a spheroidal shell by itself, and a file corrected in advance
 * is corrected twice and lands 21 km out. A *point* at negative depth is normal,
 * since the mesher writes relief as an offset outward from the reference shell
 * and a node on a 4 km peak is at depth -4000; it reads the shallowest level,
 * and a *level* above the reference sphere is refused. And `radius` is the safer of the two
 * spellings, because a surface radius is settable per model and a file built
 * against 6371 km read under a config declaring something else shifts wholesale
 * and in silence; both are accepted because papers publish depth, and the load
 * report prints depth, radius and the reference radius together so that a
 * mismatch is visible rather than inferred.
 *
 * This is not the datum a station uses. `PlaceGeographicOnTheGround` puts a
 * receiver's depth below the mesh's free surface, because "borehole, 100 m"
 * means 100 m below the ground it stands on, while "at 100 km depth" means a
 * layer of the Earth. The two must not be merged, so no message here prints a
 * bare "depth": it is depth below sea level, spelled out.
 *
 * ---- Its header keys -----------------------------------------------------
 *
 *     latitude  geocentric      # `geographic` by default, and by convention
 *
 * Every dataset drawn on a map is indexed geographically and that is what the
 * default has to be, but a model resampled from a mesh or published by a
 * normal-mode code is not, and the two differ by 0.1924 degrees at latitude 45
 * -- 21.4 km on the ground, always towards the equator. The file states it
 * because the convention belongs to the file and not to the run: a config that
 * names the same model twice cannot then describe it two ways.
 */

#ifndef SEM_GEO_GEOGRAPHIC_GRID_HPP
#define SEM_GEO_GEOGRAPHIC_GRID_HPP

#include "geo/ColumnTable.hpp"
#include "geo/GeoConstants.hpp"
#include "geo/GeoCoords.hpp"

#include <iosfwd>
#include <string>
#include <vector>

namespace SEM {
namespace Geo {

/**
 * @brief What a file said that was accepted and is probably not what was meant.
 *
 * One sentence per line, in the order they were noticed. A list of strings and
 * nothing more, because the two things that would make it more than that are
 * both wrong here.
 *
 * It is not a stream. sem_geo has no idea which rank it is on, and a warning
 * printed 128 times is a warning nobody reads, so a warning is data and the
 * caller that knows the rank does the printing -- the same division
 * WriteMeshProvenance makes for the same reason.
 *
 * And it is not a member of one class. Two of the rulings this format owes the
 * user -- a `vs` column on an acoustic band, Q columns with attenuation off --
 * are not about the file at all: they are about the band the file is being
 * asked to fill, which is settled long after the load, by a caller holding a
 * const grid that four other coefficients share and that no band may write to.
 * Those come out of CheckBand as a log of their own, and the report prints the
 * file's and the band's together so that a person reads one block and not two.
 */
using WarningLog = std::vector<std::string>;

struct GeographicGridOptions {
    /// The radius `depth` is measured down from [m]. Comes from the run's own
    /// `RadialModel1D::SurfaceRadius()`; the default is only right when there
    /// is no model to ask.
    double surface_radius = kEarthRadius;

    /// See kColumnTableTolerance.
    double coordinate_tolerance = kColumnTableTolerance;

    /// The value columns a file may carry, and those it must, in place of
    /// the isotropic `vp vs rho qkappa qmu` (`vp` and `rho` required) when
    /// non-empty: an anisotropic solid's parameters, by name. The checks on
    /// a column's values apply to the columns they name and so do not change
    /// for the isotropic set; an anisotropic medium's own check is its
    /// material's, at every quadrature point.
    std::vector<std::string> fields;
    std::vector<std::string> required_fields;

    /// How the file is read; empty reads it here. The solver passes one that
    /// reads it once per node and shares the values (ReadOncePerNode).
    ColumnTableSource source;
};

/**
 * @brief What a lookup did with a point that was not inside the grid.
 *
 * Four answers rather than a bool, because the caller's response differs for
 * each and only the caller knows the band, the point and the mesh.
 */
enum GeographicMiss {
    /// Inside, or close enough to an edge that the rulings below apply.
    kGridInside = 0,

    /// Outside in longitude or latitude. The values are the edge of the model
    /// continued sideways, which is not a model of anywhere, so a caller that
    /// evaluates a mesh has to refuse and name the point: a grid short of its
    /// band laterally is the one coverage failure that a plausible-looking
    /// wavefield would otherwise hide.
    kGridOutsideLaterally,

    /// Above the shallowest level, and clamped onto it. Ruled acceptable and
    /// reported rather than refused: continuing the topmost level introduces no
    /// discontinuity, and a mesh with relief routinely reaches above a file
    /// that starts at depth zero.
    kGridAboveShallowest,

    /// Below the deepest level, and clamped onto it. Ruled a refusal, because
    /// continuing the bottom level puts an interface where the file stops and
    /// that is a reflector nobody asked for. The caller names the band and both
    /// depth ranges -- see ShallowestDepth() and DeepestDepth().
    kGridBelowDeepest
};

/// What a lookup found. Fields the file does not carry are left at zero; ask
/// the grid, not the sample, which those are.
struct GeographicSample {
    double vp = 0.0;      ///< [m/s]
    double vs = 0.0;      ///< [m/s]
    double rho = 0.0;     ///< [kg/m^3]
    double qkappa = 0.0;
    double qmu = 0.0;

    GeographicMiss miss = kGridInside;
};

/**
 * @brief What one band needs of a model, for GeographicGrid::CheckBand.
 *
 * A model file is not right or wrong on its own. `vs` is a column an elastic
 * band cannot do without and one an acoustic band never reads; the same two Q
 * columns are what decides the attenuation in a run that has it and dead weight
 * in a run that has not. The grid cannot tell which it is serving -- a file
 * carries no physics, and one file legitimately fills several bands of
 * different ones -- so the band has to say, and this is it saying.
 *
 * Everything here is something the caller knows before it has looked at a mesh,
 * which is the point: a file that cannot fill the band it was given stops the
 * run while the config is still what the user is looking at. What cannot be
 * settled this early is whether the mesh reaches outside the model laterally --
 * that depends on the mesh and is refused at the quadrature point that does it,
 * by GeographicModelCoefficient.
 */
struct GeographicBandRequirement {
    /**
     * @brief How a refusal names the band, e.g. "attribute 5".
     *
     * There is nothing else to name it by. The file is the same file for every
     * band that reads it, so a message quoting only the path tells a user with
     * five entries which one to look at with a probability of one in five.
     */
    std::string band;

    /**
     * @brief The band carries a shear modulus.
     *
     * True for an elastic material and false for an acoustic one, and it
     * decides three of the rulings. An elastic band whose file has no `vs`
     * column has one modulus where it needs two, and is refused naming the
     * column it wants. An elastic band whose `vs` is zero somewhere is a fluid
     * written as a solid with no rigidity, and is refused too: the fluid
     * belongs on an acoustic band, where the solver solves for a potential
     * instead of pretending. An acoustic band whose file *has* a `vs` column is
     * accepted with a warning -- nothing reads it, which is surprising and not
     * ambiguous, and the costs of the two are not the same.
     */
    bool elastic = true;

    /**
     * @brief The run attenuates.
     *
     * The band then needs `qkappa`, and `qmu` as well when it is elastic --
     * acoustic attenuation is bulk only, which is why this is not a third flag.
     * Without them nothing decides Q and the run is refused; with them and no
     * attenuation they are a warning, since the columns are then read by
     * nobody.
     */
    bool attenuation = false;

    /**
     * @brief The depth range the band occupies [m below sea level].
     *
     * Shallowest first, and in the file's own datum rather than as radii,
     * because the refusal prints the band's range and the model's beside each
     * other and a message with a radius on one line and a depth on the next is
     * one nobody can compare.
     *
     * Stating it is what turns the deepest ruling from a refusal at some
     * quadrature point somewhere into one at load: a model that stops at 220 km
     * under a band that reaches 400 is not a mesh-dependent accident but an
     * arithmetic fact about two numbers, and the user should hear it before the
     * mesh is read. The coefficient still refuses at the point as well, because
     * a caller that does not know its band's extent leaves this empty.
     */
    double shallowest_depth = 0.0;
    double deepest_depth = 0.0;

    /// Whether the range above was filled in. A band of no thickness is not a
    /// band, so the degenerate case is free to mean "not stated".
    bool DepthStated() const { return deepest_depth > shallowest_depth; }
};

/**
 * @class GeographicGrid
 * @brief A tomographic model on a lon/lat/depth lattice.
 *
 * Reading is eager -- a 1 degree global model at 40 levels is 2.6 M rows and
 * 117 MB of text, 104 MB once read -- so a run holds one and shares it, and
 * the solver holds one per node rather than one per rank (see
 * GeographicGridOptions::source).
 * Lookups are const and thread-safe.
 */
class GeographicGrid {
public:
    /**
     * @brief Read a model and make the spherical sense of it.
     *
     * The columns are `lon`, `lat` and either `depth` or `radius`, in any
     * order, with any of `vp`, `vs`, `rho`, `qkappa`, `qmu` beside them. `vp`
     * and `rho` are required because no material can be built without them;
     * which of the rest a band needs is the band's business and is checked
     * where the band is known.
     *
     * Refused here, on the whole table, so that nothing survives to a
     * quadrature point: a latitude outside +-90, whose message suggests the
     * lon/lat swap it almost always is; a level above the surface (a radius
     * past it, a negative depth) or past the centre; a non-positive `vp` or
     * `rho`, a bulk modulus that is not positive, a non-positive Q. A unit mistake is *not*
     * refused, because "this looks like km/s" is a guess about what the author
     * meant: a velocity near 8 rather than 8000, a density near 3.4, depths or
     * radii in kilometres are warned about, and the warnings are in the report.
     *
     * @throws std::invalid_argument naming the file, and the line where a line
     *         is what is wrong
     */
    explicit GeographicGrid(const std::string& path,
                            const GeographicGridOptions& options =
                                GeographicGridOptions());

    /**
     * @brief The model at a point, trilinearly interpolated.
     *
     * @param lat    carrying its own frame, which is why it is not a double;
     *               converted to the file's convention here
     * @param lon_deg  any longitude; folded onto the grid's own run
     * @param depth  metres below sea level, negative above it
     *
     * Always returns values. `miss` says whether they are a reading of the
     * model or the model continued past its edge, and what the caller owes the
     * user in each case; see GeographicMiss.
     */
    GeographicSample At(Latitude lat, double lon_deg, double depth) const;

    /**
     * @brief The same, at a radius in the unstretched frame [m].
     *
     * Exists so that a caller holding a mesh point does not restate the datum:
     * `SurfaceRadius() - r` written at the call site is one more place for a
     * model whose surface is not 6371 km to be read against the wrong one.
     */
    GeographicSample AtRadius(Latitude lat, double lon_deg, double r) const;

    /**
     * @brief Every column at a point, as At() reads them, in the file's
     *        column order (FieldIndex). @a out holds FieldCount() values;
     *        the return is At()'s `miss`.
     */
    GeographicMiss Values(Latitude lat, double lon_deg, double depth,
                          double* out) const;

    /// The column of a value, or -1 when the file does not carry it.
    int FieldIndex(const std::string& name) const { return table_.FieldIndex(name); }
    int FieldCount() const { return table_.FieldCount(); }

    /**
     * @brief Check the model against what a band needs of it.
     *
     * Everything the load could not decide, decided here, where the physics of
     * the band is known: an elastic band with no `vs` column, refused naming
     * the modulus it is missing; an elastic band whose `vs` is zero, refused
     * naming the first point at which it is and saying that a fluid belongs on
     * an acoustic band; a run that attenuates with no `qkappa`, or no `qmu`
     * under a band that has a shear modulus, refused because nothing then
     * decides Q; and a band that reaches deeper than the model does, refused
     * naming the band and both depth ranges, whenever the band stated its own.
     *
     * Accepted and returned as warnings: a `vs` column an acoustic band will
     * never read, and Q columns a run without attenuation will never read. Both
     * are files that say more than the run needs, which is not the same fault
     * as a file that says nothing about what it needs.
     *
     * Called once per band and not once per field: the answer is the same five
     * times over, and a warning printed five times is one nobody reads. The
     * caller prints them with the load report, which is where a person is
     * already looking --
     *
     *     WriteGeographicGridReport(out, grid, grid.CheckBand(band));
     *
     * so that forgetting the report and forgetting the check are the same
     * mistake rather than two.
     *
     * @throws std::invalid_argument naming the file and the band
     */
    WarningLog CheckBand(const GeographicBandRequirement& band) const;

    /// Whether the file carries the column. `vp` and `rho` always do.
    bool HasVs() const { return vs_field_ >= 0; }
    bool HasQkappa() const { return qkappa_field_ >= 0; }
    bool HasQmu() const { return qmu_field_ >= 0; }

    /// Whether it has a vertical axis at all. A model with neither `depth` nor
    /// `radius` is constant with depth, which is a legitimate thing to write
    /// and never reports kGridBelowDeepest.
    bool HasVertical() const { return vertical_axis_ >= 0; }

    /// It was written in `radius`, so the report prints that as its own column
    /// and the depths below are derived. Nothing else depends on it.
    bool VerticalIsRadius() const { return vertical_is_radius_; }

    /// The file's own latitude convention, as its `latitude` key set it.
    bool GeocentricLatitude() const { return geocentric_latitude_; }

    /**
     * @brief Whether the grid closes on itself in longitude.
     *
     * True when the span between the westernmost and easternmost column plus
     * one more step reaches 360 degrees -- i.e. when the missing gap is exactly
     * the one cell that would join the two ends. That is the only case in which
     * a longitude anywhere on the planet is inside the model, and it is also
     * the condition under which the poles are clamped rather than refused: a
     * global grid on cell centres stops at +-89.5 and every mesh node above
     * that is inside the model's domain, while a regional grid's northern edge
     * is a real edge and a point beyond it is outside the map.
     */
    bool WrapsInLongitude() const { return wraps_; }

    /// Shallowest and deepest level [m below sea level]. Both are zero when
    /// there is no vertical axis; ask HasVertical() first. A coverage check
    /// against a band asks here, and the plan's ruling is that a band reaching
    /// deeper than the model is refused while one reaching shallower is not.
    double ShallowestDepth() const;
    double DeepestDepth() const;

    /// The lateral extent, in the file's own latitude convention as carried by
    /// the type. A point outside it is kGridOutsideLaterally unless the grid
    /// wraps, and this is what the refusal quotes.
    Latitude SouthEdge() const;
    Latitude NorthEdge() const;

    /**
     * @brief The longitudes of the western and eastern edges [deg].
     *
     * As a run, not as a pair of normalised numbers: a region across the date
     * line written `170 ... 190` and the same region written `170 ... 180,
     * -180 ... -170` are one model, and both report 170 and 190. The east edge
     * may therefore exceed 180, and on a grid that wraps the two are 360 apart
     * and neither is an edge of anything.
     */
    double WestEdge() const { return lon_west_; }
    double EastEdge() const { return lon_west_ + lon_span_; }

    /**
     * @brief The same longitude, written on that run [deg].
     *
     * A point arrives from a mesh normalised into (-180, 180] and the edges
     * above are a run that may reach past it, so on a model across the date
     * line the two are 360 apart over half the axis: a point five degrees east
     * of an eastern edge at 190 is -165, and a message quoting the two beside
     * each other tells the user their mesh is a third of the planet away from
     * a model it is five degrees outside of. Anything that prints a longitude
     * next to WestEdge() or EastEdge() asks here first.
     *
     * Folded onto the half turn either side of the western edge rather than
     * eastward from it, because a point three degrees west of the model is
     * three degrees west of it and not 357 east.
     */
    double LongitudeOnItsRun(double lon_deg) const;

    /// The radius depth is measured from [m], as it was supplied.
    double SurfaceRadius() const { return surface_radius_; }

    /**
     * @brief What the file said that was accepted but is probably not meant.
     *
     * The file's own, noticed at the load and fixed for the run: depth in
     * kilometres, and the 360 polar values of a global grid disagreeing with
     * each other. What a *band* has to say about the same file is not here and
     * cannot be -- see CheckBand and WarningLog.
     */
    const WarningLog& Warnings() const { return warnings_; }

    /// The lattice underneath, for a caller that wants the ranges column by
    /// column rather than the readings above.
    const ColumnTable& Table() const { return table_; }

    const std::string& Path() const { return table_.Path(); }

private:
    ColumnTable table_;

    int lon_axis_ = -1;
    int lat_axis_ = -1;
    int vertical_axis_ = -1;

    int vp_field_ = -1;
    int vs_field_ = -1;
    int rho_field_ = -1;
    int qkappa_field_ = -1;
    int qmu_field_ = -1;

    bool vertical_is_radius_ = false;
    bool geocentric_latitude_ = false;
    bool wraps_ = false;

    /// The longitude axis as one ascending run rather than as a set: the file's
    /// values are folded into (-180, 180], sorted, and then re-anchored at the
    /// widest gap between neighbours and unwrapped eastward from there. Without
    /// that, a region written across the date line comes back as two blocks at
    /// opposite ends of the axis with the whole Pacific interpolated across the
    /// hole between them.
    double lon_west_ = 0.0;
    double lon_span_ = 0.0;

    /// That run itself, ascending and unwrapped eastward from lon_west_, beside
    /// the longitude each of its knots is written as in the table. A lookup
    /// needs both: the run is what a query is placed on, and the table's own
    /// number is what it has to be asked for -- on a grid across the date line
    /// the two differ by 360 on half the axis, and the pair is what makes
    /// `170 ... 190` and `170 ... 180, -180 ... -170` one model.
    std::vector<double> lon_run_;
    std::vector<double> lon_of_run_;

    double surface_radius_ = kEarthRadius;

    /// See kColumnTableTolerance. Held because a lookup asks it too: a point on
    /// the eastern edge of a chunk is an edge and not a miss, and which of the
    /// two it is decides whether the caller refuses a legitimate mesh.
    double tolerance_ = kColumnTableTolerance;

    WarningLog warnings_;
};

/**
 * @brief Print what was loaded.
 *
 * Counts and ranges per axis, minimum and maximum per field, the latitude
 * convention, the depths and the radii together with the reference radius, the
 * clamping a lookup outside the grid will do, and the warnings. Printed on rank
 * 0 every time, because this is where the errors
 * the format cannot detect -- a swapped lon and lat near the equator, a model
 * read against the wrong surface -- become visible to a person.
 *
 * Takes a stream, as WriteMeshProvenance does, so that the rank guard stays
 * with the caller that owns it.
 */
void WriteGeographicGridReport(std::ostream& out, const GeographicGrid& grid);

/**
 * @brief The same, with what a band's own check had to say about the file.
 *
 * A band's warnings are about this file and belong under its heading, not in a
 * second block somewhere further down the log where the reader has to work out
 * which of three models they refer to. An overload rather than a defaulted
 * argument so that the two-argument call above stays exactly the function it
 * was for the callers that have no band -- the tools that print a model file.
 */
void WriteGeographicGridReport(std::ostream& out, const GeographicGrid& grid,
                               const WarningLog& band_warnings);

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_GEOGRAPHIC_GRID_HPP
