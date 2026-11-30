// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ColumnTable.hpp
 * @brief A table of numbers whose rows carry the coordinates they belong to
 *
 * A flat array read in file order has to trust that the first coordinate varies
 * fastest; nested the other way round it loads permuted, and a square grid
 * passes the point count too. So every row repeats its own coordinates and the
 * reader sorts. Row order
 * stops being a concept: shuffled, reversed, or written with the second
 * coordinate varying fastest, the file means the same thing. Recovering the
 * lattice by sorting also makes irregular spacing free, which matters --
 * published models are almost never evenly spaced in depth (24.4, 40, 60, 80,
 * 115, 150, 185, 220 km).
 *
 * One header line says what the columns are, and it is the header row of a
 * spreadsheet and nothing more:
 *
 *     # Upper mantle, my own inversion.
 *
 *     columns  lon lat depth  vp vs rho
 *
 *       130.5   30.5   100000   8100.0   4480.0   3370.0
 *       131.5   30.5   100000   8105.0   4482.0   3371.0
 *       130.5   31.5   100000   8098.0   4479.0   3369.0
 *
 * ---- What it knows about the Earth ---------------------------------------
 *
 * Nothing. `lon`, `depth` and `attribute` are strings the caller handed it, and
 * an axis is a sorted list of numbers with a name on it. That a longitude wraps
 * at the date line, that a radius is measured from a surface, that a latitude
 * has two conventions and stops at the pole -- all of that is GeographicGrid's,
 * and the Cartesian reading of the same file is another caller's again. What is
 * shared is the part that is hard to get right once: the parse, the lattice,
 * the diagnostics and the interpolation.
 *
 * ---- Notation ------------------------------------------------------------
 *
 * Free, because none of it can change what the file means: spaces, tabs and
 * commas all separate; `#` starts a comment anywhere on a line; blank lines and
 * a missing final newline are fine; a trailing carriage return is stripped, and
 * so is a leading byte-order mark, so a file written on Windows reads the same,
 * including on its `columns` line. Header keys may be written in any order.
 *
 * A line whose first token is a number is data. Any other line is a header
 * line, and its first token has to be `columns` or one of the keys the caller
 * declared -- an unknown one is refused rather than skipped, because a typo and
 * a key this reader does not implement yet look exactly alike.
 *
 * ---- Units ---------------------------------------------------------------
 *
 * There are none here. A table is numbers, and what they have to be in is the
 * business of whoever named the columns; the range checks that catch a velocity
 * in km/s live with the names they belong to.
 */

#ifndef SEM_GEO_COLUMN_TABLE_HPP
#define SEM_GEO_COLUMN_TABLE_HPP

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace SEM {
namespace Geo {

/**
 * @brief Relative tolerance two coordinates are the same value within.
 *
 * A coordinate written out to six figures and one recomputed from a formula do
 * not agree bit for bit, and every such pair is a duplicated row or a missing
 * lattice point if the reader believes them. A coordinate written 0.001 degrees
 * from its neighbour, on the other hand, is a different place, and collapsing
 * the two would quietly average two levels of a model into one.
 *
 * The tolerance is therefore relative to the axis's own extent, which separates
 * the two by four orders of magnitude on any grid anyone writes: over a chunk
 * 16 degrees wide, 1e-9 of jitter is 6e-11 of the extent and 1e-3 of a degree
 * is 6e-5 of it. An axis of one value has no extent, and the value's own
 * magnitude is used instead.
 */
constexpr double kColumnTableTolerance = 1e-7;

/**
 * @brief One coordinate system a file may be written in.
 *
 * A file names its columns, not its coordinate system, so the system is read
 * off the names: the columns that appear in some system's `axes` are the
 * coordinates, everything else is a value column, and the coordinates have to
 * fit inside one system. That is what refuses `attribute` beside `lon` and `x`
 * beside `lon` -- neither pair is any one thing -- while `lon lat depth` and
 * `lon lat radius` are two systems rather than one with four axes precisely so
 * that a file carrying both verticals is refused as well.
 *
 * Any subset containing `required` is accepted, so a table constant in one
 * coordinate simply leaves that column out. Where more than one system fits,
 * the first that does wins; they then agree on which columns are axes, which is
 * all a fit decides.
 */
struct ColumnTableSystem {
    /// Every coordinate column the system allows, in the order lookups take
    /// them. This, not the order the file writes them in, is what fixes the
    /// axis order -- a permuted `columns` line must not change a call.
    std::vector<std::string> axes;

    /// Those of `axes` that may not be left out.
    std::vector<std::string> required;
};

/**
 * @brief What the caller will accept in a file.
 *
 * Everything a name can mean is declared here and nothing is inferred: an
 * unlisted column is a refusal naming what was allowed, which is the whole
 * reason the format can afford to be a bare list of names.
 */
struct ColumnTableFormat {
    /// The coordinate systems, most specific first.
    std::vector<ColumnTableSystem> systems;

    /// Every value column allowed. A table with none of them is refused: there
    /// is nothing to interpolate and nothing the caller could have wanted.
    std::vector<std::string> fields;

    /// Those of `fields` that may not be left out.
    std::vector<std::string> required_fields;

    /// Header keys accepted besides `columns`, whose values are handed back
    /// unparsed by HeaderValue -- what they mean is not this reader's business.
    std::vector<std::string> keys;

    /// See kColumnTableTolerance.
    double tolerance = kColumnTableTolerance;
};

/**
 * @brief Where a lookup fell outside the lattice.
 *
 * The table clamps and says so rather than refusing, because it cannot know
 * whether the edge it hit is a real one. Two callers of the same table want
 * opposite things -- a point above the shallowest level of a model continues
 * that level, a point below the deepest one is a reflector nobody asked for --
 * and both are one call plus this struct.
 */
struct ColumnTableMiss {
    /// The first axis, in axis order, whose range the point was outside; -1
    /// when it was inside all of them. First, so a system that declares its
    /// lateral axes before its vertical one hears that a point is outside the
    /// map rather than that it is also too deep.
    int axis = -1;

    /// Past the axis's last value rather than before its first.
    bool above = false;

    /// What was asked for, and the axis value it was clamped onto, so a caller
    /// that refuses can say by how much without going back to the axis.
    double coordinate = 0.0;
    double edge = 0.0;
};

/// One coordinate axis, as the load report states it.
struct ColumnTableAxisReport {
    std::string name;
    int count = 0;
    double first = 0.0;   ///< values are ascending, so this is also the least
    double last = 0.0;    ///< and this the greatest
};

/// One value column, as the load report states it.
struct ColumnTableFieldReport {
    std::string name;
    double min = 0.0;
    double max = 0.0;
};

/**
 * @brief What the file turned out to contain.
 *
 * Printed at load, every time, on rank 0: the errors this format cannot detect
 * are the ones where every number is plausible and the labels are wrong, and a
 * range per column is where a swapped `lon` and `lat` becomes a latitude of 130
 * in front of somebody. Held rather than recomputed, since the caller adds its
 * own reading of it -- depths beside radii, a datum, a latitude convention --
 * and prints the two together.
 */
struct ColumnTableReport {
    std::string path;
    std::size_t points = 0;
    std::vector<ColumnTableAxisReport> axes;
    std::vector<ColumnTableFieldReport> fields;
};

/**
 * @class ColumnTable
 * @brief A lattice recovered from a file of rows, with multilinear lookup.
 *
 * Reading is eager and a table is held for the length of a run. Lookups are
 * const and thread-safe.
 */
class ColumnTable {
public:
    /**
     * @brief Read a table, recover its lattice, and check it.
     *
     * @param path    the file
     * @param format  the names it may use; see ColumnTableFormat
     *
     * Everything is decided here, so that a file which will not do what the
     * user meant fails at load rather than at a quadrature point: no `columns`
     * line, two of them, an unknown header key, an unknown or repeated column
     * name, a row with too few or too many values, a token that is not a
     * number, a value that is NaN or infinite, coordinates that fit no one
     * coordinate system, a coordinate that appears twice, and a lattice with a
     * hole in it. The last is the expensive one to diagnose and the one worth
     * diagnosing: the message names the first absent combination in full, since
     * "1 point missing of 19200" is not something anyone can act on.
     *
     * @throws std::invalid_argument naming the file, and the line where a line
     *         is what is wrong
     */
    ColumnTable(const std::string& path, const ColumnTableFormat& format);

    /**
     * @brief A table another process read, over values it did not copy.
     *
     * @param image   what Image() returned on the process that read the file
     * @param values  PointCount() x FieldCount() values in the order
     *                Values() gives them, owned by somebody else
     * @param keep    held for as long as the table is and released with it;
     *                whatever keeps @a values alive
     *
     * For the caller that reads a model once and shares its values -- one copy
     * per node rather than one per rank, of a table that is 104 MB at one
     * degree. Nothing is checked again: the image is the checked table.
     */
    ColumnTable(const std::vector<char>& image, const double* values,
                std::shared_ptr<const void> keep);

    /// Everything but the values, as the constructor above takes it back.
    std::vector<char> Image() const;

    /// The values, PointCount() x FieldCount() of them, as PointValues()
    /// walks them.
    const double* Values() const { return values_; }

    /// Moved and never copied: the values may be the table's own, and a copy
    /// would point into the one it was copied from.
    ColumnTable(ColumnTable&&) = default;
    ColumnTable& operator=(ColumnTable&&) = default;
    ColumnTable(const ColumnTable&) = delete;
    ColumnTable& operator=(const ColumnTable&) = delete;

    /**
     * @brief Interpolate at a point, multilinearly over the axes.
     *
     * Exact on a lattice point, and exact everywhere for a field that is linear
     * in the coordinates, including on irregularly spaced axes.
     *
     * @param coordinate  AxisCount() values, in axis order
     * @param value       filled with FieldCount() values, in field order
     * @return where the point fell outside, if it did; see ColumnTableMiss
     *
     * Both arrays belong to the caller. This runs once per quadrature point of
     * a mesh, which is where the interface would otherwise spend its time in
     * the allocator.
     *
     * A coordinate outside an axis is clamped onto that axis's edge, so the
     * values written are always defined -- they are the model continued, which
     * is what a caller wants above the top of a grid and what it must refuse
     * below the bottom of one. The return value is how it tells the two apart.
     */
    ColumnTableMiss ValueAt(const double* coordinate, double* value) const;

    /// Number of coordinate axes the file turned out to have, which is the
    /// number the matched system declares less the ones it left out.
    int AxisCount() const { return static_cast<int>(axis_names_.size()); }

    const std::string& AxisName(int axis) const {
        return axis_names_[static_cast<std::size_t>(axis)];
    }

    /// The axis's knots, ascending and unique. Their count and their ends are
    /// the lattice, so a caller checking coverage asks here.
    const std::vector<double>& AxisValues(int axis) const {
        return axis_values_[static_cast<std::size_t>(axis)];
    }

    /// Index of a named axis, or -1 when the file left that column out. The
    /// only way to build the argument to ValueAt, since which axes are present
    /// is a property of the file rather than of the format.
    int AxisIndex(const std::string& name) const;

    int FieldCount() const { return static_cast<int>(field_names_.size()); }

    /// Number of lattice points, which is every combination of the axis values
    /// and so the product of their counts.
    std::size_t PointCount() const {
        return value_count_ / static_cast<std::size_t>(FieldCount());
    }

    /// The FieldCount() values of one lattice point, in field order, as they
    /// are stored: points run with the last axis varying fastest, the order
    /// Offset() gives. For a caller that has to look at all of them -- the
    /// checks a load runs -- this is the whole table in one pass, where
    /// ValueAt would search for each point's own coordinate to arrive back at
    /// the row it started from.
    const double* PointValues(std::size_t point) const {
        return values_ + point * static_cast<std::size_t>(FieldCount());
    }

    /// Where that point is, axis by axis -- "(lon 10, lat 20)" -- the way a
    /// refusal has to state it.
    std::string PointName(std::size_t point) const;

    const std::string& FieldName(int field) const {
        return field_names_[static_cast<std::size_t>(field)];
    }

    /// Index of a named value column, or -1 when the file does not carry it.
    int FieldIndex(const std::string& name) const;

    /// What a header key was given, or empty when the file did not write it.
    /// Unparsed and untrimmed of nothing but the comment and the surrounding
    /// whitespace: what `latitude geocentric` means is the caller's to say.
    const std::string& HeaderValue(const std::string& key) const;

    const ColumnTableReport& Report() const { return report_; }

    const std::string& Path() const { return report_.path; }

private:
    /// Flat index of a lattice point from one index per axis, the last axis
    /// varying fastest -- the order the file is free not to be written in.
    std::size_t Offset(const int* index) const;

    std::vector<std::string> axis_names_;
    std::vector<std::vector<double>> axis_values_;   ///< ascending, unique
    std::vector<std::string> field_names_;

    /// One lattice point after another, all its fields together: in owned_
    /// when this table read the file, in whatever keep_ holds when it did not.
    /// A moved vector keeps its buffer, so the pointer survives a move.
    std::vector<double> owned_;
    const double* values_ = nullptr;
    std::size_t value_count_ = 0;
    std::shared_ptr<const void> keep_;

    std::vector<std::string> header_keys_;
    std::vector<std::string> header_values_;

    ColumnTableReport report_;
};

/**
 * @brief How a caller turns a file into a table.
 *
 * Empty means the constructor: read the file here. sem_geo knows nothing of
 * ranks, so a caller that does -- and wants a model read once per node rather
 * than once per rank -- hands one in through the grid's options.
 */
using ColumnTableSource =
    std::function<ColumnTable(const std::string& path, const ColumnTableFormat& format)>;

/// Refuse any lattice point no material can be: a speed or density that is
/// not positive, a bulk modulus that is not (HasPositiveBulkModulus in the
/// @a dim dimensions the table spans), a quality factor that is not positive.
/// Point by point, naming the point. CartesianGrid and GeographicGrid both run it.
void CheckMaterialPoints(const ColumnTable& table, int dim);

/// A `vp` or `rho` column that tops out below anything on Earth is likely in
/// km/s or g/cm^3: append a warning (it is a guess, so it does not refuse).
void AppendUnitWarnings(const ColumnTable& table, std::vector<std::string>& warnings);

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_COLUMN_TABLE_HPP
