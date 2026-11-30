// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ColumnTable.cpp
 * @brief Reading a table of rows, recovering its lattice and looking it up
 */

#include "geo/ColumnTable.hpp"
#include "geo/IsotropicSolid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SEM {
namespace Geo {

namespace {

/// The most coordinate axes a lookup interpolates over. Every coordinate
/// system anyone has written down has three; the cap is here because a lookup
/// runs once per quadrature point of a mesh and visits 2^n corners, so the
/// indices and the weights are stack arrays rather than an allocation apiece.
const int kMaxAxes = 6;

/// Enough digits that a coordinate quoted in a refusal can be found in the file
/// with a text search. Six, which is what a stream gives by default, turns a
/// radius of 6371000 into 6.371e+06.
const int kMessageDigits = 12;

[[noreturn]] void Invalid(const std::string& path, const std::string& what) {
    throw std::invalid_argument(path + ": " + what);
}

/// The same, for everything that is wrong with one line rather than with the
/// file: a message that does not say where to look costs the user the search.
[[noreturn]] void Invalid(const std::string& path, int line,
                          const std::string& what) {
    std::ostringstream oss;
    oss << "line " << line << ": " << what;
    Invalid(path, oss.str());
}

/// A token as it can safely be printed back. A file that is not text at all
/// still has to produce a message somebody can read, and half a megabyte of a
/// binary header quoted in full is not one.
std::string Quote(const std::string& token) {
    const std::size_t keep = token.size() < 24 ? token.size() : 24;
    std::string out = "`";
    for (std::size_t i = 0; i < keep; i++) {
        const unsigned char c = static_cast<unsigned char>(token[i]);
        out += (c >= 0x20 && c < 0x7f) ? token[i] : '?';
    }
    out += "`";
    if (keep < token.size()) { out += " (truncated)"; }
    return out;
}

std::string Number(double value) {
    std::ostringstream oss;
    oss << std::setprecision(kMessageDigits) << value;
    return oss.str();
}

std::string Join(const std::vector<std::string>& names, const char* between) {
    std::string out;
    for (std::size_t i = 0; i < names.size(); i++) {
        if (i != 0) { out += between; }
        out += names[i];
    }
    return out;
}

int IndexOf(const std::vector<std::string>& names, const std::string& name) {
    for (std::size_t i = 0; i < names.size(); i++) {
        if (names[i] == name) { return static_cast<int>(i); }
    }
    return -1;
}

bool Contains(const std::vector<std::string>& names, const std::string& name) {
    return IndexOf(names, name) >= 0;
}

/// Spaces, tabs and commas all separate, and so does a carriage return, which
/// is how a file written on Windows reads the same as one typed by hand right
/// down to its `columns` line -- a stray \r there would otherwise make the last
/// column name a name nobody declared.
bool IsSeparator(char c) {
    return c == ' ' || c == '\t' || c == ',' || c == '\r';
}

/// The three bytes an editor on Windows writes in front of a UTF-8 file, and
/// that "CSV UTF-8" is the spelling of in every spreadsheet offering it. They
/// are not a separator and not a comment, so without this the first token of
/// the first line is not `columns` but something invisible with `columns`
/// after it, and the file is refused for the one thing about it that is right.
void StripByteOrderMark(std::string& line) {
    if (line.size() < 3) { return; }
    if (static_cast<unsigned char>(line[0]) == 0xef &&
        static_cast<unsigned char>(line[1]) == 0xbb &&
        static_cast<unsigned char>(line[2]) == 0xbf) {
        line.erase(0, 3);
    }
}

/// Split a line into its tokens. `#` starts a comment anywhere on the line,
/// including after data, so that a row may be annotated where it stands.
void Split(const std::string& line, std::vector<std::string>& token) {
    token.clear();
    std::size_t end = line.find('#');
    if (end == std::string::npos) { end = line.size(); }

    std::size_t i = 0;
    while (i < end) {
        while (i < end && IsSeparator(line[i])) { i++; }
        const std::size_t start = i;
        while (i < end && !IsSeparator(line[i])) { i++; }
        if (i > start) { token.push_back(line.substr(start, i - start)); }
    }
}

/// A token is a number only if the whole of it is one. strtod stops where it
/// stops, so `130.5x` reads back as a longitude of 130.5 and `1.0e` as 1.0, and
/// both are lines somebody wrote by accident and would never see again.
bool ToNumber(const std::string& token, double& out) {
    if (token.empty()) { return false; }
    const char* first = token.c_str();
    char* last = nullptr;
    const double value = std::strtod(first, &last);
    if (last != first + token.size()) { return false; }
    out = value;
    return true;
}

/// What a header line said after its key: handed back as it was written, less
/// the comment and the whitespace around it. What `latitude geocentric` means
/// is the caller's to say, and parsing it here would be this file deciding.
std::string HeaderRest(const std::string& line, std::size_t key_length) {
    std::size_t end = line.find('#');
    if (end == std::string::npos) { end = line.size(); }

    std::size_t i = 0;
    while (i < end && IsSeparator(line[i])) { i++; }
    i += key_length;
    while (i < end && IsSeparator(line[i])) { i++; }
    while (end > i && IsSeparator(line[end - 1])) { end--; }
    return line.substr(i, end - i);
}

/// One point, named axis by axis, the way a refusal has to state it: "1 point
/// missing of 19200" is not something anybody can act on.
std::string Tuple(const std::vector<std::string>& axis_names,
                  const std::vector<std::vector<double>>& axis_values,
                  const int* index) {
    std::string out = "(";
    for (std::size_t a = 0; a < axis_names.size(); a++) {
        if (a != 0) { out += ", "; }
        out += axis_names[a] + " " +
               Number(axis_values[a][static_cast<std::size_t>(index[a])]);
    }
    return out + ")";
}

/**
 * @brief Read the `columns` line: which names are coordinates and which values.
 *
 * The names decide everything and nothing is inferred from them. A name the
 * caller never declared is refused rather than skipped, because a typo and a
 * parameter this reader does not carry yet look exactly alike, and skipping the
 * column loads a model with a field missing and not a word said about it.
 */
void ReadColumns(const std::string& path, int line,
                 const std::vector<std::string>& name,
                 const ColumnTableFormat& format,
                 std::vector<std::string>& axis_names,
                 std::vector<std::string>& field_names,
                 std::vector<int>& column_axis,
                 std::vector<int>& column_field) {
    if (name.empty()) {
        Invalid(path, line, "`columns` names no columns");
    }

    std::vector<std::string> every_axis;
    for (std::size_t s = 0; s < format.systems.size(); s++) {
        const std::vector<std::string>& axes = format.systems[s].axes;
        for (std::size_t a = 0; a < axes.size(); a++) {
            if (!Contains(every_axis, axes[a])) {
                every_axis.push_back(axes[a]);
            }
        }
    }

    std::vector<std::string> found;
    for (std::size_t c = 0; c < name.size(); c++) {
        for (std::size_t d = 0; d < c; d++) {
            // Two columns of one thing is a row that says two things about the
            // same point, and whichever of them wins is invisible afterwards.
            if (name[d] == name[c]) {
                Invalid(path, line,
                        "column " + Quote(name[c]) + " is named twice");
            }
        }
        if (Contains(every_axis, name[c])) {
            found.push_back(name[c]);
            continue;
        }
        if (Contains(format.fields, name[c])) { continue; }
        Invalid(path, line, "unknown column " + Quote(name[c]) +
                                " (coordinates: " + Join(every_axis, ", ") +
                                "; values: " + Join(format.fields, ", ") + ")");
    }

    const ColumnTableSystem* system = nullptr;
    for (std::size_t s = 0; s < format.systems.size(); s++) {
        if (system != nullptr) { break; }
        const ColumnTableSystem& candidate = format.systems[s];
        bool fits = true;
        for (std::size_t a = 0; a < found.size(); a++) {
            if (!Contains(candidate.axes, found[a])) { fits = false; }
        }
        for (std::size_t a = 0; a < candidate.required.size(); a++) {
            if (!Contains(found, candidate.required[a])) { fits = false; }
        }
        if (fits) { system = &candidate; }
    }
    if (system == nullptr) {
        // `depth` beside `radius` lands here, and so do `x` beside `lon` and
        // `attribute` beside `lon`: none of the three is any one thing, and a
        // file that could be read two ways is read the wrong way about half the
        // time and looks like a working model either way.
        std::string allowed;
        for (std::size_t s = 0; s < format.systems.size(); s++) {
            if (s != 0) { allowed += " | "; }
            allowed += Join(format.systems[s].axes, " ");
        }
        Invalid(path, line, "the coordinate columns " + Join(found, ", ") +
                                " are not one coordinate system (" + allowed +
                                ")");
    }

    // From the system rather than from the file: a permuted `columns` line is
    // notation and must not reach the caller as a different order of lookup.
    axis_names.clear();
    for (std::size_t a = 0; a < system->axes.size(); a++) {
        if (Contains(found, system->axes[a])) {
            axis_names.push_back(system->axes[a]);
        }
    }
    if (axis_names.size() > static_cast<std::size_t>(kMaxAxes)) {
        std::ostringstream oss;
        oss << axis_names.size() << " coordinate columns; this reader "
            << "interpolates over at most " << kMaxAxes;
        Invalid(path, line, oss.str());
    }

    field_names.clear();
    for (std::size_t f = 0; f < format.fields.size(); f++) {
        if (Contains(name, format.fields[f])) {
            field_names.push_back(format.fields[f]);
        }
    }
    if (field_names.empty()) {
        Invalid(path, line, "no value columns, so there is nothing to "
                            "interpolate (values: " +
                                Join(format.fields, ", ") + ")");
    }
    for (std::size_t f = 0; f < format.required_fields.size(); f++) {
        if (!Contains(field_names, format.required_fields[f])) {
            Invalid(path, line, "no `" + format.required_fields[f] +
                                    "` column, which may not be left out");
        }
    }

    column_axis.assign(name.size(), -1);
    column_field.assign(name.size(), -1);
    for (std::size_t c = 0; c < name.size(); c++) {
        column_axis[c] = IndexOf(axis_names, name[c]);
        column_field[c] = IndexOf(field_names, name[c]);
    }
}

/**
 * @brief The knots of one axis: its values sorted, the near ones collapsed.
 *
 * A coordinate written out to six figures and one recomputed from a formula do
 * not agree bit for bit, and believing them makes every such pair a duplicated
 * row or a hole in the lattice. A coordinate a thousandth of a degree from its
 * neighbour is a different place, and collapsing those two averages two levels
 * of a model into one and says nothing. The tolerance is therefore relative to
 * the axis's own extent, which separates the two by four orders of magnitude on
 * any grid anybody writes.
 */
std::vector<double> MakeKnots(const std::vector<double>& point,
                              std::size_t axis, std::size_t axes,
                              double tolerance) {
    std::vector<double> sorted;
    sorted.reserve(point.size() / axes);
    for (std::size_t i = axis; i < point.size(); i += axes) {
        sorted.push_back(point[i]);
    }
    std::sort(sorted.begin(), sorted.end());

    // An axis of one value has no extent, so its own magnitude stands in --
    // and it is one value when everything on it lies within the tolerance of
    // one, not only when the numbers are written identically. A model at a
    // single latitude whose rows were computed rather than typed spreads that
    // latitude over a nanodegree, and against a nanodegree of extent a
    // nanodegree of jitter is the whole axis.
    const double extent = sorted.back() - sorted.front();
    const double magnitude =
        std::max(std::fabs(sorted.front()), std::fabs(sorted.back()));
    const double scale = extent > tolerance * magnitude ? extent : magnitude;
    const double tol = tolerance * scale;

    std::vector<double> knot;
    knot.push_back(sorted.front());
    for (std::size_t i = 1; i < sorted.size(); i++) {
        if (sorted[i] - knot.back() > tol) { knot.push_back(sorted[i]); }
    }
    return knot;
}

/// The refusal for a hole in the lattice, which is also what a set of scattered
/// points with no lattice in them comes out as -- there the shape is enormous
/// against the row count and that is the reader saying what it found.
[[noreturn]] void NoRowAt(const std::string& path,
                          const std::vector<std::string>& axis_names,
                          const std::vector<std::vector<double>>& axis_values,
                          const int* index, std::size_t rows) {
    std::ostringstream oss;
    oss << "no row at " << Tuple(axis_names, axis_values, index)
        << ": the coordinates make a ";
    for (std::size_t a = 0; a < axis_values.size(); a++) {
        if (a != 0) { oss << " x "; }
        oss << axis_values[a].size();
    }
    oss << " lattice and the file has " << rows << " rows";
    Invalid(path, oss.str());
}

/// Below this a velocity [m/s] or a density [kg/m^3] is not one: the same
/// model written in km/s or g/cm^3 tops out in the tens.
const double kUnitFloor = 100.0;

}  // namespace

void AppendUnitWarnings(const ColumnTable& table, std::vector<std::string>& warning) {
    // A unit mistake is a guess about what the author meant, so it warns and
    // does not refuse. Sediment and soil have shear velocities of 50 to
    // 150 m/s, so `vs` is not tested at all -- its smallness is a model,
    // not a mistake -- and a file that really is in km/s is caught by `vp`,
    // for which nothing on Earth is under a hundred metres a second.
    const std::vector<ColumnTableFieldReport>& column = table.Report().fields;
    for (std::size_t f = 0; f < column.size(); f++) {
        const std::string& name = column[f].name;
        if (name != "vp" && name != "rho") { continue; }
        if (column[f].max <= 0.0 || column[f].max >= kUnitFloor) { continue; }
        warning.push_back(
            "`" + name + "` reaches only " + Number(column[f].max) +
            (name == "vp" ? ", which is slower than anything on Earth -- is the"
                            " file written in km/s? velocities are in m/s"
                          : ", which is lighter than anything on Earth -- is"
                            " the file written in g/cm3? densities are in"
                            " kg/m3"));
    }
}


/**
 * @brief Every lattice point, checked against what a material can be.
 *
 * Point by point rather than column by column, because `vs` too large for its
 * `vp` is not a range: a file whose vs runs 3500 to 4500 and whose vp runs 4000 to 8000 has
 * both columns in range and a negative bulk modulus somewhere in the middle of
 * it. The point is named in full for the reason a missing lattice point is --
 * "some row has no bulk modulus" is not something anybody can act on.
 */
void CheckMaterialPoints(const ColumnTable& table, int dim) {
    const std::string& path = table.Path();

    const int vp_field = table.FieldIndex("vp");
    const int vs_field = table.FieldIndex("vs");
    const int rho_field = table.FieldIndex("rho");
    const int qkappa_field = table.FieldIndex("qkappa");
    const int qmu_field = table.FieldIndex("qmu");

    // The values of a point are read where they are stored rather than
    // interpolated back out of the table at their own coordinate, which is a
    // binary search per axis and a corner blend to recover a row that is
    // sitting there. A global 1-degree model is 2.6 M points, and the blend is
    // not exactly the identity either: a value that is over its neighbour by
    // less than the corner weights can carry lands back inside the bound it
    // broke.
    for (std::size_t point = 0; point < table.PointCount(); point++) {
        const double* value = table.PointValues(point);

        const double vp = vp_field >= 0 ? value[vp_field] : 1.0;
        const double rho = rho_field >= 0 ? value[rho_field] : 1.0;
        if (vp <= 0.0) {
            Invalid(path, "`vp` is " + Number(vp) + " at " +
                              table.PointName(point) +
                              ", and a material has a speed everywhere");
        }
        if (rho <= 0.0) {
            Invalid(path, "`rho` is " + Number(rho) + " at " +
                              table.PointName(point) +
                              ", and a material has a density everywhere");
        }
        if (vs_field >= 0) {
            const double vs = value[vs_field];
            if (vs < 0.0) {
                Invalid(path, "`vs` is " + Number(vs) + " at " +
                                  table.PointName(point));
            }
            const std::string why =
                vp_field >= 0 ? SolidRefusal(vp, vs, dim) : std::string();
            if (!why.empty()) {
                Invalid(path, why + ", at " + table.PointName(point));
            }
        }
        const int q_field[2] = {qkappa_field, qmu_field};
        const char* q_name[2] = {"qkappa", "qmu"};
        for (int q = 0; q < 2; q++) {
            if (q_field[q] < 0) { continue; }
            const double quality = value[q_field[q]];
            if (quality > 0.0) { continue; }
            // Not zero either: a Q of zero is a wave that has lost all of its
            // energy before it has travelled anywhere, and a model saying there
            // is no attenuation here says so with 9999.
            Invalid(path, std::string("`") + q_name[q] + "` is " +
                              Number(quality) + " at " +
                              table.PointName(point) +
                              ", and a quality factor is positive; a model with "
                              "no attenuation writes 9999");
        }
    }
}

ColumnTable::ColumnTable(const std::string& path,
                         const ColumnTableFormat& format) {
    report_.path = path;

    std::ifstream in(path.c_str());
    if (!in) { Invalid(path, "cannot be opened"); }

    std::vector<std::string> column;      // the names, as the file wrote them
    std::vector<int> column_axis;
    std::vector<int> column_field;
    int columns_line = 0;

    std::vector<double> point;            // rows x axes, in axis order
    std::vector<double> field;            // rows x fields, in field order
    std::vector<int> line_of;

    std::string line;
    std::vector<std::string> token;
    int line_number = 0;
    double number = 0.0;

    while (std::getline(in, line)) {
        line_number++;
        if (line_number == 1) { StripByteOrderMark(line); }
        Split(line, token);
        if (token.empty()) { continue; }

        // A line whose first token is a number is data; anything else is a
        // header line. Nothing else distinguishes them and nothing needs to:
        // no column name is a number and no key is one either.
        if (!ToNumber(token[0], number)) {
            if (token[0] == "columns") {
                if (columns_line != 0) {
                    std::ostringstream oss;
                    oss << "a second `columns` line; the first is on line "
                        << columns_line;
                    Invalid(path, line_number, oss.str());
                }
                columns_line = line_number;
                column.assign(token.begin() + 1, token.end());
                ReadColumns(path, line_number, column, format, axis_names_,
                            field_names_, column_axis, column_field);
                continue;
            }
            // Refused rather than skipped, for the reason an unknown column is:
            // a key this reader does not implement yet and a mistyped one look
            // the same, and one of them changes what the file means.
            if (!Contains(format.keys, token[0])) {
                std::vector<std::string> allowed = format.keys;
                allowed.insert(allowed.begin(), "columns");
                Invalid(path, line_number, "unknown header key " +
                                               Quote(token[0]) + " (allowed: " +
                                               Join(allowed, ", ") + ")");
            }
            if (Contains(header_keys_, token[0])) {
                Invalid(path, line_number,
                        "header key " + Quote(token[0]) + " is given twice");
            }
            header_keys_.push_back(token[0]);
            header_values_.push_back(HeaderRest(line, token[0].size()));
            continue;
        }

        if (columns_line == 0) {
            Invalid(path, line_number,
                    "a row of numbers before the `columns` line, which is what "
                    "says what they are");
        }
        if (token.size() != column.size()) {
            std::ostringstream oss;
            oss << token.size() << " values for " << column.size()
                << " columns (" << Join(column, " ") << ")";
            Invalid(path, line_number, oss.str());
        }

        const std::size_t p0 = point.size();
        const std::size_t f0 = field.size();
        point.resize(p0 + axis_names_.size());
        field.resize(f0 + field_names_.size());
        for (std::size_t c = 0; c < token.size(); c++) {
            if (!ToNumber(token[c], number)) {
                Invalid(path, line_number, Quote(token[c]) +
                                               " is not a number (column " +
                                               Quote(column[c]) + ")");
            }
            if (!std::isfinite(number)) {
                // A NaN spreads to every point the interpolation touches and
                // stops nothing on the way, so the run finishes and the whole
                // seismogram is empty.
                Invalid(path, line_number,
                        Quote(token[c]) + " is not a finite number (column " +
                            Quote(column[c]) + ")");
            }
            if (column_axis[c] >= 0) {
                point[p0 + static_cast<std::size_t>(column_axis[c])] = number;
            } else {
                field[f0 + static_cast<std::size_t>(column_field[c])] = number;
            }
        }
        line_of.push_back(line_number);
    }

    if (columns_line == 0) {
        Invalid(path, "no `columns` line, the one line that says what the "
                      "numbers on each row are");
    }
    if (line_of.empty()) {
        Invalid(path, "`columns` names " + Join(column, " ") +
                          " and no row follows it");
    }

    // ---- The lattice -------------------------------------------------------

    const std::size_t axes = axis_names_.size();
    const std::size_t fields = field_names_.size();
    const std::size_t rows = line_of.size();

    axis_values_.resize(axes);
    for (std::size_t a = 0; a < axes; a++) {
        axis_values_[a] = MakeKnots(point, a, axes, format.tolerance);
    }

    // Every value is at or above its own knot and below the next one, since the
    // knots are the first value of each group and the groups are ascending.
    std::vector<int> index(rows * axes);
    for (std::size_t r = 0; r < rows; r++) {
        for (std::size_t a = 0; a < axes; a++) {
            const std::vector<double>& knot = axis_values_[a];
            const double value = point[r * axes + a];
            const std::size_t above =
                std::upper_bound(knot.begin(), knot.end(), value) -
                knot.begin();
            index[r * axes + a] = static_cast<int>(above) - 1;
        }
    }

    // The sort is what the repeated coordinates are for: after it the order the
    // file was written in has stopped being a concept, and the lattice is a
    // walk over what the sort produced.
    const int* at = index.data();
    std::vector<std::size_t> order(rows);
    for (std::size_t r = 0; r < rows; r++) { order[r] = r; }
    std::sort(order.begin(), order.end(),
              [at, axes](std::size_t a, std::size_t b) {
                  return std::lexicographical_compare(
                      at + a * axes, at + a * axes + axes,
                      at + b * axes, at + b * axes + axes);
              });

    for (std::size_t k = 1; k < rows; k++) {
        const int* before = at + order[k - 1] * axes;
        const int* now = at + order[k] * axes;
        if (!std::equal(now, now + axes, before)) { continue; }
        const int one = line_of[order[k - 1]];
        const int other = line_of[order[k]];
        std::ostringstream oss;
        oss << "the point " << Tuple(axis_names_, axis_values_, now)
            << " is already given on line " << std::min(one, other);
        Invalid(path, std::max(one, other), oss.str());
    }

    // Counting through the lattice beside the sorted rows. The two run together
    // exactly when every point is there once, and where they part is the first
    // point that is not -- which is the one worth naming.
    std::vector<int> want(axes, 0);
    for (std::size_t k = 0; k < rows; k++) {
        const int* now = at + order[k] * axes;
        if (!std::equal(want.begin(), want.end(), now)) {
            NoRowAt(path, axis_names_, axis_values_, want.data(), rows);
        }
        for (std::size_t a = axes; a-- > 0;) {
            if (++want[a] < static_cast<int>(axis_values_[a].size())) { break; }
            want[a] = 0;
        }
    }
    for (std::size_t a = 0; a < axes; a++) {
        if (want[a] != 0) {
            NoRowAt(path, axis_names_, axis_values_, want.data(), rows);
        }
    }

    owned_.assign(rows * fields, 0.0);
    for (std::size_t r = 0; r < rows; r++) {
        const std::size_t offset = Offset(at + r * axes) * fields;
        for (std::size_t f = 0; f < fields; f++) {
            owned_[offset + f] = field[r * fields + f];
        }
    }
    values_ = owned_.data();
    value_count_ = owned_.size();

    // ---- The report --------------------------------------------------------

    report_.points = rows;
    report_.axes.resize(axes);
    for (std::size_t a = 0; a < axes; a++) {
        report_.axes[a].name = axis_names_[a];
        report_.axes[a].count = static_cast<int>(axis_values_[a].size());
        report_.axes[a].first = axis_values_[a].front();
        report_.axes[a].last = axis_values_[a].back();
    }
    report_.fields.resize(fields);
    for (std::size_t f = 0; f < fields; f++) {
        report_.fields[f].name = field_names_[f];
        report_.fields[f].min = field[f];
        report_.fields[f].max = field[f];
    }
    for (std::size_t r = 1; r < rows; r++) {
        for (std::size_t f = 0; f < fields; f++) {
            const double value = field[r * fields + f];
            report_.fields[f].min = std::min(report_.fields[f].min, value);
            report_.fields[f].max = std::max(report_.fields[f].max, value);
        }
    }
}

namespace {

/// The image is a flat run of sizes, numbers and strings, read back in the
/// order it was written. Both ends are this file, so it needs no version.
void Put(std::vector<char>& out, const void* data, std::size_t bytes) {
    const char* p = static_cast<const char*>(data);
    out.insert(out.end(), p, p + bytes);
}

void PutSize(std::vector<char>& out, std::size_t n) { Put(out, &n, sizeof n); }

void PutDouble(std::vector<char>& out, double x) { Put(out, &x, sizeof x); }

void PutString(std::vector<char>& out, const std::string& s) {
    PutSize(out, s.size());
    Put(out, s.data(), s.size());
}

void PutStrings(std::vector<char>& out, const std::vector<std::string>& s) {
    PutSize(out, s.size());
    for (const std::string& one : s) { PutString(out, one); }
}

class ImageReader {
public:
    explicit ImageReader(const std::vector<char>& image) : image_(image) {}

    void Get(void* data, std::size_t bytes) {
        if (bytes > image_.size() - at_) {
            throw std::invalid_argument("a column table image is truncated");
        }
        std::copy(image_.data() + at_, image_.data() + at_ + bytes,
                  static_cast<char*>(data));
        at_ += bytes;
    }
    std::size_t Size() { std::size_t n = 0; Get(&n, sizeof n); return n; }
    double Double() { double x = 0.0; Get(&x, sizeof x); return x; }
    std::string String() {
        std::string s(Size(), '\0');
        Get(&s[0], s.size());
        return s;
    }
    std::vector<std::string> Strings() {
        std::vector<std::string> s(Size());
        for (std::string& one : s) { one = String(); }
        return s;
    }

private:
    const std::vector<char>& image_;
    std::size_t at_ = 0;
};

}  // namespace

std::vector<char> ColumnTable::Image() const {
    std::vector<char> out;
    PutStrings(out, axis_names_);
    PutSize(out, axis_values_.size());
    for (const std::vector<double>& knot : axis_values_) {
        PutSize(out, knot.size());
        Put(out, knot.data(), knot.size() * sizeof(double));
    }
    PutStrings(out, field_names_);
    PutSize(out, value_count_);
    PutStrings(out, header_keys_);
    PutStrings(out, header_values_);
    PutString(out, report_.path);
    PutSize(out, report_.points);
    PutSize(out, report_.axes.size());
    for (const ColumnTableAxisReport& a : report_.axes) {
        PutString(out, a.name);
        PutSize(out, static_cast<std::size_t>(a.count));
        PutDouble(out, a.first);
        PutDouble(out, a.last);
    }
    PutSize(out, report_.fields.size());
    for (const ColumnTableFieldReport& f : report_.fields) {
        PutString(out, f.name);
        PutDouble(out, f.min);
        PutDouble(out, f.max);
    }
    return out;
}

ColumnTable::ColumnTable(const std::vector<char>& image, const double* values,
                         std::shared_ptr<const void> keep)
    : values_(values), keep_(std::move(keep)) {
    ImageReader in(image);
    axis_names_ = in.Strings();
    axis_values_.resize(in.Size());
    for (std::vector<double>& knot : axis_values_) {
        knot.resize(in.Size());
        in.Get(knot.data(), knot.size() * sizeof(double));
    }
    field_names_ = in.Strings();
    value_count_ = in.Size();
    header_keys_ = in.Strings();
    header_values_ = in.Strings();
    report_.path = in.String();
    report_.points = in.Size();
    report_.axes.resize(in.Size());
    for (ColumnTableAxisReport& a : report_.axes) {
        a.name = in.String();
        a.count = static_cast<int>(in.Size());
        a.first = in.Double();
        a.last = in.Double();
    }
    report_.fields.resize(in.Size());
    for (ColumnTableFieldReport& f : report_.fields) {
        f.name = in.String();
        f.min = in.Double();
        f.max = in.Double();
    }
}

ColumnTableMiss ColumnTable::ValueAt(const double* coordinate,
                                     double* value) const {
    const int axes = AxisCount();
    const int fields = FieldCount();

    int lower[kMaxAxes];       // the knot at or below the point
    int step[kMaxAxes];        // 0 on an axis of one knot, 1 on any other
    double weight[kMaxAxes];   // how far from that knot to the next
    ColumnTableMiss miss;

    for (int a = 0; a < axes; a++) {
        const std::vector<double>& knot =
            axis_values_[static_cast<std::size_t>(a)];
        const double x = coordinate[a];

        lower[a] = 0;
        step[a] = 0;
        weight[a] = 0.0;

        if (x < knot.front() || x > knot.back()) {
            // The first axis outside, not the last: a system that declares its
            // lateral axes before its vertical one hears that its point is off
            // the map rather than that it is also below the deepest level.
            if (miss.axis < 0) {
                miss.axis = a;
                miss.above = x > knot.back();
                miss.coordinate = x;
                miss.edge = miss.above ? knot.back() : knot.front();
            }
            if (x > knot.back() && knot.size() > 1) {
                lower[a] = static_cast<int>(knot.size()) - 2;
                step[a] = 1;
                weight[a] = 1.0;
            }
            continue;
        }
        if (knot.size() > 1) {
            std::size_t upper =
                std::upper_bound(knot.begin(), knot.end(), x) - knot.begin();
            if (upper == knot.size()) { upper--; }   // x is the last knot
            lower[a] = static_cast<int>(upper) - 1;
            step[a] = 1;
            weight[a] = (x - knot[upper - 1]) / (knot[upper] - knot[upper - 1]);
        }
    }

    for (int f = 0; f < fields; f++) { value[f] = 0.0; }

    // The 2^n corners of the cell, each weighted by the product of its own
    // share of every axis. A corner of no weight is skipped rather than added,
    // which is also what carries an axis of a single knot: its upper corner
    // has nowhere to step to and never contributes.
    int index[kMaxAxes];
    const int corners = 1 << axes;
    for (int c = 0; c < corners; c++) {
        double w = 1.0;
        for (int a = 0; a < axes; a++) {
            const bool up = ((c >> a) & 1) != 0;
            w *= up ? weight[a] : 1.0 - weight[a];
            index[a] = lower[a] + (up ? step[a] : 0);
        }
        if (w == 0.0) { continue; }
        const std::size_t offset =
            Offset(index) * static_cast<std::size_t>(fields);
        for (int f = 0; f < fields; f++) {
            value[f] += w * values_[offset + static_cast<std::size_t>(f)];
        }
    }
    return miss;
}

int ColumnTable::AxisIndex(const std::string& name) const {
    return IndexOf(axis_names_, name);
}

int ColumnTable::FieldIndex(const std::string& name) const {
    return IndexOf(field_names_, name);
}

const std::string& ColumnTable::HeaderValue(const std::string& key) const {
    static const std::string none;
    const int i = IndexOf(header_keys_, key);
    return i < 0 ? none : header_values_[static_cast<std::size_t>(i)];
}

std::string ColumnTable::PointName(std::size_t point) const {
    std::string out;
    for (std::size_t a = axis_values_.size(); a-- > 0;) {
        const std::vector<double>& knot = axis_values_[a];
        out = axis_names_[a] + " " + Number(knot[point % knot.size()])
            + (out.empty() ? "" : ", ") + out;
        point /= knot.size();
    }
    return "(" + out + ")";
}

std::size_t ColumnTable::Offset(const int* index) const {
    std::size_t flat = 0;
    for (std::size_t a = 0; a < axis_values_.size(); a++) {
        flat = flat * axis_values_[a].size() +
               static_cast<std::size_t>(index[a]);
    }
    return flat;
}

}  // namespace Geo
}  // namespace SEM
