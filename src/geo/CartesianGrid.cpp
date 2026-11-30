// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CartesianGrid.cpp
 * @brief The Cartesian reading of a column table
 */

#include "geo/CartesianGrid.hpp"

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SEM {
namespace Geo {

namespace {

/// The three axis names, in mesh order.
const char* const kAxisNames[3] = {"x", "y", "z"};

/// Enough digits that a coordinate quoted in a message can be found in the
/// file with a text search.
const int kMessageDigits = 12;

std::string Number(double value) {
    std::ostringstream oss;
    oss << std::setprecision(kMessageDigits) << value;
    return oss.str();
}



/// The axes a file declares, listed the way a message wants them.
std::string AxisList(const ColumnTable& table) {
    std::string out;
    for (int a = 0; a < table.AxisCount(); a++) {
        if (a > 0) { out += a + 1 == table.AxisCount() ? " and " : ", "; }
        out += "`" + table.AxisName(a) + "`";
    }
    return out;
}

}  // namespace

ColumnTableFormat CartesianGridFormat() {
    ColumnTableFormat format;

    ColumnTableSystem cartesian;
    cartesian.axes.push_back("x");
    cartesian.axes.push_back("y");
    cartesian.axes.push_back("z");

    // `z` is what a 2D file leaves out, and leaving out anything else is a
    // mistake rather than a dimension: a file on `x` and `z` is a section
    // through a volume that has forgotten to say which one.
    cartesian.required.push_back("x");
    cartesian.required.push_back("y");

    format.systems.push_back(cartesian);

    format.fields.push_back("vp");
    format.fields.push_back("vs");
    format.fields.push_back("rho");
    format.fields.push_back("qkappa");
    format.fields.push_back("qmu");

    format.required_fields.push_back("vp");
    format.required_fields.push_back("rho");
    return format;
}

bool IsColumnFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) { return false; }

    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::string first;
        if (!(words >> first)) { continue; }          // blank
        if (first.empty() || first[0] == '#') { continue; }
        return first == "columns";
    }
    return false;
}

namespace {

ColumnTable Read(const std::string& path, const ColumnTableFormat& format,
                 const ColumnTableSource& source) {
    return source ? source(path, format) : ColumnTable(path, format);
}

}  // namespace

CartesianGrid::CartesianGrid(const std::string& path, const ColumnTableSource& source)
    : table_(Read(path, CartesianGridFormat(), source)) {
    for (int c = 0; c < 3; c++) {
        axis_of_[c] = -1;
        for (int a = 0; a < table_.AxisCount(); a++) {
            if (table_.AxisName(a) == kAxisNames[c]) { axis_of_[c] = a; }
        }
    }

    CheckMaterialPoints(table_, Dimension());
    AppendUnitWarnings(table_, warnings_);
}

namespace {

ColumnTableFormat CartesianFieldsFormat(const std::vector<std::string>& fields,
                                        const std::vector<std::string>& required) {
    ColumnTableFormat format = CartesianGridFormat();
    format.fields = fields;
    format.required_fields = required;
    return format;
}

}  // namespace

CartesianGrid::CartesianGrid(const std::string& path,
                             const std::vector<std::string>& fields,
                             const std::vector<std::string>& required,
                             const ColumnTableSource& source)
    : table_(Read(path, CartesianFieldsFormat(fields, required), source)) {
    if (table_.FieldCount() > kCartesianFields) {
        throw std::invalid_argument(path + ": more value columns than a lookup holds");
    }
    for (int c = 0; c < 3; c++) {
        axis_of_[c] = -1;
        for (int a = 0; a < table_.AxisCount(); a++) {
            if (table_.AxisName(a) == kAxisNames[c]) { axis_of_[c] = a; }
        }
    }
}

void CartesianGrid::CheckDimension(int dim) const {
    if (Dimension() == dim) { return; }
    std::ostringstream oss;
    oss << table_.Path() << ": a " << dim << "D run needs a model on ";
    for (int c = 0; c < dim; c++) {
        if (c > 0) { oss << (c + 1 == dim ? " and " : ", "); }
        oss << "`" << kAxisNames[c] << "`";
    }
    oss << "; this one is on " << AxisList(table_);
    throw std::invalid_argument(oss.str());
}

bool CartesianGrid::Has(const std::string& field) const {
    return FieldIndex(field) >= 0;
}

int CartesianGrid::FieldIndex(const std::string& field) const {
    for (int f = 0; f < table_.FieldCount(); f++) {
        if (table_.FieldName(f) == field) { return f; }
    }
    return -1;
}

ColumnTableMiss CartesianGrid::ValueAt(const double* xyz, double* value) const {
    double point[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < 3; c++) {
        if (axis_of_[c] >= 0) { point[axis_of_[c]] = xyz[c]; }
    }
    return table_.ValueAt(point, value);
}

std::string CartesianGrid::Extent() const {
    std::string out;
    for (int a = 0; a < table_.AxisCount(); a++) {
        const std::vector<double>& knot = table_.AxisValues(a);
        if (a > 0) { out += ", "; }
        out += table_.AxisName(a) + "=[" + Number(knot.front()) + ", " +
               Number(knot.back()) + "]";
    }
    return out;
}

}  // namespace Geo
}  // namespace SEM
