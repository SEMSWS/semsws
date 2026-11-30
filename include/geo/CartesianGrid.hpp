// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CartesianGrid.hpp
 * @brief The Cartesian reading of a column table: x, y and, in 3D, z
 *
 * `ColumnTable` sorts numbers into a lattice and knows nothing else. This is
 * what those numbers mean when the columns are called `x`, `y` and `z`, and it
 * is the third coordinate system the one table serves -- `lon lat depth` and
 * `lon lat radius` being the other two, in GeographicGrid. There is no new
 * reader here, no second lattice recovery and no second interpolator: the file
 *
 *     columns x y vp vs rho
 *     0     0     3000 1732 2500
 *     ...
 *
 * is the same grammar the geographic files are written in, read by the same
 * code, and the only thing this class adds is what the axes mean.
 *
 * ---- The frame ------------------------------------------------------------
 *
 * The coordinates are the mesh's own, in metres, with no datum and no
 * transformation: `x` is the mesh's first coordinate and `y` its second, which
 * in 2D is the vertical one and in 3D is the second horizontal. That is why
 * this class is so much smaller than GeographicGrid -- there is no pole, no
 * meridian that wraps, no surface radius a file could have been written
 * against, and no ellipticity. A row states where it is and the mesh means the
 * same thing by those numbers.
 *
 * ---- The dimension --------------------------------------------------------
 *
 * One system with `z` optional rather than two systems, so that a file missing
 * a lateral axis is refused for missing `y` rather than for fitting neither of
 * two spellings. The dimension of the file is then how many axes it declares,
 * and whether that is the dimension of the run is a question this class cannot
 * answer -- the mesh is not here -- so CheckDimension is a separate call made
 * where the mesh is known.
 *
 * ---- What is checked ------------------------------------------------------
 *
 * The isotropic columns, by the checks GeographicGrid makes of its own
 * (CheckMaterialPoints, AppendUnitWarnings): a lattice point no material can be
 * is refused by name, and a unit mistake, being a guess, is warned about. A
 * file of anisotropic parameters is left to the material, which checks each
 * point for positive definiteness where it is built.
 */

#ifndef SEM_GEO_CARTESIAN_GRID_HPP
#define SEM_GEO_CARTESIAN_GRID_HPP

#include "geo/ColumnTable.hpp"

#include <string>
#include <vector>

namespace SEM {
namespace Geo {

/// The most value columns a Cartesian model file can declare, and so the size
/// of the stack buffer a lookup fills (it runs once per quadrature point): the
/// isotropic vp, vs, rho, qkappa, qmu, or an anisotropic parameterization's
/// parameters with rho (at most 21 + 1).
const int kCartesianFields = 24;

/**
 * @brief The names a Cartesian model file may use.
 *
 * `vp` and `rho` may not be left out because no material can be built without
 * them. `vs` is required by the elastic side and ignored by the acoustic one,
 * which is a property of the band and not of the file, so it is checked where
 * the band is known rather than here.
 */
ColumnTableFormat CartesianGridFormat();

/**
 * @brief True when @a path is written in the column form this class reads.
 *
 * The first non-blank, non-comment token of a column file is the word
 * `columns`; the reader this replaces began with a line of numbers. So the
 * grammar is decided by the file rather than by the config, which is why
 * `format: grid` keeps its name across the migration and why a directory
 * holding both forms loads.
 *
 * A file that cannot be opened is not this function's to refuse -- it answers
 * false and lets whoever opens it next say so with the message it has.
 */
bool IsColumnFile(const std::string& path);

/**
 * @class CartesianGrid
 * @brief A model on the mesh's own coordinates, as a lattice.
 */
class CartesianGrid {
public:
    /**
     * @param path    the file, read in full and held
     * @param source  how it is read; empty reads it here. The solver passes
     *                ReadOncePerNode, so a node holds one copy and not one per
     *                rank (see GeographicGridOptions::source).
     * @throws std::invalid_argument naming the file and the line, column or
     *         lattice point that made it refuse -- ColumnTable's diagnostics,
     *         unchanged.
     */
    explicit CartesianGrid(const std::string& path,
                           const ColumnTableSource& source = ColumnTableSource());

    /**
     * @brief A file of other value columns: an anisotropic parameterization's
     *        parameters (AnisotropicParameterNames), of which @a required may
     *        not be left out.
     *
     * The axes, the lattice and the interpolation are the same; the checks on
     * vp, vs and rho are the isotropic file's and are not made -- whether an
     * anisotropic medium is physical is the material's to check, point by
     * point (positive definiteness), where it is built.
     */
    CartesianGrid(const std::string& path, const std::vector<std::string>& fields,
                  const std::vector<std::string>& required,
                  const ColumnTableSource& source = ColumnTableSource());

    /// How many coordinate axes the file declares: 2 or 3.
    int Dimension() const { return table_.AxisCount(); }

    /**
     * @brief Refuse a file that cannot fill a mesh of @a dim dimensions.
     *
     * @throws std::invalid_argument when the file's axes are not the mesh's.
     *         A 2D run handed `columns x y z ...` would otherwise read the
     *         first two axes of a volume and call it a section.
     */
    void CheckDimension(int dim) const;

    /// True when the file has a column of this name.
    bool Has(const std::string& field) const;

    /**
     * @brief What was surprising about the file but not wrong.
     *
     * The same channel GeographicGrid has, and for the same reason: sem_geo
     * does not know which rank it is on, and a warning printed 128 times is a
     * warning nobody reads. A unit mistake lives here rather than in a
     * refusal, because "this looks like km/s" is a guess about what the author
     * meant and a guess must not reject a file.
     */
    const std::vector<std::string>& Warnings() const { return warnings_; }

    /// Which slot of the ValueAt buffer this field lands in, or -1.
    int FieldIndex(const std::string& field) const;

    /// How many slots the ValueAt buffer needs; never above kCartesianFields.
    int FieldCount() const { return table_.FieldCount(); }

    /**
     * @brief The model at a point, and where the point fell outside it.
     *
     * @param xyz    the point, in mesh coordinates, x first; only the first
     *               Dimension() entries are read
     * @param value  filled with FieldCount() values, in FieldIndex order
     * @return which axis the point was outside, if any. The value is the
     *         lattice clamped onto its edge either way -- see ColumnTableMiss.
     */
    ColumnTableMiss ValueAt(const double* xyz, double* value) const;

    /// The axis a miss names, as the file spells it.
    const std::string& AxisName(int axis) const { return table_.AxisName(axis); }

    /// Every axis and its range, as one line: `x=[0, 2000], y=[-500, 0]`.
    std::string Extent() const;

    const std::string& Path() const { return table_.Path(); }

    const ColumnTable& Table() const { return table_; }

private:
    ColumnTable table_;
    std::vector<std::string> warnings_;

    /// Where x, y and z landed among the table's axes, -1 for an axis the file
    /// does not declare. The caller passes a point in mesh order and the table
    /// wants it in file order; doing that by name here is what keeps the two
    /// orders from ever having to be assumed equal.
    int axis_of_[3];
};

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_CARTESIAN_GRID_HPP
