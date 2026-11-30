// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElevationGrid.hpp
 * @brief Elevation on a regular grid, read and interpolated
 *
 * The layout is the one `material.format: grid` already uses in this codebase,
 * with one value per point instead of three or five:
 *
 *     3D:  nx ny            2D:  nx
 *          dx dy                 dx
 *          x0 y0                 x0
 *          h h h ...             h h h ...
 *
 * Values are lexicographic with the first axis fastest -- `index = j * nx + i`
 * -- because that is what `InterpolatingCoefficient2D` documents and a second
 * convention for the same file shape would be a trap rather than a feature.
 *
 * Elevation is in metres, positive up, in the mesh's own coordinates. This is
 * deliberately not a geographic format: converting from ETOPO or GEBCO is a
 * separate step with its own choices of projection and datum, and folding it in
 * here would make every mesh depend on getting those right.
 *
 * Points outside the grid clamp to the nearest edge, as the material grid does.
 * A mesh wider than its topography then continues at the edge elevation rather
 * than falling to zero, which is the lesser of the two wrong answers -- and the
 * reader reports the overhang so it is not silent.
 *
 * The box mesher fits relief with it and smooth_kernel orients its widths by
 * it, so it sits below both.
 */

#ifndef SEM_MESHER_COMMON_ELEVATION_GRID_HPP
#define SEM_MESHER_COMMON_ELEVATION_GRID_HPP

#include <mfem.hpp>

#include <string>
#include <vector>

namespace mesher::common {

using mfem::real_t;

/**
 * @class ElevationGrid
 * @brief A regular grid of elevations, 1D (for a 2D mesh) or 2D (for a 3D one).
 */
class ElevationGrid {
public:
    ElevationGrid() = default;

    /// Read from `path`. `dim` is the *mesh* dimension: 2 wants a 1D profile,
    /// 3 wants a 2D grid. Returns an empty message on success.
    std::string Read(const std::string& path, int dim);

    /// Build directly, for tests and for callers holding their own data.
    /// `values` is lexicographic, first axis fastest.
    void Set(std::vector<real_t> values, int nx, int ny,
             real_t dx, real_t dy, real_t x0, real_t y0);

    /// Elevation at (x, y). `y` is ignored for a 1D profile. Bilinear, or
    /// linear in 1D, clamped outside.
    real_t At(real_t x, real_t y = 0.0) const;

    bool Empty() const { return values_.empty(); }
    int  Nx() const { return nx_; }
    int  Ny() const { return ny_; }
    real_t Dx() const { return dx_; }
    real_t Dy() const { return dy_; }
    real_t X0() const { return x0_; }
    real_t Y0() const { return y0_; }

    /// Smallest and largest elevation present.
    void Range(real_t& lo, real_t& hi) const;

    /// Replace the grid with a Gaussian-smoothed copy of itself, width `sigma`
    /// in metres. A `sigma` at or below half the grid spacing is a no-op and
    /// says so: blurring a grid that is already coarser than the filter asks
    /// only loses relief that was legitimately there.
    ///
    /// Separable, and truncated at three sigma, where a Gaussian has 1.1e-4 of
    /// its peak left.
    /// @return a line describing what was done, for the caller to report.
    std::string Smooth(real_t sigma);

private:
    std::vector<real_t> values_;
    int nx_ = 0, ny_ = 1;
    real_t dx_ = 1.0, dy_ = 1.0, x0_ = 0.0, y0_ = 0.0;
};

}  // namespace mesher::common

#endif  // SEM_MESHER_COMMON_ELEVATION_GRID_HPP
