// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GmtGrid.hpp
 * @brief Read a published elevation grid in GMT's netCDF-classic form
 *
 * ETOPO1, GEBCO and most other relief products are distributed as a netCDF
 * file holding one array. The classic (CDF-1) container is a fixed header
 * followed by the arrays laid out contiguously, so reading it needs no library
 * -- a few hundred lines against the published format description, and none of
 * the dependency that carrying netCDF for one array would mean.
 *
 * What does need care is that these grids are far finer than the mesh. ETOPO1
 * samples every 1.85 km; a whole Earth at 0.02 Hz places its free-surface
 * nodes 39 km apart, so each node stands for about 445 samples. Asking the
 * grid for the value *at* the node throws away 444 of them and picks the
 * survivor by where the node happened to land -- a peak is captured or missed
 * by luck, and the answer changes when the mesh does.
 *
 * SPECFEM's answer is to ship the data pre-smoothed over a fixed seven-sample
 * window, about 50 km, chosen once and unrelated to the mesh being built. That
 * is the same operation with the window hidden and detached from the thing
 * that should set it. Here the window comes from the mesh -- from the target
 * frequency, the velocity model and the element order, which are what fix the
 * node spacing -- and it is reported with them.
 *
 * Two ways in, and which one is used is a property of the request rather than
 * a setting:
 *
 *   - a box smaller than the grid is read by seeking, at full resolution;
 *   - a reduction to a coarser cell is a single sequential pass, so the memory
 *     is the output grid and never the input. That is what keeps a 7.5 GB
 *     15-arc-second grid usable on a machine that could not hold it.
 */

#ifndef SEM_MESH_GMT_GRID_HPP
#define SEM_MESH_GMT_GRID_HPP

#include "mesher/sphere/GriddedSurface.hpp"

#include "geo/EllipticityModel.hpp"

#include <mfem.hpp>

#include <cmath>
#include <string>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/// What a grid file says about itself, read from its header alone.
struct GmtGridInfo {
    int n_lon = 0;
    int n_lat = 0;
    double lon_min = 0.0, lon_max = 0.0;
    double lat_min = 0.0, lat_max = 0.0;
    double d_lon = 0.0, d_lat = 0.0;

    /// Byte offset and element width of the elevation array.
    long long z_offset = 0;
    int z_bytes = 0;
    bool z_is_float = false;

    /// True when the first row is the southernmost, which is what GMT writes.
    bool south_first = true;

    /**
     * @brief Grid-line registered, i.e. samples sit *on* the bounding parallels
     *        and meridians rather than at cell centres.
     *
     * Half a cell (927 m at one arc minute) on a steep slope is a large
     * elevation error, so the registration is read, not assumed. Decided by
     * `SamplesSitOnTheBounds` below.
     */
    bool grid_line_registered = true;

    std::string title;   ///< whatever the file calls itself
    std::string source;  ///< path, for the report
};

/**
 * @brief Whether a bound lies on the cell lattice rather than half a cell off.
 *
 * Registration is about where the samples sit, not how many there are, so it
 * has to be read off a bound. A grid-line registered grid puts its samples ON
 * the bounds, so a bound is a whole number of cells from the meridian or the
 * equator; a cell-registered one puts them at cell centres, exactly half a
 * cell off -- -180 + d/2 against -180.
 *
 * Assumes the grid's origin is on the cell lattice, which every GMT product
 * this reads is. A regional cut whose bounds are arbitrary is reported as
 * whichever it is nearer, and the flag is a report line rather than an input
 * to any number.
 */
inline bool SamplesSitOnTheBounds(double bound, double cell) {
    if (!(cell > 0.0)) { return true; }
    const double cells = bound / cell;
    return std::fabs(cells - std::round(cells)) < 0.25;
}

/// Read the header. Cheap: no elevation data is touched.
/// @throws std::runtime_error if the file is not netCDF-classic or has no
///         two-dimensional array to read
GmtGridInfo InspectGmtGrid(const std::string& path);

/// How a grid finer than the mesh is brought down to it.
enum class GridReduction {
    kPoint,    ///< nearest sample. Reproducible only for a fixed mesh
    kArea,     ///< mean over the samples inside the output cell. The default
    kMax,      ///< largest inside the cell; for asking what the mesh discards
    kMin,      ///< smallest; the same question for bathymetry
    kGaussian  ///< weighted by a Gaussian of `sigma_deg`; the mesh sets it
};

const char* GridReductionName(GridReduction r);

struct GmtGridRequest {
    /// Box to read. Leave at the defaults to take the whole grid. On a grid
    /// round the whole globe the longitudes may run past +-180, as a chunk
    /// over the date line has them, and are read from the other side.
    double lat_min = -90.0, lat_max = 90.0;
    double lon_min = -180.0, lon_max = 180.0;

    /**
     * @brief Output cell size [deg]. Zero keeps the file's own resolution.
     *
     * Set it from the mesh: the free-surface node spacing is the element width
     * divided by the geometry order, and sampling finer than that is sampling
     * something the mesh cannot carry.
     */
    double cell_deg = 0.0;

    GridReduction reduction = GridReduction::kArea;

    /**
     * @brief Gaussian width [deg] for kGaussian.
     *
     * Derived from the mesh -- points per wavelength at the largest node gap,
     * low-passed to a stated residual -- not chosen. Once the field is band
     * limited to what the elements carry, reading it from a grid rather than
     * at the nodes costs nothing: there is nothing between the samples for
     * the interpolation to miss.
     */
    double sigma_deg = 0.0;

    /// Radius the surface replaces [m], and a scale applied to every value.
    double nominal_radius = 6371000.0;
    double scale = 1.0;
};

/// What the read actually did, for the mesh report.
struct GmtGridReport {
    GmtGridInfo info;
    int out_n_lat = 0, out_n_lon = 0;
    double out_d_lat = 0.0, out_d_lon = 0.0;
    GridReduction reduction = GridReduction::kArea;
    long long samples_read = 0;
    double samples_per_cell = 0.0;   ///< mean; one or below means no reduction
    double relief_min = 0.0, relief_max = 0.0;

    /**
     * @brief The range of the samples before they were reduced.
     *
     * What the smoothing took out, which the tool could not say: it reported
     * the relief that survived and nothing about the relief that did not, so a
     * filter wide enough to flatten a range read exactly like one that had
     * nothing to flatten. Free -- the samples pass through the same streaming
     * loop either way.
     */
    double raw_min = 0.0, raw_max = 0.0;
    bool streamed = false;           ///< reduced in one pass rather than sought
};

/**
 * @brief Read @a path into a surface, reducing it to the requested cell.
 *
 * @throws std::runtime_error if the file cannot be read or the box lies
 *         outside it
 */
GriddedSurface ReadGmtGrid(const std::string& path,
                           const GmtGridRequest& request,
                           GmtGridReport& report);

/// One block of text for the plan file: what was read, how it was reduced, and
/// the numbers that decided the reduction.
/// Amplitude the filter leaves at the shortest surviving wavelength. Not a
/// setting: moving it moves the wavelength that survives, which is what
/// `points_per_wavelength` already says, and two knobs on one filter leave
/// each of them meaning less than it says.
constexpr double kFilterResidual = 0.01;

/**
 * @brief Largest gap between the geometry nodes of a degree-p basis.
 *
 * In units of the element, so multiplying by an element width gives the node
 * spacing. GLL nodes cluster at the ends, so this is the middle gap and not
 * `1/p`: 1.000, 0.500, 0.327, 0.216 at orders 1, 2, 4, 6.
 *
 * Public because an internal interface is smoothed by the same rule as the
 * free surface and has to reach the same number, and because it is the one
 * place the geometry order enters the filter.
 */
double WidestNodeGap(int geometry_order);

/**
 * @brief The Gaussian width that leaves relief the nodes can carry [m].
 *
 *     lambda = points_per_wavelength x node_spacing
 *     sigma  = sqrt(ln(1/kFilterResidual)) / (pi sqrt2) x lambda
 *
 * Separated out so that the free surface and an internal interface cannot
 * drift apart: both call this, and a number quoted in one place means the
 * same thing in the other.
 */
double FilterSigmaForNodeSpacing(double node_spacing,
                                 double points_per_wavelength);

/**
 * @brief The Gaussian width a surface's relief has to be smoothed to [m].
 *
 * Settled by what the mesh's geometry can represent, and that is its node
 * spacing: a degree-p patch on elements of width W holds the shape at nodes
 * `W * largest_gap` apart, so everything shorter is removed. One criterion.
 *
 *     spacing = largest gap between geometry nodes x mean element width
 *     lambda  = points_per_wavelength x spacing
 *     sigma   = sqrt(ln(1/residual)) / (pi sqrt2) x lambda
 *
 * Nothing here reads the wave field. Whether a shape can be drawn and whether
 * a wave is resolved are different questions.
 *
 * The gap is the largest one and comes from the basis. GLL nodes cluster at
 * the ends, so at degree 4 the middle gap is 0.327 of the element against 0.25
 * if they were even, and a node set follows nothing shorter than its widest
 * spacing.
 *
 * The width is the *mean* over the elements touching the surface, not the
 * widest, so one outlier cannot decide the filter for a whole planet. Elements
 * are found by their own radial extent rather than by a boundary attribute,
 * because an internal interface -- a seafloor, a Moho -- carries none.
 * The width follows the mesh rather than a constant.
 *
 * @param points_per_wavelength geometry nodes the shortest surviving feature
 *                              must span
 * @param surface_radius        the shell whose elements are being measured, as
 *                              a *spherical* radius [m]
 * @param ellipticity           removed before a vertex is measured, or null on
 *                              a spherical mesh. A spheroid puts the surface up
 *                              to 14 km from the shell it was cut at, which is
 *                              a thousand times the tolerance this needs
 * @param width_out             receives the mean element width [m]
 * @param node_spacing_out      receives the node spacing [m]
 */
double TopographyFilterWidth(mfem::Mesh& mesh, double points_per_wavelength,
                             double surface_radius,
                             const Geo::EllipticityModel* ellipticity,
                             double* width_out,
                             double* node_spacing_out = nullptr);

std::string FormatGmtGridReport(const GmtGridReport& report);

}  // namespace mesher::sphere

#endif  // SEM_MESH_GMT_GRID_HPP
