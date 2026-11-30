// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GriddedSurface.hpp
 * @brief A surface read from a latitude/longitude grid
 *
 * Everything the mesher fits to — topography, the Moho, the sediment base — is
 * published the same way: a rectangular grid of values against latitude and
 * longitude. ETOPO gives elevation in metres above sea level, CRUST1.0 gives
 * layer depths below it, and either becomes a radius by adding or subtracting
 * from the reference surface.
 *
 * The file format is deliberately plain text, because the alternative is a
 * NetCDF dependency for something that is one array. Converting a published
 * grid to it is a few lines of Python, and doing that conversion once is
 * better than carrying a reader for every format that exists.
 */

#ifndef SEM_MESH_GRIDDED_SURFACE_HPP
#define SEM_MESH_GRIDDED_SURFACE_HPP

#include "mesher/sphere/RadialSurfaceFit.hpp"

#include <string>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/**
 * @class GriddedSurface
 * @brief A radial surface interpolated from a latitude/longitude grid.
 *
 * Values are bilinear between grid points, and longitude wraps, so a grid that
 * covers the globe has no seam at the date line. Latitude is clamped at the
 * poles, where a grid of this kind is degenerate anyway.
 *
 * The grid is read as *offsets* from the nominal radius, positive outward, so
 * the same file serves whichever shell it is applied to. What it means
 * physically is the caller's business: elevation above sea level for the free
 * surface, minus the crustal thickness for the Moho.
 *
 * `RadiusAt` takes a *geocentric* direction, which is what RadialSurface
 * promises and what RadialSurfaceFit hands it, and converts to the *geographic*
 * latitude the grid is indexed by -- ETOPO, GEBCO and every other file drawn on
 * a map. Reading the grid at the geocentric latitude instead lands up to 0.1924
 * degrees away, 21.4 km at latitude 45 and always towards the equator, which is
 * two ETOPO1 cells and more than a ridge is wide. It was doing exactly that.
 */
class GriddedSurface : public RadialSurface {
public:
    /**
     * @brief Read a grid from a text file.
     *
     * The format is a header line
     *
     *     n_lat n_lon lat_min lat_max lon_min lon_max
     *
     * followed by `n_lat * n_lon` values in metres, latitude varying slowest.
     * Lines beginning with `#` are comments.
     *
     * @param path     the file
     * @param nominal  radius of the shell the surface replaces [m]
     * @param scale    multiply every value by this before use; -1 turns a
     *                 published depth into an inward offset, and 1000 turns
     *                 kilometres into metres
     *
     * @throws std::runtime_error if the file is missing or malformed
     */
    GriddedSurface(const std::string& path, double nominal,
                   double scale = 1.0);

    /**
     * @brief A grid held in memory rather than read from a file.
     *
     * @param values  n_lat * n_lon offsets [m], latitude varying slowest
     */
    GriddedSurface(std::vector<double> values, int n_lat, int n_lon,
                   double lat_min, double lat_max, double lon_min,
                   double lon_max, double nominal);

    double RadiusAt(Latitude lat, double lon_deg) const override;
    double NominalRadius() const override { return nominal_; }
    const char* Name() const override { return name_.c_str(); }

    /// Largest and smallest offset in the grid [m], for reporting and guards.
    void OffsetRange(double& lowest, double& highest) const;

    int NumLatitudes() const { return n_lat_; }
    int NumLongitudes() const { return n_lon_; }

private:
    void SetWrapping();
    double Sample(int i_lat, int i_lon) const;

    std::vector<double> values_;
    int n_lat_ = 0;
    int n_lon_ = 0;
    double lat_min_ = -90.0;
    double lat_max_ = 90.0;
    double lon_min_ = -180.0;
    double lon_max_ = 180.0;
    double nominal_ = 0.0;
    bool wraps_ = false;        ///< longitude queries wrap into range
    bool index_wraps_ = false;  ///< and the last column joins the first
    std::string name_;
};

}  // namespace mesher::sphere

#endif  // SEM_MESH_GRIDDED_SURFACE_HPP
