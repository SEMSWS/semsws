// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GMTWavefieldWriter.hpp
 * @brief GMT-compatible ASCII xyz wavefield output
 *
 * Interpolates wavefield from GLL points onto a regular grid
 * for GMT visualization. Supports 2D (full domain) and 3D (cross-sections, the mid-planes by default).
 * Points outside the mesh are written as NaN.
 */

#ifndef SEM_GMT_WAVEFIELD_WRITER_HPP
#define SEM_GMT_WAVEFIELD_WRITER_HPP

#include "io/WavefieldWriter.hpp"
#include "io/OwnedGather.hpp"
#include "config/ConfigTypes.hpp"
#include <mfem.hpp>
#include <string>
#include <memory>
#include <vector>

namespace SEM {

using namespace mfem;

/// A run of points, and where this rank evaluates them.
struct LocatedPoints {
    /// Point p's local element, or -1 when it belongs to another rank
    /// (PointFinder's owner) or to none.
    std::vector<int> elem;
    std::vector<real_t> ref_pos;  ///< Reference coordinates [dim*n] of the owned points
    /// 1 where some rank holds point p, on every rank; NaN is written elsewhere.
    std::vector<int> found;
    /// Each snapshot's owned values to rank 0 (OwnedGather.hpp).
    OwnedGather gather;
};

/**
 * @brief Information for a single interpolation grid (2D plane)
 *
 * For 2D simulations: one grid covering the full domain.
 * For 3D simulations: one grid per cross-section slice.
 */
struct GMTGrid {
    std::string name;             ///< Subdirectory (e.g., "xy_z250.0"); empty in 2D
    int ax1 = 0, ax2 = 1;         ///< Axes the grid's x and y run along
    int ax_fixed = -1;            ///< Axis held constant; -1 for a 2D grid
    real_t fixed_val = 0.0;
    int nx, ny;                   ///< Grid dimensions
    real_t x_min, x_max;         ///< Grid extent in first axis
    real_t y_min, y_max;         ///< Grid extent in second axis
    std::string axis1, axis2;     ///< Axis labels (e.g., "x", "z")
    std::vector<real_t> grid_x;  ///< 1D coordinates of first axis
    std::vector<real_t> grid_y;  ///< 1D coordinates of second axis
    LocatedPoints at;             ///< Every point, where the writer keeps them located
    int npts;                     ///< Total grid points (nx*ny)

    /// Write grid_info.txt header file for plotting scripts
    void WriteGridInfo(const std::string& dir) const;

    /// Locate points [p0, p1) -- x fastest, the .xyz files' order -- with a
    /// `finder` set up on the mesh. Collective over `comm`.
    LocatedPoints Locate(int p0, int p1, PointFinder& finder, int dim,
                         MPI_Comm comm) const;
};

/// The grids of a GMT output over [bb_min, bb_max], each `nx` x `ny`, with
/// its directory and grid_info.txt written but not located: the whole domain in 2D; in
/// 3D one per cross-section, yz then xz then xy, each list in its config order,
/// or the three mid-planes when `cs` names none. Collective over `comm`.
std::vector<GMTGrid> SetupGMTGrids(ParMesh& mesh, const GMTCrossSections& cs,
                                   const std::array<int, 2>& resolution,
                                   const Vector& bb_min, const Vector& bb_max,
                                   const std::string& gmt_dir, MPI_Comm comm);

/**
 * @class GMTWavefieldWriter
 * @brief GMT xyz output strategy for wavefield snapshots
 *
 * Output format: ASCII "x y value" per line (2D) or "axis1 axis2 value" (3D slice).
 *
 * Output structure:
 *   2D: {output_dir}/wavefield/gmt/{field}_{step:06d}.xyz
 *   3D: {output_dir}/wavefield/gmt/{slice_name}/{field}_{step:06d}.xyz
 */
class GMTWavefieldWriter : public WavefieldWriter {
public:
    struct Options {
        std::array<int,2> resolution = {100, 100};
        std::vector<int> components = {-1}; ///< -1=magnitude, 0=x, 1=y, 2=z
        GMTCrossSections cross_sections;
        bool write_displacement = true;
        bool write_velocity = false;
        bool write_acceleration = false;
        bool write_pressure = false;
    };

    GMTWavefieldWriter(const std::string& output_dir, int interval,
                       const Options& opts);

    void Init(ParMesh& mesh, int total_steps, MPI_Comm comm) override;
    bool ShouldWrite(int step) const override;
    void Write(int step, real_t time,
               const ParGridFunction* u,
               const ParGridFunction* v,
               const ParGridFunction* a,
               int source_id = -1) override;
    void Finalize() override;

    void SetBoundingBoxOverride(const Vector& bb_min,
                                const Vector& bb_max) override;

private:
    std::unique_ptr<ParGridFunction> pressure_;   ///< -a, for PS

    // Step 1 — interpolate the field onto the grid once per call, filling
    // one column per requested component: a single sweep calls
    // `gf->GetVectorValue` once per grid point and extracts every
    // requested component from the same result.
    void InterpolateField(const GMTGrid& grid,
                          const ParGridFunction* gf,
                          const std::vector<int>& components,
                          std::vector<std::vector<real_t>>& local_values_per_comp);

    // Step 2 — gather each owner's values to rank 0 and write the ASCII
    // `.xyz` file there.
    void ReduceAndWriteComponent(const GMTGrid& grid,
                                 const std::vector<real_t>& local_values,
                                 int component,
                                 const std::string& field_name,
                                 int step,
                                 int vdim,
                                 int source_id);

    static real_t ExtractComponent(const Vector& vec, int component);
    static std::string ComponentSuffix(int component);

    std::string output_dir_;
    int interval_;
    Options opts_;
    int rank_ = 0;
    int dim_ = 0;
    MPI_Comm comm_;

    // Optional parent-mesh bounding-box override (see base class doc).
    // When set, Init lays out the grids over this rectangle instead of the submesh's own bbox; points outside the
    // submesh fall through to NaN via PointFinder.
    bool has_bbox_override_ = false;
    Vector bbox_min_override_, bbox_max_override_;

    std::vector<GMTGrid> grids_;
};

}  // namespace SEM

#endif  // SEM_GMT_WAVEFIELD_WRITER_HPP
