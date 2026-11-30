// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GMTWavefieldWriter.cpp
 * @brief Implementation of GMTWavefieldWriter
 */

#include "io/GMTWavefieldWriter.hpp"
#include "util/Directories.hpp"
#include "util/PointFinder.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <limits>

namespace SEM {

// =============================================================================
// The grids and where their points lie, shared with FieldVizWriter
// =============================================================================

namespace {

/// The grid on axes (ax1, ax2), at fixed_val along ax_fixed (-1 in 2D).
GMTGrid MakeGMTGrid(const std::string& name, int ax1, int ax2, int ax_fixed,
                    real_t fixed_val, int nx, int ny,
                    const Vector& bb_min, const Vector& bb_max) {
    static const char* kAxis[] = {"x", "y", "z"};
    GMTGrid grid;
    grid.name = name;
    grid.ax1 = ax1;
    grid.ax2 = ax2;
    grid.ax_fixed = ax_fixed;
    grid.fixed_val = fixed_val;
    grid.nx = nx;
    grid.ny = ny;
    grid.npts = nx * ny;
    grid.axis1 = kAxis[ax1];
    grid.axis2 = kAxis[ax2];
    grid.x_min = bb_min(ax1);
    grid.x_max = bb_max(ax1);
    grid.y_min = bb_min(ax2);
    grid.y_max = bb_max(ax2);
    grid.grid_x.resize(nx);
    grid.grid_y.resize(ny);
    for (int i = 0; i < nx; ++i) {
        grid.grid_x[i] = grid.x_min + i * (grid.x_max - grid.x_min) / (nx - 1);
    }
    for (int j = 0; j < ny; ++j) {
        grid.grid_y[j] = grid.y_min + j * (grid.y_max - grid.y_min) / (ny - 1);
    }
    return grid;
}

}  // anonymous namespace

LocatedPoints GMTGrid::Locate(int p0, int p1, PointFinder& finder, int dim,
                              MPI_Comm comm) const {
    Vector pts(dim * (p1 - p0));  // byVDIM
    pts = 0.0;
    real_t* x = pts.GetData();
    for (int p = p0; p < p1; ++p, x += dim) {
        x[ax1] = grid_x[p % nx];
        x[ax2] = grid_y[p / nx];
        if (ax_fixed >= 0) x[ax_fixed] = fixed_val;
    }
    LocatedPoints out;
    std::vector<int> owner;
    LocateOwned(finder, pts, dim, comm, owner, out.elem, out.ref_pos);
    out.found.resize(owner.size());
    for (std::size_t p = 0; p < owner.size(); ++p) { out.found[p] = owner[p] >= 0; }
    out.gather.Setup(owner, comm);
    return out;
}

std::vector<GMTGrid> SetupGMTGrids(ParMesh& mesh, const GMTCrossSections& cs,
                                   const std::array<int, 2>& resolution,
                                   const Vector& bb_min, const Vector& bb_max,
                                   const std::string& gmt_dir, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int dim = mesh.Dimension();

    GMTCrossSections slices = cs;
    if (dim == 3 && slices.Empty()) {
        auto mid = [&](int d) { return 0.5 * (bb_min(d) + bb_max(d)); };
        slices.yz.push_back(mid(0));
        slices.xz.push_back(mid(1));
        slices.xy.push_back(mid(2));
        if (rank == 0) {
            mfem::out << "GMT output: no cross_sections given, writing the "
                         "mid-planes x=" << mid(0) << ", y=" << mid(1)
                      << ", z=" << mid(2) << std::endl;
        }
    }

    std::vector<GMTGrid> grids;
    auto add = [&](const std::string& name, int ax1, int ax2, int ax_fixed,
                   real_t at) {
        if (rank == 0 && !name.empty()) { MakeDirectories(gmt_dir + "/" + name); }
        grids.push_back(MakeGMTGrid(name, ax1, ax2, ax_fixed, at, resolution[0],
                                    resolution[1], bb_min, bb_max));
        if (rank == 0) { grids.back().WriteGridInfo(gmt_dir); }
    };
    auto add_slices = [&](const std::vector<real_t>& values, const char* prefix,
                          int ax1, int ax2, int ax_fixed) {
        for (real_t v : values) {
            std::ostringstream name;
            name << prefix << v;
            add(name.str(), ax1, ax2, ax_fixed, v);
        }
    };
    if (dim == 2) {
        add("", 0, 1, -1, 0.0);
    } else {
        add_slices(slices.yz, "yz_x", 1, 2, 0);
        add_slices(slices.xz, "xz_y", 0, 2, 1);
        add_slices(slices.xy, "xy_z", 0, 1, 2);
    }
    MPI_Barrier(comm);
    return grids;
}

// =============================================================================
// GMTGrid::WriteGridInfo
// =============================================================================

void GMTGrid::WriteGridInfo(const std::string& dir) const {
    std::string filepath = dir + "/grid_info.txt";
    if (!name.empty()) {
        filepath = dir + "/" + name + "/grid_info.txt";
    }
    std::ofstream ofs(filepath);
    MFEM_VERIFY(ofs.good(), "cannot open '" << filepath << "' for writing");

    real_t dx = (nx > 1) ? (x_max - x_min) / (nx - 1) : 0.0;
    real_t dy = (ny > 1) ? (y_max - y_min) / (ny - 1) : 0.0;

    ofs << std::setprecision(15);
    ofs << "# GMT grid info (auto-generated)\n";
    ofs << "nx=" << nx << "\n";
    ofs << "ny=" << ny << "\n";
    ofs << "x_min=" << x_min << "\n";
    ofs << "x_max=" << x_max << "\n";
    ofs << "y_min=" << y_min << "\n";
    ofs << "y_max=" << y_max << "\n";
    ofs << "dx=" << dx << "\n";
    ofs << "dy=" << dy << "\n";
    ofs << "region=" << x_min << "/" << x_max << "/" << y_min << "/" << y_max << "\n";
    ofs << "spacing=" << dx << "/" << dy << "\n";
}

// =============================================================================
// Constructor
// =============================================================================

GMTWavefieldWriter::GMTWavefieldWriter(
    const std::string& output_dir, int interval, const Options& opts)
    : output_dir_(output_dir), interval_(interval), opts_(opts) {}

// =============================================================================
// Init
// =============================================================================

void GMTWavefieldWriter::Init(ParMesh& mesh, int total_steps, MPI_Comm comm) {
    comm_ = comm;
    MPI_Comm_rank(comm, &rank_);
    dim_ = mesh.Dimension();

    // Create output directories
    std::string gmt_dir = output_dir_ + "/wavefield/gmt";
    if (rank_ == 0) {
        MakeDirectories(output_dir_);
        MakeDirectories(output_dir_ + "/wavefield");
        MakeDirectories(gmt_dir);
    }
    MPI_Barrier(comm);

    // The parent mesh's box in a coupled run, so that the fluid's and the
    // solid's writers share one grid; a point outside this submesh is found by
    // no rank and written as NaN.
    Vector bb_min, bb_max;
    if (has_bbox_override_) {
        bb_min = bbox_min_override_;
        bb_max = bbox_max_override_;
    } else {
        mesh.GetBoundingBox(bb_min, bb_max);
    }
    grids_ = SetupGMTGrids(mesh, opts_.cross_sections, opts_.resolution,
                           bb_min, bb_max, gmt_dir, comm);
    PointFinder finder(comm);
    finder.Setup(mesh);
    for (GMTGrid& grid : grids_) {
        grid.at = grid.Locate(0, grid.npts, finder, dim_, comm);
    }
}

void GMTWavefieldWriter::SetBoundingBoxOverride(const Vector& bb_min,
                                                 const Vector& bb_max)
{
    has_bbox_override_ = true;
    bbox_min_override_.SetSize(bb_min.Size());
    bbox_min_override_ = bb_min;
    bbox_max_override_.SetSize(bb_max.Size());
    bbox_max_override_ = bb_max;
}

// =============================================================================
// ShouldWrite
// =============================================================================

bool GMTWavefieldWriter::ShouldWrite(int step) const {
    return (step % interval_ == 0);
}

// =============================================================================
// Write
// =============================================================================

void GMTWavefieldWriter::Write(int step, real_t time,
                                const ParGridFunction* u,
                                const ParGridFunction* v,
                                const ParGridFunction* a,
                                int source_id) {
    for (const auto& grid : grids_) {
        auto write_field = [&](const ParGridFunction* gf, const std::string& name) {
            if (!gf) return;
            const int vdim = gf->VectorDim();

            // Resolve the component list for this field. Scalar fields
            // have only the trivial "magnitude" column; vector fields
            // walk `opts_.components`, dropping (with a warning) any
            // component that's out of range for the current vdim.
            std::vector<int> comps_to_write;
            if (vdim == 1) {
                comps_to_write.push_back(-1);
            } else {
                for (int c : opts_.components) {
                    if (c >= vdim) {
                        if (rank_ == 0) {
                            MFEM_WARNING("GMTWavefieldWriter: component " << c
                                         << " is out of range for a vdim=" << vdim
                                         << " field ('" << name
                                         << "'); skipping. Valid: -1 (mag), 0.."
                                         << (vdim - 1) << ".");
                        }
                        continue;
                    }
                    comps_to_write.push_back(c);
                }
            }
            if (comps_to_write.empty()) return;

            // One interpolation sweep feeds every requested component.
            std::vector<std::vector<real_t>> local_values_per_comp;
            InterpolateField(grid, gf, comps_to_write,
                             local_values_per_comp);

            for (size_t k = 0; k < comps_to_write.size(); ++k) {
                ReduceAndWriteComponent(grid,
                                        local_values_per_comp[k],
                                        comps_to_write[k],
                                        name, step, vdim, source_id);
            }
        };

        if (opts_.write_displacement) write_field(u, "DISP");
        if (opts_.write_pressure)     write_field(PressureField(a, pressure_), "PS");
        if (opts_.write_velocity)     write_field(v, "VEL");
        if (opts_.write_acceleration) write_field(a, "ACC");
    }
}

// =============================================================================
// InterpolateField — Stage A: one sweep, many components
// =============================================================================

void GMTWavefieldWriter::InterpolateField(
    const GMTGrid& grid,
    const ParGridFunction* gf,
    const std::vector<int>& components,
    std::vector<std::vector<real_t>>& local_values_per_comp) {

    const int vdim = gf->VectorDim();
    const int ncomp = static_cast<int>(components.size());

    local_values_per_comp.assign(ncomp, std::vector<real_t>(grid.npts, 0.0));

    // Hoist the per-point scratch Vectors out of the inner loop — the
    // old code allocated both on every iteration (400k+ mallocs per
    // snapshot per field).
    Vector ref_pt(dim_);
    Vector val(vdim);  // size 1 when scalar, matches gf layout

    for (int p = 0; p < grid.npts; ++p) {
        const int e = grid.at.elem[p];
        if (e < 0) continue;            // another rank's point, or nobody's

        for (int d = 0; d < dim_; ++d) {
            ref_pt(d) = grid.at.ref_pos[p * dim_ + d];
        }

        IntegrationPoint ip;
        ip.Set(ref_pt.GetData(), dim_);

        if (vdim == 1) {
            const real_t s = gf->GetValue(e, ip);
            // Single-component case: components must be {-1}; store the
            // scalar in every requested column (there is only one).
            for (int k = 0; k < ncomp; ++k) {
                local_values_per_comp[k][p] = s;
            }
        } else {
            // Vector case: one GetVectorValue call, then pick off each
            // requested component (-1 = magnitude, 0..vdim-1 = axis).
            gf->GetVectorValue(e, ip, val);
            for (int k = 0; k < ncomp; ++k) {
                local_values_per_comp[k][p] = ExtractComponent(val, components[k]);
            }
        }
    }
}

// =============================================================================
// ReduceAndWriteComponent — Stage B: MPI reduce + ASCII write
// =============================================================================

void GMTWavefieldWriter::ReduceAndWriteComponent(
    const GMTGrid& grid,
    const std::vector<real_t>& local_values,
    int component,
    const std::string& field_name,
    int step,
    int vdim,
    int source_id) {

    // Only the points this rank owns travel; which those are was settled
    // when the grid was located.
    const std::vector<int>& mine = grid.at.gather.Mine();
    std::vector<real_t> packed(mine.size());
    for (std::size_t i = 0; i < mine.size(); ++i) { packed[i] = local_values[mine[i]]; }
    std::vector<real_t> global_values;
    grid.at.gather.Gather(packed, 1, global_values);

    if (rank_ != 0) return;

    std::string gmt_dir = output_dir_ + "/wavefield/gmt";
    std::string comp_str = (vdim > 1) ? "_" + ComponentSuffix(component) : "";

    std::ostringstream filename;
    if (grid.name.empty()) {
        filename << gmt_dir << "/" << field_name << comp_str << "_"
                 << ShotPrefix(source_id)
                 << std::setfill('0') << std::setw(6) << step << ".xyz";
    } else {
        filename << gmt_dir << "/" << grid.name << "/" << field_name
                 << comp_str << "_" << ShotPrefix(source_id)
                 << std::setfill('0') << std::setw(6) << step << ".xyz";
    }

    std::ofstream ofs(filename.str());
    MFEM_VERIFY(ofs.good(), "cannot open '" << filename.str() << "' for writing");

    ofs << std::scientific << std::setprecision(8);
    for (int j = 0; j < grid.ny; ++j) {
        for (int i = 0; i < grid.nx; ++i) {
            int p = j * grid.nx + i;
            ofs << grid.grid_x[i] << " " << grid.grid_y[j] << " ";
            if (grid.at.found[p]) {
                ofs << global_values[p];
            } else {
                ofs << "NaN";
            }
            ofs << "\n";
        }
    }
}

// =============================================================================
// ExtractComponent / ComponentSuffix
// =============================================================================

real_t GMTWavefieldWriter::ExtractComponent(const Vector& vec, int component) {
    if (component >= 0 && component < vec.Size()) {
        return vec(component);
    }
    // Magnitude
    real_t mag = 0.0;
    for (int i = 0; i < vec.Size(); ++i) {
        mag += vec(i) * vec(i);
    }
    return std::sqrt(mag);
}

std::string GMTWavefieldWriter::ComponentSuffix(int component) {
    switch (component) {
        case 0: return "x";
        case 1: return "y";
        case 2: return "z";
        default: return "mag";
    }
}

// =============================================================================
// Finalize
// =============================================================================

void GMTWavefieldWriter::Finalize() {
    // Clear grids for potential re-use in sequential source mode
    grids_.clear();
}

}  // namespace SEM
