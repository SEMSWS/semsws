// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FieldVizWriter.cpp
 * @brief Implementation of FieldVizWriter
 *
 * Shared by the runtime-material path and the offline `sem_viz` tool. The
 * `subdir` argument picks the category folder ("material", "kernels", "", …).
 */

#include "io/FieldVizWriter.hpp"
#include "util/Directories.hpp"
#include "io/GMTWavefieldWriter.hpp"
#include "util/PointFinder.hpp"

#include <filesystem>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <vector>

namespace SEM {

using namespace mfem;
namespace FieldVizWriter {

namespace {

std::string JoinDir(const std::string& base, const std::string& sub) {
    if (sub.empty()) return base;
    if (base.empty()) return sub;
    return base + "/" + sub;
}

}  // anonymous namespace

// =============================================================================
// WriteParaView
// =============================================================================

void WriteParaView(const std::string& output_dir,
                   const std::string& subdir,
                   const FieldList& fields,
                   const OutputFormatConfig& fmt,
                   ParMesh* mesh) {
    const std::string prefix = JoinDir(output_dir, subdir);

    ParaViewDataCollection pv_dc("paraview", mesh);
    pv_dc.SetPrefixPath(prefix);
    pv_dc.SetLevelsOfDetail(fmt.refinement);
    pv_dc.SetHighOrderOutput(true);

    VTKFormat vtk_fmt = VTKFormat::BINARY32;
    if (fmt.data_format == "ascii") vtk_fmt = VTKFormat::ASCII;
    else if (fmt.data_format == "binary") vtk_fmt = VTKFormat::BINARY;
    pv_dc.SetDataFormat(vtk_fmt);

#ifdef MFEM_USE_ZLIB
    if (fmt.compression >= 0) {
        pv_dc.SetCompressionLevel(fmt.compression);
    }
#endif

    for (const auto& [name, gf] : fields) {
        pv_dc.RegisterField(name, gf);
    }

    pv_dc.SetCycle(0);
    pv_dc.SetTime(0.0);
    pv_dc.Save();
}

// =============================================================================
// WriteGLVis
// =============================================================================

void WriteGLVis(const std::string& output_dir,
                const std::string& subdir,
                const FieldList& fields) {
    if (fields.empty()) return;

    const std::string cat_dir = JoinDir(output_dir, subdir);
    const std::string glvis_dir = JoinDir(cat_dir, "glvis");

    int rank = 0;
    MPI_Comm_rank(fields[0].second->ParFESpace()->GetComm(), &rank);
    if (rank == 0) {
        MakeDirectories(output_dir);
        if (!subdir.empty()) MakeDirectories(cat_dir);
        MakeDirectories(glvis_dir);
    }
    MPI_Barrier(fields[0].second->ParFESpace()->GetComm());

    // One file per rank, as the wavefield writer does (WavefieldWriter.cpp):
    // `glvis -np <ranks> -m mesh -g <name>.gf`.
    for (const auto& [name, gf] : fields) {
        gf->Save((glvis_dir + "/" + name + ".gf").c_str());
    }

    ParMesh* mesh = fields[0].second->ParFESpace()->GetParMesh();
    mesh->Save(glvis_dir + "/mesh");
}

// =============================================================================
// WriteGMT
// =============================================================================

// Points located, gathered and written at a time, about 100 bytes each on every
// rank: what bounds the peak whatever the grid and the rank count. A model .bp
// is read with the rank count that wrote it, so the ranks of a node cannot be
// lowered to fit a large grid.
constexpr int kGMTBlockPoints = 1 << 18;

void WriteGMT(const std::string& output_dir,
              const std::string& subdir,
              const FieldList& fields,
              const OutputFormatConfig& fmt,
              ParMesh& mesh,
              MPI_Comm comm) {
    int rank;
    MPI_Comm_rank(comm, &rank);
    const int dim = mesh.Dimension();

    const std::string cat_dir = JoinDir(output_dir, subdir);
    const std::string gmt_dir = JoinDir(cat_dir, "gmt");

    if (rank == 0) {
        MakeDirectories(output_dir);
        if (!subdir.empty()) MakeDirectories(cat_dir);
        MakeDirectories(gmt_dir);
    }
    MPI_Barrier(comm);

    Vector bb_min, bb_max;
    mesh.GetBoundingBox(bb_min, bb_max);
    const std::vector<GMTGrid> grids = SetupGMTGrids(
        mesh, fmt.cross_sections, fmt.resolution, bb_min, bb_max, gmt_dir, comm);

    PointFinder finder(comm);
    finder.Setup(mesh);
    for (const GMTGrid& grid : grids) {
        // One stream per field, held open across the blocks, which append in
        // point order: the file is what a single block would have produced.
        std::vector<std::ofstream> out(fields.size());
        for (std::size_t f = 0; rank == 0 && f < fields.size(); ++f) {
            const std::string filename = gmt_dir + "/"
                + (grid.name.empty() ? "" : grid.name + "/") + fields[f].first + ".xyz";
            out[f].open(filename);
            MFEM_VERIFY(out[f].good(), "cannot open '" << filename << "' for writing");
            out[f] << std::scientific << std::setprecision(8);
        }

        for (int p0 = 0; p0 < grid.npts; p0 += kGMTBlockPoints) {
            const int n = std::min(kGMTBlockPoints, grid.npts - p0);
            const LocatedPoints at = grid.Locate(p0, p0 + n, finder, dim, comm);
            const std::vector<int>& mine = at.gather.Mine();
            std::vector<real_t> packed(mine.size()), values;
            for (std::size_t f = 0; f < fields.size(); ++f) {
                for (std::size_t k = 0; k < mine.size(); ++k) {
                    IntegrationPoint ip;
                    ip.Set(&at.ref_pos[static_cast<std::size_t>(mine[k]) * dim], dim);
                    packed[k] = fields[f].second->GetValue(at.elem[mine[k]], ip);
                }
                at.gather.Gather(packed, 1, values);
                for (int p = 0; rank == 0 && p < n; ++p) {
                    const int i = (p0 + p) % grid.nx, j = (p0 + p) / grid.nx;
                    out[f] << grid.grid_x[i] << " " << grid.grid_y[j] << " ";
                    if (at.found[p]) { out[f] << values[p]; }
                    else { out[f] << "NaN"; }
                    out[f] << "\n";
                }
            }
        }
    }
}

// =============================================================================
// Write
// =============================================================================

bool Write(const std::string& output_dir,
           const std::string& subdir,
           const FieldList& fields,
           const OutputFormatConfig& fmt,
           ParMesh& mesh,
           MPI_Comm comm) {
    const OutputFormatInfo* info = FindOutputFormat(fmt.type);
    if (!info) { return false; }
    switch (info->format) {
        case OutputFormat::GLVis:
            WriteGLVis(output_dir, subdir, fields);
            return true;
        case OutputFormat::ParaView:
            WriteParaView(output_dir, subdir, fields, fmt, &mesh);
            return true;
        case OutputFormat::GMT:
            WriteGMT(output_dir, subdir, fields, fmt, mesh, comm);
            return true;
        case OutputFormat::Surface:
        case OutputFormat::GreatCircle:
            return false;
    }
    return false;
}

}  // namespace FieldVizWriter
}  // namespace SEM
