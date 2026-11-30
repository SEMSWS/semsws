// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WavefieldWriter.cpp
 * @brief Implementation of GLVisWavefieldWriter
 */

#include "io/WavefieldWriter.hpp"
#include "util/Directories.hpp"
#include "util/PointFinder.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>

namespace SEM {

void LocateOwned(PointFinder& finder, const Vector& pts, int dim, MPI_Comm comm,
                 std::vector<int>& owner, std::vector<int>& elem,
                 std::vector<real_t>& ref) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int npts = pts.Size() / dim;

    finder.FindPoints(pts);

    owner.assign(npts, -1);
    elem.assign(npts, -1);
    ref.assign(static_cast<std::size_t>(npts) * dim, 0.0);
    for (int p = 0; p < npts; ++p) {
        if (finder.GetCode()[p] == 2) { continue; }
        owner[p] = static_cast<int>(finder.GetProc()[p]);
        if (owner[p] != rank) { continue; }
        elem[p] = static_cast<int>(finder.GetElem()[p]);
        for (int d = 0; d < dim; ++d) {
            ref[p * dim + d] = finder.GetReferencePosition()(p * dim + d);
        }
    }
}

// =============================================================================
// GLVisWavefieldWriter Implementation
// =============================================================================

GLVisWavefieldWriter::GLVisWavefieldWriter(const std::string& output_dir, int interval,
                                           const SnapshotFields& fields)
    : output_dir_(output_dir), interval_(interval), fields_(fields) {}

void GLVisWavefieldWriter::Init(ParMesh& mesh, int total_steps, MPI_Comm comm) {
    mesh_ = &mesh;
    MPI_Comm_rank(comm, &rank_);

    // Create output directories
    std::string glvis_dir = output_dir_ + "/wavefield/glvis";
    if (rank_ == 0) {
        MakeDirectories(output_dir_);
        MakeDirectories(output_dir_ + "/wavefield");
        MakeDirectories(glvis_dir);
    }
    MPI_Barrier(comm);
}

bool GLVisWavefieldWriter::ShouldWrite(int step) const {
    return (step % interval_ == 0);
}

void GLVisWavefieldWriter::Write(int step, real_t time,
                                  const ParGridFunction* u,
                                  const ParGridFunction* v,
                                  const ParGridFunction* a,
                                  int source_id) {
    std::string glvis_dir = output_dir_ + "/wavefield/glvis";

    const std::string src_prefix = ShotPrefix(source_id);

    // MFEM's parallel format: every rank writes its own piece, suffixed
    // with its rank (mesh.000000, u_000100.gf.000000, ...), and nothing is
    // gathered. Open with `glvis -np <ranks> -m mesh -g u_000100.gf`.
    if (!mesh_saved_ && mesh_) {
        mesh_->Save(glvis_dir + "/mesh");
        mesh_saved_ = true;
    }

    auto save = [&](const char* name, const ParGridFunction* f) {
        if (!f) { return; }
        std::ostringstream oss;
        oss << glvis_dir << "/" << name << "_" << src_prefix
            << std::setfill('0') << std::setw(6) << step << ".gf";
        f->Save(oss.str().c_str());
    };
    if (fields_.displacement) { save("u", u); }
    if (fields_.velocity)     { save("v", v); }
    if (fields_.acceleration) { save("a", a); }
    if (fields_.pressure)     { save("p", PressureField(a, pressure_)); }
}

void GLVisWavefieldWriter::Finalize() {
    // Nothing to finalize for GLVis output
}

}  // namespace SEM
