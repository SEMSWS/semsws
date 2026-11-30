// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ParaViewWavefieldWriter.cpp
 * @brief Implementation of ParaViewWavefieldWriter
 */

#include "io/ParaViewWavefieldWriter.hpp"
#include "util/Directories.hpp"

#include <filesystem>
#include <sstream>
#include <iomanip>

namespace SEM {

// =============================================================================
// Constructor
// =============================================================================

ParaViewWavefieldWriter::ParaViewWavefieldWriter(
    const std::string& output_dir, int interval, const Options& opts)
    : output_dir_(output_dir), interval_(interval), opts_(opts) {}

// =============================================================================
// Init
// =============================================================================

void ParaViewWavefieldWriter::Init(ParMesh& mesh, int total_steps, MPI_Comm comm) {
    MPI_Comm_rank(comm, &rank_);

    // Create base output directory (MFEM DataCollection creates subdirs)
    if (rank_ == 0) {
        MakeDirectories(output_dir_);
    }
    MPI_Barrier(comm);

    // Reset state for re-initialization (sequential source mode)
    initialized_ = false;
    pv_dc_.reset();
    u_copy_.reset();
    v_copy_.reset();
    a_copy_.reset();
}

// =============================================================================
// Deferred initialization (needs FESpace from actual GridFunction)
// =============================================================================

void ParaViewWavefieldWriter::InitCollection(const ParGridFunction* u, int source_id) {
    if (initialized_ || !u) return;

    ParFiniteElementSpace* fes = u->ParFESpace();
    ParMesh* mesh = fes->GetParMesh();

    // One collection per shot: paraview_NNNN/ beside paraview/ for a run
    // without a shot id.
    const std::string prefix = ShotPrefix(source_id);
    pv_dc_ = std::make_unique<ParaViewDataCollection>(
        prefix.empty() ? std::string("paraview")
                       : "paraview_" + prefix.substr(0, prefix.size() - 1), mesh);
    pv_dc_->SetPrefixPath(output_dir_ + "/wavefield");
    pv_dc_->SetLevelsOfDetail(opts_.refinement);
    pv_dc_->SetHighOrderOutput(true);
    pv_dc_->SetDataFormat(ParseVTKFormat(opts_.data_format));
    // Only set compression if zlib is available (MFEM_USE_ZLIB)
#ifdef MFEM_USE_ZLIB
    if (opts_.compression >= 0) {
        pv_dc_->SetCompressionLevel(opts_.compression);
    }
#endif

    // Create owned copies and register fields
    if (opts_.write_displacement) {
        u_copy_ = std::make_unique<ParGridFunction>(fes);
        *u_copy_ = 0.0;
        pv_dc_->RegisterField("displacement", u_copy_.get());
    }
    if (opts_.write_pressure) {
        // An acoustic run's unknown is phi; its pressure is -phi_tt
        // (PressureField), the PS its receivers record.
        p_copy_ = std::make_unique<ParGridFunction>(fes);
        *p_copy_ = 0.0;
        pv_dc_->RegisterField("pressure", p_copy_.get());
    }
    if (opts_.write_velocity) {
        v_copy_ = std::make_unique<ParGridFunction>(fes);
        *v_copy_ = 0.0;
        pv_dc_->RegisterField("velocity", v_copy_.get());
    }
    if (opts_.write_acceleration) {
        a_copy_ = std::make_unique<ParGridFunction>(fes);
        *a_copy_ = 0.0;
        pv_dc_->RegisterField("acceleration", a_copy_.get());
    }

    initialized_ = true;
}

// =============================================================================
// ShouldWrite
// =============================================================================

bool ParaViewWavefieldWriter::ShouldWrite(int step) const {
    return (step % interval_ == 0);
}

// =============================================================================
// Write
// =============================================================================

void ParaViewWavefieldWriter::Write(int step, real_t time,
                                     const ParGridFunction* u,
                                     const ParGridFunction* v,
                                     const ParGridFunction* a,
                                     int source_id) {
    // Deferred initialization on first write
    if (!initialized_) {
        InitCollection(u, source_id);
    }
    if (!pv_dc_) return;

    // Copy L-vector data into owned GridFunctions.
    // We use operator=(const Vector&) which copies the underlying data
    // without touching the T-vector (true DOF vector).
    // This avoids the need for SetTrueVector()/GetTrueVector() which
    // the simulation loop does not call.
    if (u_copy_ && u) {
        u_copy_->GridFunction::operator=(*u);
    }
    if (v_copy_ && v) {
        v_copy_->GridFunction::operator=(*v);
    }
    if (a_copy_ && a) {
        a_copy_->GridFunction::operator=(*a);
    }
    if (p_copy_ && a) {
        p_copy_->Set(-1.0, *a);
    }

    pv_dc_->SetCycle(step);
    pv_dc_->SetTime(time);
    pv_dc_->Save();
}

// =============================================================================
// Finalize
// =============================================================================

void ParaViewWavefieldWriter::Finalize() {
    // ParaViewDataCollection handles cleanup on destruction
    // Reset for potential re-use in sequential source mode
    initialized_ = false;
    pv_dc_.reset();
    u_copy_.reset();
    v_copy_.reset();
    a_copy_.reset();
}

// =============================================================================
// Helper
// =============================================================================

VTKFormat ParaViewWavefieldWriter::ParseVTKFormat(const std::string& fmt) {
    if (fmt == "ascii") return VTKFormat::ASCII;
    if (fmt == "binary32") return VTKFormat::BINARY32;
    return VTKFormat::BINARY;
}

}  // namespace SEM
