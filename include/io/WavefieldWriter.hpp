// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WavefieldWriter.hpp
 * @brief Wavefield output strategy classes for forward simulation
 *
 * Strategy pattern for wavefield output:
 * - GLVisWavefieldWriter: MFEM's parallel format (one file per rank) for GLVis
 */

#ifndef SEM_WAVEFIELD_WRITER_HPP
#define SEM_WAVEFIELD_WRITER_HPP

#include <mfem.hpp>
#include <string>
#include <memory>
#include <vector>

namespace SEM {

class PointFinder;


using namespace mfem;

/// "NNNN_" for a shot id, empty for none (-1): what every wavefield writer
/// puts before the step number, so that shots writing into one directory do
/// not overwrite each other's snapshots.
inline std::string ShotPrefix(int source_id) {
    if (source_id < 0) { return std::string(); }
    std::string id = std::to_string(source_id);
    if (id.size() < 4) { id.insert(0, 4 - id.size(), '0'); }
    return id + "_";
}

/// Where the snapshot writers evaluate each of `pts` (dim per point), by
/// PointFinder::FindPoints, so a snapshot samples the element a receiver at the
/// same place does. `owner[p]` is the rank that evaluates point p, or -1 for a
/// point no rank holds, on every rank; on that rank `elem[p]` and
/// `ref[dim * p ...]` are its element and reference coordinates, elsewhere -1
/// and 0. `finder` is set up on the mesh. Collective; OwnedGather takes `owner`.
void LocateOwned(PointFinder& finder, const Vector& pts, int dim, MPI_Comm comm,
                 std::vector<int>& owner, std::vector<int>& elem,
                 std::vector<real_t>& ref);

// =============================================================================
// WavefieldWriter - Abstract Base Class
// =============================================================================

/**
 * @class WavefieldWriter
 * @brief Abstract interface for wavefield output strategies
 */
class WavefieldWriter {
public:
    virtual ~WavefieldWriter() = default;

    /**
     * @brief Initialize writer with mesh and simulation info
     * @param mesh Parallel mesh
     * @param total_steps Total simulation steps
     * @param comm MPI communicator
     */
    virtual void Init(ParMesh& mesh, int total_steps, MPI_Comm comm) = 0;

    /**
     * @brief Check if output should occur at this step
     * @param step Current time step
     * @return true if output should be written
     */
    virtual bool ShouldWrite(int step) const = 0;

    /**
     * @brief Write wavefield data
     * @param step Current time step
     * @param time Current simulation time
     * @param u Displacement field (may be nullptr)
     * @param v Velocity field (may be nullptr)
     * @param a Acceleration field (may be nullptr)
     * @param source_id Source ID for filename (-1 = no source info)
     */
    virtual void Write(int step, real_t time,
                       const ParGridFunction* u,
                       const ParGridFunction* v,
                       const ParGridFunction* a,
                       int source_id = -1) = 0;

    /**
     * @brief Finalize output (close files, flush buffers)
     */
    virtual void Finalize() = 0;

    /**
     * @brief Override the bounding box used to lay out regular grids.
     *
     * Coupled fluid-solid simulations hand each writer a submesh whose
     * own bbox covers only the elements on that side (e.g. just the
     * letter-shaped fluid inclusions). For grid-based outputs (GMT)
     * that means the fluid and solid xyz files end up on DIFFERENT
     * grids, which breaks overlay visualisations. Calling this with
     * the parent-mesh bbox BEFORE `Init()` makes both writers share a
     * common interpolation grid — points outside the submesh are
     * padded with NaN as usual.
     *
     * Default: no-op (writers that don't use a regular grid ignore it).
     */
    virtual void SetBoundingBoxOverride(const mfem::Vector& bb_min,
                                         const mfem::Vector& bb_max) {
        (void)bb_min; (void)bb_max;
    }
};

/// The fields a snapshot writer writes.
struct SnapshotFields {
    bool displacement = true, velocity = false, acceleration = false, pressure = false;
};

/// An acoustic field's pressure, P = -phi_tt: the PS a receiver records
/// (ReceiverRecord), so a snapshot and a seismogram of one run agree. The
/// solver's unknown is phi, not P; -a goes into `buf`, made on the first call.
inline const ParGridFunction* PressureField(const ParGridFunction* a,
                                            std::unique_ptr<ParGridFunction>& buf) {
    if (!a) { return nullptr; }
    if (!buf) { buf = std::make_unique<ParGridFunction>(a->ParFESpace()); }
    buf->Set(-1.0, *a);
    return buf.get();
}

// =============================================================================
// GLVisWavefieldWriter - Implemented
// =============================================================================

/**
 * @class GLVisWavefieldWriter
 * @brief GLVis visualization output in MFEM's parallel format
 *
 * Output format, one file per rank (suffix .RRRRRR):
 * - Mesh: output_dir/wavefield/glvis/mesh.RRRRRR (saved once on first write)
 * - Wavefield: output_dir/wavefield/glvis/u_NNNNNN.gf.RRRRRR (per step), and
 *   v_, a_ and p_ where VEL, ACC and PS are asked for
 *
 * Nothing is gathered: each rank writes its own piece. Open with
 * `glvis -np <ranks> -m mesh -g u_NNNNNN.gf`.
 */
class GLVisWavefieldWriter : public WavefieldWriter {
public:
    /**
     * @brief Construct GLVis writer
     * @param output_dir Output directory path
     * @param interval Output interval in steps (default 100)
     * @param fields   What to write (default the displacement)
     */
    GLVisWavefieldWriter(const std::string& output_dir, int interval = 100,
                         const SnapshotFields& fields = SnapshotFields());

    void Init(ParMesh& mesh, int total_steps, MPI_Comm comm) override;
    bool ShouldWrite(int step) const override;
    void Write(int step, real_t time,
               const ParGridFunction* u,
               const ParGridFunction* v,
               const ParGridFunction* a,
               int source_id = -1) override;
    void Finalize() override;

private:
    std::string output_dir_;
    int interval_;
    SnapshotFields fields_;
    std::unique_ptr<ParGridFunction> pressure_;
    int rank_ = 0;
    bool mesh_saved_ = false;
    ParMesh* mesh_ = nullptr;
};

}  // namespace SEM

#endif  // SEM_WAVEFIELD_WRITER_HPP
