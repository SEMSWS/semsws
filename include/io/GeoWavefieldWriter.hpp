// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoWavefieldWriter.hpp
 * @brief Wavefield snapshots on a whole-Earth mesh, sampled where a globe
 *        renderer wants them.
 *
 * Two layouts, chosen by the format entry's `type`:
 *
 *   surface       a latitude-longitude grid on the free surface. Each sample
 *                 sits at the shallowest of a short list of depths that is
 *                 inside the side's mesh, so a point over the ocean lands on
 *                 the sea floor rather than in the unmeshed water. Vectors are
 *                 written as the local up / north / east components.
 *
 *   great_circle  a disc through the centre of the Earth, containing the
 *                 great circle that leaves (latitude, longitude) at `azimuth`.
 *                 Samples run over angle along that circle and fraction of the
 *                 surface radius, so the outer ring follows the spheroid when
 *                 the mesh has one. Vectors are written as radial, along-arc
 *                 (in the disc) and normal-to-disc components.
 *
 * Both are interpolated with PointFinder at Init, once. Points that the side
 * does not contain are NaN, which is how the fluid core and the solid mantle
 * of a coupled run are drawn into one picture: each side writes its own file
 * over the same samples, and the renderer takes whichever is finite.
 *
 * Output (rank 0, little-endian float32, no header):
 *
 *   {dir}/wavefield/{name}/info.txt              layout, sizes, component names
 *   {dir}/wavefield/{name}/coords.f32            surface: lat, lon, depth[m] per point
 *                                                great_circle: angle[deg], radius[m]
 *   {dir}/wavefield/{name}/{FIELD}_{comp}_{step:06d}.f32   one value per point
 *   {dir}/wavefield/{name}/times.txt             "step time" per snapshot
 */

#ifndef SEM_GEO_WAVEFIELD_WRITER_HPP
#define SEM_GEO_WAVEFIELD_WRITER_HPP

#include "io/WavefieldWriter.hpp"
#include "util/PointFinder.hpp"
#include "io/OwnedGather.hpp"
#include "geo/GeoCoords.hpp"

#include <mfem.hpp>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

namespace Geo { class GeoTransform; }

class GeoWavefieldWriter : public WavefieldWriter {
public:
    enum class Layout { Surface, GreatCircle };

    struct Options {
        Layout layout = Layout::Surface;
        std::string name;              ///< subdirectory; defaults to the layout name

        // surface
        double spacing_deg = 1.0;      ///< grid step in latitude and longitude
        double depth_m = 0.0;          ///< below the free surface (first depth tried below the reference one where there is none)

        // great_circle
        double latitude = 0.0;         ///< a point on the circle (usually the epicentre)
        double longitude = 0.0;
        double azimuth = 0.0;          ///< direction the circle leaves that point, deg from north
        int n_angle = 720;             ///< samples over the full 360 degrees
        int n_radius = 300;            ///< samples from the centre to the surface

        bool write_displacement = true;
        bool write_velocity = false;
        bool write_acceleration = false;
        bool write_pressure = false;
        /// The P and S parts of the velocity: div v and curl v, averaged over
        /// the elements at each node (io/DivCurl.hpp). On the fluid side,
        /// whose unknown is a potential, DIV is the Laplacian of its rate and
        /// there is no CURL.
        bool write_divergence = false;
        bool write_curl = false;
    };

    GeoWavefieldWriter(const std::string& output_dir, int interval,
                       const Options& opts, const Geo::GeoTransform& geo);

    void Init(ParMesh& mesh, int total_steps, MPI_Comm comm) override;
    bool ShouldWrite(int step) const override;
    void Write(int step, real_t time,
               const ParGridFunction* u,
               const ParGridFunction* v,
               const ParGridFunction* a,
               int source_id = -1) override;
    void Finalize() override;

    /// Sample positions, for tests. Valid after Init.
    const std::vector<Geo::Point3>& Points() const { return points_; }
    /// 1 where this side holds the sample, after Init; identical on every rank.
    const std::vector<int>& Found() const { return found_global_; }

private:
    void BuildSurface(ParMesh& mesh);
    void BuildGreatCircle(ParMesh& mesh);
    /// Move each surface sample onto the free surface over it, as a station is.
    void ProjectOntoSurface(ParMesh& mesh);
    /// Locate `pts` (indices into points_) and record where each landed.
    void Locate(const std::vector<int>& which);
    void WriteInfo() const;
    void WriteField(const ParGridFunction* gf, const std::string& field, int step);
    /// DIV and CURL of the velocity, built in spaces made on first use.
    void WriteDivCurl(const ParGridFunction& v, int step);

    std::unique_ptr<ParFiniteElementSpace> scalar_fes_, vector_fes_;
    std::unique_ptr<ParGridFunction> div_, curl_, grad_;
    std::unique_ptr<ParGridFunction> pressure_;   ///< -a, for PS

    std::string output_dir_;
    std::string dir_;
    int interval_;
    Options opts_;
    const Geo::GeoTransform& geo_;

    MPI_Comm comm_ = MPI_COMM_WORLD;
    int rank_ = 0;
    int dim_ = 3;
    ParMesh* mesh_ = nullptr;

    // Samples
    std::vector<Geo::Point3> points_;
    std::vector<std::array<float, 3>> coords_;   ///< what coords.f32 holds per point
    int ncoord_ = 2;
    int nx_ = 0, ny_ = 0;                        ///< layout sizes for info.txt
    /// Per point, the three unit vectors vectors are projected on.
    std::vector<std::array<Geo::Point3, 3>> frames_;
    std::array<std::string, 3> comp_names_;

    // Where each sample landed (only entries owned by this rank are used)
    std::vector<int> elem_;
    std::vector<int> owner_;
    /// Each snapshot's owned samples to rank 0, set up from owner_ on first use.
    OwnedGather gather_;
    /// ShotPrefix of the shot being written, set by Write.
    std::string shot_prefix_;
    std::vector<std::array<double, 3>> ref_;
    std::vector<int> found_global_;
    bool any_found_ = false;
};

}  // namespace SEM

#endif  // SEM_GEO_WAVEFIELD_WRITER_HPP
