// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialSurfaceFit.hpp
 * @brief Conform mesh shells to non-spherical surfaces
 *
 * The Earth's internal boundaries are not spheres. The Moho ranges from about
 * 5 km under the oceans to 70 km under Tibet; the free surface carries
 * topography and bathymetry; the 410, the 660 and the core-mantle boundary all
 * have relief. A mesh built on spheres has to be deformed onto them.
 *
 * SPECFEM3D_GLOBE does this by stretching element control nodes radially onto
 * the target, and keeps the mesh valid by smoothing the crustal model: its
 * settings note that smoothing narrower than about a degree produces invalid
 * Jacobians, so the input is smoothed until the mesh is acceptable.
 *
 * The approach here is SPECFEM's stretch, done so that nothing has to be
 * blurred to survive it: the relief is spread over a taper depth, each node
 * taking a share of it by its radius (mesher/common/Taper.hpp, the box
 * mesher's rule too), with a falling limb above an internal surface and the
 * shells either side checked for room before anything moves. An optimiser
 * after the taper was tried and removed -- see SurfaceFitOptions.
 */

#ifndef SEM_MESH_SURFACE_FITTING_HPP
#define SEM_MESH_SURFACE_FITTING_HPP

#include "geo/EllipticityModel.hpp"
#include "geo/RadialSurface.hpp"

#include <mfem.hpp>

#include <string>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

using namespace mfem;

/**
 * @brief A smooth analytic surface, for tests and for sanity checks.
 *
 * `nominal + amplitude * cos(degree * colatitude)`: a single spherical
 * harmonic in latitude, which has a known amplitude and no data dependency, so
 * the fit can be checked against the exact answer.
 */
class HarmonicRadialSurface : public RadialSurface {
public:
    /**
     * @param degree_lat  harmonic in colatitude
     * @param degree_lon  harmonic in longitude; zero makes the surface
     *                    zonal, which is the simplest thing to check by hand
     */
    HarmonicRadialSurface(double nominal, double amplitude, int degree_lat = 2,
                          int degree_lon = 0)
        : nominal_(nominal),
          amplitude_(amplitude),
          degree_lat_(degree_lat),
          degree_lon_(degree_lon) {}

    double RadiusAt(Latitude lat, double lon_deg) const override;
    double NominalRadius() const override { return nominal_; }
    const char* Name() const override { return "harmonic"; }

private:
    double nominal_;
    double amplitude_;
    int degree_lat_;
    int degree_lon_;
};

/**
 * @brief A sphere, as a surface to measure a mesh against.
 *
 * The target a mesh with no relief was built to, so that the same measurement
 * works whether or not the surface was fitted to anything.
 */
class SphericalSurface : public RadialSurface {
public:
    explicit SphericalSurface(double radius) : radius_(radius) {}

    double RadiusAt(Latitude, double) const override { return radius_; }
    double NominalRadius() const override { return radius_; }
    const char* Name() const override { return "sphere"; }

private:
    double radius_;
};

/**
 * @brief How far the mesh's free surface departs from the one it was built to,
 *        measured between its nodes rather than at them [m].
 *
 * The fit drives the residual at the nodes to zero, and a face of geometry
 * degree p interpolates between them: it passes through the surface where the
 * nodes are and sags inside it in between. So the number the fit reports is
 * not what the mesh's surface actually is, and the difference is not small at
 * the resolutions a whole Earth is run at; it falls as the cube of the
 * element size.
 *
 * It matters for what is measured against sea level rather than the mesh: an
 * ocean's depth (`boundary.ocean_load.min_depth`) and a station at zero depth.
 *
 * @param mesh              a curved mesh
 * @param surface           what it was built to; SphericalSurface when nothing
 * @param ellipticity       the stretch it carries, or null
 * @param surface_attribute the boundary to measure
 * @return the largest departure, or -1 when no boundary carries that
 *         attribute -- which a zero would otherwise read as a perfect fit
 *
 * `mean` takes the average over the same points. On a ball the two are far
 * apart: the departure is concentrated where the map is most distorted, at the
 * eight corners of the cube, and is much smaller over the faces.
 */
double SurfaceSagFromTarget(Mesh& mesh, const RadialSurface& surface,
                            const Geo::EllipticityModel* ellipticity,
                            int surface_attribute,
                            double* worst_lat_deg = nullptr,
                            double* worst_lon_deg = nullptr,
                            double* mean = nullptr);

/**
 * @brief How the fit is asked for.
 *
 * A TMOP pass (fitting term against a mesh-quality term) is not offered: the
 * quality term's target is the undeformed mesh, so asking for quality pulls
 * the surface back off the data, and no weight improved fit and shape
 * together.
 */
struct SurfaceFitOptions {
    /// Radial tolerance for deciding a node is on the shell [m].
    double shell_tolerance = 1.0;

    /**
     * @brief The spheroid the mesh was stretched onto, if it was.
     *
     * A shell is a sphere in the coordinates the mesh was built in, not in the
     * physical ones: stretched onto the spheroid, a surface node's radius runs
     * over 21 km from pole to equator, and testing that against a shell radius
     * finds nothing. Must match how the mesh was built; null for a spherical
     * mesh.
     */
    const Geo::EllipticityModel* ellipticity = nullptr;

    /**
     * @brief Spread the deformation over this depth [m].
     *
     * SPECFEM's `add_topography` does not put the relief into the outermost
     * element; it tapers it linearly to zero over 220 km, so that every
     * element between there and the surface takes a share. With 9 km of relief
     * over 220 km, a 15 km element stretches by 0.6 km -- four percent -- where
     * asking one element to swallow the lot is sixty.
     *
     * That is what limits how much relief a fit can take. It is the whole
     * deformation, so it must be positive.
     */
    double taper_depth = 220000.0;

    /**
     * @brief Taper distance *above* the shell [m]; zero means none.
     *
     * Needed whenever the fitted shell is internal. A one-sided taper reaches
     * full strength at the shell and stays there, which for the Moho would
     * carry the whole crust and the free surface along with it. Two-sided, the
     * displacement rises to the interface and falls away again, so the
     * surfaces above stay where they were put.
     *
     * Leave it at zero for the free surface, where there is nothing above.
     *
     * Measured in the as-built frame -- see `reference_nodes`, without which
     * this taper stops dying out where it was asked to as soon as anything
     * else has been fitted.
     */
    double taper_above = 0.0;

    /**
     * @brief The mesh as it was built, when this is not the first fit.
     *
     * Everything this function decides about *which* nodes are where is an
     * absolute radius against the surface's nominal one: a node is on the shell
     * when it is within `shell_tolerance` of it, and the taper's strength is
     * the node's distance from it. Both statements are about the mesh as
     * designed, and both were read off the mesh as it currently is -- which is
     * the same thing only for the first fit.
     *
     * After a first fit (topography) the taper has moved the next shell's
     * nodes (the Moho) off their nominal radius, so the shell marker and the
     * taper would be read in the wrong frame. Passing the nodes as built keeps
     * both decisions in the designed frame. The displacement is still applied
     * to where the node
     * actually is, so earlier fits are kept rather than undone.
     *
     * Null means "this mesh has not been fitted yet", which is correct for the
     * first call and is what every caller wants there.
     *
     * Holding the earlier shells instead does not work: nodes a few
     * kilometres above a pinned shell move by the full relief and cross it.
     */
    const mfem::Vector* reference_nodes = nullptr;

    /**
     * @brief Hold the lateral faces of the chunk.
     *
     * Off by default: the taper moves nodes radially, and a chunk's
     * lateral face is a plane through the origin, so radial motion keeps a
     * node on it. Freezing those faces outright would fight the taper and
     * kink the mesh at the edges.
     */
    bool freeze_lateral_faces = false;

    /// Print what was fitted and by how much.
    bool verbose = false;
};

struct SurfaceFitReport {
    int fitted_nodes = 0;
    double fit_error_max_before = 0.0;  ///< [m]
    double fit_error_avg_before = 0.0;
    double fit_error_max_after = 0.0;   ///< after the taper
    double fit_error_avg_after = 0.0;
    double skew_after = 0.0;            ///< [rad] from a right angle
    double min_jacobian_after = 0.0;
    int inverted_after = 0;
};

/**
 * @brief Deform @a mesh so that the shell at `surface.NominalRadius()` lands on
 *        @a surface, keeping element quality.
 *
 * The mesh must be curved. Nodes within `shell_tolerance` of the nominal radius
 * are the ones moved; everything else is free to accommodate them, which is the
 * point — a purely radial stretch has nowhere to put the distortion.
 *
 * The taper places the surface on its own; nothing else moves a node.
 *
 * @throws std::invalid_argument if the mesh has no nodes, if no node lies on
 *         the shell, or if `taper_depth` is not positive, since then nothing
 *         would move
 */
SurfaceFitReport FitMeshToSurface(Mesh& mesh, const RadialSurface& surface,
                                  const SurfaceFitOptions& options);

}  // namespace mesher::sphere

#endif  // SEM_MESH_SURFACE_FITTING_HPP
