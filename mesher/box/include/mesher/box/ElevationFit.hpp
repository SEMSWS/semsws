// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElevationFit.hpp
 * @brief Move a mesh's nodes so a surface follows an elevation grid
 *
 * ---- The taper --------------------------------------------------------------
 *
 *     z' = z + gamma(z) * h(x, y)
 *
 * with `gamma` one at the surface being fitted and falling linearly to zero at
 * `taper_depth` below it. Every element between the two takes a share of the
 * relief instead of the topmost one absorbing all of it: with nine kilometres of
 * relief over a two hundred and twenty kilometre taper a fifteen kilometre
 * element stretches by four percent, where giving it all to one element is
 * sixty.
 *
 * ---- An internal surface needs a tent, not a ramp ---------------------------
 *
 * A seafloor, a basement, a Moho -- these are interfaces, not the free surface,
 * and they undulate. Deforming one with a one-sided taper carries everything
 * above it along: raise the seafloor and the whole water column and the sea
 * surface rise with it. So `taper_above` gives `gamma` a falling limb as well,
 * and the deformation dies out before it reaches the next surface up.
 *
 * ---- Deepest first ----------------------------------------------------------
 *
 * When several surfaces move, the order matters. Fitting a shallow surface
 * first and a deep one after would apply the deep taper to nodes the shallow one
 * had already displaced, moving them twice. Deepest first, and each taper's
 * reach checked against the surfaces on either side, keeps the surfaces
 * independent.
 *
 * ---- No optimiser afterwards ------------------------------------------------
 *
 * The taper reaches the data exactly; a TMOP pass after it pushes the surface
 * back off. The taper is the whole deformation.
 */

#ifndef SEM_MESHER_SURFACE_FITTING_HPP
#define SEM_MESHER_SURFACE_FITTING_HPP

#include "mesher/box/ElevationGrid.hpp"

#include <mfem.hpp>

#include <string>
#include <vector>

namespace mesher::box {

/**
 * @brief One surface to fit and how far its deformation reaches.
 */
struct SurfaceFit {
    /// Height the undeformed surface sits at [m]. For the free surface this is
    /// the top of the box; for an interface, the band boundary.
    real_t level = 0.0;

    /// How far below `level` the deformation reaches [m], must be positive.
    real_t taper_depth = 0.0;

    /// How far above `level` it reaches [m]. Zero for the free surface, which
    /// has nothing above it; positive for an interface, so the relief does not
    /// carry the material above it along.
    real_t taper_above = 0.0;

    /// Elevations, in metres relative to `level` -- an offset, not an absolute
    /// height, so one file can be reused at more than one interface.
    ElevationGrid grid;

    std::string name;
};

/// What the fit did, for the caller to report and for tests to assert on.
struct SurfaceFitReport {
    int nodes_moved = 0;
    real_t largest_move = 0.0;       ///< [m]
    real_t worst_fit_error = 0.0;    ///< how far the surface ended from the data
    real_t min_detJ = 0.0;           ///< after the move; must stay positive
    std::string note;

    /// The surface as the computation will see it: the geometry nodes that
    /// ended up on it, flattened as (x, z) in 2D and (x, y, z) in 3D.
    ///
    /// This is the boundary data, and it is not the input grid. The grid is
    /// what was asked for; these are the points the shape is actually built
    /// from, at the mesh's own sampling. Comparing them against the grid as
    /// given is the only way to see the whole error -- what the filter removed
    /// plus what the node spacing could not place -- rather than the filter's
    /// share of it alone.
    std::vector<real_t> surface_points;

    /// Points per entry in `surface_points`: 2 in 2D, 3 in 3D.
    int point_stride = 0;

    int NumSurfacePoints() const {
        return point_stride ? static_cast<int>(surface_points.size()) /
                              point_stride : 0;
    }
};

/**
 * @brief Fit `surfaces` into `mesh`, deepest first.
 *
 * The mesh must already carry nodes -- a straight-sided mesh has no degrees of
 * freedom between its corners, so its surface would be a chord across the relief
 * in every element and fitting it would be a fiction. Order 2 or above.
 *
 * An inverted element stops the fit. That is not a warning: MFEM cannot repair
 * an inverted hexahedron -- its fix branch for that case is empty -- so a mesh
 * that got past here would reach the solver intact and be wrong there instead.
 *
 * The failure is returned rather than thrown, for the same reason
 * ValidateBoxSpec returns one: a caller can report it, and a test can assert on
 * the message instead of on a process dying.
 *
 * @param[out] reports one per surface, deepest first, however they were given
 * @return empty on success, otherwise what went wrong
 */
std::string FitSurfaces(mfem::Mesh& mesh, std::vector<SurfaceFit> surfaces,
                        std::vector<SurfaceFitReport>& reports);

/**
 * @brief The Gaussian width a mesh asks of an elevation grid [m].
 *
 * Sampling elevation at the nodes without a low-pass first puts relief into the
 * mesh that it cannot represent: the aliased part distorts elements, can invert
 * them, and leaves energy at wavelengths the method will not propagate.
 *
 * The question is only what wavenumbers this mesh's *geometry* can carry, and
 * that follows from its node spacing. A degree-p patch on elements of lateral
 * width `W` carries the shape at nodes spaced `W * largest_gap` apart, where the
 * largest gap is what limits it -- GLL nodes cluster at the element ends, so at
 * order 4 the middle gap is 0.327 of the element against 0.25 if they were even.
 * Everything shorter than that spacing can resolve is removed:
 *
 *     lambda = points_per_wavelength * largest_gap * W
 *     sigma  = sqrt(ln(1/residual)) / (pi sqrt2) * lambda
 *
 * One criterion, not two. An earlier form also demanded a feature span several
 * elements, which is a second way of saying the same thing and needed a second
 * knob to say it with.
 *
 * The gap comes from the *geometry* order, since the geometry's nodes are what
 * carry the relief; `points_per_wavelength` is the wavefield's own, i.e. the
 * config's `ppw`, because a surface a wave runs along has no reason to be
 * resolved worse than the wave and no reason for the number to be written twice.
 *
 * The residual is not a parameter either. It is what "removed" means, and
 * choosing it separately would move which wavelength survives -- which is what
 * `points_per_wavelength` already says.
 *
 * `W` is the mean lateral width of the elements touching the surface. Taking
 * the widest instead would let one outlier decide the filter for the whole
 * surface. For the meshes this mesher builds the two coincide, since a
 * surface's elements are all the same width laterally.
 *
 * @param mesh              must carry nodes
 * @param level             height of the surface being fitted [m]
 * @param points_per_wavelength    the wavefield's, i.e. the config's ppw
 * @param[out] width        the element width the filter was derived from
 * @param[out] node_spacing the geometry node spacing it came down to [m]
 */
real_t FilterWidthForSurface(mfem::Mesh& mesh, real_t level,
                             real_t points_per_wavelength,
                             real_t* width = nullptr,
                             real_t* node_spacing = nullptr);

/**
 * @brief The fitted surface, sampled more finely than its own nodes.
 *
 * The geometry's nodes are Gauss-Lobatto points, and the taper places the ones
 * on a surface exactly on the data -- so measuring the fit *at* them reports
 * very nearly zero whatever the shape does in between. Between them the
 * polynomial is free, and GLL points cluster at the element ends, which leaves
 * the widest unconstrained stretch in the middle of each element.
 *
 * That in-between behaviour is not a curiosity: the solver integrates at its
 * own quadrature points, not at the geometry's nodes, so it is what the run
 * actually sees.
 *
 * Sampling walks the element transformation rather than the control points, so
 * what comes back is the surface itself.
 *
 * @param samples_per_element points along each element's surface face; at the
 *        geometry order plus one it reproduces the nodes, and twice that shows
 *        what happens between them
 * @return flattened (x, z) in 2D and (x, y, z) in 3D, one entry per sample
 */
std::vector<real_t> SampleFittedSurface(mfem::Mesh& mesh, const SurfaceFit& s,
                                        int samples_per_element);

/**
 * @brief Which columns of a band are land, from the raw relief at its base.
 *
 * `raw` is the relief of the band's base as given (an offset from the base,
 * positive up), before any smoothing: the coastline is where the data put it,
 * not where a low-pass moved it. A column is dry when the water over its centre
 * is no thicker than zero, `thickness - raw(x) <= 0`.
 *
 * @return one entry per column, `nx` of them, for `BoxBand::dry`
 */
std::vector<char> DryColumns(const ElevationGrid& raw, real_t thickness,
                             real_t x0, real_t sx, int nx);

/**
 * @brief Make a band's base relief one a coast can be meshed on.
 *
 * `grid` is the relief about to be fitted (already low-passed); `dry` the
 * band's columns as `DryColumns` marked them, across `[x0, x0 + sx]`. Under the
 * wet columns -- edges included, so the foot of the step is one of them -- the
 * base is kept at least `min_thickness` below the band top, and the water
 * elements never close up. Under the land the base is a line inside rock: it
 * leaves the coast at `min_thickness` and returns to the band's full thickness
 * at 45 degrees, so the rock elements next to the shore are not left as thin as
 * the thinnest water.
 *
 * The sea is taken from the columns and not from the relief, because the mesh
 * puts the coast on a column edge and the relief puts it wherever the data do;
 * a node between the two would otherwise belong to neither rule.
 *
 * 2D (a 1D profile) only, like `BoxBand::dry`.
 * @return a line describing what was done, for the caller to report
 */
std::string ShapeShoreline(ElevationGrid& grid, const std::vector<char>& dry,
                           real_t x0, real_t sx, real_t thickness,
                           real_t min_thickness);

}  // namespace mesher::box

#endif  // SEM_MESHER_SURFACE_FITTING_HPP
