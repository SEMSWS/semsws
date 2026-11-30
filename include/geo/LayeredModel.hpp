// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file LayeredModel.hpp
 * @brief A radial model written by the user instead of built in
 *
 * `MakeRadialModel` knows two models by name. Everything downstream takes a
 * `RadialModel1D` and nothing else — `RadialLayering::FromModel` cuts its bands
 * at the model's discontinuities, `RadialVelocitySource` sizes elements against
 * its velocities, `RadialModelCoefficient` evaluates it at every quadrature
 * point — so a model read from a file is not a new path through the mesher. It
 * is the same path with a different table, and the whole of the simplest user
 * case falls out of that: constant layers at constant depths need no fitting,
 * no smoothing and no new code, because every interface is a level set of
 * radius and the layering already lands element boundaries on those exactly.
 *
 * ---- The file ------------------------------------------------------------
 *
 * YAML, read with the yaml-cpp the rest of the codebase already uses, in SI
 * units like every other number in a semsws config:
 *
 *     surface_radius: 6371000.0        # optional; the Earth's by default
 *     layers:
 *       - {name: sediment, bottom: 2000.0,  vp: 2000.0, vs: 800.0,  rho: 2000.0}
 *       - {name: crust,    bottom: 35000.0, vp: 6000.0, vs: 3460.0, rho: 2700.0}
 *       - {name: mantle,   bottom: 400000.0, vp: 8100.0, vs: 4490.0, rho: 3380.0}
 *
 * `bottom` is a depth below the surface, listed from the top down, which is how
 * a section is drawn and read. Everything else is what the material needs.
 * `qkappa` and `qmu` are optional and default to no attenuation.
 *
 * A layer may also give `vp_top`/`vp_bottom` and their siblings, which makes it
 * a linear gradient between the two — the same degree-one polynomial PREM's own
 * layers carry, so a gradient costs nothing extra downstream.
 *
 * ---- A layer bottom that is not a sphere ---------------------------------
 *
 *     - {name: crust, bottom: {grid: moho.grd, nominal: 35000.0}, ...}
 *
 * The grid gives the departure from `nominal`, which is where the layering puts
 * the band boundary. Both are needed and neither is derivable from the other
 * here: the layering is cut before any file is read, since the element counts
 * decide how much memory the run will take, and the mesher refuses to allocate
 * before it can say that. The report prints the grid's actual range beside the
 * nominal, so a mismatch is visible rather than silently absorbed into the fit.
 *
 * What the mesh then does with it is not the model's business and is not
 * decided here: how far an interface may tilt depends on how the mesh was cut,
 * so the smoothing width is solved against the element size at fit time, the
 * way the Moho's is.
 */

#ifndef SEM_GEO_LAYERED_MODEL_HPP
#define SEM_GEO_LAYERED_MODEL_HPP

#include "geo/RadialModel1D.hpp"

#include <memory>
#include <string>
#include <vector>

namespace SEM {
namespace Geo {

/// A layer bottom that came from a grid rather than from a depth.
struct GriddedBottom {
    std::string layer;      ///< the layer whose base this is
    std::string path;       ///< the grid
    double nominal_radius;  ///< [m], where the layering put the boundary
};

/**
 * @brief A model whose layers came from a file.
 *
 * Holds exactly what it was given. The one thing it computes is the layer
 * table's radii, since the file is written in depths and everything inside is
 * a radius.
 */
class LayeredModel : public RadialModel1D {
public:
    LayeredModel(std::vector<RadialLayer> layers, double surface_radius,
                 std::string name);

    const std::vector<RadialLayer>& Layers() const override { return layers_; }
    double SurfaceRadius() const override { return surface_radius_; }

    /// The layer bottoms that came from a grid, outermost first, which is the
    /// order they have to be fitted in: fitting an inner one first would have
    /// the outer one's taper move it again.
    const std::vector<GriddedBottom>& Gridded() const { return gridded_; }

    void SetGridded(std::vector<GriddedBottom> gridded) {
        gridded_ = std::move(gridded);
    }

    /// Where it was read from, for the report and for error messages. The
    /// base class returns a `const char*`, so the string has to outlive the
    /// call, which is why it is held rather than built.
    const char* Name() const override { return name_.c_str(); }

private:
    std::vector<RadialLayer> layers_;
    std::vector<GriddedBottom> gridded_;
    double surface_radius_;
    std::string name_;
};

/**
 * @brief Read a model from a YAML file.
 *
 * Validated in one pass before anything is built, the way YamlConfig validates
 * a run: an unknown key, a missing velocity, a layer that does not descend, a
 * negative depth are all reported with the layer they came from rather than
 * surfacing later as a mesh that will not build.
 *
 * @throws std::invalid_argument with a message naming the file and the layer
 */
std::unique_ptr<LayeredModel> ReadLayeredModel(const std::string& path);

/**
 * @brief The built-in models, or a file if the name is one.
 *
 * A drop-in for MakeRadialModel that also accepts a path, so `-m` and
 * `material.model` take a file wherever they took "prem". Anything that is not
 * a recognised name is tried as a file, which makes a typo in a model name read
 * as a missing file -- the message says both.
 */
std::unique_ptr<RadialModel1D> MakeRadialModelOrFile(const std::string& name);

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_LAYERED_MODEL_HPP
