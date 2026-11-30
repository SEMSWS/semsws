// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialModel1D.hpp
 * @brief Spherically symmetric reference Earth models
 *
 * A 1D model here is nothing but an ordered table of layers, each holding
 * cubic polynomials in the normalised radius x = r / R_surface. Everything
 * else — evaluating properties, listing the discontinuities the mesher has to
 * honour, integrating the density profile for ellipticity — is derived from
 * that table, so adding a model means adding a table and no code.
 */

#ifndef SEM_GEO_RADIAL_MODEL_1D_HPP
#define SEM_GEO_RADIAL_MODEL_1D_HPP

#include <memory>
#include <string>
#include <vector>

namespace SEM {
namespace Geo {

/// Material properties at one radius. SI units throughout.
struct RadialProperties {
    double rho = 0.0;      ///< density [kg/m^3]
    double vp = 0.0;       ///< P velocity [m/s]
    double vs = 0.0;       ///< S velocity [m/s], zero in a fluid
    double qkappa = 0.0;   ///< bulk quality factor; 0 means "no attenuation"
    double qmu = 0.0;      ///< shear quality factor; 0 in a fluid
};

/**
 * @brief One layer of a piecewise-polynomial 1D model.
 *
 * Coefficients are ordered constant-first, in the normalised radius
 * x = r / R_surface, and are already in SI units (PREM is published in km/s
 * and g/cm^3; the tables here carry the factor of 1000).
 *
 * The interval is half-open at the bottom, (r_bottom, r_top], except for the
 * innermost layer which includes r = 0.
 */
struct RadialLayer {
    std::string name;
    double r_bottom = 0.0;   ///< [m]
    double r_top = 0.0;      ///< [m]
    double rho[4] = {0.0, 0.0, 0.0, 0.0};
    double vp[4] = {0.0, 0.0, 0.0, 0.0};
    double vs[4] = {0.0, 0.0, 0.0, 0.0};
    double qkappa = 0.0;
    double qmu = 0.0;

    /// True when the layer carries no shear strength (vs identically zero).
    bool IsFluid() const;
};

/**
 * @brief A spherically symmetric reference model.
 *
 * Subclasses supply the layer table and the surface radius; everything public
 * here is derived from those two.
 */
class RadialModel1D {
public:
    virtual ~RadialModel1D() = default;

    virtual const char* Name() const = 0;
    virtual double SurfaceRadius() const = 0;
    virtual const std::vector<RadialLayer>& Layers() const = 0;

    /// Index of the layer containing @a r, clamped to the table at both ends.
    int LayerIndex(double r) const;

    /**
     * @brief Properties at radius @a r [m].
     *
     * At a discontinuity the value from the layer *below* is returned, because
     * the interval convention is (r_bottom, r_top]. Callers that need the
     * value just above a discontinuity should ask for r + epsilon, or use
     * LayerIndex to pick a side explicitly.
     */
    RadialProperties At(double r) const;

    /**
     * @brief Properties at radius @a r, forced to a chosen layer.
     *
     * A mesh element never straddles a discontinuity, so which layer it
     * belongs to is a property of the element, not of the point being asked
     * about. Asking point by point puts the top quadrature layer of the inner
     * core on the wrong side of the inner core boundary whenever the radius
     * rounds up, and a shear modulus of zero there is not a small error.
     *
     * The layer's polynomial is evaluated as given, so a radius a hair outside
     * the layer extends it smoothly rather than jumping.
     */
    RadialProperties AtLayer(double r, int layer_index) const;

    /// Convenience accessor used by the ellipticity integration.
    double Density(double r) const;

    /**
     * @brief Radii of the internal discontinuities, ascending.
     *
     * Every layer top except the outermost. These are the radii the mesher
     * must land element boundaries on, so that no element straddles a jump in
     * material properties.
     */
    std::vector<double> Discontinuities() const;

    /**
     * @brief The model's Moho: the deepest interface still in the crust [m].
     *
     * Found by depth rather than by name, so that a model that calls its bands
     * something else still works. Every crustal band of a 1D Earth model lies
     * within 80 km of the surface and the mantle lid below it does not, so the
     * shallowest layer bottom in that range is the base of the crust: 6346.6 km
     * for PREM, whether or not it carries an ocean on top.
     *
     * It lives here, on the layer table it is a pure function of, because more
     * than one place needs it and they have to agree: the mesher cuts a band
     * there, the crustal coefficient anchors its stretch there, and a model
     * sampled onto a grid has to stop taking CRUST1.0 at the same radius the
     * solver does. Two implementations of one number drift in silence, and a
     * check comparing the two paths then compares two different Earths and
     * passes.
     */
    double MohoRadius() const;

    /**
     * @brief Smallest shear velocity over [r_min, r_max], ignoring fluid layers.
     *
     * This is what sets the element size needed to resolve a given frequency,
     * so it is the quantity an automatic radial-resolution rule keys off.
     * Returns the smallest P velocity instead if the whole range is fluid.
     */
    double MinimumVelocity(double r_min, double r_max, int samples = 200) const;
};

/**
 * @brief PREM (Dziewonski & Anderson 1981).
 *
 * The isotropic form: PREM is transversely isotropic between 220 km and 80 km
 * depth, and this table carries the equivalent isotropic velocities there.
 */
class PremModel : public RadialModel1D {
public:
    struct Options {
        // PREM's 3 km water layer is not offered. A water layer is acoustic,
        // so a mesh that carries it needs a fluid region on top as well as at
        // the outer core, and the ocean here is a boundary mass load instead --
        // the same choice SPECFEM makes. It is also incompatible with honoured
        // bathymetry, which is the case anyone asking for it would want: a 3 km
        // band cannot absorb a 9.8 km trench, and the elements invert. The
        // upper crust is extended to the surface.
        /// Collapse the two crustal layers into one 5.8 / 3.2 / 2.6 layer.
        /// Halves the number of thin elements near the surface, and with it
        /// the time step, at the cost of the upper/lower crust contrast.
        bool one_crust = false;
    };

    /// Standard PREM: two crustal layers.
    PremModel() : PremModel(Options()) {}

    explicit PremModel(const Options& options);

    const char* Name() const override { return "prem"; }
    double SurfaceRadius() const override;
    const std::vector<RadialLayer>& Layers() const override { return layers_; }

private:
    std::vector<RadialLayer> layers_;
};

/**
 * @brief Build a model by name.
 *
 * Recognised: BuiltinRadialModelNames().
 * Returns nullptr for an unknown name; callers report the error with the
 * offending string so the message points at the config key.
 */
std::unique_ptr<RadialModel1D> MakeRadialModel(const std::string& name);

/// The names MakeRadialModel builds, in one list for whoever validates or
/// reports them.
inline const std::vector<std::string>& BuiltinRadialModelNames() {
    static const std::vector<std::string> names = {"prem", "prem_one_crust"};
    return names;
}

/// The same for a message: "prem, prem_one_crust".
inline std::string BuiltinRadialModelList() {
    std::string list;
    for (const std::string& n : BuiltinRadialModelNames()) {
        list += (list.empty() ? "" : ", ") + n;
    }
    return list;
}

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_RADIAL_MODEL_1D_HPP
