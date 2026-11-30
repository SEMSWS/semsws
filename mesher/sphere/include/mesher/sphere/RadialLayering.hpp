// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialLayering.hpp
 * @brief How the radial direction of a spherical mesh is divided into elements
 *
 * The radial direction is the one that carries all the structure: every
 * material discontinuity in the Earth is a sphere, and an element that
 * straddles one averages across a jump in velocity and density that the
 * spectral element method cannot represent inside an element.
 *
 * So the radial axis is described as an ordered list of *bands*, each spanning
 * two consecutive interfaces and meshed with a whole number of elements. The
 * map from the unit interval to radius is then piecewise linear and monotone,
 * and element boundaries land exactly on the interfaces by construction rather
 * than by luck.
 *
 * This file depends only on geo/, not on MFEM: it decides *where* the element
 * boundaries go, and ChunkMesh turns that into an actual mesh.
 */

#ifndef SEM_MESH_RADIAL_LAYERING_HPP
#define SEM_MESH_RADIAL_LAYERING_HPP

#include "geo/RadialModel1D.hpp"

#include <string>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/**
 * @brief One radial band of the mesh.
 *
 * A band is homogeneous in the sense that matters to the mesher: no material
 * discontinuity lies strictly inside it, so its elements can all be tagged
 * with one attribute and its fluid/solid character is well defined.
 */
struct RadialBand {
    std::string name;         ///< from the 1D model layer it came from
    double r_bottom = 0.0;    ///< [m]
    double r_top = 0.0;       ///< [m]
    int n_elements = 1;       ///< elements across the band, at least one
    int attribute = 1;        ///< mesh element attribute for this band
    bool is_fluid = false;    ///< no shear strength — the outer core, an ocean

    double Thickness() const { return r_top - r_bottom; }
};

/// How finely to resolve the wavefield; drives the automatic element counts.
struct ResolutionTarget {
    double max_freq = 1.0;   ///< highest frequency to resolve [Hz]
    double ppw = 5.0;        ///< required points per wavelength
    int order = 4;           ///< SEM polynomial order N (not N+1)
};

/**
 * @brief Element size that just meets a resolution target.
 *
 * Uses the same convention as util/WavelengthReport, so that a mesh built to
 * this size passes that check rather than merely almost passing it:
 *
 *     ppw = (N+1) * v / (f_max * h)   =>   h = (N+1) * v / (f_max * ppw)
 *
 * @param v_min     slowest velocity the element must resolve [m/s]
 * @param max_freq  [Hz]
 * @param ppw       required points per wavelength
 * @param order     polynomial order N
 */
double ElementSizeForResolution(double v_min, double max_freq, double ppw,
                                int order);

/**
 * @class RadialLayering
 * @brief The radial element structure of a spherical mesh.
 */
/**
 * @brief Where a radial layering's element counts come from.
 *
 * Two rules that disagree, kept side by side so the disagreement can be
 * measured instead of argued about.
 */
enum class RadialSizing {
    /**
     * @brief From the resolution target and the local velocity.
     *
     * Each band gets as few elements as still resolve the slowest wave in it.
     * Cheapest by element count, and it makes no reference to how wide the
     * elements are, so a band 180 km thick and 30 km wide is accepted as long
     * as both resolve the wavelength.
     */
    Resolution,

    /**
     * @brief Enough elements to make each one about as tall as it is wide.
     *
     * The rule SPECFEM's auto_optimal_ner uses, and the reason its meshes look
     * uniform: start from what the resolution asks for and add elements while
     * the radial-to-lateral ratio moves closer to one. It never goes below the
     * resolution count, so it can only cost elements, never accuracy.
     *
     * Needs the lateral element width, which the resolution rule does not, so
     * it can only be applied once the lateral counts and the doubling radii
     * are known.
     */
    CubicElements
};

class RadialLayering {
public:
    RadialLayering() = default;

    /**
     * @brief Derive the layering from a 1D model.
     *
     * Splits [r_bottom, r_top] at every discontinuity of @a model strictly
     * inside it, then sizes each band independently against the slowest
     * velocity *in that band*. Sizing per band rather than globally is the
     * whole point: the crust needs elements a few kilometres thick and the
     * lower mantle does not, and using one global size would multiply the
     * element count for no gain in accuracy.
     *
     * @throws std::invalid_argument if the radius range is empty or inverted
     */
    static RadialLayering FromModel(const Geo::RadialModel1D& model,
                                    double r_bottom, double r_top,
                                    const ResolutionTarget& target);

    /**
     * @brief Build the layering explicitly.
     *
     * @param interfaces  ascending radii, size `n_bands + 1`
     * @param n_elements  elements per band, size `n_bands`, each at least one
     * @param model       optional, used only to name bands and mark fluid ones
     *
     * @throws std::invalid_argument if the sizes disagree, the interfaces are
     *         not strictly ascending, or an element count is below one
     */
    static RadialLayering FromInterfaces(const std::vector<double>& interfaces,
                                         const std::vector<int>& n_elements,
                                         const Geo::RadialModel1D* model
                                             = nullptr);

    /**
     * @brief The same bands, re-counted so elements come out near-cubic.
     *
     * @param angular_width_xi  of one chunk face along xi [rad]
     * @param angular_width_eta the same along eta
     * @param surface_lateral_xi  lateral count at the top along xi
     * @param surface_lateral_eta the same along eta
     * @param doubling_radii  where the count halves going inward [m]
     *
     * Element counts only ever rise, so nothing this returns is coarser than
     * the resolution rule already accepted.
     */
    RadialLayering WithCubicElements(
        double angular_width_xi, double angular_width_eta,
        int surface_lateral_xi, int surface_lateral_eta,
        const std::vector<double>& doubling_radii) const;

    const std::vector<RadialBand>& Bands() const { return bands_; }
    int NumBands() const { return static_cast<int>(bands_.size()); }

    /// Total elements across the radius — the mesh's element count in z.
    int TotalElements() const;

    double RadiusBottom() const;
    double RadiusTop() const;

    /**
     * @brief Radius at the normalised radial coordinate @a t in [0, 1].
     *
     * Monotone and piecewise linear, uniform *in element index* rather than in
     * radius, so that `RadiusAt(k / TotalElements())` is exactly an element
     * boundary and, at a band edge, exactly an interface radius.
     */
    double RadiusAt(double t) const;

    /// Band containing the element with radial index @a k in [0, TotalElements).
    int BandOfElement(int k) const;

    /// Band containing radius @a r, clamped to the ends of the range.
    int BandOfRadius(double r) const;

    /// True if any band is fluid — i.e. the mesh needs fluid-solid coupling.
    bool HasFluid() const;

private:
    std::vector<RadialBand> bands_;
    /// Cumulative element offsets, size NumBands() + 1; last entry is the total.
    std::vector<int> first_element_;

    void BuildOffsets();
};

}  // namespace mesher::sphere

#endif  // SEM_MESH_RADIAL_LAYERING_HPP
