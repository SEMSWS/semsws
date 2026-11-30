// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Surface.hpp
 * @brief CRUST1.0's Moho as a surface a mesh can be fitted to
 *
 * `Crust1Model` answers what the crust is at a point. A mesher asks a different
 * question -- where does the Moho go, as one smooth surface an element face can
 * land on -- and the published model cannot answer it as it stands.
 *
 * CRUST1.0 is piecewise constant on one-degree cells, and neighbouring cells
 * differ by as much as 28.80 km: at 24.5 S, 71.5 W the Moho steps from 11.00 to
 * 39.80 km deep across the 101 km to the next cell, which is the Peru-Chile
 * margin doing in one cell what it does in reality over a hundred kilometres of
 * subducting slab. A conforming face cannot follow a step, and refining is no
 * answer to it: the step is in the data, so a smaller element only resolves it
 * better. Measured over the globe, the largest change across one element edge
 * falls from 21.73 to 15.60 km when the lateral count goes from 128 to 256 --
 * a quarter, for twice the mesh -- while the same traverse over a surface
 * filtered to 200 km halves with the element, 6.75 to 3.38 km, because there
 * the surface is smooth and the element is only sampling it. The data has to
 * be low-passed to what the mesh can represent, which is what the free surface
 * already does -- see `TopographyFilterWidth`, where the width comes from the
 * mesh rather than from a constant.
 *
 * So the Gaussian width arrives from the caller. Choosing it is the mesher's
 * business: it is the element size and the element order that say what a face
 * can carry, and neither is visible from here.
 */

#ifndef SEM_GEO_CRUST1_SURFACE_HPP
#define SEM_GEO_CRUST1_SURFACE_HPP

#include "geo/Crust1Model.hpp"
#include "geo/RadialSurface.hpp"

#include <memory>
#include <vector>

namespace SEM {
namespace Geo {

/**
 * @class Crust1MohoSurface
 * @brief The CRUST1.0 Moho, smoothed on the sphere, as a radial surface.
 *
 * The smoothing is a Gaussian in *great-circle distance*, not in latitude and
 * longitude. The two are the same thing near the equator and nothing like each
 * other near the poles, where a degree of longitude is 970 m at 89.5 N: a
 * kernel stated in degrees is not a kernel in kilometres, it narrows to
 * nothing towards the pole, and it never carries weight across the pole at all
 * -- two points a hundred kilometres apart either side of it are half the
 * planet apart in longitude. The mesh has elements there like anywhere else,
 * and they are the ones a step would break.
 *
 * The field is smoothed once at construction and read back by interpolation.
 * The mesher calls `RadiusAt` once per node of every element face on the
 * interface -- hundreds of thousands of them on a global mesh -- and a
 * convolution over 64800 cells per call would cost more than everything else
 * the mesher does together.
 *
 * It is smoothed on the model's own one-degree lattice, which is where
 * `Crust1Model` already puts CRUST1.0: the published table is exactly a
 * bilinear field on those cell centres, so this surface is as faithful to it
 * as the model is, and a width of zero is a no-op rather than a near-miss.
 * What that ordering costs is smoothing the sampled field instead of sampling
 * the smoothed one, and the two differ where the surface is steepest --
 * measured against a convolution centred on the query point itself, tens of
 * metres over most of the globe and up to 0.5 km on the Andean margin at a 150
 * km width, worst when the width is near the cell and falling away either side
 * of that. Both are the same two operations in the other order; neither is the
 * error of the other.
 */
class Crust1MohoSurface : public RadialSurface {
public:
    /**
     * @brief Smooth the Moho and hold it.
     *
     * @param crust           the model; shared, since a run holds one
     * @param surface_radius  radius of zero elevation [m], i.e. sea level
     * @param sigma           Gaussian width [m], measured along the surface.
     *                        Zero means no smoothing and returns CRUST1.0
     *                        exactly, which is right for reading the model and
     *                        wrong for fitting a mesh to it
     *
     * Costs one convolution over the model's 64800 cells: 24 ms at a 200 km
     * width, and 3 ms at none.
     *
     * @throws std::invalid_argument if @a crust is null or @a sigma is negative
     */
    Crust1MohoSurface(std::shared_ptr<const Crust1Model> crust,
                      double surface_radius, double sigma);

    /**
     * @brief Radius of the smoothed Moho [m], in a *geocentric* direction.
     *
     * Geocentric because that is what RadialSurface promises and what
     * RadialSurfaceFit hands it: a node of the mesh is a direction from the
     * centre, and turning it into a latitude gives a geocentric one. CRUST1.0
     * is published on geographic latitude, like every dataset drawn on a map,
     * so the conversion happens here rather than at the call site -- which is
     * the same conversion Crust1Coefficient was missing, where it read the
     * crust from up to 21.4 km away.
     *
     * Use RadiusAtGeographic to ask in the data's own frame.
     */
    double RadiusAt(Latitude lat, double lon_deg) const override;

    /**
     * @brief Radius of the smoothed Moho [m] at a *geographic* latitude.
     *
     * The frame CRUST1.0 is published in, and the one to compare against
     * Crust1Model with. Bilinear between the cell centres the field was
     * computed on, by the same interpolation `Crust1Model::CellAt` performs, so
     * that a width of zero reproduces `MohoElevation` exactly rather than
     * approximately.
     */
    double RadiusAtGeographic(double lat_deg, double lon_deg) const;

    /**
     * @brief Area-weighted mean Moho radius [m].
     *
     * This is where the radial layering puts the band boundary, and what the
     * fit then moves the nodes off, so it has to be the mean of the surface
     * that is actually fitted rather than of the table.
     *
     * Area-weighted, because a one-degree cell at 89.5 N covers a hundredth of
     * the ground one at the equator does. Weighting them equally over-counts
     * the thick polar crust (by about 1.5 km).
     */
    double NominalRadius() const override { return nominal_; }

    const char* Name() const override { return "crust1-moho"; }

    /// The width the field was smoothed with [m]; zero if it was not.
    double FilterWidth() const { return sigma_; }

    /// Shallowest and deepest radius in the smoothed field [m], for the mesh
    /// report and for bounding how far the fit has to move a node.
    void RadiusRange(double& lowest, double& highest) const;

private:
    /// The model's lattice.
    static constexpr int kNumLat = Crust1Model::kNumLat;
    static constexpr int kNumLon = Crust1Model::kNumLon;

    /// Held, not read again after construction: the surface is one reading of
    /// this model, and there is no sense in it outliving what it is a reading of.
    std::shared_ptr<const Crust1Model> crust_;

    std::vector<double> radius_;  ///< [m], south to north, then west to east
    double sigma_ = 0.0;
    double nominal_ = 0.0;
};

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_CRUST1_SURFACE_HPP
