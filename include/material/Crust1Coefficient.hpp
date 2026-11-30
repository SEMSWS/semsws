// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Coefficient.hpp
 * @brief CRUST1.0 on the mesh, with a 1D model underneath
 *
 * The hard part is not reading CRUST1.0 but deciding where its layers land.
 * The mesh's crust is whatever the mesher built — PREM's 24.4 km unless the
 * Moho was fitted — while CRUST1.0's runs from 7 km under the oceans to 70
 * under Tibet. Taken at face value the two disagree almost everywhere, and a
 * point 30 km down would be given mantle by the mesh's own layering and lower
 * crust by CRUST1.0, or the reverse.
 *
 * So the crust is *stretched*: the mesh's crust, whatever its thickness, is
 * mapped onto CRUST1.0's, and the point is looked up at the depth it
 * corresponds to. A point a third of the way down the mesh's crust reads a
 * third of the way down the real one. Every layer then lands inside the
 * meshed crust at its right relative position, the Moho jump stays exactly on
 * the element boundary the mesher put it on, and no mesh has to be rebuilt to
 * change crustal model.
 *
 * What it gives up is the absolute depth of each internal boundary: under
 * Tibet the sediment/basement contact is placed at a third of 24.4 km rather
 * than a third of 70. Fitting the mesh's Moho to CRUST1.0 first removes that
 * error, because then the two crusts have the same thickness and the stretch
 * becomes the identity. This is the same trade SPECFEM makes.
 */

#ifndef SEM_MATERIAL_CRUST1_COEFFICIENT_HPP
#define SEM_MATERIAL_CRUST1_COEFFICIENT_HPP

#include "geo/GeoConstants.hpp"
#include "geo/Crust1Model.hpp"
#include "geo/EllipticityModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/RadialModelCoefficient.hpp"

#include <mfem.hpp>

#include <memory>
#include <string>

namespace SEM {

using mfem::real_t;

struct Crust1Options {
    /**
     * @brief Map the mesh's crust onto CRUST1.0's rather than using depth
     *        directly.
     *
     * On unless the mesh's Moho was fitted to the same crustal model, in which
     * case the two thicknesses already agree and either setting gives the
     * same answer.
     */
    bool stretch = true;

    /**
     * @brief Radius of the mesh's Moho [m]; zero takes it from the 1D model.
     *
     * This is the shell the mesher actually put the Moho on, which is what the
     * stretch has to be anchored to. It is not always the 1D model's: a mesh
     * can be built with the crust as one band or three.
     */
    double mesh_moho_radius = 0.0;

    /// Radius of the mesh's free surface [m]; zero takes it from the 1D model.
    double mesh_surface_radius = 0.0;

    /**
     * @brief The spheroid the mesh was stretched onto, or null.
     *
     * Same reason as everywhere else: on a spheroidal mesh the physical radius
     * differs from the shell radius by up to 14 km, which at the Moho is the
     * difference between crust and mantle.
     */
    std::shared_ptr<const Geo::EllipticityModel> ellipticity;

    /**
     * @brief Which of the 1D model's layers each attribute is, or null.
     *
     * Two things read it. Below the Moho, where CRUST1.0 has nothing to say,
     * it picks the layer the 1D model answers from -- the same lookup a
     * radial_1d band does, settled the same way. And it decides *which side of
     * the Moho a point is on at all*: the band it belongs to, not its radius.
     *
     * The two are not the same rule. A mesh face is curved and does not lie
     * exactly on the shell it was cut at, so the quadrature points along the
     * Moho fall a little either side of it. Asked by radius, a crustal band's
     * bottom row of points is answered from under the Moho and a mantle band's
     * top row from CRUST1.0 -- one row of nodes on the strongest interface in
     * the model given the wrong material, on every element of the face. Asked
     * by band, they are answered as what they are. This is the ruling
     * RadialModelCoefficient::LayerOfElement already makes for the same reason:
     * a mesh element never straddles a discontinuity, so which side of one it
     * is on is a property of the element.
     *
     * The radius is still the rule when the record is absent, which is all a
     * mesh built elsewhere can offer.
     */
    std::shared_ptr<const std::vector<int>> layer_of_attribute;
};

/**
 * @brief Whether a point is crust, which CRUST1.0 answers for.
 *
 * By the model layer it belongs to when that is known -- a layer lies wholly
 * above the Moho or wholly below it, so its top decides for every point of it
 * -- and by its radius otherwise. See Crust1Options::layer_of_attribute for why
 * the layer and not the radius. @a layer is -1 when unknown.
 */
bool IsCrustal(const Geo::RadialModel1D& model, int layer, double radius,
               double moho_radius);

/**
 * @brief CRUST1.0 at a point of the mesh's crust.
 *
 * With @a stretch the point's fraction of the way down the mesh's crust, from
 * @a surface_radius to @a moho_radius, is read the same fraction of the way
 * down CRUST1.0's, from its solid surface to its Moho; without, at its depth
 * below @a model_surface. The one statement Crust1Coefficient and model_grid
 * share, so the grid a tool writes is the crust the solver reads.
 *
 * @param lat  geographic latitude [deg], as CRUST1.0 is indexed
 */
Geo::Crust1Sample Crust1AtRadius(const Geo::Crust1Model& crust, double lat,
                                 double lon, double radius,
                                 double model_surface, double moho_radius,
                                 double surface_radius, bool stretch);

/**
 * @class Crust1Coefficient
 * @brief One field of CRUST1.0 above the Moho, of the 1D model below it.
 *
 * Shares its model and its 1D fallback between fields, so the 2.3 MB of tables
 * are read once per material rather than once per field.
 */
class Crust1Coefficient : public mfem::Coefficient, public ModelSampler {
public:
    Crust1Coefficient(std::shared_ptr<const Geo::Crust1Model> crust,
                      std::shared_ptr<const Geo::RadialModel1D> fallback,
                      RadialField field, Crust1Options options);

    real_t Eval(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override;

    /// Every field at the point, from one transform; @a field plays no part.
    ModelValues Sample(mfem::ElementTransformation& T,
                       const mfem::IntegrationPoint& ip) override;

private:
    /// The 1D model's answer, for below the Moho and for Q.
    ModelValues Fallback(double radius, int attribute) const;

    /// Whether the band @a attribute is crust, from the mesher's record; the
    /// radius decides when there is no record. See layer_of_attribute.
    bool IsCrustalBand(int attribute, double radius) const;

    std::shared_ptr<const Geo::Crust1Model> crust_;
    std::shared_ptr<const Geo::RadialModel1D> fallback_;
    RadialField field_;
    Crust1Options options_;
    double moho_radius_ = 0.0;
    double surface_radius_ = 0.0;
};

/**
 * @brief The Earth model a run asked for, every field at once.
 *
 * The 1D model when CRUST1.0 is off. When it is on, the velocities and the
 * density are CRUST1.0's above the Moho and Q is the 1D model's, read as a
 * radial_1d band reads it, so that a builder writes the loop once and does not
 * care which. The crustal model is passed in rather than read here: it is
 * 2.3 MB of tables.
 *
 * The attribute is the band being filled. A crustal model fills the crust, so
 * being handed a band that is not crustal is a mistake in the config rather
 * than a case to handle, and it is refused here while the layering is still
 * in reach.
 */
std::unique_ptr<ModelSampler> MakeEarthSampler(
    const RadialModelBundle& bundle,
    const std::shared_ptr<const Geo::Crust1Model>& crust,
    const Geo::Crust1Settings& settings, int attribute);

}  // namespace SEM

#endif  // SEM_MATERIAL_CRUST1_COEFFICIENT_HPP
