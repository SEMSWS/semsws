// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicInput.hpp
 * @brief From a configuration to an isotropic material, acoustic or elastic
 *
 * LoadIsotropicInput reads what a config names into an IsotropicInput;
 * BuildIsotropicMaterial makes the material from one. Both serve a fluid and a
 * solid: a fluid is the one that has no `vs` and no `qmu`.
 */

#ifndef SEM_ISOTROPIC_INPUT_HPP
#define SEM_ISOTROPIC_INPUT_HPP

#include "config/ConfigTypes.hpp"
#include "geo/CartesianGrid.hpp"
#include "geo/Crust1Model.hpp"
#include "geo/GeoConstants.hpp"
#include "material/MaterialField.hpp"

#include <memory>
#include <string>
#include <vector>

namespace SEM {

using mfem::real_t;

/**
 * @struct IsotropicBand
 * @brief Where one attribute of a mesh, or the whole of it, takes its
 *        properties from
 */
struct IsotropicBand {
    int attribute = 0;          ///< Mesh element attribute; 0 for the whole mesh
    /// "constant" | "grid" | "adios2" | "radial_1d" | "crust1" |
    /// "geographic_grid"
    std::string mode = "constant";

    // constant
    real_t vp = 0.0;            ///< P-wave velocity (m/s)
    real_t vs = 0.0;            ///< S-wave velocity (m/s), solid only
    real_t rho = 0.0;           ///< Density (kg/m^3)
    real_t Qkappa = 0.0;        ///< Q factor for bulk modulus (0 = unspecified)
    real_t Qmu = 0.0;           ///< Q factor for shear modulus (0 = unspecified), solid only

    /// grid: the band's own model, read through ColumnTable.
    std::shared_ptr<const Geo::CartesianGrid> cartesian_grid;

    // adios2: pre-computed GLL data over the whole mesh, Q rather than 1/Q
    std::shared_ptr<MaterialField> adios2_vp;
    std::shared_ptr<MaterialField> adios2_vs;       ///< solid only
    std::shared_ptr<MaterialField> adios2_rho;
    std::shared_ptr<MaterialField> adios2_qkappa;   ///< optional
    std::shared_ptr<MaterialField> adios2_qmu;      ///< optional, solid only

    // radial_1d: a spherically symmetric reference model, evaluated where the
    // solver asks, so the band keeps the gradient inside it.
    std::string radial_model = Geo::kDefaultRadialModel;
    bool radial_ellipticity = false;  ///< must match how the mesh was built

    // crust1: the band is crust, and takes CRUST1.0 over the 1D model's
    // mantle. Which bands are crust is then a fact in the config rather than
    // "everything above the Moho".
    Geo::Crust1Settings crust1;

    // geographic_grid: the user's own model on latitude, longitude and depth.
    //
    // The path and not the model, unlike cartesian_grid, because this file is
    // opened in the builder rather than in the loader, as crust1's tables are:
    // everything the read needs is in reach there and nowhere else at once --
    // the surface radius the depths are measured from and the ellipticity
    // spline both come from the band's RadialModelBundle, and the band's own
    // depth range comes from that bundle's layer record, which is what lets a
    // model too shallow for its band be refused before a quadrature point is
    // evaluated. The radial_* fields are read with it and supply that frame,
    // not any value: a point the model does not cover is refused rather than
    // filled from anywhere else.
    std::string geographic_model_file;
};

/**
 * @struct IsotropicInput
 * @brief Everything an isotropic material is made from
 */
struct IsotropicInput {
    /// One band per attribute.
    std::vector<IsotropicBand> bands;
    /// A single band, over every element whatever its attribute.
    bool whole = false;

    /// Which of the 1D model's layers each attribute is, by name, as the
    /// mesher recorded it. Empty when the mesh has no record, and the layer is
    /// then worked out from a radius. See geo/MeshProvenance.hpp.
    std::vector<std::string> layer_of_attribute;

    AttenuationConfig attenuation;
};

/**
 * @brief Read what a material config names.
 *
 * @param elastic  a solid, with `vs` and `qmu`; otherwise a fluid
 * @param dim      2 or 3
 * @param comm     the ranks building the material; a gridded file is read once
 *                 per node of them (ReadOncePerNode)
 */
IsotropicInput LoadIsotropicInput(const MaterialConfig& config, bool elastic,
                                  int dim, MPI_Comm comm);

/**
 * @brief The material an input describes, its moduli unrelaxed when it
 *        attenuates.
 *
 * Instantiated for IsotropicAcousticMaterialT and IsotropicElasticMaterialT.
 *
 * @param fes  scalar finite element space
 * @param ir   tensor-product GLL rule
 */
template <class Material>
std::unique_ptr<Material> BuildIsotropicMaterial(const IsotropicInput& data,
                                                 mfem::ParFiniteElementSpace& fes,
                                                 const mfem::IntegrationRule& ir);

}  // namespace SEM

#endif  // SEM_ISOTROPIC_INPUT_HPP
