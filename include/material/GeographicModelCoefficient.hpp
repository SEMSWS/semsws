// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeographicModelCoefficient.hpp
 * @brief A model on latitude, longitude and depth, evaluated on the mesh
 *
 * The other two coefficients in this directory answer everywhere. A 1D model is
 * defined from the centre of the planet to the surface, and CRUST1.0 covers the
 * whole globe with a 1D model underneath it for wherever it does not; both can
 * be asked for a point without either of us wondering first whether the point
 * is in them.
 *
 * A user's own model is not like that. It is a box — a chunk of the upper
 * mantle, a lithosphere under one array — and the interesting question is not
 * how to interpolate inside it but what to do at a point outside it, which on
 * any real mesh there will be. Continuing the edge sideways is the obvious
 * answer and it is the wrong one: it fills half a mesh with the values of a
 * boundary, produces a wavefield that looks entirely plausible, and is a model
 * of nowhere. So there is no fallback here, deliberately. Every way out of the
 * box is a ruling of its own —
 *
 *   above the shallowest level   the level, continued upwards. A mesh with
 *                                relief reaches above any file that starts at
 *                                sea level, and continuing the top level adds
 *                                no discontinuity to anything.
 *   below the deepest level      refused. Continuing the bottom level puts an
 *                                interface exactly where the file happens to
 *                                stop, and that is a reflector nobody asked
 *                                for and everybody would believe. Bar the sag:
 *                                a mesh does not lie on the shells it was cut
 *                                at, so a band cut at the depth the file stops
 *                                at -- which is what the refusal asks for --
 *                                has its deepest layer of quadrature points a
 *                                metre or two past the file, and refusing
 *                                those would refuse every model ever cut to
 *                                its own band.
 *   outside laterally            refused, naming the point. This is the
 *                                coverage failure a plausible-looking
 *                                wavefield hides best.
 *
 * — and the two refusals are why a band gets checked against its model before
 * a mesh is touched, in GeographicGrid::CheckBand: a model that stops short of
 * its band in depth is two numbers failing to reach each other and the user
 * should hear it while looking at the config, not at whichever quadrature point
 * happened to be evaluated first.
 *
 * ---- The transform chain -------------------------------------------------
 *
 * Crust1Coefficient's, step for step, because there is one right way to get
 * from a quadrature point to a place on the Earth and a second way to do it is
 * a second way to get it wrong: transform to Cartesian, un-stretch the
 * ellipticity, take the radius, read the geocentric latitude off the
 * colatitude, normalise the longitude, look up.
 *
 * One thing differs, and it is the bug that named Geo::Latitude. Crust1
 * converts to the geographic convention itself, at the call site, because
 * CRUST1.0 is drawn on a map and there is nothing else it could be. A user's
 * file is drawn on whichever convention its author used and says so in its
 * `latitude` key, so the latitude is handed over typed and the grid converts
 * to what the file wants. Nothing here knows which of the two that is, which is
 * the only way of never getting it wrong.
 */

#ifndef SEM_MATERIAL_GEOGRAPHIC_MODEL_COEFFICIENT_HPP
#define SEM_MATERIAL_GEOGRAPHIC_MODEL_COEFFICIENT_HPP

#include "geo/Crust1Model.hpp"
#include "geo/EllipticityModel.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeographicGrid.hpp"
#include "material/RadialModelCoefficient.hpp"

#include <mfem.hpp>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace SEM {

using mfem::real_t;

struct GeographicModelOptions {
    /**
     * @brief The band this coefficient fills.
     *
     * Held rather than checked and thrown away, because the refusal at a
     * quadrature point has to name the band and its depth range, and by then
     * the config that knew both is long out of reach. The same value is what
     * GeographicGrid::CheckBand was given, and passing the two the same struct
     * is what keeps the message at the point and the message at the load
     * describing one band rather than two.
     */
    Geo::GeographicBandRequirement band;

    /**
     * @brief The spheroid the mesh was stretched onto, or null.
     *
     * Same reason as everywhere else, and it bites harder here than on a 1D
     * model: the physical radius of a point on a spheroidal mesh differs from
     * the radius its shell was built at by up to 14 km, and a file whose levels
     * are 20 km apart would then be read a whole level out at the poles. The
     * file itself carries no ellipticity correction, which is the other half of
     * the same rule — the un-stretching happens here and once, so a constant
     * depth in the file is a spheroidal shell in the mesh by itself.
     */
    std::shared_ptr<const Geo::EllipticityModel> ellipticity;
};

/**
 * @class GeographicModelCoefficient
 * @brief One field of a gridded model, as an mfem::Coefficient.
 *
 * One object per field, as RadialModelCoefficient is, sharing the grid between
 * them: a 1 degree global model at 40 levels is 2.6 M rows and 117 MB of text,
 * and five fields reading it five times is the difference between a run that
 * starts and one that does not.
 */
class GeographicModelCoefficient : public mfem::Coefficient, public ModelSampler {
public:
    /**
     * @param grid     shared model; five fields of one band hold the same one
     * @param field    which column to report
     * @param options  the band it fills and the mesh's ellipticity
     *
     * @throws std::invalid_argument if the file has no column for @a field, or
     *         if it cannot fill the band at all. The second is
     *         GeographicGrid::CheckBand again, whose refusals are cheap and
     *         repeated here on purpose: a coefficient that cannot serve its
     *         band must not be constructible, whether or not the caller
     *         remembered to run the check. Its *warnings* are not repeated —
     *         they belong to the load report, which is printed once per band
     *         rather than once per field.
     */
    GeographicModelCoefficient(std::shared_ptr<const Geo::GeographicGrid> grid,
                               RadialField field,
                               GeographicModelOptions options);

    /**
     * @brief The model at a quadrature point.
     *
     * @throws std::invalid_argument when the point is outside the model
     *         laterally, or below its deepest level; see the rulings at the top
     *         of this file. There is nothing to fall back to.
     *
     *         It throws rather than aborting so the refusal can be tested. The
     *         throw leaves a collective loop, so everything that can be
     *         settled before the mesh is settled there, and this is the
     *         backstop.
     */
    real_t Eval(mfem::ElementTransformation& T, const mfem::IntegrationPoint& ip) override;

    /**
     * @brief Every column of the file at a mesh point, with Eval's frame and
     *        refusals: the anisotropic solid's parameters are read here, all
     *        at once, in the file's column order (GeographicGrid::FieldIndex).
     *        @a out holds the grid's FieldCount() values.
     */
    void ValuesAt(const double xyz[3], double* out) const;

    /**
     * @brief vp, vs, rho, qkappa and qmu at a quadrature point, from one
     *        lookup, with Eval's refusals. A column the file has not is 0:
     *        which of them a band needs is GeographicGrid::CheckBand's
     *        ruling, and @a field plays no part.
     */
    ModelValues Sample(mfem::ElementTransformation& T,
                       const mfem::IntegrationPoint& ip) override;

private:
    /**
     * @brief The refusal a point outside the model earns. Never returns.
     *
     * Takes the point rather than the sample, because what the user needs is
     * where they were: a latitude and a longitude for a point off the map, and
     * a depth beside both depth ranges for one below the bottom. The grid's own
     * edges come from the grid and the band's from the options, so nothing here
     * has to be carried down from Eval but the place.
     */
    [[noreturn]] void Refuse(Geo::GeographicMiss miss, Geo::Latitude lat,
                             double lon_deg, double depth) const;

    std::shared_ptr<const Geo::GeographicGrid> grid_;
    RadialField field_;
    GeographicModelOptions options_;
    /// Column of vp, vs, rho, qkappa and qmu, or -1 where there is none.
    int columns_[5];
};

/**
 * @brief What a band needs of its model, assembled where the band is known.
 *
 * The three things a GeographicBandRequirement states are known in three
 * different places and in one place together, which is here.
 *
 * Whether the band carries a shear modulus is not in the config at all and
 * never will be: it is which material the builder is making, a solid or a
 * fluid, and that is the whole derivation -- there is no key a user could
 * contradict it with, which is the reason it is a parameter and not a field of
 * the entry. Whether the run attenuates is the material's AttenuationConfig,
 * for the same reason: it is a property of the run, not of the band.
 *
 * How deep the band reaches is the mesher's layer record read against the
 * model's layer table -- exactly the pair the bundle already carries for the
 * fields it builds, which is why the bundle is the argument and not a radius.
 * That range is what turns "the model stops at 220 km under a band that
 * reaches 400" from a refusal at whichever quadrature point happened to be
 * evaluated first into an arithmetic fact stated while the user is still
 * looking at the config.
 *
 * The range is left unstated -- DepthStated() false -- when the mesh carries
 * no layer record, or records a layer this model does not name. That is not a
 * failure and must not be one: meshes built before the record existed are
 * legitimate, and all that is lost is the early message.
 * GeographicModelCoefficient still refuses at the point.
 */
Geo::GeographicBandRequirement MakeGeographicBandRequirement(
    const RadialModelBundle& bundle, int attribute, bool elastic,
    bool attenuation);

/**
 * @brief The 1D model a geographic one is read in the frame of.
 *
 * A geographic band takes no value from a 1D model. What it takes is the frame
 * -- the surface radius its depths are measured down from, the spheroid its
 * points are un-stretched onto, and, where the mesher recorded one, the layer
 * table the band's depth range is read off. `model` being the file, there is no
 * key left for a config to name that model with, so it is whatever the default
 * is whichever model the mesh was cut from.
 *
 * Which is why this exists rather than RadialModelBundle::Make being called
 * here as the radial modes call it. Make refuses a mesh whose recorded layer
 * names its model does not have, and that refusal is right where the values
 * come from the model: a mesh cut from one and filled from another is exactly
 * the mistake it catches, and its advice -- fill it from the model it was cut
 * from -- is advice a config can act on. Here it is not. No value comes from
 * the model, the two that can be named differ only in how they cut the crust,
 * and a mesh built from `prem_one_crust` records its crustal band as `crust`,
 * which PREM has no layer called. The run would end over a name that decides
 * nothing, quoting advice there is no key to follow.
 *
 * So a name this model does not have is dropped rather than refused, and the
 * band it belongs to is left with no stated depth range -- which is what
 * MakeGeographicBandRequirement already rules for a mesh that recorded no layer
 * at all, and for the same reason. All that is lost is the early message. The
 * coefficient still refuses at every point the model does not cover.
 */
RadialModelBundle MakeGeographicFrame(const std::string& model_name,
                                      bool ellipticity,
                                      const std::vector<std::string>& layers);

/**
 * @brief A source that reads a table once per node and shares its values.
 *
 * A whole model per rank is large (about 100 MB for a 1 degree global model
 * at 40 levels). Every rank evaluates the model at its own quadrature points,
 * anywhere on the
 * lattice, and the load's checks -- a hole in the lattice, no bulk modulus, a
 * band reaching below the model -- are over the whole table, so a rank cannot
 * read only the corner it needs without the checks seeing less than the file.
 * What is shared instead is the copy: the node's first rank reads and checks
 * the file, its values go into one MPI shared-memory window, and every rank of
 * the node builds its table over that window. The answers are bit for bit the
 * ones a rank's own copy gave.
 *
 * Collective over @a comm at every call of the source, and so is releasing the
 * last table built from it. A refusal on the reading rank reaches every rank of
 * the node, which throws the same std::invalid_argument.
 */
Geo::ColumnTableSource ReadOncePerNode(MPI_Comm comm);

/**
 * @brief The models one material has read, so that it reads each of them once.
 *
 * Sharing a grid between the fields of a band is not a choice -- a 1 degree
 * global model at 40 levels is 117 MB of text, and five fields reading it five
 * times is the difference between a run that starts and one that does not.
 * Sharing it between *bands* is the same arithmetic one level up, and the case
 * is not hypothetical: the plan's own advice for keeping a global model
 * manageable is to cut it per band, and a whole Earth then names one file from
 * several entries.
 *
 * It is sound and not merely cheap, because a model file is described by
 * nothing but itself. The columns, the units and the latitude convention are
 * declared in the file, and `model` is the only key an entry carries, so two
 * entries naming one path are asking for one model and cannot be asking for
 * two.
 *
 * CRUST1.0 goes through it too (Crust1): one rank reads its tables once and
 * a node shares one copy of the cells.
 *
 * Held by the builder for the length of one material and destroyed with it. A
 * cache that outlived the run would have to answer what happens when the file
 * on disk changes underneath it, and nothing here wants that question.
 */
class GeographicModelCache {
public:
    /// The ranks that build the material together; Open is collective over
    /// them, and a model is read once per node of them (ReadOncePerNode).
    explicit GeographicModelCache(MPI_Comm comm) : comm_(comm) {}

    /**
     * @brief The model at @a path, read on the first ask and shared after it.
     *
     * @param path            resolved already; the key is taken as given
     * @param surface_radius  the radius `depth` is measured down from, from
     *                        the band's own 1D model
     *
     * @throws std::invalid_argument if the file cannot be read -- the message
     *         is GeographicGrid's, naming the file and the line -- and if a
     *         second band asks for a file already read against a different
     *         surface radius. The second is why the radius is passed on every
     *         call rather than only on the first: one path meaning two models
     *         is precisely what the config surface promises cannot happen, and
     *         handing back the first grid without looking would keep the
     *         promise by declining to check it.
     */
    std::shared_ptr<const Geo::GeographicGrid> Open(const std::string& path,
                                                    double surface_radius);

    /**
     * @brief CRUST1.0 from @a directory, thinned as @a options says, read on
     *        the first ask and shared after it.
     *
     * The comm's first rank reads and thins the tables; the cells go into one
     * MPI shared-memory window a node, passed between nodes by their first
     * ranks, and every rank looks up in its node's copy (Crust1Model's cells
     * constructor). The lookups are bit for bit the reader's. Keyed on the
     * directory and the sediment threshold, the two things the cells depend
     * on. Collective over the comm, and so is releasing the last model built
     * from it.
     *
     * @throws std::runtime_error on every rank, with the reader's message, if
     *         the reading rank could not read the tables
     */
    std::shared_ptr<const Geo::Crust1Model> Crust1(
        const std::string& directory, const Geo::Crust1ModelOptions& options);

private:
    /// Keyed on the path as the caller resolved it. Two spellings of one file
    /// read it twice, which wastes memory and cannot mislead -- the opposite
    /// way round, canonicalising here, would mean this class deciding what two
    /// paths on a network filesystem have in common.
    std::map<std::string, std::shared_ptr<const Geo::GeographicGrid>> by_path_;
    std::map<std::pair<std::string, double>,
             std::shared_ptr<const Geo::Crust1Model>> crust1_;
    MPI_Comm comm_;
};

}  // namespace SEM

#endif  // SEM_MATERIAL_GEOGRAPHIC_MODEL_COEFFICIENT_HPP
