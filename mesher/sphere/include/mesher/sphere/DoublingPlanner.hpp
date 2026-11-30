// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DoublingPlanner.hpp
 * @brief Where the lateral resolution should change, solved rather than guessed
 *
 * A cubed-sphere mesh carries one lateral element count per radial band, and
 * the count may halve going inward at a doubling. Choosing those radii is the
 * single decision that sets how large the mesh is: get it wrong outward and the
 * crust is under-resolved, wrong inward and the deep mantle is meshed twenty
 * times finer than any wave there can see.
 *
 * It is worth solving properly because it is a small, exactly solvable problem.
 *
 * ---- The model reduces to one curve -------------------------------------
 *
 * Whatever the velocity model — one dimension, a 3D crust over a 1D mantle, or
 * something not written yet — all the mesher needs from it is the largest
 * element that still resolves the slowest wave anywhere on that shell:
 *
 *     h_max(r) = (N+1) * min_over_sphere v_s(r, lat, lon) / (f_max * ppw)
 *
 * That is the same convention util/WavelengthReport checks against, so a mesh
 * built to it passes that check rather than merely almost passing it. A model
 * supplies this through ShellVelocitySource and nothing else, which is what
 * keeps the planner independent of what the model is.
 *
 * ---- The mesh is a staircase --------------------------------------------
 *
 * Lateral size is `r * width / n(r)`, and `n` only ever halves going inward.
 * So a plan is a choice of the surface count and of where the halvings happen,
 * and the constraint is that `h_lat(r) <= h_max(r)` everywhere.
 *
 * ---- Why this is not greedy ---------------------------------------------
 *
 * The obvious rule — coarsen as soon as the elements are twice finer than
 * needed — fails on any low-velocity zone, and the Earth has one at 80 to 220
 * km. Coarsening just above it satisfies the constraint where the decision is
 * made and violates it a hundred kilometres below, where the velocity drops
 * again. A rule that only looks at the radius it is standing on cannot see
 * that.
 *
 * So it is solved as a shortest path instead: the state is (radius, how many
 * times the count has halved), the moves are "step inward" and "halve here",
 * and the cost is the elements each step adds. Levels are at most log2(n) and
 * radii are a few hundred samples, so the exact optimum costs microseconds.
 *
 * ---- What it optimises ---------------------------------------------------
 *
 * Element count divided by the time step, which is what a run pays. Not the
 * count alone: that was the objective until a measurement showed the plan with
 * the fewest elements running 3.3 times slower than one with more, because the
 * doubling slab it chose cut the time step by four. Elements and the time step
 * do trade against each other, through the slab, and the thing being minimised
 * has to say so.
 *
 * The time step is a minimum over the whole mesh, so it does not compose into
 * a shortest path. It is enumerated instead: every value any configuration
 * could produce becomes a floor, the search minimises elements subject to
 * keeping it, and the winner is whichever pass ends with the smallest
 * elements-per-time-step. That is exact, and the candidate list is a few
 * hundred entries.
 *
 * Resolution and the time step are different questions and read different
 * numbers: resolution is the *largest* dimension of an element against the
 * *shear* speed, the time step is the *smallest* against the *compressional*
 * one. A planner given only the shear speed cannot see half of what it is
 * choosing.
 */

#ifndef SEM_MESH_DOUBLING_PLANNER_HPP
#define SEM_MESH_DOUBLING_PLANNER_HPP

#include "geo/Crust1Model.hpp"
#include "geo/MeshProvenance.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <functional>
#include <memory>

#include <string>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/**
 * @brief The slowest wave on a shell, however the model knows it.
 *
 * The only thing a velocity model has to tell the planner. A 1D model answers
 * from its layer table; a 3D crust answers by scanning its own cells; a future
 * tomographic model answers however it likes. Radii are the *spherical* ones
 * the mesh's shells were built at, not physical radii on a spheroid.
 */
class ShellVelocitySource {
public:
    virtual ~ShellVelocitySource() {}

    /**
     * @brief Slowest shear velocity anywhere on the shell at @a radius [m/s].
     *
     * Shear rather than compressional because it is the shorter wavelength and
     * therefore the binding one. A fluid shell has no shear wave, and must
     * report its compressional velocity instead of zero — zero would demand an
     * infinitely fine mesh for a wave that does not exist.
     */
    virtual double MinVelocity(double radius) const = 0;

    /**
     * @brief Fastest compressional velocity on the shell [m/s].
     *
     * The time step is set by the *compressional* wave and the *smallest*
     * element dimension, while the resolution is set by the shear wave and the
     * largest. A planner that knows only one of them is choosing a mesh by
     * element count and calling it cost.
     */
    virtual double MaxVelocity(double radius) const = 0;

    /// For the report, so a plan says what it was planned against.
    virtual const char* Name() const = 0;
};

/// A 1D model, which is the same everywhere on a shell.
class RadialVelocitySource : public ShellVelocitySource {
public:
    explicit RadialVelocitySource(const Geo::RadialModel1D& model)
        : model_(&model) {}

    double MinVelocity(double radius) const override;
    double MaxVelocity(double radius) const override;
    const char* Name() const override { return "1D model"; }

private:
    const Geo::RadialModel1D* model_;
};

/**
 * @brief A 1D mantle with CRUST1.0 laid over it, as the mesher will build it.
 *
 * The crust is where the resolution is decided, and a 1D model does not know
 * what is there: PREM says 3.2 km/s at the top, CRUST1.0 says 0.44 in a
 * sediment basin, which is seven times the element count. Planning against the
 * 1D model and then running with the 3D crust is planning against a model that
 * will not be used.
 *
 * The radius is mapped onto the real crust exactly as Crust1Coefficient maps
 * it, so what the planner resolves is what the solver will evaluate.
 */
class Crust1VelocitySource : public ShellVelocitySource {
public:
    /**
     * @param crust        the crustal model
     * @param mantle       for below the Moho, and for the attenuation
     * @param moho_radius  the shell the mesher puts the Moho on [m]
     * @param sample_step  degrees between samples when scanning a shell; one
     *                     degree is every cell, which costs 64800 lookups per
     *                     radius and is still nothing
     */
    Crust1VelocitySource(std::shared_ptr<const Geo::Crust1Model> crust,
                         const Geo::RadialModel1D& mantle,
                         double moho_radius = 0.0,
                         double sample_step = 1.0);

    /**
     * @brief Look only inside this box, in geographic degrees.
     *
     * A chunk over Japan has no business being resolved against the slowest
     * sediment in the Caspian. Left alone, the whole sphere is scanned, which
     * is right for a ball and about three times too fine for a region -- the
     * slowest crust anywhere sets the element size everywhere, so the mesh is
     * built for a basin the domain does not contain.
     *
     * The box is the chunk's own footprint with a margin, and the margin
     * matters: the mesh is fitted after it is planned, and a node can end up
     * outside the box the plan was made in.
     */
    void RestrictTo(double lat_min_deg, double lat_max_deg,
                    double lon_min_deg, double lon_max_deg);

    double MinVelocity(double radius) const override;
    double MaxVelocity(double radius) const override;
    const char* Name() const override { return "1D model with CRUST1.0"; }

    double MohoRadius() const { return moho_radius_; }

private:
    std::shared_ptr<const Geo::Crust1Model> crust_;
    const Geo::RadialModel1D* mantle_;
    double moho_radius_ = 0.0;
    double surface_radius_ = 0.0;
    double sample_step_ = 1.0;
    double lat_min_ = -89.5, lat_max_ = 89.5;
    double lon_min_ = -179.5, lon_max_ = 180.0;
};

struct DoublingPlanOptions {
    /// Angular width of one chunk face along each axis [rad]; pi/2 both ways
    /// for a global mesh. They are separate because the counts are: a chunk 30
    /// degrees wide and 10 tall meshed with one count has elements three times
    /// longer than they are wide, and nothing in the plan would say so.
    double angular_width_xi = 1.5707963267948966;
    double angular_width_eta = 1.5707963267948966;

    /**
     * @brief How many faces of this width the mesh has: six, or one.
     *
     * Only the reported element counts depend on it -- a constant factor
     * cannot move the argument of a minimum -- but reporting a regional chunk
     * as six times its size is wrong in the one number a user reads to decide
     * whether to build it.
     */
    int faces = 6;

    // No cap on the lateral count: the count follows the model, and the plan
    // reports the cost in bytes so the user can decide.

    /// Smallest lateral count, at the centre. Below two a face has no interior.
    int min_lateral = 2;

    /**
     * @brief How close to its ideal thickness a slab must come.
     *
     * A slab is built from whole radial elements of the band it sits in, so it
     * gets the nearest whole number of them to a thickness of about twice the
     * coarse lateral size. Too far off and it cannot be built at all, so the
     * range is wide and exists to refuse the impossible rather than to choose
     * between the possible.
     *
     * The floor sits where a slab starts to cost skew: well-shaped slabs (shape
     * near 1) cost nothing, a squashed one (around 0.55) trades a few elements
     * for several degrees. The worst angle left (about 55 degrees) is the
     * template's own.
     */
    double min_slab_shape_ratio = 0.6;
    double max_slab_shape_ratio = 4.0;

    /// Cap on how many doublings a plan may use.
    int max_doublings = 6;

    /**
     * @brief Plan for a model this fraction slower than the one given.
     *
     * A mesh is built once and used with many models. In an inversion that is
     * the whole arrangement: the geometry is fixed at iteration zero and the
     * velocities move underneath it for hundreds of iterations afterwards.
     * Where they move down, the mesh that resolved the starting model no
     * longer resolves the current one, and nothing about the mesh knows it --
     * the run reports a points-per-wavelength warning, if anyone is reading.
     *
     * So a mesh meant to outlive its model is planned against a slower one.
     * 0.8 leaves room for a twenty per cent drop, which is a large update for
     * a well-posed inversion and cheap to buy in advance: element count grows
     * as the inverse square, so twenty per cent of margin is about fifty per
     * cent more elements, against rebuilding and repartitioning the mesh
     * mid-inversion.
     *
     * One means no margin, which is right for a single forward run against a
     * model that is not going to change.
     */
    double velocity_margin = 1.0;

    /**
     * @brief Use this surface count instead of solving for one; zero solves.
     *
     * For a user who has already chosen the resolution and wants only the
     * radii. The plan then reports what that count fails to resolve rather
     * than raising it.
     */
    int force_lateral_xi = 0;
    int force_lateral_eta = 0;

    /**
     * @brief The element count the mesher would build for a candidate plan.
     *
     * The search prices a step at `faces * lat_xi * lat_eta` and sums those,
     * and that number is not what a mesh costs. Two reasons, both structural:
     * a shell carrying a doubling is built as a block of eight elements per
     * coarse cell, and -- the larger one -- the layering is re-cut for cubic
     * elements against the candidate's *own* counts and radii, so how many
     * radial shells a plan has depends on the plan being judged. On a chunk
     * `PlanBoxLayers` also grows the transition over a run of shells and
     * replaces the whole run with one layer.
     *
     * Measured on the Japan chunk of examples/regional: the plan with one
     * doubling builds 18480 elements and the plan without builds 22572, at the
     * same time step of 1.3824 s. The objective is elements per time step, so
     * the first is 18 per cent cheaper to run -- and a search reading its own
     * price picked whichever the price happened to favour, which was the right
     * one there by luck and the wrong one as soon as the price was corrected.
     *
     * Given `(surface_lateral_xi, surface_lateral_eta, radii)`, return what
     * the builder would produce. Throw, or return a non-positive number, for a
     * combination that cannot be built; the search then passes over it.
     *
     * Left unset the search falls back to its own sum, which is what it used
     * before this existed.
     */
    std::function<long long(int surface_lateral_xi, int surface_lateral_eta,
                            const std::vector<double>& radii)> built_elements;

    /**
     * @brief Round the surface count up to a power of two times this.
     *
     * The count must stay even through every doubling, so the surface count
     * has to be divisible by 2^(number of doublings). Rounding up front is
     * simpler than repairing it afterwards and costs at most one doubling's
     * worth of elements.
     */
    int lateral_granularity = 2;
};

/// One radial sample of what the model asks for and what the plan gives it.
struct ResolutionSample {
    double radius = 0.0;       ///< [m]
    double v_min = 0.0;        ///< slowest velocity on the shell [m/s]
    double h_needed = 0.0;     ///< largest element that resolves it [m]
    double h_planned = 0.0;    ///< what the plan puts there [m]
    int lateral = 0;           ///< lateral count there
    bool resolved = false;     ///< h_planned <= h_needed
};

/// A doubling the plan chose, with the numbers that justify it.
struct PlannedDoubling {
    double radius = 0.0;          ///< [m]
    int lateral_above = 0;        ///< count immediately outside
    int lateral_below = 0;        ///< count immediately inside
    double h_above = 0.0;         ///< lateral element size outside [m]
    double h_needed_below = 0.0;  ///< what the shell below asks for [m]
    double band_thickness = 0.0;  ///< room the band offers [m]
    double slab_thickness = 0.0;  ///< room a well-shaped slab wants [m]
    double slab_shape = 0.0;      ///< achieved / ideal; one is best
    std::string band;             ///< the band it sits in
};

struct DoublingPlan {
    int surface_lateral_xi = 0;              ///< count at the free surface
    int surface_lateral_eta = 0;
    std::vector<PlannedDoubling> doublings;  ///< outermost first
    std::vector<double> radii;               ///< the same radii, for the mesher

    /**
     * @brief Shell elements the plan implies.
     *
     * The shells only. A doubling replaces a run of them with transition
     * blocks of eight, and the central block of a global mesh is extra, so
     * the mesher's own count is lower and is the one to build against.
     */
    /// Largest stable time step the plan allows [s], up to the CFL factor.
    double time_step = 0.0;
    /// Where that time step comes from [m], and what set it.
    double time_step_radius = 0.0;
    std::string time_step_reason;

    long long elements = 0;
    long long elements_uniform = 0; ///< the same mesh with no doubling at all

    /// Radial samples, for plotting or for arguing with the plan.
    std::vector<ResolutionSample> profile;

    /**
     * @brief What the cap cost, when the model asked for more than it allows.
     *
     * `capped` says the count is short of what the model asks, which can
     * only happen because `force_lateral_xi`/`_eta` chose it.
     * `worst_shortfall` is
     * the largest ratio of what a shell needed to what it got, and
     * `unresolved_fraction` is how much of the radial range is short. All
     * three are zero on a plan that met its target everywhere.
     */
    bool capped = false;
    /// The count the model actually asked for, which the cap refused. Saying
    /// only that a plan is short leaves the reader to bisect for the number.
    int wanted_lateral_xi = 0;
    int wanted_lateral_eta = 0;
    double worst_shortfall = 1.0;
    double worst_shortfall_radius = 0.0;
    double unresolved_fraction = 0.0;

    std::string source_name;
};

/**
 * @brief The cheapest doubling plan that resolves the model.
 *
 * @param source    the velocity model, as a curve over radius
 * @param layering  the radial bands, which fix where a slab may go
 * @param target    frequency, points per wavelength and order
 *
 * Minimises the shell element count subject to resolving @a source at every
 * radius, or, when the caller has fixed the counts with `force_lateral_xi`
 * and `_eta`,
 * resolving as much of
 * it as the cap allows and reporting the rest.
 *
 * @throws std::invalid_argument if the layering has no bands
 */
DoublingPlan PlanDoubling(const ShellVelocitySource& source,
                          const RadialLayering& layering,
                          const ResolutionTarget& target,
                          const DoublingPlanOptions& options =
                              DoublingPlanOptions());

/// The plan as a table, for a tool to print.
std::string FormatDoublingPlan(const DoublingPlan& plan);

/**
 * @brief Write the plan beside the mesh it produced.
 *
 * A mesh file records its geometry and nothing about why that geometry. For a
 * mesh used once that is enough; for one that outlives its model it is not.
 * An inversion runs for hundreds of iterations on a mesh built at iteration
 * zero, and six months later the only honest way to answer "does this mesh
 * still resolve this model" is to know what it was built to resolve.
 *
 * So the plan is written next to the mesh: the model it was planned against,
 * the frequency and order it was planned for, the margin it was given, and the
 * slowest velocity it assumed at every radius. Plain text, one radius per line,
 * so it can be read, plotted, or compared without a library.
 *
 * The same file carries the record of how the mesh was built, which is a
 * different question and is answered by MeshProvenance: what the mesh resolves
 * is for a human reading it later, what it was built from is for the run that
 * has to agree with it.
 *
 * @param path  file to write, conventionally `<mesh>.plan`
 * @param built how the mesh was built, appended as its own block
 * @throws std::runtime_error if the file cannot be written
 */
void WriteDoublingPlan(const std::string& path, const DoublingPlan& plan,
                       const ResolutionTarget& target,
                       const DoublingPlanOptions& options,
                       const MeshProvenance& built);

}  // namespace mesher::sphere

#endif  // SEM_MESH_DOUBLING_PLANNER_HPP
