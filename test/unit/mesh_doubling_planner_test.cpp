// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_doubling_planner_test — the doubling radii, against cases whose answer
// is known without running the planner.
//
// A planner that returns a plausible list of radii is impossible to check by
// looking at it, so every case here is one where the answer follows from
// arithmetic: a model with no velocity contrast can need no doubling; a model
// whose velocity doubles must halve the count exactly once; and a low-velocity
// zone must defeat any rule that decides from the radius it is standing on.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/DoublingPlanner.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

const double kSurface = 6371000.0;

/// A velocity profile given by a table, so a test states the model it means.
class TableSource : public ShellVelocitySource {
public:
    struct Entry { double radius; double v; };

    explicit TableSource(std::vector<Entry> entries)
        : entries_(std::move(entries)) {}

    double MinVelocity(double radius) const override {
        // Piecewise constant, taking the value of the entry at or below the
        // radius: velocity in the Earth jumps at interfaces, and a test that
        // smoothed them would not be testing what the planner sees.
        double v = entries_.front().v;
        for (const Entry& e : entries_) {
            if (radius >= e.radius) { v = e.v; }
        }
        return v;
    }
    /// A Poisson solid, so the time step follows the shear velocity the case
    /// states rather than being a second free parameter.
    double MaxVelocity(double radius) const override {
        return 1.73 * MinVelocity(radius);
    }
    const char* Name() const override { return "table"; }

private:
    std::vector<Entry> entries_;
};

/// A layering of equal bands, so radial structure never confuses a case.
RadialLayering UniformLayering(double r_bottom, double r_top, int n_bands,
                               int per_band) {
    std::vector<double> interfaces;
    std::vector<int> counts;
    interfaces.push_back(r_bottom);
    for (int i = 1; i <= n_bands; i++) {
        interfaces.push_back(r_bottom + (r_top - r_bottom) * i / n_bands);
        counts.push_back(per_band);
    }
    return RadialLayering::FromInterfaces(interfaces, counts, nullptr);
}

ResolutionTarget Target(double f) {
    ResolutionTarget t;
    t.max_freq = f;
    t.ppw = 5.0;
    t.order = 4;
    return t;
}

/**
 * @brief One velocity everywhere means one lateral count everywhere.
 *
 * The lateral size already shrinks with radius on its own -- an element at
 * half the radius is half as wide -- so a constant velocity is the case where
 * doubling is *most* tempting and still wrong below a factor of two.
 */
void TestNoContrastNeedsNoDoubling() {
    TableSource source({{0.0, 5000.0}});
    // A shallow range, so the radius itself never halves.
    const RadialLayering layering =
        UniformLayering(kSurface - 400000.0, kSurface, 4, 2);

    const DoublingPlan plan =
        PlanDoubling(source, layering, Target(0.05));
    std::printf("  no contrast: n=%d, %d doublings\n",
                plan.surface_lateral_xi, (int)plan.doublings.size());
    REQUIRE(plan.doublings.empty());
    REQUIRE(plan.unresolved_fraction == 0.0);
    REQUIRE(plan.elements == plan.elements_uniform);
}

/**
 * @brief A velocity that more than doubles must halve the count, once.
 *
 * Going from 2 to 5 km/s is a factor of 2.5: enough for one halving and not
 * for two. Anything else is a planner that is not reading the model.
 */
void TestOneContrastGivesOneDoubling() {
    const double r_jump = kSurface - 200000.0;
    TableSource source({{0.0, 5000.0}, {r_jump, 2000.0}});
    const RadialLayering layering =
        UniformLayering(kSurface - 600000.0, kSurface, 6, 2);

    const DoublingPlan plan = PlanDoubling(source, layering, Target(0.05));
    std::printf("  2.5x contrast: n=%d, %d doublings",
                plan.surface_lateral_xi, (int)plan.doublings.size());
    if (!plan.doublings.empty()) {
        std::printf(", outermost at %.0f km (jump at %.0f)",
                    plan.doublings[0].radius / 1000.0, r_jump / 1000.0);
    }
    std::printf("\n");

    REQUIRE(plan.doublings.size() == 1);
    // And it belongs at the jump, not somewhere that merely satisfies the
    // constraint: coarsening any later wastes elements, any earlier breaks it.
    REQUIRE(std::fabs(plan.doublings[0].radius - r_jump) < 60000.0);
    REQUIRE(plan.unresolved_fraction == 0.0);
    REQUIRE(plan.elements < plan.elements_uniform);
}

/**
 * @brief A low-velocity zone defeats the greedy rule, and must not defeat this.
 *
 * Velocity rises with depth, then drops again below. A rule that halves the
 * count as soon as the elements are twice finer than needed halves it in the
 * fast layer and is left too coarse in the slow one underneath. The Earth has
 * exactly this between 80 and 220 km, which is why it is worth a test.
 */
void TestALowVelocityZoneIsNotWalkedInto() {
    const double r_fast_top = kSurface - 100000.0;
    const double r_slow_top = kSurface - 300000.0;
    TableSource source({
        {0.0, 6000.0},              // deep: fast again
        {r_slow_top, 2000.0},       // the low-velocity zone
        {r_fast_top, 6000.0},       // fast layer above it
        {kSurface - 1.0, 2000.0},   // slow crust at the very top
    });
    const RadialLayering layering =
        UniformLayering(kSurface - 800000.0, kSurface, 8, 2);

    const DoublingPlan plan = PlanDoubling(source, layering, Target(0.05));
    std::printf("  low-velocity zone: n=%d, %d doublings, "
                "%.1f%% unresolved\n", plan.surface_lateral_xi,
                (int)plan.doublings.size(),
                100.0 * plan.unresolved_fraction);

    // The whole point: nothing is left under-resolved, however tempting the
    // fast layer looked on the way down.
    REQUIRE(plan.unresolved_fraction == 0.0);
    for (const ResolutionSample& s : plan.profile) {
        REQUIRE(s.resolved);
    }
    // And no doubling sits inside the fast layer, which is where a greedy rule
    // would have put one.
    for (const PlannedDoubling& d : plan.doublings) {
        const bool inside = d.radius < r_fast_top && d.radius > r_slow_top;
        REQUIRE(!inside);
    }
}

/// Every plan resolves what it claims to, on the real Earth.
void TestPremIsResolvedEverywhere() {
    const Geo::PremModel prem;
    const RadialVelocitySource source(prem);
    ResolutionTarget target = Target(0.05);
    const RadialLayering layering =
        RadialLayering::FromModel(prem, 3480000.0, prem.SurfaceRadius(),
                                  target);

    const DoublingPlan plan = PlanDoubling(source, layering, target);
    std::printf("  PREM mantle at 0.05 Hz: n=%d, %d doublings, "
                "%lld elements (%.0f%% of uniform)\n",
                plan.surface_lateral_xi, (int)plan.doublings.size(),
                plan.elements,
                100.0 * plan.elements / plan.elements_uniform);
    for (const PlannedDoubling& d : plan.doublings) {
        std::printf("      %8.1f km  %4d -> %-4d  %s\n", d.radius / 1000.0,
                    d.lateral_above, d.lateral_below, d.band.c_str());
    }

    REQUIRE(plan.unresolved_fraction == 0.0);
    REQUIRE(!plan.doublings.empty());
    REQUIRE(plan.elements < plan.elements_uniform);

    // Doublings go one way only, and each halves exactly.
    for (std::size_t i = 0; i < plan.doublings.size(); i++) {
        REQUIRE(plan.doublings[i].lateral_below * 2 ==
                plan.doublings[i].lateral_above);
        if (i > 0) {
            REQUIRE(plan.doublings[i].radius < plan.doublings[i - 1].radius);
        }
    }
}

/**
 * @brief Asking for more than the cap allows is reported, not hidden.
 *
 * CRUST1.0's slowest marine sediment is the case: it wants elements no global
 * mesh can carry, and a planner that quietly returns a coarse mesh is worse
 * than one that says by how much it fell short.
 */
void TestAChosenCountIsReportedAsShort() {
    TableSource source({{0.0, 8000.0}, {kSurface - 20000.0, 300.0}});
    const RadialLayering layering =
        UniformLayering(kSurface - 400000.0, kSurface, 4, 2);

    DoublingPlanOptions options;
    options.force_lateral_xi = 64;
    options.force_lateral_eta = 64;
    const DoublingPlan plan =
        PlanDoubling(source, layering, Target(0.05), options);

    std::printf("  capped: n=%d, %.1f%% unresolved, worst factor %.1f\n",
                plan.surface_lateral_xi, 100.0 * plan.unresolved_fraction,
                plan.worst_shortfall);
    REQUIRE(plan.capped);
    REQUIRE(plan.surface_lateral_xi == 64);
    REQUIRE(plan.unresolved_fraction > 0.0);
    REQUIRE(plan.worst_shortfall > 2.0);
    REQUIRE(plan.worst_shortfall_radius > kSurface - 30000.0);
}

/// A band too thin to hold a slab cannot carry a doubling.
void TestAThinBandRefusesASlab() {
    const double r_jump = kSurface - 20000.0;
    TableSource source({{0.0, 8000.0}, {r_jump, 1000.0}});
    // Bands of 10 km: far thinner than a slab at any useful lateral size.
    const RadialLayering layering =
        UniformLayering(kSurface - 200000.0, kSurface, 20, 1);

    DoublingPlanOptions options;
    options.min_slab_shape_ratio = 1.0;   // demand a well-shaped slab
    const DoublingPlan plan =
        PlanDoubling(source, layering, Target(0.02), options);
    std::printf("  thin bands: n=%d, %d doublings\n", plan.surface_lateral_xi,
                (int)plan.doublings.size());

    // The name of this test is the assertion, and it was not made: the only
    // REQUIRE was inside a loop over `plan.doublings`, which is empty here by
    // construction, so the body never ran and the case passed whatever the
    // planner did. Deleting the shape check from `SlabFits` left it green.
    //
    // A 10 km band cannot hold a slab that wants about 190 km at this lateral
    // count, so the refusal is the whole point.
    REQUIRE(plan.doublings.empty());

    // And the count is the surface one all the way down, which is what "no
    // doubling was placed" means for the mesh that comes out.
    REQUIRE(plan.radii.empty());

    // The loop is kept for a case that does place one.
    for (const PlannedDoubling& d : plan.doublings) {
        REQUIRE(d.slab_thickness > 0.0);
        REQUIRE(d.band_thickness >=
                d.slab_thickness * options.min_slab_shape_ratio);
    }
}

/**
 * @brief A margin buys resolution for a model that does not exist yet.
 *
 * The case an inversion is: the mesh is fixed at iteration zero and the
 * velocities move under it afterwards. Planning at a margin of 0.8 must give a
 * mesh that resolves a model twenty per cent slower than the one it was shown,
 * because that is the one it will be asked to run.
 */
void TestAMarginResolvesASlowerModel() {
    TableSource shown({{0.0, 5000.0}});
    TableSource slower({{0.0, 4000.0}});      // 20 per cent down
    const RadialLayering layering =
        UniformLayering(kSurface - 400000.0, kSurface, 4, 2);

    DoublingPlanOptions margin;
    margin.velocity_margin = 0.8;
    const DoublingPlan planned =
        PlanDoubling(shown, layering, Target(0.05), margin);
    const DoublingPlan none =
        PlanDoubling(shown, layering, Target(0.05));

    std::printf("  margin: n=%d with 0.8 against n=%d without\n",
                planned.surface_lateral_xi, none.surface_lateral_xi);
    REQUIRE(planned.surface_lateral_xi > none.surface_lateral_xi);

    // The test that matters: the margined plan resolves the slower model,
    // which is what it was bought for. Every element of it, not on average.
    const DoublingPlan check =
        PlanDoubling(slower, layering, Target(0.05),
                     [&] {
                         DoublingPlanOptions o;
                         o.force_lateral_xi = planned.surface_lateral_xi;
                         o.force_lateral_eta = planned.surface_lateral_eta;
                         return o;
                     }());
    REQUIRE(check.unresolved_fraction == 0.0);
    for (const ResolutionSample& s : check.profile) { REQUIRE(s.resolved); }

    // And the unmargined one does not, which is the trap it exists to avoid.
    const DoublingPlan trap =
        PlanDoubling(slower, layering, Target(0.05),
                     [&] {
                         DoublingPlanOptions o;
                         o.force_lateral_xi = none.surface_lateral_xi;
                         o.force_lateral_eta = none.surface_lateral_eta;
                         return o;
                     }());
    REQUIRE(trap.unresolved_fraction > 0.0);
}

/**
 * @brief A plan's radii, its lateral counts and its element count describe one
 *        mesh.
 *
 * A doubling lands on a step's outer face, and the outermost step's outer face
 * is the free surface -- a boundary, with no room outside it for the half of a
 * transition slab that belongs there, so the search may not take it.
 *
 * The case needs slack at the very top, which a solved count never has: the
 * count is solved as the finest any shell asks for, and coarsening only ever
 * goes downwards, so the shell that set it would be left short. A caller who
 * fixes the count with `force_lateral_xi` above what the model asks does have
 * that slack, everywhere -- and then the cheapest path coarsens as early as it
 * can, which is at the free surface.
 */
void TestNoDoublingIsPlacedOnTheFreeSurface() {
    // One velocity, and a shallow range so the radius does not halve on its
    // own: what is coarsened here is coarsened because the count was too high,
    // and nothing else.
    TableSource source({{0.0, 5000.0}});
    const RadialLayering layering =
        UniformLayering(kSurface - 600000.0, kSurface, 6, 4);

    DoublingPlanOptions options;
    options.force_lateral_xi = 512;     // the model asks for about a hundred
    options.force_lateral_eta = 512;

    const DoublingPlan plan =
        PlanDoubling(source, layering, Target(0.05), options);

    std::printf("  forced 512: n=%d, %d doublings, %lld elements\n",
                plan.surface_lateral_xi, (int)plan.doublings.size(),
                plan.elements);
    for (const PlannedDoubling& d : plan.doublings) {
        std::printf("    at %.1f km, %d -> %d\n", d.radius / 1000.0,
                    d.lateral_above, d.lateral_below);
    }

    // It really did coarsen, or the case proves nothing.
    REQUIRE(!plan.doublings.empty());

    // No doubling sits on either boundary face.
    for (const PlannedDoubling& d : plan.doublings) {
        REQUIRE(d.radius < layering.RadiusTop() - 1.0);
        REQUIRE(d.radius > layering.RadiusBottom() + 1.0);
    }
    REQUIRE(plan.radii.size() == plan.doublings.size());

    // The profile is the plan read shell by shell, so what it says about the
    // counts has to be what the radii say. The outermost sample carries the
    // surface count, and the count changes exactly as often as there are
    // doublings -- which is the statement the dropped one broke.
    REQUIRE(!plan.profile.empty());
    REQUIRE(plan.profile.front().lateral == plan.surface_lateral_xi);
    int changes = 0;
    for (std::size_t i = 1; i < plan.profile.size(); i++) {
        if (plan.profile[i].lateral != plan.profile[i - 1].lateral) {
            changes++;
        }
    }
    std::printf("    %d count change(s) in the profile, %d radii\n",
                changes, (int)plan.radii.size());
    REQUIRE(changes == (int)plan.radii.size());
}

/**
 * @brief The search minimises what a mesh costs, not what the search charges.
 *
 * A step is priced `faces * lat_xi * lat_eta` and those are summed, and that
 * sum is not the element count. A shell carrying a doubling is built as a
 * block of eight per coarse cell; a ball has a central block of
 * `(surface >> levels)^3` on top of its shells; and -- the one no correction
 * factor can reach -- `WithCubicElements` re-cuts the layering against the
 * candidate's own counts and radii, so how many radial shells a plan has
 * depends on the plan being judged.
 *
 * `built_elements` hands the search the real count. Two things have to hold:
 * the plan then reports what will actually be built, and the plan it picks is
 * no worse on the real objective than the one the internal sum picks. The
 * second is the point -- the first without it would only mean the report was
 * corrected after the fact.
 */
void TestTheSearchIsPricedOnWhatTheMesherBuilds() {
    const Geo::PremModel prem;
    RadialVelocitySource source(prem);
    const std::vector<double> interfaces = {
        Geo::kPremRCMB, Geo::kPremR670, Geo::kPremR220, Geo::kPremRSurface};
    const std::vector<int> counts = {12, 6, 3};
    const RadialLayering layering =
        RadialLayering::FromInterfaces(interfaces, counts, &prem);

    DoublingPlanOptions options;   // a ball: six faces of a quarter turn
    const double w = options.angular_width_xi;

    // The mesher's own walk: re-cut for cubic elements, then count.
    auto built = [&](int surf_xi, int surf_eta,
                     const std::vector<double>& radii) -> long long {
        std::vector<double> use = radii;
        std::sort(use.begin(), use.end());
        const RadialLayering cut =
            layering.WithCubicElements(w, w, surf_xi, surf_eta, use);
        GlobalMeshOptions g;
        g.n_lateral = surf_xi;
        g.geometry_order = 2;
        g.doubling_radii = use;
        return GlobalMeshElementCount(g, cut);
    };

    // 0.05 Hz, where the two disagree. Below about 0.03 they pick the same
    // plan and the comparison would be vacuous; the frequency is named here
    // rather than swept so a failure says which case moved.
    const DoublingPlan blind = PlanDoubling(source, layering, Target(0.05));

    DoublingPlanOptions priced = options;
    priced.built_elements = built;
    const DoublingPlan seeing =
        PlanDoubling(source, layering, Target(0.05), priced);

    const long long blind_real =
        built(blind.surface_lateral_xi, blind.surface_lateral_eta, blind.radii);
    const long long seeing_real = built(seeing.surface_lateral_xi,
                                        seeing.surface_lateral_eta,
                                        seeing.radii);

    std::printf("  priced search: n=%d, %d doublings, reports %lld, "
                "builds %lld\n", seeing.surface_lateral_xi,
                (int)seeing.doublings.size(), seeing.elements, seeing_real);
    std::printf("  blind search:  n=%d, %d doublings, reports %lld, "
                "builds %lld\n", blind.surface_lateral_xi,
                (int)blind.doublings.size(), blind.elements, blind_real);

    // The plan says what will be built, exactly.
    REQUIRE(seeing.elements == seeing_real);

    // And the two really are different numbers, or the case proves nothing:
    // the blind plan's own report is not the mesh it describes.
    REQUIRE(blind.elements != blind_real);

    // The objective is elements per time step. Both time steps are real
    // choices the search made, so compare the ratios rather than the counts.
    REQUIRE(seeing.time_step > 0.0);
    REQUIRE(blind.time_step > 0.0);
    const double seeing_cost = seeing_real / seeing.time_step;
    const double blind_cost = blind_real / blind.time_step;
    std::printf("  cost: priced %.1f, blind %.1f (%.2f%%)\n",
                seeing_cost, blind_cost,
                100.0 * (blind_cost - seeing_cost) / blind_cost);
    REQUIRE(seeing_cost < blind_cost);
    // Measured when this was written: the blind search takes one doubling at
    // n=156 and builds 3285360 elements, the priced one takes two at n=160 and
    // builds 2953600 -- ten per cent fewer, and 8.8 per cent cheaper to run.
    // At 0.08 Hz it is 13431096 against 11812864. A margin is asserted rather
    // than the numbers so that a better plan is not a failure.
    REQUIRE(seeing_cost < 0.95 * blind_cost);
    REQUIRE(seeing_real < blind_real);

    // Both plans still resolve the model; the cheaper one is not cheaper for
    // having given that up.
    REQUIRE(seeing.unresolved_fraction == 0.0);
}

void TestRejectsAnEmptyLayering() {
    const Geo::PremModel prem;
    const RadialVelocitySource source(prem);
    bool threw = false;
    try {
        PlanDoubling(source, RadialLayering(), Target(0.05));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);
}

}  // namespace

int main() {
    TestNoContrastNeedsNoDoubling();
    TestOneContrastGivesOneDoubling();
    TestALowVelocityZoneIsNotWalkedInto();
    TestPremIsResolvedEverywhere();
    TestAChosenCountIsReportedAsShort();
    TestAThinBandRefusesASlab();
    TestAMarginResolvesASlowerModel();
    TestNoDoublingIsPlacedOnTheFreeSurface();
    TestTheSearchIsPricedOnWhatTheMesherBuilds();
    TestRejectsAnEmptyLayering();
    std::printf("doubling planner tests passed\n");
    return 0;
}
