// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DoublingPlanner.cpp
 * @brief Solving for the doubling radii
 */

#include "geo/GeoCoords.hpp"
#include "mesher/sphere/DoublingPlanner.hpp"

#include <algorithm>
#include <fstream>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

/// Closer than this to an end and a doubling has nowhere to put its slab.
constexpr double kInterfaceEpsilon = 1.0;

namespace {

const double kInfinity = std::numeric_limits<double>::infinity();

/// Lateral element size of a chunk face at a radius, for a given count.
double LateralSize(double radius, double angular_width, int lateral) {
    return radius * angular_width / lateral;
}

/// Round up to the granularity, then to a multiple of 2^levels.
int RoundLateral(double wanted, int levels, const DoublingPlanOptions& o) {
    const int step = o.lateral_granularity * (1 << levels);
    int n = static_cast<int>(std::ceil(wanted / step)) * step;
    return std::max(n, o.min_lateral * (1 << levels));
}

}  // namespace

Crust1VelocitySource::Crust1VelocitySource(
    std::shared_ptr<const Geo::Crust1Model> crust,
    const Geo::RadialModel1D& mantle, double moho_radius, double sample_step)
    : crust_(std::move(crust)),
      mantle_(&mantle),
      moho_radius_(moho_radius),
      surface_radius_(mantle.SurfaceRadius()),
      sample_step_(sample_step > 0.0 ? sample_step : 1.0) {
    if (!crust_) {
        throw std::invalid_argument(
            "Crust1VelocitySource: no crustal model");
    }
    if (moho_radius_ <= 0.0) {
        // The same rule Crust1Coefficient uses: the shallowest layer bottom
        // within 80 km of the surface is the base of the crust.
        double moho = surface_radius_;
        for (const Geo::RadialLayer& layer : mantle.Layers()) {
            const double b = layer.r_bottom;
            if (b > surface_radius_ - 80000.0 && b < surface_radius_ &&
                b < moho) {
                moho = b;
            }
        }
        moho_radius_ = moho < surface_radius_ ? moho
                                              : surface_radius_ - 24400.0;
    }
}

double Crust1VelocitySource::MinVelocity(double radius) const {
    if (radius < moho_radius_) {
        const Geo::RadialProperties p = mantle_->At(radius);
        return p.vs > 1.0 ? p.vs : p.vp;
    }

    // Where in the mesh's crust this shell sits, then the same fraction of the
    // way down every real crustal column on Earth. Exactly the mapping
    // Crust1Coefficient applies, so the planner resolves what will be run.
    const double fraction = std::min(1.0, std::max(0.0,
        (radius - moho_radius_) / (surface_radius_ - moho_radius_)));

    double slowest = std::numeric_limits<double>::max();
    for (double lat = lat_min_; lat <= lat_max_; lat += sample_step_) {
        for (double walk = lon_min_; walk < lon_max_; walk += sample_step_) {
            // The box may run past +-180: a chunk over the date line is a
            // narrow one written across the seam, and folding it into
            // (-180, 180] where it is built would make it the whole planet.
            const double lon = Geo::NormalizeLongitude(walk);
            const double moho = crust_->MohoElevation(lat, lon);
            const double top = crust_->SolidSurfaceElevation(lat, lon);
            const double elevation = moho + fraction * (top - moho);
            const Geo::Crust1Sample s = crust_->At(lat, lon, elevation);
            if (!s.found) { continue; }
            // Ice and rock both have shear strength; only water does not, and
            // At() never returns it.
            if (s.vs > 1.0 && s.vs < slowest) { slowest = s.vs; }
        }
    }
    if (slowest == std::numeric_limits<double>::max()) {
        const Geo::RadialProperties p = mantle_->At(radius);
        return p.vs > 1.0 ? p.vs : p.vp;
    }
    return slowest;
}

void Crust1VelocitySource::RestrictTo(double lat_min_deg, double lat_max_deg,
                                      double lon_min_deg, double lon_max_deg) {
    lat_min_ = std::max(-89.5, lat_min_deg);
    lat_max_ = std::min(89.5, lat_max_deg);
    lon_min_ = lon_min_deg;
    lon_max_ = lon_max_deg;
    // A box that has collapsed would find nothing and fall back to the mantle,
    // which is a slower way of saying the crust is not there.
    if (lat_max_ < lat_min_ || lon_max_ <= lon_min_) {
        lat_min_ = -89.5;
        lat_max_ = 89.5;
        lon_min_ = -179.5;
        lon_max_ = 180.0;
    }
}

double RadialVelocitySource::MaxVelocity(double radius) const {
    return model_->At(radius).vp;
}

double Crust1VelocitySource::MaxVelocity(double radius) const {
    // The mantle's compressional speed. CRUST1.0's crust is slower in vp too,
    // so taking the 1D model here is the conservative side for the time step:
    // it can only report a shorter one than the crust would.
    return mantle_->At(radius).vp;
}

double RadialVelocitySource::MinVelocity(double radius) const {
    const Geo::RadialProperties p = model_->At(radius);
    // A fluid shell has no shear wave. Reporting its zero would ask for an
    // infinitely fine mesh to resolve a wave that is not there.
    return p.vs > 1.0 ? p.vs : p.vp;
}

DoublingPlan PlanDoubling(const ShellVelocitySource& source,
                          const RadialLayering& layering,
                          const ResolutionTarget& target,
                          const DoublingPlanOptions& options) {
    const std::vector<RadialBand>& bands = layering.Bands();
    if (bands.empty()) {
        throw std::invalid_argument(
            "PlanDoubling: the layering has no bands, so there is nothing to "
            "plan for");
    }
    const double r_bottom = bands.front().r_bottom;
    const double r_surface = bands.back().r_top;

    // ---- one sample per radial element, outermost first --------------------
    // Radial elements are the grain the mesher works in: a doubling replaces a
    // run of them, and the lateral count is constant across one. Sampling
    // finer would let the plan propose a radius no mesh can be built at.
    struct Step {
        double r_outer = 0.0;
        double r_inner = 0.0;
        double v_min = 0.0;
        double v_max = 0.0;      ///< compressional, for the time step
        double h_needed = 0.0;
        double dr = 0.0;         ///< radial element size here
        int band = 0;
    };
    std::vector<Step> steps;
    for (int b = static_cast<int>(bands.size()) - 1; b >= 0; b--) {
        const RadialBand& band = bands[b];
        const double dr = band.Thickness() / band.n_elements;
        for (int k = band.n_elements - 1; k >= 0; k--) {
            Step s;
            s.r_outer = band.r_bottom + dr * (k + 1);
            s.r_inner = band.r_bottom + dr * k;
            s.band = b;
            // The slowest point of the element, which is the one that has to
            // be resolved. Both ends, because velocity gradients run either
            // way and a discontinuity sits exactly on a boundary.
            const double v_out = source.MinVelocity(s.r_outer * 0.999999);
            const double v_in = source.MinVelocity(s.r_inner * 1.000001);
            const double v_mid = source.MinVelocity(0.5 * (s.r_outer + s.r_inner));
            s.v_min = std::min(v_mid, std::min(v_out, v_in));
            // Headroom for a model that has not been inverted yet.
            s.v_min *= options.velocity_margin;
            s.h_needed = ElementSizeForResolution(s.v_min, target.max_freq,
                                                  target.ppw, target.order);
            s.v_max = std::max(source.MaxVelocity(0.5 * (s.r_outer + s.r_inner)),
                               1.0);
            s.dr = s.r_outer - s.r_inner;
            steps.push_back(s);
        }
    }
    const int n_steps = static_cast<int>(steps.size());

    // ---- the count the surface must carry ---------------------------------
    // A doubling only ever makes the count smaller going inward, so the
    // surface count has to be at least what the *most demanding* shell asks
    // for, wherever that shell is. A low-velocity zone three hundred
    // kilometres down therefore sets the resolution of the free surface, which
    // is exactly the coupling that makes a per-radius rule wrong.
    // One requirement per direction. They are independent -- a wide, short
    // chunk needs more elements across than along -- and asking for a single
    // count would either starve the wide direction or over-resolve the narrow
    // one by the ratio of the widths.
    double wanted_xi = 0.0, wanted_eta = 0.0;
    for (int i = 0; i < n_steps; i++) {
        const double r = 0.5 * (steps[i].r_outer + steps[i].r_inner);
        wanted_xi = std::max(wanted_xi,
                             r * options.angular_width_xi / steps[i].h_needed);
        wanted_eta = std::max(wanted_eta,
                              r * options.angular_width_eta / steps[i].h_needed);
    }
    const double asked_xi = wanted_xi, asked_eta = wanted_eta;
    if (options.force_lateral_xi > 0) { wanted_xi = options.force_lateral_xi; }
    if (options.force_lateral_eta > 0) { wanted_eta = options.force_lateral_eta; }

    // ---- which levels a doubling may be placed at --------------------------
    // A slab has to fit inside one band without crossing a discontinuity, and
    // be about as thick as the coarse elements are wide or its blocks come out
    // distorted.
    // What the slab will actually get, by the mesher's own rule rather than a
    // guess at it. Both matter and they are not the same:
    //
    //   *Which element.* The mesher centres the slab on the radial element
    //   whose midpoint is nearest the doubling radius, which is the *thinner*
    //   of the two meeting there -- a boundary is half an element from each
    //   midpoint. Assuming the element below instead put a Moho doubling in a
    //   55 km band on paper and a 9.4 km one in the mesh, predicting a shape
    //   of 0.88 where the mesher computed 0.15 and printed "squashed".
    //
    //   *How thick.* The run grows by whole elements of that band while it
    //   gets closer to the ideal, so what it gets is the nearest whole number
    //   of them, capped by the band.
    //
    // The ideal itself is not arbitrary. Measured on the block alone, its
    // worst corner angle bottoms out at 45 degrees from a right angle when the
    // slab is two coarse cells thick, and rises to 76 at one -- which is where
    // our meshes were sitting.
    auto SlabShape = [&](int step_index, int xi_below, int eta_below) {
        const Step& s = steps[step_index];
        // The two elements meeting at this radius; the mesher takes whichever
        // midpoint is nearer, and midpoint distance is half the thickness.
        int centre = step_index;
        if (step_index > 0) {
            const Step& above = steps[step_index - 1];
            const double d_above = 0.5 * (above.r_outer - above.r_inner);
            const double d_below = 0.5 * (s.r_outer - s.r_inner);
            if (d_above < d_below) { centre = step_index - 1; }
        }
        const RadialBand& band = bands[steps[centre].band];
        const double r_centre =
            0.5 * (steps[centre].r_outer + steps[centre].r_inner);
        // Each half of the block wants to be as tall as one coarse lateral
        // cell, and the two halves are the two directions, so the slab wants
        // `cell_xi + cell_eta` of radius. That is what the mesher builds
        // (`ChunkMesh.cpp`, `Run::ideal`) and what the template's own
        // derivation asks for (not 2 max(cell_xi, cell_eta), which agrees
        // only on square cells).
        const double ideal =
            LateralSize(r_centre, options.angular_width_xi, xi_below) +
            LateralSize(r_centre, options.angular_width_eta, eta_below);
        const double dr = band.Thickness() / band.n_elements;
        double achieved = std::max(1.0, std::floor(ideal / dr + 0.5)) * dr;
        achieved = std::min(achieved, band.Thickness());
        return ideal > 0.0 ? achieved / ideal : 0.0;
    };
    // The largest time step a step allows at a given lateral count. dt is set
    // by the *smallest* dimension of an element and the *compressional* speed,
    // so it is a different question from resolution, which is the largest
    // dimension against the shear speed. A planner that reads only the second
    // chooses by element count and calls it cost: on one chunk the plan with
    // the fewest elements ran 3.3 times slower, because a squashed slab cut
    // the time step by four.
    auto StepTimeStep = [&](int step_index, int lat_xi, int lat_eta,
                            bool carries_slab, double slab_thickness) {
        const Step& s = steps[step_index];
        const double r_mid = 0.5 * (s.r_outer + s.r_inner);
        // The *smallest* dimension, so the smaller of the two lateral extents.
        double h = std::min(
            std::min(LateralSize(r_mid, options.angular_width_xi, lat_xi),
                     LateralSize(r_mid, options.angular_width_eta, lat_eta)),
            s.dr);
        if (carries_slab) {
            // Inside the block the slab is cut into four levels and the
            // lateral cell is the fine one, so both dimensions are smaller
            // than the band's.
            h = std::min(h, slab_thickness / 4.0);
            h = std::min(h, std::min(
                LateralSize(r_mid, options.angular_width_xi, lat_xi * 2),
                LateralSize(r_mid, options.angular_width_eta, lat_eta * 2)));
        }
        return h / s.v_max;
    };

    auto SlabFits = [&](int step_index, int xi_below, int eta_below) {
        const double shape = SlabShape(step_index, xi_below, eta_below);
        if (shape < options.min_slab_shape_ratio ||
            shape > options.max_slab_shape_ratio) { return false; }

        return true;
    };

    // ---- solve, once per number of levels the plan is allowed --------------
    // The surface count has to divide by two once per doubling, so it depends
    // on how many doublings there turn out to be -- and how many there can be
    // depends on the count. Rather than guess, solve for each allowed number
    // of levels and keep the cheapest: seven small shortest paths, and the
    // rounding is inside the optimisation instead of ahead of it.
    DoublingPlan plan;
    plan.source_name = source.Name();
    bool have_plan = false;

    // Candidate time steps: every value any configuration could produce. For
    // each, the search is restricted to configurations that keep it, and
    // minimises elements; the winner is the one with the smallest
    // elements-per-time-step. dt is a minimum over the whole path and so does
    // not compose into a shortest path, but enumerating it does, exactly.
    std::vector<double> dt_candidates;
    {
        const int probe_max = std::min(options.max_doublings, 20);
        // Every surface count the search will actually try, not just the one
        // level zero uses: the count depends on how many doublings a pass
        // allows, so enumerating one of them leaves the others with no
        // candidate that admits them and the floor rejects everything.
        for (int lv = 0; lv <= probe_max; lv++) {
            const int probe_xi = options.force_lateral_xi > 0
                                     ? options.force_lateral_xi
                                     : RoundLateral(wanted_xi, lv, options);
            const int probe_eta = options.force_lateral_eta > 0
                                      ? options.force_lateral_eta
                                      : RoundLateral(wanted_eta, lv, options);
            for (int i = 0; i < n_steps; i++) {
                for (int l = 0; l <= lv; l++) {
                    const int lx = std::max(1, probe_xi >> l);
                    const int le = std::max(1, probe_eta >> l);
                    dt_candidates.push_back(StepTimeStep(i, lx, le, false, 0.0));
                    const double slab =
                        SlabShape(i, lx, le) * 2.0 *
                        std::max(LateralSize(steps[i].r_outer,
                                             options.angular_width_xi, lx),
                                 LateralSize(steps[i].r_outer,
                                             options.angular_width_eta, le));
                    dt_candidates.push_back(StepTimeStep(i, lx, le, true, slab));
                }
            }
        }
        std::sort(dt_candidates.begin(), dt_candidates.end());
        dt_candidates.erase(std::unique(dt_candidates.begin(),
                                        dt_candidates.end()),
                            dt_candidates.end());
    }

    double best_ratio = kInfinity;
    for (std::size_t ci = 0; ci < dt_candidates.size(); ci++) {
    const double dt_floor = dt_candidates[ci] * (1.0 - 1.0e-12);
    for (int levels = 0; levels <= std::min(options.max_doublings, 20);
         levels++) {
        const int surface_xi = options.force_lateral_xi > 0
                                   ? options.force_lateral_xi
                                   : RoundLateral(wanted_xi, levels, options);
        const int surface_eta = options.force_lateral_eta > 0
                                    ? options.force_lateral_eta
                                    : RoundLateral(wanted_eta, levels, options);
        if ((surface_xi >> levels) < options.min_lateral ||
            (surface_eta >> levels) < options.min_lateral) { break; }
        if ((options.force_lateral_xi > 0 &&
             (options.force_lateral_xi % (1 << levels)) != 0) ||
            (options.force_lateral_eta > 0 &&
             (options.force_lateral_eta % (1 << levels)) != 0)) {
            continue;   // this count cannot halve that many times
        }
        // Short of what the model asks for, which happens only when the
        // caller chose the count. The shortfall is the worse of the two axes.
        const bool capped = asked_xi > surface_xi + 1.0e-9 ||
                            asked_eta > surface_eta + 1.0e-9;

        const int n_levels = levels + 1;
        const int n_nodes = (n_steps + 1) * n_levels;
        std::vector<double> cost(n_nodes, kInfinity);
        std::vector<int> from(n_nodes, -1);
        std::vector<char> halved(n_nodes, 0);
        auto Node = [&](int step, int level) { return step * n_levels + level; };

        cost[Node(0, 0)] = 0.0;
        for (int i = 0; i < n_steps; i++) {
            const Step& s = steps[i];
            const double r_mid = 0.5 * (s.r_outer + s.r_inner);
            for (int level = 0; level < n_levels; level++) {
                const int here = Node(i, level);
                if (cost[here] == kInfinity) { continue; }

                for (int take = 0; take < 2; take++) {
                    const int next_level = level + take;
                    if (next_level >= n_levels) { continue; }
                    const int lat_xi = surface_xi >> next_level;
                    const int lat_eta = surface_eta >> next_level;
                    if (lat_xi < options.min_lateral ||
                        lat_eta < options.min_lateral) { continue; }
                    if (take == 1 && !SlabFits(i, lat_xi, lat_eta)) {
                        continue;
                    }
                    // A doubling lands on this step's outer face, and that
                    // face has to be strictly inside the mesh: the free
                    // surface is a boundary and no transition slab can be
                    // built against it. Refused here rather than dropped from
                    // the plan after the walk-back, which left the element
                    // count, the rounding of the surface counts and the level
                    // of every step below all charged for a doubling that the
                    // plan's radii did not carry.
                    if (take == 1 &&
                        (s.r_outer >= r_surface - kInterfaceEpsilon ||
                         s.r_outer <= r_bottom + kInterfaceEpsilon)) {
                        continue;
                    }

                    // The constraint, applied where the element actually is,
                    // and relaxed by exactly what the plan could not afford.
                    //
                    // A capped plan misses h_needed by the factor the count
                    // was short by, everywhere. Demanding h <= h_needed then
                    // rejects every coarsening -- the only moves left are at
                    // the finest level -- and the plan degenerates to one
                    // lateral count throughout. That is how a whole Earth came
                    // out with 10112 elements and 38 per cent of them taller
                    // than wide, where two doublings give 4576 and 8 per cent
                    // at the same time step.
                    //
                    // Relaxing by the shortfall says the honest thing instead:
                    // the target was unaffordable, so every element is allowed
                    // to miss it by the same factor rather than the shallow
                    // ones missing it and the deep ones being held to a
                    // standard the plan has already given up on. Since
                    // asked_xi and asked_eta are the largest r * width /
                    // h_needed over the steps, level zero satisfies this by
                    // construction, so no escape hatch is needed to keep a
                    // plan available. Resolution reads the *larger* extent.
                    const double shortfall =
                        std::max(1.0, std::max(asked_xi / surface_xi,
                                               asked_eta / surface_eta));
                    const double h = std::max(
                        LateralSize(r_mid, options.angular_width_xi, lat_xi),
                        LateralSize(r_mid, options.angular_width_eta, lat_eta));
                    if (h > s.h_needed * shortfall * (1.0 + 1.0e-9)) {
                        continue;
                    }

                    // Anything that would cut the time step below the floor
                    // this pass is exploring is not part of this plan.
                    const double slab_dr =
                        take == 1
                            ? SlabShape(i, lat_xi, lat_eta) * 2.0 *
                                  std::max(LateralSize(s.r_outer,
                                                       options.angular_width_xi,
                                                       lat_xi),
                                           LateralSize(s.r_outer,
                                                       options.angular_width_eta,
                                                       lat_eta))
                            : 0.0;
                    if (StepTimeStep(i, lat_xi, lat_eta, take == 1, slab_dr) <
                        dt_floor) {
                        continue;
                    }

                    const double added = static_cast<double>(options.faces) *
                                         lat_xi * lat_eta;
                    const int there = Node(i + 1, next_level);
                    if (cost[here] + added < cost[there]) {
                        cost[there] = cost[here] + added;
                        from[there] = here;
                        halved[there] = static_cast<char>(take);
                    }
                }
            }
        }

        int best = -1;
        double best_cost = kInfinity;
        for (int level = 0; level < n_levels; level++) {
            const int node = Node(n_steps, level);
            if (cost[node] < best_cost) { best_cost = cost[node]; best = node; }
        }
        if (best < 0) { continue; }

        // ---- walk it back, then price it ----------------------------------
        // Every candidate is walked back: the search's own sum is not what a
        // mesh costs (`DoublingPlanOptions::built_elements`), and the built
        // count needs the plan's radii.
        std::vector<int> level_of(n_steps, 0);
        std::vector<char> halve_at(n_steps, 0);
        for (int node = best; from[node] >= 0; node = from[node]) {
            const int step = node / n_levels - 1;
            level_of[step] = node % n_levels;
            halve_at[step] = halved[node];
        }

        DoublingPlan candidate;
        candidate.source_name = source.Name();
        candidate.surface_lateral_xi = surface_xi;
        candidate.surface_lateral_eta = surface_eta;
        candidate.capped = capped;
        candidate.wanted_lateral_xi = static_cast<int>(std::ceil(asked_xi));
        candidate.wanted_lateral_eta = static_cast<int>(std::ceil(asked_eta));
        candidate.elements_uniform = static_cast<long long>(options.faces) *
                                     surface_xi * surface_eta * n_steps;

        double unresolved = 0.0, total_span = 0.0;
        for (int i = 0; i < n_steps; i++) {
            const Step& s = steps[i];
            const int lat_xi = surface_xi >> level_of[i];
            const int lat_eta = surface_eta >> level_of[i];
            const double r_mid = 0.5 * (s.r_outer + s.r_inner);
            const double h = std::max(
                LateralSize(r_mid, options.angular_width_xi, lat_xi),
                LateralSize(r_mid, options.angular_width_eta, lat_eta));

            ResolutionSample sample;
            sample.radius = r_mid;
            sample.v_min = s.v_min;
            sample.h_needed = s.h_needed;
            sample.h_planned = h;
            sample.lateral = lat_xi;
            sample.resolved = h <= s.h_needed * (1.0 + 1.0e-9);
            candidate.profile.push_back(sample);

            const double span = s.r_outer - s.r_inner;
            total_span += span;
            if (!sample.resolved) {
                unresolved += span;
                const double shortfall = h / s.h_needed;
                if (shortfall > candidate.worst_shortfall) {
                    candidate.worst_shortfall = shortfall;
                    candidate.worst_shortfall_radius = r_mid;
                }
            }

            if (halve_at[i]) {
                PlannedDoubling d;
                d.radius = s.r_outer;
                const int above = level_of[i > 0 ? i - 1 : 0];
                d.lateral_above = surface_xi >> above;
                d.lateral_below = lat_xi;
                d.h_above = std::max(
                    LateralSize(s.r_outer, options.angular_width_xi,
                                surface_xi >> above),
                    LateralSize(s.r_outer, options.angular_width_eta,
                                surface_eta >> above));
                d.h_needed_below = s.h_needed;
                d.band_thickness = bands[s.band].Thickness();
                d.slab_thickness =
                    LateralSize(s.r_outer, options.angular_width_xi, lat_xi) +
                    LateralSize(s.r_outer, options.angular_width_eta, lat_eta);
                d.slab_shape = SlabShape(i, lat_xi, lat_eta);
                d.band = bands[s.band].name;
                // The search above never takes a doubling on a boundary
                // face, so this holds by construction. Kept as a check and
                // not as a filter: skipping one would leave the levels, the
                // counts and the radii describing different meshes.
                if (d.radius >= r_surface - kInterfaceEpsilon ||
                    d.radius <= r_bottom + kInterfaceEpsilon) {
                    std::ostringstream oss;
                    oss << "PlanDoublings: a doubling was placed on a boundary "
                           "face at radius " << d.radius
                        << " m; the search is supposed to refuse those";
                    throw std::logic_error(oss.str());
                }
                candidate.doublings.push_back(d);
                candidate.radii.push_back(d.radius);
            }
        }
        candidate.unresolved_fraction =
            total_span > 0.0 ? unresolved / total_span : 0.0;

        // Cost is element count over time step, which is what a run pays. The
        // count is the mesher's whenever the caller can supply it; the
        // search's own sum prices neither the transition blocks nor the cubic
        // re-cut, and the re-cut depends on the very plan being judged.
        double built = best_cost;
        if (options.built_elements) {
            long long n = 0;
            try {
                n = options.built_elements(surface_xi, surface_eta,
                                           candidate.radii);
            } catch (const std::exception&) {
                n = 0;   // a combination the builder refuses
            }
            if (n <= 0) { continue; }
            built = static_cast<double>(n);
        }
        candidate.elements = static_cast<long long>(built);

        const double ratio = built / dt_candidates[ci];
        if (ratio >= best_ratio) { continue; }

        candidate.time_step = dt_candidates[ci];
        best_ratio = ratio;
        plan = candidate;
        have_plan = true;
    }
    }

    if (!have_plan) {
        // Not reachable through the resolution constraint, which level zero
        // satisfies by construction, so this catches a caller that has fixed a
        // count too small to halve even once.
        throw std::invalid_argument(
            "PlanDoubling: no plan exists at any number of levels; the lateral "
            "count is below min_lateral");
    }

    // The mesher wants the radii innermost first, the way a reader of the
    // table wants them outermost first. Keep the table's order in `doublings`
    // and reverse only the bare list.
    std::reverse(plan.radii.begin(), plan.radii.end());
    return plan;
}

std::string FormatDoublingPlan(const DoublingPlan& plan) {
    std::ostringstream out;
    out.setf(std::ios::fixed);

    // `source_name` is empty when nothing was solved (the caller supplied
    // the radii).
    if (plan.source_name.empty()) {
        out << "Doubling radii given, not solved\n";
    } else {
        out << "Doubling solved against the " << plan.source_name << "\n";
    }
    out << "  surface lateral count  " << plan.surface_lateral_xi
        << " x " << plan.surface_lateral_eta;
    if (plan.capped) { out << "  (capped)"; }
    out << "\n";

    if (plan.doublings.empty() && plan.source_name.empty()) {
        out << "  the radii are listed above; nothing here was checked "
               "against a velocity model\n";
    } else if (plan.doublings.empty()) {
        out << "  none: one lateral count resolves the whole radial range\n";
    } else {
        out.precision(1);
        out << "  " << "  radius km   lateral         have km    need km"
            << "    band room   slab wants   shape\n";
        for (const PlannedDoubling& d : plan.doublings) {
            out.precision(1);
            out << "  " << std::string(1, ' ');
            out.width(10); out << d.radius / 1000.0;
            out << "  ";
            out.width(4); out << d.lateral_above;
            out << " -> ";
            out.width(4); out << d.lateral_below;
            out << "  ";
            out.width(10); out << d.h_above / 1000.0;
            out << " ";
            out.width(10); out << d.h_needed_below / 1000.0;
            out << " ";
            out.width(12); out << d.band_thickness / 1000.0;
            out << " ";
            out.width(12); out << d.slab_thickness / 1000.0;
            out.precision(2);
            out << " "; out.width(7); out << d.slab_shape;
            out << "  " << d.band << "\n";
        }
    }

    if (plan.time_step > 0.0) {
        out.precision(4);
        out << "  time step allowed     " << plan.time_step
            << " s before the CFL factor\n";
        out.precision(3);
        out << "  elements / time step  "
            << plan.elements / plan.time_step
            << "   (what a run pays; the count alone is not it)\n";
    }
    out.precision(2);
    const double saving =
        plan.elements_uniform > 0
            ? 100.0 * (1.0 - static_cast<double>(plan.elements) /
                                 static_cast<double>(plan.elements_uniform))
            : 0.0;
    out << "  shell elements         " << plan.elements << "  ("
        << saving << "% fewer than one count throughout)\n";

    if (plan.unresolved_fraction > 0.0) {
        out.precision(1);
        out << "  NOT resolved           "
            << 100.0 * plan.unresolved_fraction
            << "% of the radial range, worst by a factor of ";
        out.precision(2);
        out << plan.worst_shortfall << " at "
            << plan.worst_shortfall_radius / 1000.0 << " km\n";
        out << "  the model asks for a surface count of "
            << plan.wanted_lateral_xi << " x " << plan.wanted_lateral_eta
            << " and this plan was told to use "
            << plan.surface_lateral_xi << " x " << plan.surface_lateral_eta
            << ";\n"
               "  let the solve choose the counts to resolve the model, or "
               "keep these and know where they are short\n";
    }
    return out.str();
}

void WriteDoublingPlan(const std::string& path, const DoublingPlan& plan,
                       const ResolutionTarget& target,
                       const DoublingPlanOptions& options,
                       const MeshProvenance& built) {
    std::ofstream out(path.c_str());
    if (!out) {
        throw std::runtime_error("WriteDoublingPlan: cannot write " + path);
    }
    out.setf(std::ios::fixed);

    out << "# semsws mesh plan\n";
    out << "# What this mesh was built to resolve. Compare a later model\n";
    out << "# against v_min_assumed to find out whether it still does.\n";
    out << "source " << plan.source_name << "\n";
    out.precision(6);
    out << "max_freq " << target.max_freq << "\n";
    out << "ppw " << target.ppw << "\n";
    out << "order " << target.order << "\n";
    out << "angular_width_xi " << options.angular_width_xi << "\n";
    out << "angular_width_eta " << options.angular_width_eta << "\n";
    out << "velocity_margin " << options.velocity_margin << "\n";
    out << "surface_lateral_xi " << plan.surface_lateral_xi << "\n";
    out << "surface_lateral_eta " << plan.surface_lateral_eta << "\n";
    out << "capped " << (plan.capped ? 1 : 0) << "\n";
    out << "wanted_lateral_xi " << plan.wanted_lateral_xi << "\n";
    out << "wanted_lateral_eta " << plan.wanted_lateral_eta << "\n";
    out.precision(3);
    out << "unresolved_fraction " << plan.unresolved_fraction << "\n";
    out << "worst_shortfall " << plan.worst_shortfall << "\n";
    out << "shell_elements " << plan.elements << "\n";

    out << "doublings " << plan.doublings.size() << "\n";
    out.precision(1);
    for (const PlannedDoubling& d : plan.doublings) {
        out << "  " << d.radius << " " << d.lateral_above << " "
            << d.lateral_below << " " << d.band << "\n";
    }

    out << "# radius_m  v_min_assumed_m_s  h_needed_m  h_planned_m  lateral\n";
    out << "profile " << plan.profile.size() << "\n";
    for (const ResolutionSample& s : plan.profile) {
        out << "  " << s.radius << " " << s.v_min << " " << s.h_needed << " "
            << s.h_planned << " " << s.lateral << "\n";
    }

    WriteMeshProvenance(out, built);
}

}  // namespace mesher::sphere
