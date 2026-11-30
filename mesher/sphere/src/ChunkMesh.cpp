// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ChunkMesh.cpp
 * @brief Implementation of the regional chunk mesher
 */

#include "mesher/sphere/ChunkMesh.hpp"

#include "mesher/sphere/InterfaceMarking.hpp"

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

[[noreturn]] void Invalid(const std::string& message) {
    throw std::invalid_argument("BuildChunkMesh: " + message);
}

void Validate(const ChunkMeshOptions& options, const RadialLayering& layering) {
    if (options.n_xi < 1 || options.n_eta < 1) {
        Invalid("n_xi and n_eta must be at least 1");
    }
    if (options.geometry_order < 1) {
        Invalid("geometry_order must be at least 1");
    }
    if (layering.NumBands() < 1) { Invalid("the radial layering is empty"); }
    if (layering.RadiusBottom() < 0.0) {
        Invalid("the radial layering starts below the centre");
    }

    // A chunk is a solid angle, so it cannot reach the centre: its elements
    // would collapse to zero lateral size. A mesh that includes r = 0 needs
    // the seven-block construction instead, not a chunk.
    if (layering.RadiusBottom() <= 0.0) {
        Invalid("a chunk cannot contain the centre of the planet; give the "
                "layering a positive inner radius, or build a closed global "
                "mesh instead");
    }

    const int n_doublings =
        static_cast<int>(options.doubling_radii.size());
    const int factor = 1 << n_doublings;
    if (options.n_xi % factor != 0 || options.n_eta % factor != 0) {
        std::ostringstream oss;
        oss << "with " << n_doublings << " doubling(s) the surface counts "
            << options.n_xi << " x " << options.n_eta
            << " must both be divisible by " << factor
            << ", since the deeper levels are these counts halved";
        Invalid(oss.str());
    }

    for (double w : {options.angular_width_xi_deg,
                     options.angular_width_eta_deg}) {
        if (w <= 0.0 || w >= 180.0) {
            std::ostringstream oss;
            oss << "angular width " << w << " deg is outside (0, 180)";
            Invalid(oss.str());
        }
    }
}

/// Fill an mfem::Array with a list, for the attribute-set calls.
Array<int> MakeArray(std::initializer_list<int> values) {
    Array<int> array(static_cast<int>(values.size()));
    int i = 0;
    for (int v : values) { array[i++] = v; }
    return array;
}

}  // namespace

std::vector<DoublingSuggestion> SuggestDoublingRadii(
    const Geo::RadialModel1D& model,
    const RadialLayering& layering,
    const ChunkMeshOptions& options,
    const ResolutionTarget& target,
    int max_doublings) {
    // A slab shorter than this fraction of its ideal thickness is distorted
    // enough to be worth deferring; 0.5 of ideal already costs ~63 degrees at
    // the worst corner against the 45 degree floor.
    const double kMinShapeRatio = 0.75;

    std::vector<DoublingSuggestion> out;

    const int n_r = layering.TotalElements();
    if (n_r < 1) { return out; }

    // Cap by how many times the surface counts divide by two: a doubling the
    // mesher would then reject is not a suggestion worth making.
    int divisible = 0;
    for (int nx = options.n_xi, ny = options.n_eta;
         nx % 2 == 0 && ny % 2 == 0 && nx >= 4 && ny >= 4;
         nx /= 2, ny /= 2) {
        divisible++;
    }
    const int cap = std::min(max_doublings, divisible);
    if (cap <= 0) { return out; }

    const double width_xi = options.angular_width_xi_deg * Geo::kDegToRad;
    const double width_eta = options.angular_width_eta_deg * Geo::kDegToRad;

    int n_xi = options.n_xi;
    int n_eta = options.n_eta;

    // Walk inward from the outermost element, which is where the counts are
    // finest and the argument starts.
    double blocked_until = layering.RadiusTop();
    for (int k = n_r - 1; k >= 0 && static_cast<int>(out.size()) < cap; k--) {
        const double r = layering.RadiusAt((k + 0.5) / n_r);

        // Keep successive slabs apart: each needs cell_xi + cell_eta of radius
        // to be well shaped, and two that overlap would claim the same
        // elements and be rejected outright.
        //
        // The cells here are the ones on the *coarse* side, below the
        // doubling, which is what PlanBoxLayers will use when it places the
        // slab. Using the fine counts instead halves the figure and makes a
        // thin band look adequate when it is not.
        const double ideal =
            r * (width_xi / (n_xi / 2) + width_eta / (n_eta / 2));
        if (r > blocked_until - ideal) { continue; }

        const int band = layering.BandOfElement(k);
        const RadialBand& b = layering.Bands()[band];
        const double v_min = model.MinimumVelocity(b.r_bottom, b.r_top);
        if (!(v_min > 0.0)) { continue; }

        const double need = ElementSizeForResolution(
            v_min, target.max_freq, target.ppw, target.order);
        // The lateral size is the larger of the two directions: coarsening
        // has to be safe in both.
        const double have = std::max(r * width_xi / n_xi, r * width_eta / n_eta);

        if (have >= 0.5 * need) { continue; }

        // Resolution says coarsen here; shape decides whether *here* is a
        // sensible place. A slab needs cell_xi + cell_eta of radius to reach
        // its 45 degree floor, and it may not span a discontinuity, so a band
        // thinner than that can only hold a squashed one. Going deeper is
        // always safe -- the resolution argument only strengthens inward --
        // so skip a thin band rather than settle for a bad slab in it.
        if (b.Thickness() < kMinShapeRatio * ideal) { continue; }

        DoublingSuggestion s;
        s.radius = r;
        s.band_thickness = b.Thickness();
        s.ideal_thickness = ideal;
        s.lateral_have = have;
        s.lateral_need = need;
        s.n_xi_above = n_xi;
        s.n_eta_above = n_eta;
        out.push_back(s);

        n_xi /= 2;
        n_eta /= 2;
        blocked_until = r - 0.5 * ideal;
    }

    // The mesher wants them ascending; the walk produced them descending.
    std::reverse(out.begin(), out.end());
    return out;
}

BoxLayerPlan PlanBoxLayers(const ChunkMeshOptions& options,
                           const RadialLayering& layering) {
    const int n_r = layering.TotalElements();
    if (n_r < 1) { Invalid("the radial layering has no elements"); }

    // Doublings are applied from the inside out, since each one halves the
    // coarse count seen by the next.
    std::vector<double> radii = options.doubling_radii;
    std::sort(radii.begin(), radii.end());
    const int n_doublings = static_cast<int>(radii.size());

    const double width_xi = options.angular_width_xi_deg * Geo::kDegToRad;
    const double width_eta = options.angular_width_eta_deg * Geo::kDegToRad;

    // role: 0 plain, 1 the start of a doubling run, 2 consumed by one.
    std::vector<int> role(n_r, 0);
    std::vector<int> run_length(n_r, 1);

    BoxLayerPlan plan;

    for (int k = 0; k < n_doublings; k++) {
        const double radius = radii[k];
        if (radius <= layering.RadiusBottom() ||
            radius >= layering.RadiusTop()) {
            std::ostringstream oss;
            oss << "doubling radius " << radius / 1000.0
                << " km is outside the meshed range ["
                << layering.RadiusBottom() / 1000.0 << ", "
                << layering.RadiusTop() / 1000.0 << "] km";
            Invalid(oss.str());
        }

        // Lateral counts on the coarse side of this doubling.
        const int shift = n_doublings - k;
        const int coarse_xi = options.n_xi >> shift;
        const int coarse_eta = options.n_eta >> shift;
        if (coarse_xi < 2 || coarse_eta < 2) {
            std::ostringstream oss;
            oss << "doubling " << k << " would leave " << coarse_xi << " x "
                << coarse_eta << " lateral elements below it; a 2:1 transition "
                << "needs at least 2 in each direction";
            Invalid(oss.str());
        }

        auto ElementH = [&](int e) {
            return layering.RadiusAt(static_cast<double>(e + 1) / n_r) -
                   layering.RadiusAt(static_cast<double>(e) / n_r);
        };

        // Grow a run around one element, stopping at a *material*
        // discontinuity -- not a band boundary. A band cut into several pieces
        // for shape, which is what cubic radial sizing does to hold the aspect
        // ratio steady while the radius changes across the band, is still one
        // material; confining the slab inside one piece shrinks it to whatever
        // that piece happens to be. In the inner core that turned a 611 km slab
        // into a 159 km one and its internal hexes from 186 km to 25.
        struct Run { int lo, hi; double thickness, ideal; };
        auto Grow = [&](int centre) {
            const int material =
                layering.Bands()[layering.BandOfElement(centre)].attribute;
            // Each half-slab wants to be as tall as one coarse cell, so the
            // whole slab wants cell_xi + cell_eta of radius.
            const double r_centre = layering.RadiusAt((centre + 0.5) / n_r);
            Run run{centre, centre, ElementH(centre),
                    r_centre * (width_xi / coarse_xi + width_eta / coarse_eta)};
            const double h_centre = ElementH(centre);
            auto Free = [&](int e) {
                if (layering.Bands()[layering.BandOfElement(e)].attribute !=
                        material || role[e] != 0) {
                    return false;
                }
                // And only over elements of the same thickness. The block
                // places its internal levels uniformly, so a run of unequal
                // elements maps those levels onto unequal radii and folds: a
                // six-element run on a 90 degree chunk spanned 79 and 1363 km
                // and inverted 256 elements, while every run whose elements
                // were within a few per cent of each other came out clean. The
                // shape ratio cannot see it -- all of those runs were between
                // 0.96 and 1.05 of their ideal thickness.
                //
                // WithCubicElements cuts the window a doubling sits in as a
                // single element of the ideal thickness, so this normally
                // stops the run at that one element, which is what it is for.
                // Where the window was clipped by a band edge the run stays
                // short and the shape ratio reports the shortfall honestly
                // instead of the run reaching the thickness by swallowing
                // elements a tenth of its size.
                const double h = ElementH(e);
                return std::fabs(h - h_centre) <= 0.02 * h_centre;
            };
            // Grow while it gets *closer* to the ideal, not merely until it is
            // exceeded: overshooting distorts the slab just as squashing does,
            // so the run that minimises |thickness - ideal| is the one wanted.
            while (true) {
                const bool can_lo = run.lo - 1 >= 0 && Free(run.lo - 1);
                const bool can_hi = run.hi + 1 < n_r && Free(run.hi + 1);
                if (!can_lo && !can_hi) { break; }
                // Grow toward whichever side keeps the slab centred.
                const bool take_lo = can_lo && (!can_hi ||
                    (centre - run.lo) <= (run.hi - centre));
                const double grow_h = ElementH(take_lo ? run.lo - 1 : run.hi + 1);
                if (std::fabs(run.thickness + grow_h - run.ideal) >=
                    std::fabs(run.thickness - run.ideal)) {
                    break;
                }
                if (take_lo) { run.lo--; } else { run.hi++; }
                run.thickness += grow_h;
            }
            return run;
        };

        // Which element to build the slab on. Taking the one whose midpoint is
        // nearest the requested radius reads only the distance, and a doubling
        // is normally asked for at a material boundary, where the two nearest
        // candidates sit on opposite sides of it and their midpoints are nearly
        // tied. They are not interchangeable: the slab cannot cross the
        // boundary, so each can grow one way only, and one of the two directions
        // runs into rapidly growing cells. Picking on distance alone chose the
        // wrong side of the inner core boundary and cost 46 -> 66 degrees of
        // skew. So the candidates are scored on the shape they actually reach.
        int centre = -1;
        double best_score = -1.0;
        for (int e = 0; e < n_r; e++) {
            const double lo_r = layering.RadiusAt(static_cast<double>(e) / n_r);
            const double hi_r = layering.RadiusAt(static_cast<double>(e + 1) / n_r);
            // Only elements touching the requested radius are candidates; a
            // doubling must land where it was asked for.
            if (radius < lo_r - 0.5 * (hi_r - lo_r) ||
                radius > hi_r + 0.5 * (hi_r - lo_r)) {
                continue;
            }
            if (role[e] != 0) { continue; }
            const Run r = Grow(e);
            // Log ratio, so squashing by a half and stretching by two score
            // alike, plus a light preference for landing near the radius asked.
            const double shape = std::fabs(std::log(r.thickness / r.ideal));
            const double drift = std::fabs(0.5 * (lo_r + hi_r) - radius) /
                                 std::max(1.0, r.ideal);
            const double score = shape + drift;
            if (best_score < 0.0 || score < best_score) {
                best_score = score;
                centre = e;
            }
        }
        if (centre < 0) {
            std::ostringstream oss;
            oss << "no free radial element lies at doubling radius " << radius
                << " m; another doubling has already claimed it";
            Invalid(oss.str());
        }

        const Run run = Grow(centre);
        const int lo = run.lo, hi = run.hi;

        for (int e = lo; e <= hi; e++) { role[e] = 2; }
        role[lo] = 1;
        run_length[lo] = hi - lo + 1;

        DoublingPlacement placement;
        placement.first_element = lo;
        placement.n_elements = hi - lo + 1;
        placement.radius = 0.5 * (layering.RadiusAt(static_cast<double>(lo) / n_r) +
                                  layering.RadiusAt(static_cast<double>(hi + 1) / n_r));
        placement.thickness = run.thickness;
        placement.ideal_thickness = run.ideal;
        placement.n_xi_below = coarse_xi;
        placement.n_eta_below = coarse_eta;
        plan.doublings.push_back(placement);
    }

    // One layer per plain element; one layer per doubling run.
    for (int e = 0; e < n_r; e++) {
        if (role[e] == 2) { continue; }  // swallowed by a doubling run
        const RadialBand& band = layering.Bands()[layering.BandOfElement(e)];
        BoxLayer layer;
        layer.attribute = band.attribute;
        if (role[e] == 1) {
            layer.doubling = true;
            layer.thickness = run_length[e];
            e += run_length[e] - 1;
        } else {
            layer.thickness = 1.0;
        }
        plan.layers.push_back(layer);
    }

    return plan;
}

Mesh BuildChunkMesh(const ChunkMeshOptions& options,
                    const RadialLayering& layering,
                    const Geo::EllipticityModel* ellipticity) {
    Validate(options, layering);

    // ---- topology ---------------------------------------------------------
    // One box layer per radial element, carrying that element's band
    // attribute, with a transition slab wherever a doubling was requested.
    // With no doublings this is exactly a Cartesian grid.
    const BoxLayerPlan plan = PlanBoxLayers(options, layering);

    const int n_doublings = static_cast<int>(options.doubling_radii.size());
    const int base_xi = options.n_xi >> n_doublings;
    const int base_eta = options.n_eta >> n_doublings;

    Mesh mesh = BuildLayeredBox(base_xi, base_eta, plan.layers);

    // ---- band interfaces --------------------------------------------------
    // Before the curvature: adding boundary elements rebuilds the topology,
    // and Finalize's orientation fix does not permute a nodal GridFunction.
    // The geometry here is still the reference box, which is all the marking
    // needs -- it reads attributes, not radii.
    MarkBandInterfaces(mesh, layering);

    // ---- curvature --------------------------------------------------------
    // Continuous H1 nodes on GLL points, at the SEM order: the geometry is
    // then isoparametric and the high-order nodes land on the true shells.
    mesh.SetCurvature(options.geometry_order, /*discont=*/false, /*space_dim=*/3,
                      Ordering::byNODES);

    // ---- geometry ---------------------------------------------------------
    const double half_xi =
        0.5 * options.angular_width_xi_deg * Geo::kDegToRad;
    const double half_eta =
        0.5 * options.angular_width_eta_deg * Geo::kDegToRad;

    const double lat_geocentric =
        options.geocentric_latitude
            ? options.center_lat_deg
            : Geo::GeographicToGeocentricLatitude(options.center_lat_deg);

    const Geo::Rotation3 rotation =
        Geo::Rotation3::Euler(lat_geocentric, options.center_lon_deg,
                              options.azimuth_deg);

    const Geo::Chunk chunk = options.chunk;
    const RadialLayering* const layering_ptr = &layering;

    mesh.Transform([=](const Vector& in, Vector& out) {
        // `in` is the point's current position, i.e. its coordinate in the
        // reference unit cube. Map each axis in turn.
        const double xi = (2.0 * in(0) - 1.0) * half_xi;
        const double eta = (2.0 * in(1) - 1.0) * half_eta;
        const double r = layering_ptr->RadiusAt(in(2));

        Geo::Point3 p = Geo::ChunkToCartesian(chunk, xi, eta, r);
        p = rotation.Apply(p);
        if (ellipticity != nullptr) { p = ellipticity->Apply(p); }

        out(0) = static_cast<real_t>(p.x);
        out(1) = static_cast<real_t>(p.y);
        out(2) = static_cast<real_t>(p.z);
    });

    // ---- named attribute sets --------------------------------------------
    // Stored in the mesh file, so a config can say "free_surface" instead of
    // 6. They survive Mesh::Print and partition_mesh, and LoadParMesh keeps
    // them now that it writes through MeshPartWriter rather than through
    // MeshPart::Print, whose v1.2 has no place for them -- and there is no
    // unpartitioned path, so before that they reached the solver at no rank
    // count at all.
    //
    // What they still do not survive is SubMesh: a ParSubMesh is a freshly
    // built Mesh and carries none of them, so the solid side of a coupled run
    // sees only the bare integers. A whole Earth is always coupled, which is
    // why sphere_mesh records the names in <mesh>.plan as well.
    mesh.bdr_attribute_sets.SetAttributeSet("free_surface",
                                            MakeArray({kChunkSurface}));
    mesh.bdr_attribute_sets.SetAttributeSet("inner_boundary",
                                            MakeArray({kChunkInner}));
    mesh.bdr_attribute_sets.SetAttributeSet(
        "lateral", MakeArray({kChunkEtaMin, kChunkXiMax, kChunkEtaMax,
                              kChunkXiMin}));
    // Everything a regional run absorbs on: the four sides and the bottom.
    mesh.bdr_attribute_sets.SetAttributeSet(
        "absorbing", MakeArray({kChunkInner, kChunkEtaMin, kChunkXiMax,
                                kChunkEtaMax, kChunkXiMin}));

    {
        Array<int> fluid;
        Array<int> solid;
        for (const RadialBand& band : layering.Bands()) {
            (band.is_fluid ? fluid : solid).Append(band.attribute);
        }
        if (fluid.Size() > 0) {
            mesh.attribute_sets.SetAttributeSet("fluid", fluid);
        }
        if (solid.Size() > 0) {
            mesh.attribute_sets.SetAttributeSet("solid", solid);
        }
    }

    // The chunk map is orientation-preserving on every chunk, so this should
    // find nothing. It is left in because an inverted element is the first
    // thing a wrong axis permutation produces, and it is cheap to rule out.
    const int fixed = mesh.CheckElementOrientation(/*fix_it=*/false);
    if (fixed != 0) {
        std::ostringstream oss;
        oss << fixed << " elements came out inverted";
        Invalid(oss.str());
    }

    return mesh;
}

ChunkMeshQuality InspectChunkMesh(Mesh& mesh, bool full) {
    ChunkMeshQuality quality;
    std::vector<double> element_shortest;
    element_shortest.reserve(mesh.GetNE());
    quality.min_jacobian = std::numeric_limits<double>::max();
    quality.min_radius = std::numeric_limits<double>::max();
    quality.min_radial_size = std::numeric_limits<double>::max();
    quality.min_lateral_size = std::numeric_limits<double>::max();
    quality.n_elements = mesh.GetNE();

    DenseMatrix jacobian(3, 3);
    Vector aspect;
    Vector skew;
    Vector orientation;
    Vector point(3);

    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);

        // Element centre, or every quadrature point of an order-high rule.
        // The centre is wanted either way: the sweep below reads it to locate
        // the element that sets the time step, and IntegrationPoint has no
        // constructor, so leaving it unset on the full path samples the stack.
        const IntegrationRule* rule = nullptr;
        const IntegrationPoint centre =
            Geometries.GetCenter(mesh.GetElementGeometry(e));
        if (full) {
            rule = &IntRules.Get(mesh.GetElementGeometry(e),
                                 2 * mesh.GetNodes()->FESpace()->GetOrder(e));
        }

        const int n_points = full ? rule->GetNPoints() : 1;
        bool element_inverted = false;
        for (int q = 0; q < n_points; q++) {
            const IntegrationPoint& ip = full ? rule->IntPoint(q) : centre;
            trans->SetIntPoint(&ip);

            const double det = trans->Weight();
            if (det < quality.min_jacobian) { quality.min_jacobian = det; }
            if (det <= 0.0) {
                quality.inverted_points++;
                element_inverted = true;
            }

            jacobian = trans->Jacobian();

            // The edge lengths and the angles between them, taken from the
            // Jacobian's columns rather than from
            // Mesh::GetGeometricParametersFromJacobian. Column j is the
            // tangent along reference direction j, so its norm is that edge
            // and the angle between two columns is the corner angle.
            //
            // MFEM's routine is the natural thing to call and cannot be: it
            // aborts with "Invalid rotation matrix. Contact TMOP Developers"
            // on a half-turn, which every axis-aligned reference box produces,
            // so measuring the box the transition slab is built in was
            // impossible. It also returns four aspect entries in 3D, two of
            // them dimensional, which is a second thing to get wrong.
            double len[3];
            for (int j = 0; j < 3; j++) {
                len[j] = std::sqrt(jacobian(0, j) * jacobian(0, j) +
                                   jacobian(1, j) * jacobian(1, j) +
                                   jacobian(2, j) * jacobian(2, j));
            }
            // Which column is radial: the one most nearly along the position.
            // The other two are lateral, and RegSEM's test is the tall one
            // against the short of those.
            trans->Transform(ip, point);
            const double r_here = std::sqrt(point(0) * point(0) +
                                            point(1) * point(1) +
                                            point(2) * point(2));
            if (r_here > 0.0) {
                int radial = 0;
                double best = -1.0;
                for (int j = 0; j < 3; j++) {
                    if (len[j] <= 0.0) { continue; }
                    const double align =
                        std::fabs(jacobian(0, j) * point(0) +
                                  jacobian(1, j) * point(1) +
                                  jacobian(2, j) * point(2)) /
                        (r_here * len[j]);
                    if (align > best) { best = align; radial = j; }
                }
                const double dz = len[radial];
                const double dh = std::min(len[(radial + 1) % 3],
                                           len[(radial + 2) % 3]);
                quality.min_radial_size = std::min(quality.min_radial_size, dz);
                quality.max_radial_size = std::max(quality.max_radial_size, dz);
                quality.min_lateral_size = std::min(quality.min_lateral_size, dh);
                quality.max_lateral_size = std::max(quality.max_lateral_size, dh);
                // `taller_than_wide` counts elements, so it is not decided
                // here: on the full path `q == 0` is a corner-most Gauss point
                // of the rule, not the centre, and the two paths would count
                // different things. It is taken at the centre below, which
                // both paths reach.
            }

            for (int a = 0; a < 3; a++) {
                const int b = (a + 1) % 3;
                if (len[a] <= 0.0 || len[b] <= 0.0) { continue; }
                quality.max_aspect_ratio =
                    std::max(quality.max_aspect_ratio,
                             std::max(len[a] / len[b], len[b] / len[a]));

                double dot = 0.0;
                for (int d = 0; d < 3; d++) {
                    dot += jacobian(d, a) * jacobian(d, b);
                }
                const double c =
                    std::max(-1.0, std::min(1.0, dot / (len[a] * len[b])));
                quality.max_skew_deviation =
                    std::max(quality.max_skew_deviation,
                             std::fabs(std::acos(c) - Geo::kPiOverTwo));
            }

            trans->Transform(ip, point);
            const double r = std::sqrt(point(0) * point(0) +
                                       point(1) * point(1) +
                                       point(2) * point(2));
            quality.min_radius = std::min(quality.min_radius, r);
            quality.max_radius = std::max(quality.max_radius, r);
        }

        if (element_inverted) { quality.inverted_elements++; }
        quality.volume += mesh.GetElementVolume(e);

        // The smallest dimension this element has anywhere in it, and where,
        // and whether it is taller than it is wide. Both are one number per
        // element, so both are sampled at the centre: the point is which
        // element, not which quadrature point of it.
        {
            trans->SetIntPoint(&centre);
            jacobian = trans->Jacobian();
            double edge[3];
            double shortest = std::numeric_limits<double>::max();
            for (int a = 0; a < 3; a++) {
                double length = 0.0;
                for (int d = 0; d < 3; d++) {
                    length += jacobian(d, a) * jacobian(d, a);
                }
                edge[a] = std::sqrt(length);
                shortest = std::min(shortest, edge[a]);
            }
            element_shortest.push_back(shortest);

            trans->Transform(centre, point);
            const double r = std::sqrt(point(0) * point(0) +
                                       point(1) * point(1) +
                                       point(2) * point(2));
            if (r > 0.0) {
                int radial = 0;
                double best = -1.0;
                for (int a = 0; a < 3; a++) {
                    if (edge[a] <= 0.0) { continue; }
                    const double align = std::fabs(jacobian(0, a) * point(0) +
                                                   jacobian(1, a) * point(1) +
                                                   jacobian(2, a) * point(2)) /
                                         (r * edge[a]);
                    if (align > best) { best = align; radial = a; }
                }
                const double lateral = std::min(edge[(radial + 1) % 3],
                                                edge[(radial + 2) % 3]);
                if (edge[radial] > lateral) { quality.taller_than_wide++; }
            }

            if (quality.smallest_size == 0.0 || shortest < quality.smallest_size) {
                quality.smallest_size = shortest;
                quality.smallest_radius = r;
                quality.smallest_lat_deg =
                    std::asin(point(2) / r) * Geo::kRadToDeg;
                quality.smallest_lon_deg =
                    std::atan2(point(1), point(0)) * Geo::kRadToDeg;
            }
        }
    }

    // How many elements are as small as the worst. One is a sliver paying for
    // the whole run; a hundred thousand is the mesh being what it is.
    for (double shortest : element_shortest) {
        if (shortest <= 1.1 * quality.smallest_size) { quality.near_smallest++; }
    }

    return quality;
}

std::vector<InterfaceReport> InspectInterfaces(
    Mesh& mesh, const Geo::EllipticityModel* ellipticity) {
    // Keyed by the attribute pair, so one entry per material interface however
    // many faces it is made of.
    std::map<std::pair<int, int>, InterfaceReport> found;

    IsoparametricTransformation face_trans;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) { continue; }  // a boundary, not an interface

        const int a1 = mesh.GetAttribute(e1);
        const int a2 = mesh.GetAttribute(e2);
        if (a1 == a2) { continue; }

        const std::pair<int, int> key(std::min(a1, a2), std::max(a1, a2));
        auto it = found.find(key);
        if (it == found.end()) {
            InterfaceReport fresh;
            fresh.attribute_below = key.first;
            fresh.attribute_above = key.second;
            fresh.min_radius = std::numeric_limits<double>::max();
            it = found.emplace(key, fresh).first;
        }
        InterfaceReport& report = it->second;
        report.faces++;

        // The corners of the face carry its radial extent. On a curved mesh the
        // vertex array is not where the geometry lives, so this goes through
        // the face transformation.
        mesh.GetFaceTransformation(f, &face_trans);
        const IntegrationRule& corners =
            *Geometries.GetVertices(face_trans.GetGeometryType());
        Vector point(3);
        for (int c = 0; c < corners.GetNPoints(); c++) {
            face_trans.Transform(corners.IntPoint(c), point);
            Geo::Point3 p{point(0), point(1), point(2)};
            if (ellipticity != nullptr) { p = ellipticity->Remove(p); }
            const double r = Geo::Norm(p);
            report.min_radius = std::min(report.min_radius, r);
            report.max_radius = std::max(report.max_radius, r);
        }
    }

    std::vector<InterfaceReport> reports;
    reports.reserve(found.size());
    for (const auto& entry : found) { reports.push_back(entry.second); }
    std::sort(reports.begin(), reports.end(),
              [](const InterfaceReport& a, const InterfaceReport& b) {
                  return a.min_radius < b.min_radius;
              });
    return reports;
}

}  // namespace mesher::sphere
