// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DatumPlacement.cpp
 * @brief Placing a point on the boundary its `relative_to` names — see header.
 */

#include "srcrecv/DatumPlacement.hpp"

#include "common/BoundaryUtils.hpp"
#include "config/ConfigLoaders.hpp"

namespace SEM {

using namespace mfem;

namespace {

/// How many times the boundary's own relief a station may travel past its
/// stated offset before it is worth saying so. Measured against the relief
/// because that is the most a station honestly measured from this boundary can
/// be out by; further means it was measured from something else.
constexpr real_t kFarInReliefs = 4.0;

/// And a floor, so a boundary with no relief at all -- an exact sphere, a flat
/// top -- does not make rounding look like a mistake.
constexpr real_t kFarFloor = 1.0;   // [m]


/// The boundary set names a mesh carries, for a message that has to say what
/// the alternatives are.
std::string SetNames(const Mesh& mesh) {
    std::string out;
    for (const auto& n : mesh.bdr_attribute_sets.GetAttributeSetNames()) {
        if (!out.empty()) { out += ", "; }
        out += n;
    }
    return out.empty() ? "(none)" : out;
}

/**
 * @brief The boundary a `relative_to` names, as attribute numbers.
 *
 * `surface` is the top of the mesh and `ground` the top of the solid, and on a
 * mesh with no water they are the same boundary. Both are looked up by the
 * mesh's own names first, because a mesh that says which boundary is its free
 * surface is the only one that can be believed; a box that names nothing falls
 * back to the side the fixed numbering calls the top, which is what every
 * config written before this meant by the top.
 *
 * A named datum goes to the same resolver `boundary.absorbing.sides` uses, so
 * a mesh from elsewhere is served by writing the number.
 */
Array<int> DatumBoundary(const VerticalReference& datum, const Mesh& mesh,
                         int dim, Ray ray) {
    Array<int> attrs;
    if (datum.datum == VerticalDatum::Named) {
        ResolveBoundaryName(datum.text, mesh, dim, /*allow_integer=*/true,
                            attrs);
        return attrs;
    }

    // `ground` is the top of the solid. Where there is water that is the
    // fluid-solid interface, which the mesher marks and names; where there is
    // none the free surface is the ground, and the two words agree because the
    // name is simply absent.
    //
    // `seafloor` is the same interface, except where the ocean is a load on
    // the free surface: then there is no water in the mesh, any fluid-solid
    // boundary it has is a core's, and the free surface is the seafloor.
    const bool seafloor = datum.datum == VerticalDatum::Seafloor;
    if ((datum.datum == VerticalDatum::Ground ||
         (seafloor && !datum.sea_is_a_load)) &&
        mesh.bdr_attribute_sets.AttributeSetExists("fluid_solid")) {
        const Array<int>& fs =
            mesh.bdr_attribute_sets.GetAttributeSet("fluid_solid");
        // One such boundary is a seabed and `ground` means it. Several and the
        // word stops naming anything: an Earth's outer core is fluid against
        // the inner core below it and the mantle above, and neither of those
        // is ground. Refused rather than resolved to whichever the projector
        // reached first, with the names that would say which.
        MFEM_VERIFY(fs.Size() == 1,
                    "relative_to: '" << datum.text << "' means the top of the "
                    "solid, and this mesh has " << fs.Size() << " boundaries "
                    "between fluid and solid, so the word does not say which. "
                    "Name one of them instead -- the mesher writes a 'base of "
                    "<band>' for each. The mesh carries: "
                    << SetNames(mesh));
        return fs;
    }
    // A dry mesh has no seafloor. Resolving the word to the ground would put
    // an ocean-bottom node on a hilltop, in the right units and without a
    // word, so it is refused with what would make it mean something.
    MFEM_VERIFY(!seafloor || datum.sea_is_a_load,
                "relative_to: 'seafloor' is the bottom of the sea, and this "
                "run has no sea: the mesh has no fluid-solid interface "
                "('fluid_solid') and boundary.ocean_load is not enabled to "
                "carry the water on its free surface. For a dry mesh write "
                "'ground' or 'surface'; the mesh carries: " << SetNames(mesh));

    if (mesh.bdr_attribute_sets.AttributeSetExists("free_surface")) {
        return mesh.bdr_attribute_sets.GetAttributeSet("free_surface");
    }

    // The fixed six-sided numbering, which is what a box means by its top.
    // A globe has no top face, so falling back to one there would resolve to
    // a side of a bounding box and place every station on it -- silently, and
    // nowhere near the surface. Said instead.
    MFEM_VERIFY(ray != Ray::Radial,
                "relative_to: '" << datum.text << "' names no boundary this "
                "mesh carries, and a mesh measured along a radial ray has no "
                "top face to fall back on. The mesher writes 'free_surface' "
                "and a 'base of <band>' for each interface; this mesh carries: "
                << SetNames(mesh));

    const int top = ParseBoundarySide("top", dim);
    MFEM_VERIFY(top > 0, "relative_to: '" << datum.text << "' has no meaning in "
                << dim << "D");
    attrs.Append(top);
    return attrs;
}

}  // namespace

Array<int> DatumBoundaryAttributes(const VerticalReference& datum, const Mesh& mesh,
                                   int dim, Ray ray) {
    return DatumBoundary(datum, mesh, dim, ray);
}

real_t PlaceOnDatum(
    Vector& pos,
    const VerticalReference& datum,
    ParMesh& names_on,
    const std::string& what,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& made,
    Ray ray, const real_t* height) {
    return PlaceOnDatum({{&pos, &datum, what, height}}, names_on, made, ray)[0];
}

std::vector<real_t> PlaceOnDatum(
    const std::vector<DatumRequest>& points,
    ParMesh& names_on,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& made,
    Ray ray) {

    const int n = static_cast<int>(points.size());
    std::vector<real_t> moved(n, 0.0);

    // The points by datum, in the order each datum first appears, so that
    // every rank projects the same groups in the same order: one collective
    // per boundary asked for, not two per point.
    std::vector<std::string> order;
    std::map<std::string, std::vector<int>> group;
    // Whether the stated offset is the position's own vertical coordinate, as
    // a box config writes it. Read before the projection overwrites it.
    std::vector<bool> offset_is_coordinate(n, false);
    for (int i = 0; i < n; i++) {
        const DatumRequest& p = points[i];
        if (!p.datum->IsProjected()) { continue; }
        offset_is_coordinate[i] =
            ray == Ray::LastAxis && p.height != nullptr &&
            (*p.pos)(p.pos->Size() - 1) == *p.height;
        // A radial ray has to be told. Its position gives a direction and a
        // radius, and a radius is not an offset: there is no height in it to
        // read.
        MFEM_VERIFY(ray != Ray::Radial || p.height != nullptr,
                    p.what << " is placed along a radial ray, which carries no "
                    "height in its position -- the caller has to state the "
                    "offset from the boundary");
        auto& g = group[p.datum->text];
        if (g.empty()) { order.push_back(p.datum->text); }
        g.push_back(i);
    }

    std::vector<ProjectionResult> result(n, ProjectionResult::Placed);
    for (const std::string& text : order) {
        const std::vector<int>& g = group[text];
        const VerticalReference& datum = *points[g[0]].datum;
        const int dim = points[g[0]].pos->Size();
        auto it = made.find(text);
        if (it == made.end()) {
            it = made.emplace(text,
                              std::unique_ptr<SurfaceProjector>(
                                  new SurfaceProjector(
                                      names_on,
                                      DatumBoundary(datum, names_on, dim, ray),
                                      ray)))
                     .first;
        }

        // Depth counts downward and the offset counts up, so one is the
        // negation of the other. Where the caller has the offset as a number
        // of its own it says so; otherwise it is the position's vertical
        // coordinate, which is how a box writes it.
        std::vector<Vector*> pos(g.size());
        std::vector<real_t> depth(g.size());
        for (size_t k = 0; k < g.size(); k++) {
            const DatumRequest& p = points[g[k]];
            pos[k] = p.pos;
            depth[k] = (p.height != nullptr) ? -(*p.height)
                                             : -(*p.pos)(p.pos->Size() - 1);
        }
        std::vector<real_t> m;
        const std::vector<ProjectionResult> r = it->second->ProjectAll(pos, depth, &m);
        for (size_t k = 0; k < g.size(); k++) {
            result[g[k]] = r[k];
            moved[g[k]] = m[k];
        }
    }

    for (int i = 0; i < n; i++) {
        const DatumRequest& p = points[i];
        if (!p.datum->IsProjected()) { continue; }
        const std::string& text = p.datum->text;
        const ProjectionResult r = result[i];
        MFEM_VERIFY(r != ProjectionResult::NotConverged,
                    p.what << ": the search for where '" << text << "' crosses "
                    "the line through it ran out of steps on every face it "
                    "tried. The boundary may well be over it; what failed is "
                    "finding where. A face distorted enough to defeat the solve "
                    "is the usual cause.");
        MFEM_VERIFY(r != ProjectionResult::NotUnder,
                    p.what << " asks to be placed relative to '" << text
                    << "', and no part of that boundary lies over it");
        MFEM_VERIFY(r != ProjectionResult::Vertical,
                    p.what << ": the boundary '" << text << "' stands on end "
                    "over it, so there is no height to measure from");

        // Where the offset is a number of its own, whatever the station moved
        // beyond it is the distance from where it was written to the boundary
        // -- and that ought to be the boundary's own relief, not a fraction of
        // the model. Far more says the two are not measured from the same
        // place, which is a station in the wrong layer and no error anywhere.
        //
        // Only said where the offset is explicit. Written into a vertical
        // coordinate it is not separable: the value there is the offset, so
        // the move is simply how high the boundary is, and any size of it is
        // ordinary. A box config states the height too, but as that same
        // coordinate, so it is the second case: a flat seafloor 300 m down
        // moves every station 300 m with no relief to explain it.
        if (p.height != nullptr && !offset_is_coordinate[i] && Mpi::Root()) {
            const SurfaceProjector& proj = *made.at(text);
            const real_t unexplained = moved[i] - std::fabs(*p.height);
            const real_t far = std::max(kFarInReliefs * proj.Relief(),
                                        kFarFloor);
            if (unexplained > far) {
                std::cerr << "WARNING: " << p.what << " moved " << moved[i]
                          << " m onto '" << text << "', which is "
                          << unexplained << " m more than the "
                          << std::fabs(*p.height) << " m it asked for. Check "
                             "that the position and the boundary are measured "
                             "from the same place -- this boundary's own "
                             "relief is only "
                          << proj.Relief() << " m." << std::endl;
            }
        }
    }
    return moved;
}

}  // namespace SEM
