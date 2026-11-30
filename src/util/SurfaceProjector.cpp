// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SurfaceProjector.cpp
 * @brief Dropping a vertical line onto a boundary of the mesh
 */

#include "util/SurfaceProjector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace SEM {

using namespace mfem;

namespace {

/// The floor either tolerance below can be asked for, in the arithmetic this
/// is built with. The Newton step below is taken in real_t, so a step smaller
/// than a few units in its last place is not a step: it is the rounding. In
/// double that is 2.2e-16 and the numbers underneath were written without
/// thinking about it; in single it is 1.2e-7, and a convergence test at 1e-12
/// is one no iteration can ever pass. That is not a slow solve, it is a solve
/// that always runs out of steps -- every face reports NotConverged, and the
/// station is refused outright with a message about distorted faces. Every
/// receiver placed with `relative_to` failed that way on a single-precision
/// build.
constexpr double kEps = 16.0 * static_cast<double>(
    std::numeric_limits<real_t>::epsilon());

/// How close the horizontal coordinates have to come, relative to the element.
/// Absolute lengths are no use here: a metre is nothing on a planet and
/// everything in a laboratory box, and this is asked of both.
const double kRefTol = std::max(1.0e-12, kEps);

/// How far outside its reference element a solution may sit and still count as
/// on it. Faces share edges, so a station on a seam solves to the edge from
/// either side and both answers are the same point. It has the same floor:
/// the solution it is asked about was itself only found to kRefTol.
const double kOnElementTol = std::max(1.0e-8, kEps);

/// A face the radial ray is asked to cross has to face it: the cosine between
/// its normal and the ray at its centre at least this. Surface faces under a
/// station face it to within a few degrees; 0.5 is 60.
constexpr double kFacingCosine = 0.5;

/// How many units in the last place of a coordinate the residual may keep.
constexpr double kResidualUlps = 4.0;

/// How far, in reference units, the solve may go outside the element before
/// the element is taken not to be over the station at all.
constexpr double kWanderLimit = 1.0;

/// The most, in reference units, a foot may lie outside its element because
/// of that rounding. An element whose Jacobian across the ray is nearly
/// singular would otherwise turn a metre of rounding into any distance.
constexpr double kMaxEdgeSlack = 1.0e-4;

double Epsilon() {
    return static_cast<double>(std::numeric_limits<real_t>::epsilon());
}

/// Reference coordinates of the geometry's centre, as a starting guess.
void SetToCentre(Geometry::Type geom, IntegrationPoint& ip) {
    ip = Geometries.GetCenter(geom);
}

void SetReference(IntegrationPoint& ip, const Vector& r) {
    if (r.Size() == 1) { ip.Set1w(r(0), 0.0); }
    else if (r.Size() == 2) { ip.Set2(r(0), r(1)); }
    else { ip.Set3(r(0), r(1), r(2)); }
}


real_t Dot(const Vector& a, const Vector& b) {
    real_t s = 0.0;
    for (int d = 0; d < a.Size(); d++) { s += a(d) * b(d); }
    return s;
}

/// An orthonormal basis of the directions across `dir`: one vector in 2D, two
/// in 3D, which is exactly as many as a surface has reference directions.
std::vector<Vector> TransverseTo(const Vector& dir) {
    const int n = dir.Size();
    std::vector<Vector> out;
    // Start from whichever axis is least aligned with the ray, so the cross
    // product below never degenerates.
    int least = 0;
    for (int d = 1; d < n; d++) {
        if (std::fabs(dir(d)) < std::fabs(dir(least))) { least = d; }
    }
    Vector seed(n);
    seed = 0.0;
    seed(least) = 1.0;

    Vector e1(n);
    const real_t along = Dot(seed, dir);
    for (int d = 0; d < n; d++) { e1(d) = seed(d) - along * dir(d); }
    e1 /= e1.Norml2();
    out.push_back(e1);

    if (n == 3) {
        Vector e2(3);
        e2(0) = dir(1) * e1(2) - dir(2) * e1(1);
        e2(1) = dir(2) * e1(0) - dir(0) * e1(2);
        e2(2) = dir(0) * e1(1) - dir(1) * e1(0);
        e2 /= e2.Norml2();
        out.push_back(e2);
    }
    return out;
}

/// Where @a T takes @a ip, written as its first node plus the shape-weighted
/// offsets of the others. The same point as `Transform`, by the shapes summing
/// to one -- but where every node has the same coordinate the offsets are zero
/// and that coordinate comes back exactly, as it does from a position written
/// as a number. `Transform` sums the shapes times the coordinate instead, and
/// the shapes sum to one only to rounding: a flat top at y = 2000 came back as
/// 1999.9999999999998 at some stations, and a station placed a datum below it
/// was then not the station given by its coordinate.
void TransformFromFirstNode(const IsoparametricTransformation& T,
                            const IntegrationPoint& ip, Vector& x) {
    const DenseMatrix& nodes = T.GetPointMat();
    Vector shape(nodes.Width());
    T.GetFE()->CalcShape(ip, shape);
    x.SetSize(nodes.Height());
    for (int d = 0; d < nodes.Height(); d++) {
        real_t offset = 0.0;
        for (int k = 1; k < nodes.Width(); k++) {
            offset += shape(k) * (nodes(d, k) - nodes(d, 0));
        }
        x(d) = nodes(d, 0) + offset;
    }
}

}  // namespace

SurfaceProjector::SurfaceProjector(const ParMesh& parent,
                                   const Array<int>& attributes,
                                   Ray ray) {
    ray_ = ray;
    space_dim_ = parent.SpaceDimension();
    comm_ = parent.GetComm();

    long long local = 0;
    for (int b = 0; b < parent.GetNBE(); b++) {
        if (attributes.Find(parent.GetBdrAttribute(b)) >= 0) { local++; }
    }
    MPI_Allreduce(&local, &surface_elements_, 1, MPI_LONG_LONG, MPI_SUM, comm_);

    // MFEM_VERIFY rather than a throw: nothing on the way here catches, so an
    // exception left the run to std::terminate with the message swallowed --
    // which is what a coupled source asking for a name reached, since a
    // submesh carries none of the parent's boundary attributes.
    if (surface_elements_ == 0) {
        std::ostringstream oss;
        for (int i = 0; i < attributes.Size(); i++) {
            oss << " " << attributes[i];
        }
        MFEM_ABORT("SurfaceProjector: no boundary element carries" << oss.str()
                   << ", so there is no surface to place anything on");
    }

    // The boundary as a mesh of its own: one dimension down, the same space,
    // and the parent's curvature carried across. Faces become elements, so the
    // search below is an ordinary element search.
    Array<int> attrs(attributes);
    surface_.reset(new ParSubMesh(
        ParSubMesh::CreateFromBoundary(parent, attrs)));
    surface_of_bdr_.assign(parent.GetNBE(), -1);
    const Array<int>& from = surface_->GetParentElementIDMap();
    for (int e = 0; e < from.Size(); e++) { surface_of_bdr_[from[e]] = e; }

    // The horizontal reach of each surface element. Only the horizontal: the
    // vertical is the answer being looked for, so a box that constrained it
    // would reject the very elements the station is under.
    const int horiz = space_dim_ - 1;
    box_min_.assign(surface_->GetNE() * horiz,
                    std::numeric_limits<real_t>::max());
    box_max_.assign(surface_->GetNE() * horiz,
                    -std::numeric_limits<real_t>::max());
    vertical_min_ = std::numeric_limits<real_t>::max();
    vertical_max_ = -std::numeric_limits<real_t>::max();

    // How much the surface wanders along the ray -- its relief. That, not how
    // big it is, is the scale a suspicious move is judged against: a station
    // written against the same boundary can be out by the relief and no more,
    // where one written against something else is out by whatever separates
    // the two. A sphere's relief is metres and a mismatched ellipticity is
    // kilometres, which is the distance worth a word.
    real_t along_lo =  std::numeric_limits<real_t>::max();
    real_t along_hi = -std::numeric_limits<real_t>::max();

    Vector corner(space_dim_);
    for (int e = 0; e < surface_->GetNE(); e++) {
        ElementTransformation* T = surface_->GetElementTransformation(e);
        const IntegrationRule& corners =
            *Geometries.GetVertices(surface_->GetElementBaseGeometry(e));
        for (int c = 0; c < corners.GetNPoints(); c++) {
            T->SetIntPoint(&corners.IntPoint(c));
            T->Transform(corners.IntPoint(c), corner);
            for (int d = 0; d < horiz; d++) {
                real_t& lo = box_min_[e * horiz + d];
                real_t& hi = box_max_[e * horiz + d];
                lo = std::min(lo, corner(d));
                hi = std::max(hi, corner(d));
            }
            vertical_min_ = std::min(vertical_min_, corner(horiz));
            vertical_max_ = std::max(vertical_max_, corner(horiz));
            real_t along = corner(horiz);
            if (ray_ == Ray::Radial) {
                real_t r2 = 0.0;
                for (int d = 0; d < space_dim_; d++) { r2 += corner(d) * corner(d); }
                along = std::sqrt(r2);
            }
            along_lo = std::min(along_lo, along);
            along_hi = std::max(along_hi, along);
        }
    }

    // Over every rank: a rank holding no piece of the surface must not report
    // a relief of zero and make every move look enormous.
    {
        real_t lo = along_lo, hi = along_hi;
        MPI_Allreduce(&along_lo, &lo, 1, MFEM_MPI_REAL_T, MPI_MIN, comm_);
        MPI_Allreduce(&along_hi, &hi, 1, MFEM_MPI_REAL_T, MPI_MAX, comm_);
        relief_ = (hi > lo) ? hi - lo : 0.0;
    }

    // Sixteen cells a side. The index only shortens the candidate list and the
    // solve decides, so a coarse grid costs a few extra solves and a fine one
    // costs memory.
    if (surface_->GetNE() > 0) {
        index_.reset(new BBoxTensorGridMap(*surface_, 16));
    }
}

SurfaceProjector::~SurfaceProjector() = default;

void SurfaceProjector::RayThrough(const Vector& target, Vector& dir,
                                  Vector& base) const {
    dir.SetSize(space_dim_);
    base.SetSize(space_dim_);
    if (ray_ == Ray::LastAxis) {
        // Straight up the last axis, from the station's own place on the
        // others: the horizontals are kept and the height is solved for.
        dir = 0.0;
        dir(space_dim_ - 1) = 1.0;
        base = target;
        base(space_dim_ - 1) = 0.0;
        return;
    }
    // Out from the centre through the station. The base is the origin, so the
    // distance along the ray is the radius.
    real_t norm = 0.0;
    for (int d = 0; d < space_dim_; d++) { norm += target(d) * target(d); }
    norm = std::sqrt(norm);
    MFEM_VERIFY(norm > 0,
                "a radial ray has no direction at the centre of the mesh");
    for (int d = 0; d < space_dim_; d++) { dir(d) = target(d) / norm; }
    base = 0.0;
}

ProjectionResult SurfaceProjector::FootOnElement(int element,
                                                 const Vector& target,
                                                 Vector& foot) const {
    ElementTransformation* T = surface_->GetElementTransformation(element);
    const Geometry::Type geom = surface_->GetElementBaseGeometry(element);
    const int ref_dim = T->GetDimension();

    // The components across the ray number exactly as many as the surface has
    // reference directions, which is what makes this square and is the whole
    // reason the foot is a solve rather than a minimisation.
    Vector dir(space_dim_), base(space_dim_);
    RayThrough(target, dir, base);
    std::vector<Vector> across = TransverseTo(dir);

    IntegrationPoint ip;
    SetToCentre(geom, ip);

    Vector r(ref_dim), x(space_dim_), residual(ref_dim), delta(ref_dim);
    Vector gap(space_dim_);
    ip.Get(r.GetData(), ref_dim);

    // A face the radial ray meets edge-on, or from behind, is not one it
    // crosses. On a globe that is every face more than about 60 degrees from
    // the station, and asking them anyway did two kinds of harm: their
    // Jacobian across the ray is near singular, so they answered Vertical and
    // that outranked the real reason a station failed; and in single precision
    // a solve on such a face could stall inside it and be taken for a foot,
    // placing the station near the centre of the Earth. The box ray keeps
    // asking every face: there a vertical wall is a real answer.
    if (ray_ == Ray::Radial && ref_dim == 2 && space_dim_ == 3) {
        T->SetIntPoint(&ip);
        const DenseMatrix& J0 = T->Jacobian();
        Vector n(3);
        n(0) = J0(1, 0) * J0(2, 1) - J0(2, 0) * J0(1, 1);
        n(1) = J0(2, 0) * J0(0, 1) - J0(0, 0) * J0(2, 1);
        n(2) = J0(0, 0) * J0(1, 1) - J0(1, 0) * J0(0, 1);
        const double nn = n.Norml2();
        if (!(nn > 0.0) || std::fabs(Dot(n, dir)) < kFacingCosine * nn) {
            return ProjectionResult::NotUnder;
        }
    }

    DenseMatrix Jh(ref_dim), Jinv(ref_dim);
    bool converged = false;
    double ref_rounding = 0.0;   // the rounding below, in reference units
    double scale = 0.0;          // how far out the element is
    for (int it = 0; it < 32; it++) {
        SetReference(ip, r);
        // A solve that has wandered more than an element's width off this
        // one is extrapolating it, and what it says out there -- a vertical
        // wall, or no convergence -- is about a surface that is not there.
        // The station is under some other element, or under none.
        if (!Geometry::CheckPoint(geom, ip, kWanderLimit)) {
            return ProjectionResult::NotUnder;
        }
        T->SetIntPoint(&ip);
        T->Transform(ip, x);

        // How far the surface point sits off the ray, in the two directions
        // across it. Zero in both means the ray passes through it.
        for (int d = 0; d < space_dim_; d++) { gap(d) = target(d) - x(d); }
        for (int i = 0; i < ref_dim; i++) { residual(i) = Dot(gap, across[i]); }

        const DenseMatrix& J = T->Jacobian();
        for (int i = 0; i < ref_dim; i++) {
            for (int j = 0; j < ref_dim; j++) {
                real_t v = 0.0;
                for (int d = 0; d < space_dim_; d++) {
                    v += J(d, j) * across[i](d);
                }
                Jh(i, j) = v;
            }
        }

        // Vertical here means the surface has no height over this position,
        // so "below it" is not a place. Said rather than nudged: a nudge would
        // put the station on whichever side rounding chose.
        const double det = Jh.Det();
        if (std::fabs(det) <= kRefTol) { return ProjectionResult::Vertical; }

        // Converged once the surface point is as close to the ray as its own
        // coordinates can say. They are about |x| across, so their last digit
        // is |x| eps: on a globe in single precision that is half a metre,
        // and the residual stalls there while the step it gives, half a metre
        // over an element tens of kilometres wide, stays above kRefTol for
        // ever.
        //
        // The size is the element's, taken at its centre: a point the solve
        // has thrown far outside it is extrapolated there and can be any size
        // at all, and a tolerance measured off it would accept anything.
        if (it == 0) { scale = x.Normlinf(); }
        const double rounding = kResidualUlps * Epsilon() * scale;
        CalcInverse(Jh, Jinv);
        ref_rounding = std::min(rounding * Jinv.MaxMaxNorm() * ref_dim,
                                kMaxEdgeSlack);
        if (residual.Normlinf() <= rounding) { converged = true; break; }

        Jinv.Mult(residual, delta);
        r += delta;

        // A step that overflowed is a solve that diverged, not one that
        // converged. Normlinf is a reduction with fmax, which drops a NaN, so
        // a NaN step measures as zero and would pass the test below; and a
        // NaN reference point passes CheckPoint too, whose comparisons are all
        // false. Together they placed a station at an infinite height on a
        // single-precision build, where a face far from the station can blow
        // up inside 32 steps.
        bool finite = true;
        for (int i = 0; i < ref_dim; i++) {
            if (!std::isfinite(delta(i)) || !std::isfinite(r(i))) { finite = false; }
        }
        if (!finite) { return ProjectionResult::NotConverged; }

        if (delta.Normlinf() < kRefTol) { converged = true; break; }
    }

    // A solve that ran out of steps has not found the ray; it has only stopped
    // moving. Its last reference point can still sit inside the element -- on
    // a sphere, where every face is curved and most of them face away from the
    // station, that happened for the faces near a panel seam -- and reporting
    // it as a foot puts the station wherever the iteration gave up. Measured
    // on a whole Earth: four stations of seventeen placed on the free surface
    // some 87 degrees away, which is a radius of 360 km rather than 6371.
    //
    // The caller stops at the first element that reports a foot, so a false
    // one is not merely wrong -- it prevents the right element from being
    // tried at all.
    if (!converged) { return ProjectionResult::NotConverged; }

    // The foot is only known to the rounding the solve stopped at, so that is
    // how far outside its element it may land and still be on it. A station
    // over an edge otherwise lands just outside both elements that share it,
    // by a few millionths of their width in single precision, and is under
    // neither: on the 0.375-degree test grid that was one station in a
    // hundred, every one of them on a seam.
    SetReference(ip, r);
    if (!Geometry::CheckPoint(geom, ip, kOnElementTol + ref_rounding)) {
        return ProjectionResult::NotUnder;
    }
    IsoparametricTransformation at;
    surface_->GetElementTransformation(element, &at);
    TransformFromFirstNode(at, ip, foot);

    // And the foot has to be on the ray rather than on the line through it:
    // out from the centre, not back through the far side of the globe.
    if (ray_ == Ray::Radial && Dot(foot, dir) <= 0.0) {
        return ProjectionResult::NotUnder;
    }
    return ProjectionResult::Placed;
}

int SurfaceProjector::LocalCrossing(const Vector& position,
                                    double& height) const {
    const int vert = space_dim_ - 1;

    Vector dir(space_dim_), base(space_dim_);
    RayThrough(position, dir, base);

    Vector foot(space_dim_);
    int status = 2;                 // 0 placed, 1 vertical, 2 not under
    real_t surface_height = 0.0;

    const auto try_element = [&](int e) {
        const ProjectionResult r = FootOnElement(e, position, foot);
        if (r == ProjectionResult::Placed) {
            // A foot is a point on the surface; one that is not finite is a
            // solve that went wrong in a way the checks above did not see.
            if (!std::isfinite(Dot(foot, dir))) { return false; }
            status = 0;
            surface_height = Dot(foot, dir);
            return true;
        }
        if (r == ProjectionResult::Vertical && status == 2) { status = 1; }
        if (r == ProjectionResult::NotConverged && status == 2) { status = 3; }
        return false;
    };

    const int horiz = space_dim_ - 1;

    // The index is asked at heights the surface reaches, because it tests the
    // box in every direction and the height is what is being solved for: asked
    // at the station's own height it would miss a surface that has risen away
    // from it, which is the case this exists for.
    std::vector<int> candidates;
    if (ray_ == Ray::LastAxis && index_ && surface_->GetNE() > 0) {
        Vector query(position);
        const real_t heights[3] = {
            vertical_min_, static_cast<real_t>(0.5 * (vertical_min_ +
                                                      vertical_max_)),
            vertical_max_};
        for (real_t h : heights) {
            query(vert) = h;
            Array<int> hit = index_->MapPointToElements(query);
            for (int i = 0; i < hit.Size(); i++) { candidates.push_back(hit[i]); }
        }
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()),
                         candidates.end());
    }

    // Curved elements reach outside the box their corners describe, so the box
    // is padded rather than trusted.
    const auto under = [&](int e) {
        // The box is an axis-aligned horizontal extent, which says nothing
        // about a ray that is a different direction at every station. A
        // radial query scans instead: the surfaces this is asked of have a
        // few thousand faces, and the Newton solve is what decides anyway.
        if (ray_ != Ray::LastAxis) { return true; }
        for (int d = 0; d < horiz; d++) {
            const real_t lo = box_min_[e * horiz + d];
            const real_t hi = box_max_[e * horiz + d];
            const real_t pad = 0.25 * (hi - lo);
            if (position(d) < lo - pad || position(d) > hi + pad) {
                return false;
            }
        }
        return true;
    };

    bool done = false;
    for (int e : candidates) {
        if (under(e) && try_element(e)) { done = true; break; }
    }
    // The index narrows; it does not decide. A surface folded out of its own
    // cells would otherwise be reported absent, and absent is a refusal the
    // caller acts on.
    if (!done) {
        for (int e = 0; e < surface_->GetNE(); e++) {
            if (under(e) && try_element(e)) { break; }
        }
    }

    height = (status == 0) ? static_cast<double>(surface_height)
                           : -std::numeric_limits<double>::max();
    return status;
}

ProjectionResult SurfaceProjector::Project(Vector& position, real_t depth,
                                           real_t* moved) const {
    std::vector<Vector*> one = {&position};
    std::vector<real_t> moved_one;
    const std::vector<ProjectionResult> r =
        ProjectAll(one, {depth}, moved ? &moved_one : nullptr);
    if (moved) { *moved = moved_one[0]; }
    return r[0];
}

ProjectionResult SurfaceProjector::ProjectOntoFaces(
    Vector& position, real_t depth, const Array<int>& faces) const {
    Vector dir(space_dim_), base(space_dim_), foot(space_dim_);
    RayThrough(position, dir, base);
    for (int f : faces) {
        const int e = surface_of_bdr_[f];
        if (e < 0 || FootOnElement(e, position, foot) != ProjectionResult::Placed ||
            !std::isfinite(Dot(foot, dir))) {
            continue;
        }
        const real_t placed = Dot(foot, dir) - depth;
        for (int d = 0; d < space_dim_; d++) {
            position(d) = base(d) + placed * dir(d);
        }
        return ProjectionResult::Placed;
    }
    return ProjectionResult::NotUnder;
}

std::vector<ProjectionResult> SurfaceProjector::ProjectAll(
    const std::vector<Vector*>& positions, const std::vector<real_t>& depths,
    std::vector<real_t>* moved) const {
    const int n = static_cast<int>(positions.size());
    MFEM_VERIFY(static_cast<int>(depths.size()) == n,
                "SurfaceProjector::ProjectAll: " << n << " positions and "
                << depths.size() << " depths");

    // One rank holds the piece of the surface a station is over, and the rest
    // hold none of it. Every rank has to come away with the same answer, or
    // the ones that failed would drop a station the others kept. One
    // reduction for all the stations: the negated status, so MAX is the
    // lowest status, and the height, MAX over the ranks that placed it.
    std::vector<double> best(2 * static_cast<size_t>(n));
    for (int i = 0; i < n; i++) {
        double height = 0.0;
        best[i] = -static_cast<double>(LocalCrossing(*positions[i], height));
        best[n + i] = height;
    }
    MPI_Allreduce(MPI_IN_PLACE, best.data(), 2 * n, MPI_DOUBLE, MPI_MAX, comm_);

    std::vector<ProjectionResult> result(n);
    if (moved) { moved->assign(n, 0.0); }
    for (int i = 0; i < n; i++) {
        const int best_status = static_cast<int>(-best[i]);
        if (best_status != 0) {
            // MIN over ranks, so 0 (placed) wins, then 1 (vertical), then 2
            // (not under), and 3 -- a solve that gave up -- only when it is
            // all anyone has. An element the station is genuinely not under
            // says 2, and that is the more useful answer of the two.
            result[i] = best_status == 1 ? ProjectionResult::Vertical
                      : best_status == 3 ? ProjectionResult::NotConverged
                                         : ProjectionResult::NotUnder;
            continue;
        }

        // The point on the ray at `depth` back from where the surface crossed it.
        Vector& position = *positions[i];
        Vector dir(space_dim_), base(space_dim_);
        RayThrough(position, dir, base);
        const real_t placed = static_cast<real_t>(best[n + i]) - depths[i];
        Vector before(position);
        for (int d = 0; d < space_dim_; d++) {
            position(d) = base(d) + placed * dir(d);
        }
        if (moved) {
            real_t d2 = 0.0;
            for (int d = 0; d < space_dim_; d++) {
                const real_t g = position(d) - before(d);
                d2 += g * g;
            }
            (*moved)[i] = std::sqrt(d2);
        }
        result[i] = ProjectionResult::Placed;
    }
    return result;
}

}  // namespace SEM
