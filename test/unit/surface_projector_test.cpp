// SPDX-License-Identifier: GPL-3.0-or-later
// surface_projector_test — dropping a vertical line onto a boundary.
//
// A flat top proves nothing: every way of answering "where is the surface"
// agrees when the surface is level, including the wrong one. So the mesh here
// has a top that rises and falls, and the assertions are made where the answer
// is known exactly — at the nodes of the deformed surface, where the mesh's
// shape and the function it was deformed by coincide.
//
// The discriminating case is the slope. MFEM's inverse element transformation
// solves for the *nearest* point of a surface: the foot of the perpendicular,
// which from a query well below an incline lies a long way along it. Only the
// height is ever taken from that foot, so the error does not show as a station
// that moved sideways -- it shows as a station at the right place and the wrong
// depth. Asking on the steepest part of a sine and comparing against the sine's
// own value at that x is what separates the two.

#include "util/SurfaceProjector.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <algorithm>
#include <limits>
#include <memory>

#include "Require.hpp"
using namespace SEM;
using namespace mfem;

namespace {

constexpr double kLx = 1000.0;
constexpr double kLz = 500.0;
constexpr int kNx = 16;
constexpr int kNz = 8;
constexpr double kAmplitude = 60.0;   ///< a slope steep enough to tell apart
constexpr int kGeomOrder = 2;

/// How near the surface a placement lands, in metres, in the arithmetic this
/// is built with. The search works in the element's reference coordinates and
/// stops when its step stops mattering, so the physical error it leaves is
/// that step times the size of the box: exact to the nanometre these checks
/// were written to in double, and to about a tenth of a millimetre in single.
const double kPlaceTol = std::max(
    1.0e-9, kLx * static_cast<double>(std::numeric_limits<real_t>::epsilon()));

/// The shape the top is deformed to. One period across the box, so the middle
/// is the steepest place and the ends are level.
double TopAt(double x) {
    return kLz + kAmplitude * std::sin(2.0 * M_PI * x / kLx);
}

/**
 * @brief A box whose top follows TopAt and whose bottom stays put.
 *
 * The displacement is scaled by z/Lz, so every node moves by its own share and
 * no element is turned inside out. Nodes on the top land exactly on the
 * function, which is what makes an exact assertion possible: between them the
 * mesh is a degree-two interpolant of a sine and is not the sine.
 */
Mesh MakeUndulatingBox() {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNz, Element::QUADRILATERAL, false,
                                      kLx, kLz);
    mesh.SetCurvature(kGeomOrder, false, 2, Ordering::byNODES);

    GridFunction* nodes = mesh.GetNodes();
    const int n = nodes->FESpace()->GetNDofs();
    for (int i = 0; i < n; i++) {
        const double x = (*nodes)(i);
        const double z = (*nodes)(n + i);
        (*nodes)(n + i) = z + (TopAt(x) - kLz) * (z / kLz);
    }
    return mesh;
}

/// The x of every node on the top, so the tests can ask where the answer is
/// exact. MFEM numbers the top of a Cartesian quad mesh attribute 3.
std::vector<double> TopNodeX(Mesh& mesh) {
    std::vector<double> xs;
    GridFunction* nodes = mesh.GetNodes();
    const int n = nodes->FESpace()->GetNDofs();
    Array<int> dofs;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) != 3) { continue; }
        nodes->FESpace()->GetBdrElementDofs(b, dofs);
        for (int k = 0; k < dofs.Size(); k++) {
            const int d = dofs[k] < 0 ? -1 - dofs[k] : dofs[k];
            xs.push_back((*nodes)(d % n));
        }
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    return xs;
}

std::unique_ptr<ParMesh> Parallel(Mesh& serial) {
    return std::unique_ptr<ParMesh>(new ParMesh(MPI_COMM_WORLD, serial));
}

Array<int> Top() {
    Array<int> a(1);
    a[0] = 3;
    return a;
}

/**
 * At a node of the deformed top, the mesh *is* the function, so the surface
 * height is known to round-off. Checked all along the box, which means both
 * the level ends and the steep middle.
 */
void TestItLandsOnTheSurface() {
    Mesh serial = MakeUndulatingBox();
    const std::vector<double> xs = TopNodeX(serial);
    REQUIRE(xs.size() > 8);

    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    double worst = 0.0;
    for (double x : xs) {
        Vector p(2);
        p(0) = x;
        p(1) = 0.0;                      // deliberately far from the surface
        const ProjectionResult r = projector.Project(p, 0.0);
        REQUIRE(r == ProjectionResult::Placed);
        REQUIRE(p(0) == x);              // the horizontal is not to move
        worst = std::max(worst, std::fabs(p(1) - TopAt(x)));
    }
    if (Mpi::Root()) {
        std::printf("on the surface: worst %.3e m over %zu nodes, amplitude "
                    "%.0f m\n", worst, xs.size(), kAmplitude);
    }
    REQUIRE(worst < kPlaceTol);
}

/**
 * The steepest place, against the nearest point.
 *
 * At the middle of the box the top has slope 2 pi A / Lx = 0.377. A solver that
 * minimised the whole distance comes back with the foot of the perpendicular,
 * and from a query 500 m below an incline that steep the foot lies
 * d * slope / (1 + slope^2) = 165 m along the surface.
 *
 * The station would not move sideways -- only the height is taken -- so what
 * that costs is a height read 165 m away from where it was asked for. On this
 * sine that is fifty metres of depth, silently.
 */
void TestItIsTheVerticalFootAndNotTheNearest() {
    Mesh serial = MakeUndulatingBox();
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    // Half way along, where the sine crosses zero and its slope is largest.
    // A quarter of the way along is the crest, where the slope is nil and the
    // nearest point and the vertical foot coincide -- the test was written
    // there first and proved nothing.
    const double x = kLx * 0.5;
    Vector p(2);
    p(0) = x;
    p(1) = 0.0;
    REQUIRE(projector.Project(p, 0.0) == ProjectionResult::Placed);

    const double slope = 2.0 * M_PI * kAmplitude / kLx *
                         std::cos(2.0 * M_PI * x / kLx);
    const double drop = TopAt(x) - p(1);
    if (Mpi::Root()) {
        std::printf("at x=%.1f the top slopes %.3f; vertical foot is %.6f, "
                    "off by %.3e\n", x, slope, p(1), drop);
    }
    // The slope has to be steep here or the test proves nothing: at the crest
    // every way of answering agrees.
    REQUIRE(std::fabs(slope) > 0.3);
    REQUIRE(std::fabs(drop) < kPlaceTol);

    // What a nearest-point solver would have cost. Its foot is the foot of the
    // perpendicular, which from 500 m below an incline of this slope lands far
    // along the surface -- and the station does not move sideways, because only
    // the height is taken from it. It takes the *wrong* height: the surface's
    // height over there rather than over here.
    const double foot_x = x - kLz * slope / (1.0 + slope * slope);
    const double wrong_height = TopAt(foot_x);
    if (Mpi::Root()) {
        std::printf("  (for contrast: a nearest-point solver would read the "
                    "height at x=%.1f, %.1f m, and place the station %.1f m "
                    "too deep)\n",
                    foot_x, wrong_height, TopAt(x) - wrong_height);
    }
    REQUIRE(std::fabs(TopAt(x) - wrong_height) > 10.0);
}

/// Depth is measured from the surface, downward, whatever the surface is doing.
void TestDepthIsMeasuredFromTheSurface() {
    Mesh serial = MakeUndulatingBox();
    const std::vector<double> xs = TopNodeX(serial);
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    for (double depth : {0.0, 25.0, -10.0}) {
        for (double x : xs) {
            Vector p(2);
            p(0) = x;
            p(1) = 123.0;
            real_t moved = 0.0;
            REQUIRE(projector.Project(p, depth, &moved) ==
                    ProjectionResult::Placed);
            REQUIRE_NEAR(p(1), TopAt(x) - depth, kPlaceTol);
            REQUIRE_NEAR(moved, std::fabs(TopAt(x) - depth - 123.0), kPlaceTol);
        }
    }
}

/// Beyond the ends of the box there is no surface overhead, and saying so is
/// the point: the caller has to be able to refuse the station.
void TestOffTheEndIsRefused() {
    Mesh serial = MakeUndulatingBox();
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    for (double x : {-1.0, kLx + 1.0}) {
        Vector p(2);
        p(0) = x;
        p(1) = 0.0;
        const ProjectionResult r = projector.Project(p, 0.0);
        if (Mpi::Root()) {
            std::printf("x=%.1f: %s\n", x,
                        r == ProjectionResult::NotUnder ? "not under" : "placed");
        }
        REQUIRE(r == ProjectionResult::NotUnder);
    }
}

/// A side of the box stands on end, so there is no height over anything.
void TestAVerticalBoundaryHasNoHeight() {
    Mesh serial = MakeUndulatingBox();
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    Array<int> right(1);
    right[0] = 2;                        // x = Lx
    SurfaceProjector projector(*mesh, right);

    Vector p(2);
    p(0) = kLx;
    p(1) = 100.0;
    const ProjectionResult r = projector.Project(p, 0.0);
    if (Mpi::Root()) {
        std::printf("vertical face: %s\n",
                    r == ProjectionResult::Vertical ? "reported vertical"
                                                    : "not reported");
    }
    REQUIRE(r != ProjectionResult::Placed);
}

/// Every rank comes away with the same answer, including the ranks holding no
/// part of the surface at all.
void TestEveryRankAgrees() {
    Mesh serial = MakeUndulatingBox();
    const std::vector<double> xs = TopNodeX(serial);
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    for (double x : xs) {
        Vector p(2);
        p(0) = x;
        p(1) = 0.0;
        REQUIRE(projector.Project(p, 0.0) == ProjectionResult::Placed);

        double mine = p(1), lowest = 0.0, highest = 0.0;
        MPI_Allreduce(&mine, &lowest, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(&mine, &highest, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        REQUIRE(lowest == highest);
    }
    if (Mpi::Root()) {
        std::printf("%d rank(s) agree on every node\n", Mpi::WorldSize());
    }
}

/**
 * A submesh cannot be the parent, and this is why the interface is marked.
 *
 * Cutting a boundary submesh out of a submesh -- which is what asking for a
 * surface on the fluid or solid side of a coupled run would do -- returns a
 * mesh of the right size with the wrong shape. Here the top of the right-hand
 * half is eight faces spanning 60 m of relief around z = 500, and the boundary
 * submesh of it reports a bounding box reaching z = 0.
 *
 * So the projector is never given a submesh. The interface is marked as a
 * boundary element on the parent instead, which is where every other boundary
 * already lives, and both sides of the cut inherit the same attribute.
 */
void TestASubmeshIsNotUsableAsTheParent() {
    // One rank. What is being pinned is how a submesh of a submesh is built,
    // which is not a question about distribution, and cutting a second submesh
    // out of a distributed one puts the ranks through collective calls this
    // test has no business orchestrating.
    if (Mpi::WorldSize() > 1) { return; }

    Mesh serial = MakeUndulatingBox();
    Vector c(2);
    for (int e = 0; e < serial.GetNE(); e++) {
        serial.GetElementTransformation(e)->Transform(
            Geometries.GetCenter(serial.GetElementBaseGeometry(e)), c);
        serial.SetAttribute(e, c(0) > 0.5 * kLx ? 2 : 1);
    }
    serial.SetAttributes();

    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    Array<int> right(1);
    right[0] = 2;
    ParSubMesh sub = ParSubMesh::CreateFromDomain(*mesh, right);

    // The top of the submesh, by its own faces: relief around z = 500.
    double lo = 1e30, hi = -1e30;
    for (int b = 0; b < sub.GetNBE(); b++) {
        if (sub.GetBdrAttribute(b) != 3) { continue; }
        ElementTransformation* T = sub.GetBdrElementTransformation(b);
        T->Transform(Geometries.GetCenter(T->GetGeometryType()), c);
        lo = std::min(lo, static_cast<double>(c(1)));
        hi = std::max(hi, static_cast<double>(c(1)));
    }
    // Reduced before anything is asserted. A rank may hold no part of this
    // half, and a REQUIRE that exits on one rank leaves the others waiting in
    // the next collective call for ever -- which is a hung test, not a failed
    // one, and reads as the suite being slow.
    double all_lo = 0.0, all_hi = 0.0;
    MPI_Allreduce(&lo, &all_lo, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&hi, &all_hi, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    Array<int> t(1);
    t[0] = 3;
    ParSubMesh face = ParSubMesh::CreateFromBoundary(sub, t);
    double face_lo = 1.0e30;
    if (face.GetNE() > 0) {
        Vector flo, fhi;
        face.GetBoundingBox(flo, fhi);
        face_lo = flo(1);
    }
    double all_face_lo = 0.0;
    MPI_Allreduce(&face_lo, &all_face_lo, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);

    if (Mpi::Root()) {
        std::printf("submesh top sits at %.1f..%.1f; its boundary submesh "
                    "reaches down to %.1f\n", all_lo, all_hi, all_face_lo);
    }
    REQUIRE(all_lo > 0.5 * kLz);
    // The shape is not carried: the box reaches far below the faces it was
    // cut from. Pinned so that a later MFEM which fixes it is noticed.
    REQUIRE(all_face_lo < 0.5 * all_lo);
}

}  // namespace


/**
 * A radial ray, checked against a surface whose crossing can be written down.
 *
 * On a globe "vertical" is radial, and radial is a different direction at every
 * station -- so it cannot be an axis, and a projector that assumes one is right
 * only above the poles. The two rays are the same solve: match the components
 * across the line and solve for the one along it. Only which components those
 * are changes.
 *
 * The surface here is deliberately flat rather than spherical, because a plane
 * gives an exact answer to compare against. A ray leaving the origin in
 * direction d crosses the plane z = h at distance h / d_z, so the station must
 * land at radius h/d_z - depth, still pointing the way it started.
 */
void TestARadialRayFindsTheSurface() {
    // Flat top: no undulation, so the crossing is arithmetic.
    Mesh serial = Mesh::MakeCartesian2D(kNx, kNz, Element::QUADRILATERAL, false,
                                        kLx, kLz);
    serial.SetCurvature(kGeomOrder, false, 2, Ordering::byNODES);
    std::unique_ptr<ParMesh> mesh = Parallel(serial);

    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top, Ray::Radial);
    REQUIRE(projector.RayKind() == Ray::Radial);

    // Directions that leave the origin and reach the top within the box.
    for (double x_over_z : {0.2, 0.6, 1.0, 1.4}) {
        for (double depth : {0.0, 40.0, -15.0}) {
            const double norm = std::sqrt(x_over_z * x_over_z + 1.0);
            const double dx = x_over_z / norm, dz = 1.0 / norm;

            // Any point along the ray names the same ray.
            Vector p(2);
            p(0) = 111.0 * dx;
            p(1) = 111.0 * dz;

            real_t moved = 0.0;
            const ProjectionResult r = projector.Project(p, depth, &moved);
            REQUIRE(r == ProjectionResult::Placed);

            // The plane is z = kLz; the ray reaches it at radius kLz / dz.
            const double want_radius = kLz / dz - depth;
            const double got_radius = std::sqrt(p(0) * p(0) + p(1) * p(1));
            REQUIRE_NEAR(got_radius, want_radius, std::max(1.0e-7, kPlaceTol));

            // And it did not swing off its own ray.
            REQUIRE_NEAR(p(0) / got_radius, dx, kPlaceTol);
            REQUIRE_NEAR(p(1) / got_radius, dz, kPlaceTol);
            REQUIRE_NEAR(moved, std::fabs(want_radius - 111.0),
                         std::max(1.0e-7, kPlaceTol));
        }
    }
    if (Mpi::Root()) {
        std::printf("radial ray: lands at kLz/d_z - depth, on its own ray\n");
    }
}

/// And the two rays disagree, which is the point of having both.
///
/// Straight up from a station and out from the centre through it are the same
/// line only directly above the origin. Anywhere else they cross the same flat
/// top at different places, and a projector that quietly used one for the other
/// would be wrong by that difference.
void TestTheTwoRaysAreNotTheSameLine() {
    Mesh serial = Mesh::MakeCartesian2D(kNx, kNz, Element::QUADRILATERAL, false,
                                        kLx, kLz);
    serial.SetCurvature(kGeomOrder, false, 2, Ordering::byNODES);
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();

    SurfaceProjector up(*mesh, top, Ray::LastAxis);
    SurfaceProjector out(*mesh, top, Ray::Radial);

    // x/z below kLx/kLz, or the ray leaves through the side of the box before
    // it ever reaches the top -- which the projector rightly calls NotUnder.
    Vector a(2), b(2);
    a(0) = 150.0; a(1) = 100.0;
    b = a;
    REQUIRE(up.Project(a, 0.0) == ProjectionResult::Placed);
    REQUIRE(out.Project(b, 0.0) == ProjectionResult::Placed);

    // Up the axis keeps the horizontal; out from the centre does not.
    REQUIRE_NEAR(a(0), 150.0, kPlaceTol);
    REQUIRE_NEAR(a(1), kLz, kPlaceTol);
    const double gap = std::sqrt((a(0) - b(0)) * (a(0) - b(0)) +
                                 (a(1) - b(1)) * (a(1) - b(1)));
    if (Mpi::Root()) {
        std::printf("the two rays land %.1f m apart at x=150, z=100\n", gap);
    }
    REQUIRE(gap > 1.0);
}

/**
 * @brief The search converges on a curved face, and not by landing on zero.
 *
 * The Newton step is taken in real_t. In a single-precision build a step
 * cannot get below about 1.2e-7, so a convergence test written at 1e-12 is one
 * no iteration can ever pass -- unless the step happens to come out exactly
 * zero, which on a flat face it does, since the map is linear and one step is
 * the answer.
 *
 * Between the nodes of this box the face is a degree-two interpolant of a
 * sine, so the step does not land on zero and the iteration has to be allowed
 * to stop somewhere. Without the floor under kRefTol it never does: every face
 * would report NotConverged.
 *
 * Off-node on purpose: TopNodeX gives the places where the answer is exact,
 * and this asks about the places in between.
 */
void TestACurvedFaceConvergesRatherThanRunningOut() {
    Mesh serial = MakeUndulatingBox();
    std::vector<double> xs = TopNodeX(serial);
    REQUIRE(xs.size() > 8);
    std::sort(xs.begin(), xs.end());
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    Array<int> top;
    top.Append(3);
    SurfaceProjector projector(*mesh, top);

    int placed = 0;
    for (size_t i = 0; i + 1 < xs.size(); i++) {
        const double x = 0.5 * (xs[i] + xs[i + 1]);   // between two nodes
        Vector p(2);
        p(0) = x;
        p(1) = 0.0;
        const ProjectionResult r = projector.Project(p, 0.0);
        REQUIRE(r != ProjectionResult::NotConverged);
        if (r == ProjectionResult::Placed) {
            placed++;
            // On the top, not merely not-refused. Against the band the top
            // occupies rather than against TopAt: between the nodes the mesh
            // is a degree-two interpolant of the sine and is not the sine, so
            // the difference there is the interpolation and not the search.
            REQUIRE(p(1) > kLz - kAmplitude - 1.0);
            REQUIRE(p(1) < kLz + kAmplitude + 1.0);
        }
    }
    if (Mpi::Root()) {
        std::printf("%d of %d off-node points placed on the curved top\n",
                    placed, static_cast<int>(xs.size()) - 1);
    }
    REQUIRE(placed > 4);
}

/**
 * ProjectAll is Project for each point with one collective for all of them,
 * so it has to give each point exactly what Project gives it: placed points
 * at the same position bit for bit and moved by the same amount, refusals
 * (off the end, here) the same refusal. Mixed in one call, at varied depths.
 */
void TestProjectAllIsProjectForEach() {
    Mesh serial = MakeUndulatingBox();
    std::unique_ptr<ParMesh> mesh = Parallel(serial);
    const Array<int> top = Top();
    SurfaceProjector projector(*mesh, top);

    std::vector<Vector> one, all;
    std::vector<real_t> depth;
    for (int i = -2; i <= 40; i++) {
        Vector p(2);
        p(0) = kLx * i / 38.0 + 0.37;
        p(1) = 0.1 * i;
        one.push_back(p);
        all.push_back(p);
        depth.push_back(static_cast<real_t>(3.0 * (i % 5)));
    }
    std::vector<Vector*> ptrs;
    for (Vector& p : all) { ptrs.push_back(&p); }
    std::vector<real_t> moved_all;
    const std::vector<ProjectionResult> r = projector.ProjectAll(ptrs, depth, &moved_all);
    REQUIRE(r.size() == one.size() && moved_all.size() == one.size());

    int placed = 0, refused = 0;
    for (size_t i = 0; i < one.size(); i++) {
        real_t moved = -1.0;
        const ProjectionResult ri = projector.Project(one[i], depth[i], &moved);
        REQUIRE(ri == r[i]);
        REQUIRE(one[i](0) == all[i](0) && one[i](1) == all[i](1));
        if (ri == ProjectionResult::Placed) { REQUIRE(moved == moved_all[i]); placed++; }
        else { refused++; }
    }
    REQUIRE(placed > 30);
    REQUIRE(refused > 0);
}

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestItLandsOnTheSurface();
    TestACurvedFaceConvergesRatherThanRunningOut();
    TestItIsTheVerticalFootAndNotTheNearest();
    TestDepthIsMeasuredFromTheSurface();
    TestOffTheEndIsRefused();
    TestAVerticalBoundaryHasNoHeight();
    TestEveryRankAgrees();
    TestASubmeshIsNotUsableAsTheParent();
    TestARadialRayFindsTheSurface();
    TestTheTwoRaysAreNotTheSameLine();
    TestProjectAllIsProjectForEach();
    return 0;
}
