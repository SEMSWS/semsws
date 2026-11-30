// SPDX-License-Identifier: GPL-3.0-or-later
// point_finder_faces_test — a point that lies *on* an element boundary.
//
// Two tests inside PointFinder answer the same question in different
// currencies: the Newton loop stops when the residual is small enough in
// metres, and the result is kept only if the reference coordinate it reached
// is inside the reference element. With separate constants, in single
// precision a point lying exactly on a face can solve to 1.0001 and be refused
// by every element touching that face. A receiver line laid along an element
// face is the ordinary case rather than a corner one.
//
// So the assertions here are made where the answer is known exactly -- at the
// nodes of the mesh's own geometry, which lie on the element's boundary by
// construction -- giving the solve so little room that it has to accept a
// coarse residual.

#include "util/PointFinder.hpp"

#include <mfem.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mfem;

namespace {

constexpr double kL = 100.0;          ///< box side, metres
constexpr int kN = 4;                 ///< elements per side
constexpr double kAmplitude = 12.0;   ///< the top is not flat
constexpr int kGeomOrder = 2;
constexpr int kFieldOrder = 4;        ///< the order the solver runs at

/// The shape of the top. One period across the box, so the middle is the
/// steepest place and the ends are level.
double TopAt(double x, double y) {
    return kL + kAmplitude * std::sin(2.0 * M_PI * x / kL)
                           * std::cos(2.0 * M_PI * y / kL);
}

/// A field a curved element can carry exactly: linear in the physical
/// coordinates is degree two in the reference ones under a degree-two
/// geometry, and the space is degree four. Any mismatch at a query point is
/// the location, not the interpolation.
double Exact(double x, double y, double z) {
    return 1.0 + 2.0e-2 * x - 3.0e-2 * y + 4.0e-2 * z;
}

/**
 * @brief A box whose top follows TopAt and whose bottom stays put.
 *
 * The displacement is scaled by z/kL so every node moves by its own share and
 * no element is turned inside out. Nodes on the top land exactly on the
 * function, and every nodal point lies exactly on the geometry -- which is
 * what lets the queries below be placed on element boundaries to the last bit.
 */
Mesh MakeUndulatingBox() {
    Mesh mesh = Mesh::MakeCartesian3D(kN, kN, kN, Element::HEXAHEDRON,
                                      kL, kL, kL, false);
    mesh.SetCurvature(kGeomOrder, false, 3, Ordering::byNODES);

    GridFunction* nodes = mesh.GetNodes();
    const int n = nodes->FESpace()->GetNDofs();
    for (int i = 0; i < n; i++) {
        const double x = (*nodes)(i);
        const double y = (*nodes)(n + i);
        const double z = (*nodes)(2 * n + i);
        (*nodes)(2 * n + i) = z + (TopAt(x, y) - kL) * (z / kL);
    }
    return mesh;
}

/// Where a nodal point sits relative to its element: on the boundary of the
/// reference element, or strictly inside it.
enum class Where { Boundary, Interior };

/**
 * @brief Physical coordinates of the mesh's own geometry nodes.
 *
 * A node of the nodal space has a known reference position, so whether it
 * lands on a face, an edge or a corner of the element is known before any
 * search is run -- and its physical position is the mesh's geometry evaluated
 * there, which is the node's own value. Queries built this way sit on element
 * boundaries exactly, in whatever precision the build uses.
 */
std::vector<Vector> NodePoints(ParMesh& mesh, Where where) {
    std::vector<Vector> pts;
    const GridFunction* nodes = mesh.GetNodes();
    const FiniteElementSpace* fes = nodes->FESpace();
    Array<int> dofs;

    for (int e = 0; e < mesh.GetNE(); e++) {
        const FiniteElement* fe = fes->GetFE(e);
        const IntegrationRule& ref = fe->GetNodes();
        fes->GetElementDofs(e, dofs);

        for (int k = 0; k < dofs.Size(); k++) {
            const IntegrationPoint& ip = ref.IntPoint(k);
            const double r[3] = {ip.x, ip.y, ip.z};
            bool on_bnd = false;
            for (int d = 0; d < 3; d++) {
                if (r[d] == 0.0 || r[d] == 1.0) { on_bnd = true; }
            }
            if (on_bnd != (where == Where::Boundary)) { continue; }

            int dof = dofs[k] < 0 ? -1 - dofs[k] : dofs[k];
            Vector p(3);
            for (int d = 0; d < 3; d++) { p(d) = (*nodes)(fes->DofToVDof(dof, d)); }
            pts.push_back(p);
        }
    }
    return pts;
}

Vector Flatten(const std::vector<Vector>& pts) {
    Vector flat(static_cast<int>(pts.size()) * 3);
    for (std::size_t i = 0; i < pts.size(); i++) {
        for (int d = 0; d < 3; d++) { flat(static_cast<int>(i) * 3 + d) = pts[i](d); }
    }
    return flat;
}

int CountNotFound(const Array<unsigned int>& code, int npts) {
    int missing = 0;
    for (int i = 0; i < npts; i++) {
        if (code[i] == 2) { missing++; }
    }
    return missing;
}

/**
 * Every point on an element boundary is found, the reference coordinate handed
 * back is inside the reference element, and the field read there is the field.
 *
 * The last two go together: a reference coordinate left outside is not a
 * bookkeeping detail, it is the caller evaluating the element's polynomial
 * past its own face.
 */
void TestBoundaryPointsAreFoundAndRead() {
    Mesh serial = MakeUndulatingBox();
    ParMesh mesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kFieldOrder, 3);
    ParFiniteElementSpace fes(&mesh, &fec);
    ParGridFunction u(&fes);
    FunctionCoefficient exact([](const Vector& p) {
        return static_cast<real_t>(Exact(p(0), p(1), p(2)));
    });
    u.ProjectCoefficient(exact);

    const std::vector<Vector> pts = NodePoints(mesh, Where::Boundary);
    REQUIRE(pts.size() > 100);
    const Vector flat = Flatten(pts);
    const int npts = static_cast<int>(pts.size());

    PointFinder finder(MPI_COMM_WORLD);
    finder.Setup(mesh);
    finder.FindPoints(flat);

    const Array<unsigned int>& code = finder.GetCode();
    const Array<unsigned int>& elem = finder.GetElem();
    const Array<unsigned int>& proc = finder.GetProc();
    const Vector& ref = finder.GetReferencePosition();

    REQUIRE(CountNotFound(code, npts) == 0);

    const int rank = Mpi::WorldRank();
    double worst_out = 0.0, worst_val = 0.0;
    for (int i = 0; i < npts; i++) {
        for (int d = 0; d < 3; d++) {
            const double r = ref(i * 3 + d);
            worst_out = std::max(worst_out, std::max(-r, r - 1.0));
        }
        if (static_cast<int>(proc[i]) != rank) { continue; }

        IntegrationPoint ip;
        real_t rp[3] = {ref(i * 3), ref(i * 3 + 1), ref(i * 3 + 2)};
        ip.Set(rp, 3);
        const double got = u.GetValue(static_cast<int>(elem[i]), ip);
        worst_val = std::max(worst_val,
                             std::fabs(got - Exact(pts[i](0), pts[i](1), pts[i](2))));
    }

    REQUIRE(worst_out <= 0.0);
    // The field spans about 7 over the box and a linear one is carried
    // exactly, so what is left is the arithmetic: ten units of the field's own
    // resolution. Measured 2.7e-15 in double.
    REQUIRE_NEAR(worst_val, 0.0, 10.0 * SemTestTol(1e-9));

    if (Mpi::Root()) {
        std::printf("boundary nodes: %d found, worst outside %.1e, worst value "
                    "error %.3e\n", npts, worst_out, worst_val);
    }
}

/**
 * Ask the solve to stop at a metre on a twenty-five metre element, so the
 * residual it
 * accepts is coarse relative to the element -- a thousandth of one, which is
 * what single precision leaves on a mesh of this shape without being asked.
 *
 * Whatever the solve settles for, the containment test has to be read in the
 * same units, or a point on a boundary is refused by the elements that hold
 * it; with a constant containment tolerance this loses points in double too.
 */
void TestACoarseSolveStillLandsInside() {
    Mesh serial = MakeUndulatingBox();
    ParMesh mesh(MPI_COMM_WORLD, serial);

    const std::vector<Vector> pts = NodePoints(mesh, Where::Boundary);
    const Vector flat = Flatten(pts);
    const int npts = static_cast<int>(pts.size());

    PointFinder finder(MPI_COMM_WORLD);
    finder.Setup(mesh, /*newton_tol=*/1.0);
    finder.FindPoints(flat);

    const int missing = CountNotFound(finder.GetCode(), npts);
    if (Mpi::Root()) {
        std::printf("1 m Newton tolerance on %.0f m elements: %d of %d not "
                    "found\n", kL / kN, missing, npts);
    }
    REQUIRE(missing == 0);

    const Vector& ref = finder.GetReferencePosition();
    for (int i = 0; i < npts * 3; i++) {
        REQUIRE(ref(i) >= 0.0);
        REQUIRE(ref(i) <= 1.0);
    }
}

/// Interior points were never at risk, and must stay that way.
void TestInteriorPointsAreUnchanged() {
    Mesh serial = MakeUndulatingBox();
    ParMesh mesh(MPI_COMM_WORLD, serial);

    const std::vector<Vector> pts = NodePoints(mesh, Where::Interior);
    REQUIRE(pts.size() > 10);
    const Vector flat = Flatten(pts);

    PointFinder finder(MPI_COMM_WORLD);
    finder.Setup(mesh);
    finder.FindPoints(flat);
    REQUIRE(CountNotFound(finder.GetCode(), static_cast<int>(pts.size())) == 0);
}

/**
 * The tolerance is derived from the residual, so it is worth saying what
 * it did not become: a point a metre outside the box is still outside it. The
 * slack is a ten-thousandth of an element; another element is a whole element
 * away.
 */
void TestOutsideIsStillRefused() {
    Mesh serial = MakeUndulatingBox();
    ParMesh mesh(MPI_COMM_WORLD, serial);

    std::vector<Vector> pts;
    for (int i = 1; i < 8; i++) {
        Vector p(3);
        p(0) = kL * i / 8.0;
        p(1) = kL * i / 8.0;
        p(2) = TopAt(p(0), p(1)) + 1.0;        // a metre over the top
        pts.push_back(p);
        Vector q(3);
        q(0) = -1.0;                            // and a metre off the side
        q(1) = kL * i / 8.0;
        q(2) = kL * 0.5;
        pts.push_back(q);
    }
    const Vector flat = Flatten(pts);

    PointFinder finder(MPI_COMM_WORLD);
    finder.Setup(mesh);
    finder.FindPoints(flat);
    REQUIRE(CountNotFound(finder.GetCode(), static_cast<int>(pts.size()))
            == static_cast<int>(pts.size()));
}

/**
 * The tie rule, across partitions. On a Cartesian grid every element meeting
 * at a vertex or face holds a point placed there exactly, at depth zero, so
 * the rule picks the element whose centre comes first -- lowest x, then y,
 * then z -- whichever ranks those elements are on. That is the element below
 * and to the left of the point along each axis where the point is on a grid
 * plane, with a reference coordinate of 1 there; on the domain's low faces
 * only the element above exists, with 0. Every point is a vertex, an edge
 * midpoint, a face centre or an element centre, so ties of two, four and
 * eight elements are all in it, and with more than one rank many of them
 * straddle a seam, where the rule is applied between ranks.
 */
void TestTiesGoToTheLowestCentre(int dim) {
    const int n[3] = {5, 4, 3};
    const double h = 10.0;
    Mesh serial = dim == 2
        ? Mesh::MakeCartesian2D(n[0], n[1], Element::QUADRILATERAL, false,
                                n[0] * h, n[1] * h)
        : Mesh::MakeCartesian3D(n[0], n[1], n[2], Element::HEXAHEDRON,
                                n[0] * h, n[1] * h, n[2] * h);
    ParMesh mesh(MPI_COMM_WORLD, serial);

    // Half-element steps over the closed box: grid planes and mid-planes.
    std::vector<std::array<int, 3>> half;
    for (int k = 0; k <= (dim == 3 ? 2 * n[2] : 0); k++) {
        for (int j = 0; j <= 2 * n[1]; j++) {
            for (int i = 0; i <= 2 * n[0]; i++) { half.push_back({i, j, k}); }
        }
    }
    const int npts = static_cast<int>(half.size());
    Vector flat(npts * dim);
    for (int p = 0; p < npts; p++) {
        for (int d = 0; d < dim; d++) { flat(p * dim + d) = 0.5 * h * half[p][d]; }
    }

    PointFinder finder(MPI_COMM_WORLD);
    finder.Setup(mesh);
    finder.FindPoints(flat);
    REQUIRE(CountNotFound(finder.GetCode(), npts) == 0);

    const int rank = Mpi::WorldRank();
    long checked = 0;
    for (int p = 0; p < npts; p++) {
        if (static_cast<int>(finder.GetProc()[p]) != rank) { continue; }
        const int e = static_cast<int>(finder.GetElem()[p]);
        Vector centre(dim);
        ElementTransformation* T = mesh.GetElementTransformation(e);
        const IntegrationPoint& c = Geometries.GetCenter(mesh.GetElementBaseGeometry(e));
        T->Transform(c, centre);
        for (int d = 0; d < dim; d++) {
            const int m = half[p][d];
            // The element index along d and the reference coordinate in it.
            const int cell = m % 2 ? m / 2 : std::max(0, m / 2 - 1);
            const double r = m % 2 ? 0.5 : (m == 0 ? 0.0 : 1.0);
            REQUIRE_NEAR(centre(d), (cell + 0.5) * h, SemTestTol(1e-9) * h);
            // Newton's reference coordinate, which single precision lands
            // within rounding of 0, 1/2 or 1 rather than on it.
            REQUIRE_NEAR(finder.GetReferencePosition()(p * dim + d), r,
                         SemTestTol(0.0));
        }
        checked++;
    }
    long total = 0;
    MPI_Allreduce(&checked, &total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total == npts);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestBoundaryPointsAreFoundAndRead();
    TestACoarseSolveStillLandsInside();
    TestInteriorPointsAreUnchanged();
    TestOutsideIsStillRefused();
    TestTiesGoToTheLowestCentre(2);
    TestTiesGoToTheLowestCentre(3);
    return 0;
}
