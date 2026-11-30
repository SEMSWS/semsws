// SPDX-License-Identifier: GPL-3.0-or-later
// div_curl_test — the P/S split of a wavefield has no seams at element faces.
//
// The divergence and the curl of a spectral-element field are discontinuous
// across element faces: each element differentiates its own polynomial.
// Sampled element by element, the disagreement draws the mesh over a P/S
// movie. ProjectDivergenceAndCurl averages each shared node over its elements,
// and this checks what that buys, on a curved mesh:
//
//   - the averaged field is continuous: a point on a face reads the same from
//     the elements on both sides, while the per-element derivative does not;
//   - it is as accurate on the faces as inside the elements, and converges
//     when the elements shrink;
//   - the split separates: a gradient field has no curl and a curl field no
//     divergence, to discretisation accuracy.

#include "io/DivCurl.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

#include "Require.hpp"

using namespace mfem;
using namespace SEM;

namespace {

constexpr int kOrder = 4;
constexpr double kA = 2.1, kB = 1.7, kC = 1.3;

/// A smooth, curved hex mesh of the unit cube, n^3 elements.
Mesh MakeCurvedCube(int n) {
    Mesh mesh = Mesh::MakeCartesian3D(n, n, n, Element::HEXAHEDRON);
    mesh.SetCurvature(2);
    mesh.Transform([](const Vector& x, Vector& y) {
        y = x;
        y(0) += 0.04 * std::sin(M_PI * x(1)) * std::sin(M_PI * x(2));
        y(1) += 0.04 * std::sin(M_PI * x(2)) * std::sin(M_PI * x(0));
        y(2) += 0.04 * std::sin(M_PI * x(0)) * std::sin(M_PI * x(1));
    });
    return mesh;
}

// P: v = grad phi, phi = sin(ax) cos(by) sin(cz); div v = -(a^2+b^2+c^2) phi.
void PField(const Vector& x, Vector& v) {
    v(0) =  kA * std::cos(kA * x(0)) * std::cos(kB * x(1)) * std::sin(kC * x(2));
    v(1) = -kB * std::sin(kA * x(0)) * std::sin(kB * x(1)) * std::sin(kC * x(2));
    v(2) =  kC * std::sin(kA * x(0)) * std::cos(kB * x(1)) * std::cos(kC * x(2));
}
double PDiv(const Vector& x) {
    return -(kA * kA + kB * kB + kC * kC) *
           std::sin(kA * x(0)) * std::cos(kB * x(1)) * std::sin(kC * x(2));
}

// S: v = curl (0, 0, psi), psi = sin(ax) sin(by); div v = 0,
// curl v = (0, 0, (a^2 + b^2) psi).
void SField(const Vector& x, Vector& v) {
    v(0) =  kB * std::sin(kA * x(0)) * std::cos(kB * x(1));
    v(1) = -kA * std::cos(kA * x(0)) * std::sin(kB * x(1));
    v(2) = 0.0;
}
double SCurlZ(const Vector& x) {
    return (kA * kA + kB * kB) * std::sin(kA * x(0)) * std::sin(kB * x(1));
}

struct Errors {
    double interior = 0.0;   ///< max |averaged - exact| inside elements
    double face = 0.0;       ///< the same on faces shared by two elements
    double seam = 0.0;       ///< max |left - right| of the averaged field on a face
    double raw_seam = 0.0;   ///< the same for the per-element derivative
    double leak = 0.0;       ///< max |the part that should be zero|
    double scale = 0.0;      ///< max |exact|
};

/// Points inside every element and on every interior face, the latter read
/// from both elements. `exact` is the quantity checked; `check_div` picks
/// whether that is the divergence (and the curl should vanish) or the curl's
/// z component (and the divergence should vanish).
Errors Measure(int n, void (*field)(const Vector&, Vector&),
               const std::function<double(const Vector&)>& exact,
               bool check_div) {
    Mesh serial = MakeCurvedCube(n);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace vfes(&mesh, &fec, 3, Ordering::byNODES);
    ParFiniteElementSpace sfes(&mesh, &fec);

    ParGridFunction v(&vfes), div(&sfes), curl(&vfes);
    VectorFunctionCoefficient vc(3, field);
    v.ProjectCoefficient(vc);
    ProjectDivergenceAndCurl(v, div, curl);

    DivergenceGridFunctionCoefficient raw_div(&v);
    CurlGridFunctionCoefficient raw_curl(&v);

    // The checked quantity and the one that should vanish, read in element e.
    auto read = [&](int e, const IntegrationPoint& ip, bool averaged,
                    double& checked, double& zero) {
        ElementTransformation* T = mesh.GetElementTransformation(e);
        T->SetIntPoint(&ip);
        Vector c(3);
        double d;
        if (averaged) {
            d = div.GetValue(e, ip);
            curl.GetVectorValue(e, ip, c);
        } else {
            d = raw_div.Eval(*T, ip);
            raw_curl.Eval(c, *T, ip);
        }
        if (check_div) {
            checked = d;
            zero = std::sqrt(c * c);
        } else {
            checked = c(2);
            zero = std::fabs(d);
        }
    };

    Errors err;
    Vector x(3);
    const double ys[3] = {0.21, 0.5, 0.83};
    for (int e = 0; e < mesh.GetNE(); e++) {
        // Interior: a few points well inside.
        for (double s : ys) {
            IntegrationPoint ip;
            ip.Set3(0.5, s, 1.0 - s);
            mesh.GetElementTransformation(e)->Transform(ip, x);
            double got, zero;
            read(e, ip, true, got, zero);
            err.interior = std::max(err.interior, std::fabs(got - exact(x)));
            err.leak = std::max(err.leak, zero);
            err.scale = std::max(err.scale, std::fabs(exact(x)));
        }
    }
    // Every interior face, read from both of its elements at the same point.
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        if (!mesh.FaceIsInterior(f)) { continue; }
        FaceElementTransformations* FT = mesh.GetFaceElementTransformations(f);
        for (double s : ys) {
            for (double t : ys) {
                IntegrationPoint fip;
                fip.Set2(s, t);
                FT->SetAllIntPoints(&fip);
                const IntegrationPoint ip1 = FT->GetElement1IntPoint();
                const IntegrationPoint ip2 = FT->GetElement2IntPoint();
                FT->Transform(fip, x);
                const int e1 = FT->Elem1No, e2 = FT->Elem2No;

                double a, b, za, zb, ra, rb, zra, zrb;
                read(e1, ip1, true, a, za);
                read(e2, ip2, true, b, zb);
                read(e1, ip1, false, ra, zra);
                read(e2, ip2, false, rb, zrb);
                err.face = std::max({err.face, std::fabs(a - exact(x)),
                                     std::fabs(b - exact(x))});
                err.seam = std::max(err.seam, std::fabs(a - b));
                err.raw_seam = std::max(err.raw_seam, std::fabs(ra - rb));
                err.leak = std::max({err.leak, za, zb});
                err.scale = std::max(err.scale, std::fabs(exact(x)));
            }
        }
    }
    return err;
}

void Report(const char* what, int n, const Errors& e) {
    std::printf("%s n=%d: interior %.2e face %.2e seam %.2e (raw %.2e) "
                "leak %.2e scale %.2e\n", what, n, e.interior / e.scale,
                e.face / e.scale, e.seam / e.scale, e.raw_seam / e.scale,
                e.leak / e.scale, e.scale);
}

// What a continuous field may differ by across a face: rounding, so a few
// hundred ulp of real_t. A fixed 1e-10 was a double-precision number; a
// single-precision build lands at ~3 ulp (3.4e-7 of the scale) and failed it.
const double kSeamTol = 256.0 * std::numeric_limits<real_t>::epsilon();

// How far apart the continuous field and the per-element derivative have to
// be for "continuous" to mean something. The raw seam is a discretization
// error (1e-5 relative at n = 6), the continuous one is rounding, so the gap is
// what the precision leaves: three decades in double, one in single, where the
// rounding floor (~1e-7) is only two decades under the raw seam.
const double kSeparation =
    sizeof(real_t) == sizeof(double) ? 1.0e3 : 10.0;

void Check(const char* what, void (*field)(const Vector&, Vector&),
           const std::function<double(const Vector&)>& exact, bool check_div) {
    const Errors coarse = Measure(3, field, exact, check_div);
    const Errors fine = Measure(6, field, exact, check_div);
    Report(what, 3, coarse);
    Report(what, 6, fine);

    for (const Errors* e : {&coarse, &fine}) {
        const double s = e->scale;
        // Continuous: the two sides of a face read one value.
        REQUIRE(e->seam <= kSeamTol * s);
        // ... where the per-element derivative does not.
        REQUIRE(e->raw_seam > kSeparation * std::max(e->seam, kSeamTol * s / 256.0));
        // As good on the faces as inside, and good.
        REQUIRE(e->face <= 5.0 * std::max(e->interior, 1.0e-12 * s));
        REQUIRE(e->face <= 1.0e-2 * s);
        // The split separates.
        REQUIRE(e->leak <= 1.0e-2 * s);
    }
    // And converges: halving h gains well over a factor of four.
    REQUIRE(fine.face * 4.0 <= coarse.face);
    REQUIRE(fine.leak * 4.0 <= coarse.leak);
}

}  // namespace

/// The fluid's P quantity: the Laplacian of a scalar, through two averaged
/// derivatives. Continuous, and converging, like the others.
double LaplacianError(int n, double* seam) {
    Mesh serial = MakeCurvedCube(n);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, 3, BasisType::GaussLobatto);
    ParFiniteElementSpace sfes(&mesh, &fec);
    ParFiniteElementSpace vfes(&mesh, &fec, 3, Ordering::byNODES);
    ParGridFunction f(&sfes), grad(&vfes), lap(&sfes);
    FunctionCoefficient phi([](const Vector& x) {
        return std::sin(kA * x(0)) * std::cos(kB * x(1)) * std::sin(kC * x(2));
    });
    f.ProjectCoefficient(phi);
    ProjectLaplacian(f, grad, lap);

    double err = 0.0, scale = 0.0;
    *seam = 0.0;
    Vector x(3);
    const double ys[3] = {0.21, 0.5, 0.83};
    for (int fc = 0; fc < mesh.GetNumFaces(); fc++) {
        if (!mesh.FaceIsInterior(fc)) { continue; }
        FaceElementTransformations* FT = mesh.GetFaceElementTransformations(fc);
        for (double s : ys) {
            for (double t : ys) {
                IntegrationPoint fip;
                fip.Set2(s, t);
                FT->SetAllIntPoints(&fip);
                const IntegrationPoint ip1 = FT->GetElement1IntPoint();
                const IntegrationPoint ip2 = FT->GetElement2IntPoint();
                FT->Transform(fip, x);
                const double a = lap.GetValue(FT->Elem1No, ip1);
                const double b = lap.GetValue(FT->Elem2No, ip2);
                const double exact = PDiv(x);
                err = std::max({err, std::fabs(a - exact), std::fabs(b - exact)});
                *seam = std::max(*seam, std::fabs(a - b));
                scale = std::max(scale, std::fabs(exact));
            }
        }
    }
    *seam /= scale;
    return err / scale;
}

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    Check("P (div)", PField, PDiv, true);
    Check("S (curl_z)", SField, SCurlZ, false);

    double seam3, seam6;
    const double e3 = LaplacianError(3, &seam3), e6 = LaplacianError(6, &seam6);
    std::printf("Laplacian: face error %.2e -> %.2e, seam %.2e / %.2e\n",
                e3, e6, seam3, seam6);
    REQUIRE(seam3 <= kSeamTol && seam6 <= kSeamTol);
    REQUIRE(e3 <= 1.0e-2 && e6 * 4.0 <= e3);
    return 0;
}
