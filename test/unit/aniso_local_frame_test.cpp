// SPDX-License-Identifier: GPL-3.0-or-later
// aniso_local_frame_test — an anisotropic solid on a globe: its parameters in
// the local frame of each point (x = east, y = north, z = up), its moduli in
// the mesh's xyz.
//
//   - LocalFrameRotation has east, north and up as its columns, the vertical
//     radial, at points where they are known by inspection.
//   - On the equator at longitude 0 (east = +y, north = +z, up = +x) the
//     local north-up shear l + gc lands on the xyz z-x shear and the local
//     east-up shear l - gc on the x-y one: the frame is turned, not mirrored.
//   - The moduli are R c_local R^T, point by point, and isotropic moduli
//     come back unchanged.
//   - The parameters stay local: Parameter(j) is what was given.
//   - ParameterJacobian, now including each point's rotation, agrees with
//     central differences of the moduli.

#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "material/anisotropic_elastic/Parameterization.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;

namespace {

constexpr double kR = 6.371e6;
constexpr double kRho = 3300.0;
constexpr double kL = kRho * 4500.0 * 4500.0;
constexpr double kA = kRho * 8000.0 * 8000.0;

/// a c f l n bc bs gc gs hc hs ec es p1c p1s p3c p3s t1c t1s v1c v1s rho.
std::vector<double> Medium(double gc, double gs) {
    std::vector<double> p(22, 0.0);
    p[0] = kA; p[1] = 0.9 * kA; p[2] = kA - 2.2 * kL; p[3] = kL; p[4] = 1.05 * kL;
    p[5] = 0.02 * kA; p[7] = gc; p[8] = gs; p[11] = 0.01 * kA; p[13] = 0.005 * kA;
    p[21] = kRho;
    return p;
}

/// Index of c_IJ (I <= J, 1-based) in the 21 Voigt moduli.
int V(int i, int j) {
    if (i > j) { std::swap(i, j); }
    int k = 0;
    for (int a = 1; a < i; a++) { k += 7 - a; }
    return k + (j - i);
}

std::unique_ptr<AnisotropicElasticMaterial3D> Build(
    const std::vector<std::vector<double>>& points, const std::vector<double>& x) {
    const int n = static_cast<int>(points.size());
    std::vector<MaterialField3D> p;
    for (int j = 0; j < 22; j++) {
        p.emplace_back(n, 1, 1, 1);
        for (int i = 0; i < n; i++) { p[j].Data().HostWrite()[i] = points[i][j]; }
    }
    return std::make_unique<AnisotropicElasticMaterial3D>(
        "azimuthal", 0.0, std::move(p), std::vector<real_t>(x.begin(), x.end()));
}

void TestFrame() {
    double r[9];
    const double equator0[3] = {kR, 0.0, 0.0};
    LocalFrameRotation(equator0, r);
    const double want0[9] = {0, 0, 1,   1, 0, 0,   0, 1, 0};   // E=+y N=+z U=+x
    for (int k = 0; k < 9; k++) { REQUIRE_NEAR(r[k], want0[k], 1e-12); }
    const double equator90[3] = {0.0, kR, 0.0};
    LocalFrameRotation(equator90, r);
    const double want90[9] = {-1, 0, 0,   0, 0, 1,   0, 1, 0};  // E=-x N=+z U=+y
    for (int k = 0; k < 9; k++) { REQUIRE_NEAR(r[k], want90[k], 1e-12); }
    const double s = std::sqrt(0.5);
    const double lat45[3] = {kR * s, 0.0, kR * s};
    LocalFrameRotation(lat45, r);
    const double want45[9] = {0, -s, s,   1, 0, 0,   0, s, s};  // N=(-1,0,1)/sqrt2
    for (int k = 0; k < 9; k++) { REQUIRE_NEAR(r[k], want45[k], 1e-12); }
}

void TestTurned() {
    const double gc = 0.08 * kL;
    std::vector<double> local = Medium(gc, 0.0);
    // Only the 2psi shear term, so that the two shears are told apart by gc.
    for (int j : {5, 11, 13}) { local[j] = 0.0; }
    const std::vector<double> x = {kR, 0.0, 0.0};
    auto m = Build({local}, x);
    auto c = [&](int i, int j) { return m->C(V(i, j)).Data().HostRead()[0]; };
    // local (E, N, U) = xyz (y, z, x): N-U (local 4) -> z-x (xyz 5),
    // E-U (local 5) -> y-x (xyz 6), E-N (local 6) -> y-z (xyz 4).
    const double tol = 1e-6 * kA;
    REQUIRE_NEAR(c(5, 5), kL + gc, tol);
    REQUIRE_NEAR(c(6, 6), kL - gc, tol);
    REQUIRE_NEAR(c(4, 4), 1.05 * kL, tol);
    REQUIRE_NEAR(c(1, 1), 0.9 * kA, tol);       // up is x
    REQUIRE_NEAR(c(2, 2), kA, tol);
    REQUIRE_NEAR(c(3, 3), kA, tol);
    REQUIRE_NEAR(c(1, 2), kA - 2.2 * kL, tol);  // f: up with a horizontal
    for (int j = 0; j < 22; j++) {
        REQUIRE_NEAR(m->Parameter(j).Data().HostRead()[0], local[j], 1e-6 * std::fabs(local[j]) + 1e-9);
    }
}

void TestRotationAndIsotropy() {
    const std::vector<double> x = {0.3 * kR, -0.5 * kR, 0.6 * kR, 0.0, 0.0, kR};
    const std::vector<double> local = Medium(0.05 * kL, -0.03 * kL);
    std::vector<double> iso(22, 0.0);
    iso[0] = iso[1] = kA; iso[3] = iso[4] = kL; iso[2] = kA - 2 * kL; iso[21] = kRho;
    auto m = Build({local, iso}, x);
    double want[21], r[3][3];
    aniso::ToVoigt("azimuthal", 3, local.data(), 0.0, want);
    LocalFrameRotation(&x[0], &r[0][0]);
    aniso::detail::Rotate(r, want);
    for (int k = 0; k < 21; k++) {
        REQUIRE_NEAR(m->C(k).Data().HostRead()[0], want[k], 1e-6 * kA);
    }
    aniso::ToVoigt("azimuthal", 3, iso.data(), 0.0, want);
    for (int k = 0; k < 21; k++) {
        REQUIRE_NEAR(m->C(k).Data().HostRead()[1], want[k], 1e-6 * kA);
    }
}

void TestJacobian() {
    const std::vector<double> x = {0.3 * kR, -0.5 * kR, 0.6 * kR};
    const std::vector<double> p = Medium(0.05 * kL, -0.03 * kL);
    auto m = Build({p}, x);
    std::vector<double> jac(21 * 22);
    m->ParameterJacobian(0, jac.data());
    for (int j = 0; j < 22; j++) {
        const double h = j == 21 ? 1.0 : 1e-3 * kL;
        std::vector<double> lo = p, hi = p;
        lo[j] -= h; hi[j] += h;
        auto mlo = Build({lo}, x), mhi = Build({hi}, x);
        for (int k = 0; k < 21; k++) {
            const double fd = (double(mhi->C(k).Data().HostRead()[0])
                               - double(mlo->C(k).Data().HostRead()[0])) / (2 * h);
            REQUIRE_NEAR(jac[k * 22 + j], fd, 2e-3 + 1e-6 * std::fabs(fd));
        }
    }
}

/// What a gradient reads after setup is unchanged by ReleaseAfterSetup, and
/// the medium holds less; a forward run keeps its velocities and Q summary.
void TestWhatARunReadsSurvivesTheRelease() {
    const std::vector<double> x = {0.3 * kR, -0.5 * kR, 0.6 * kR, 0.2 * kR, 0.4 * kR, kR};
    auto chain = [](const AnisotropicElasticMaterial3D& m, bool local) {
        std::vector<std::vector<real_t>> kc(21, std::vector<real_t>(2));
        std::vector<const real_t*> pk;
        for (int k = 0; k < 21; k++) {
            kc[k] = {real_t(1.0 + 0.3 * k), real_t(-2.0 + 0.1 * k)};
            pk.push_back(kc[k].data());
        }
        const real_t krho[2] = {0.7, -0.2};
        std::vector<mfem::Vector> out;
        m.ChainToParameters(pk, krho, false, out, local);
        std::vector<real_t> flat;
        for (const auto& v : out) { flat.insert(flat.end(), {v.HostRead()[0], v.HostRead()[1]}); }
        return flat;
    };
    auto thomsen = [] {
        std::vector<MaterialField3D> p;
        for (double v : {3000.0, 1700.0, 0.15, 0.05, 0.1, 40.0, 65.0, 2500.0}) {
            p.emplace_back(2, 1);
            p.back().SetConstant(v);
        }
        AnisotropicElasticMaterial3D::Attenuation q;
        q.qkappa = std::make_unique<MaterialField3D>(2, 1);
        q.qmu = std::make_unique<MaterialField3D>(2, 1);
        q.qkappa->SetConstant(80.0);
        q.qmu->SetConstant(60.0);
        q.f0 = 5.0;
        q.n_units = 3;
        auto m = std::make_unique<AnisotropicElasticMaterial3D>(
            "thomsen", 0.0, std::move(p), std::vector<real_t>{}, std::move(q));
        m->ApplyAttenuationCorrection();
        return m;
    };
    for (bool globe : {true, false}) {
        auto m = globe ? Build({Medium(0.05 * kL, -0.03 * kL), Medium(0.0, 0.02 * kL)}, x)
                       : thomsen();
        const int np = m->NumParameters();
        std::vector<double> before(21 * np), after(21 * np);
        m->ParameterJacobian(1, before.data());
        const auto local = chain(*m, true), turned = chain(*m, false);
        const size_t held = m->MemoryUsage();
        const real_t vmax = m->GetMaxVelocity(), vmin = m->GetMinVelocity();
        const real_t q = m->AttenuationQkappa();

        m->ReleaseAfterSetup(MaterialUse::Gradient);
        m->ParameterJacobian(1, after.data());
        REQUIRE(after == before);
        REQUIRE(chain(*m, true) == local);
        REQUIRE(chain(*m, false) == turned);
        REQUIRE(m->HasLocalFrame() == globe);
        REQUIRE(m->MemoryUsage() < held / 2);

        m->ReleaseAfterSetup(MaterialUse::Forward);
        REQUIRE(m->MemoryUsage() == 0);
        REQUIRE(m->GetMaxVelocity() == vmax && m->GetMinVelocity() == vmin);
        REQUIRE(m->AttenuationQkappa() == q && m->HasAttenuation() == !globe);
    }
}

}  // namespace

int main() {
    TestFrame();
    TestTurned();
    TestRotationAndIsotropy();
    TestJacobian();
    TestWhatARunReadsSurvivesTheRelease();
    std::printf("aniso_local_frame_test: ok\n");
    return 0;
}
