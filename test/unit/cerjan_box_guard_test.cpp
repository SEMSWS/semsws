// SPDX-License-Identifier: GPL-3.0-or-later
// cerjan_box_guard_test — the sponge refuses a boundary it cannot describe.
//
// `ComputeCerjanTaper` measure a signed coordinate from a plane of the
// mesh's global bounding box. That is the distance to the absorbing boundary
// only when the boundary IS that plane. Tilt the floor and the sponge becomes
// a horizontal slab resting on the deepest point of the whole mesh: full
// thickness under the low corner, nothing at all under the high one, and no
// message either way. The run finishes, absorbs nothing along most of its
// boundary, and the reflections come back as signal.
//
// Measured on a floor dropping 0.15 per unit of x with a 5 m sponge, two
// thirds of the boundary had a taper of exactly 1, and on a coarse mesh the
// element-centre gate removed the sponge entirely. Relief on an absorbing free
// surface is the same defect wearing a different mesh, as is the inner shell
// of a spherical chunk -- which is how this was found.
//
// So the assumption is checked instead of assumed. The two cases here are the
// two halves that matter: a box has to pass, or every Cartesian run in the
// repository stops; and anything that is not a box has to fail, loudly, rather
// than quietly damping the wrong region.

#include "operator/WaveOperator.hpp"
#include "operator/damping/CerjanABC.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

constexpr int kOrder = 3;
constexpr real_t kAlphaPercent = 6.0;
constexpr real_t kSponge = 5.0;

/// A box, `nx` by `nz` over [0, 100] x [-20, 0].
Mesh MakeBox(int nx = 10, int nz = 4) {
    return Mesh::MakeCartesian2D(nx, nz, Element::QUADRILATERAL, false,
                                 100.0, 20.0);
}

/// The same box with its floor dropped by `slope * x`, so the bottom boundary
/// is a straight line that is not a face of the bounding box.
///
/// Only the vertices move and only downward, so the mesh stays valid and its
/// bounding box still has the same four planes -- the floor simply no longer
/// lies on the lowest of them except at one corner.
Mesh MakeTiltedFloor(real_t slope = 0.15, int nx = 10, int nz = 4) {
    Mesh mesh = MakeBox(nx, nz);
    const int nv = mesh.GetNV();
    for (int v = 0; v < nv; v++) {
        real_t* p = mesh.GetVertex(v);
        // Depth below the top, as a fraction: 0 at the surface, 1 at the floor.
        const real_t frac = (20.0 - p[1]) / 20.0;
        p[1] -= slope * p[0] * frac;
    }
    return mesh;
}

DampingConfig BottomOnly() {
    DampingConfig config;
    config.attrs = {1};                       // 2D: 1 is the bottom
    config.abc_lengths = {kSponge, kSponge};
    config.alpha = {kAlphaPercent, kAlphaPercent};
    return config;
}

Vector Build(Mesh& mesh, const DampingConfig& config) {
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    H1_FECollection fec(kOrder, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&pmesh, &fec);
    Vector taper;
    damping::ComputeCerjanTaper(fes, config, kOrder + 1, taper);
    return taper;
}

/**
 * @brief A box is accepted, and damps what it should.
 *
 * The negative case first, because a guard that fires on everything would be
 * worse than the defect: every waveform benchmark in this repository runs a
 * Cartesian mesh with absorbing sides.
 */
void TestABoxIsAccepted() {
    Mesh mesh = MakeBox();
    const Vector taper = Build(mesh, BottomOnly());

    REQUIRE(taper.Size() > 0);
    real_t lo = 1.0, hi = 0.0;
    for (int i = 0; i < taper.Size(); i++) {
        lo = std::min(lo, taper(i));
        hi = std::max(hi, taper(i));
    }
    std::printf("box: taper spans %.6f .. %.6f\n", lo, hi);

    // Damped somewhere and undamped somewhere. A sponge that did nothing, or
    // one that damped the whole mesh, would pass a bounds check alone.
    REQUIRE(hi > 1.0 - SemTestTol(1.0e-9));
    REQUIRE(lo < 0.999);
    // The floor of the Cerjan profile is (1 - alpha/100), reached where the
    // normalised distance is 1, i.e. on the boundary itself.
    REQUIRE(lo >= 1.0 - kAlphaPercent / 100.0 - SemTestTol(1.0e-9));
}

/**
 * @brief A tilted floor is refused.
 *
 * Without the guard this returns a taper of exactly 1 over most of the floor.
 * The mesh is deliberately coarse -- four elements deep -- because that is the
 * case where the element-centre gate removes the sponge completely, which is
 * the worst and the quietest form of the defect.
 */
void TestATiltedFloorIsRefused() {
    Mesh mesh = MakeTiltedFloor();
    bool refused = false;
    try {
        Build(mesh, BottomOnly());
    } catch (const std::invalid_argument& e) {
        refused = true;
        std::printf("tilted floor refused: %.200s\n", e.what());
    }
    REQUIRE(refused);
}

/**
 * @brief Relief on the free surface is fine while the surface is not absorbing.
 *
 * The common case, and it must keep working: a Cartesian run with topography
 * damps its sides and its floor and leaves the surface free. Only the faces
 * named in `attrs` are checked, so relief on a face nobody absorbs at cannot
 * refuse a run.
 */
void TestReliefOnANonAbsorbingSurfaceIsFine() {
    Mesh mesh = MakeBox();
    // Push the top row of vertices up by a bump; the floor stays flat.
    const int nv = mesh.GetNV();
    for (int v = 0; v < nv; v++) {
        real_t* p = mesh.GetVertex(v);
        const real_t frac = p[1] / 20.0;      // 0 at the floor, 1 at the top
        p[1] += 3.0 * std::sin(p[0] * M_PI / 100.0) * frac;
    }
    const Vector taper = Build(mesh, BottomOnly());   // bottom only
    REQUIRE(taper.Size() > 0);
    real_t lo = 1.0;
    for (int i = 0; i < taper.Size(); i++) { lo = std::min(lo, taper(i)); }
    std::printf("relief, bottom-only: taper floor %.6f\n", lo);
    REQUIRE(lo < 0.999);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    TestABoxIsAccepted();
    TestATiltedFloorIsRefused();
    TestReliefOnANonAbsorbingSurfaceIsFine();
    if (Mpi::Root()) {
        std::printf("cerjan_box_guard_test: all checks passed\n");
    }
    return 0;
}
