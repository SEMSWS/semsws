// SPDX-License-Identifier: GPL-3.0-or-later
// surface_projector_globe_test — placing stations on a surface at Earth radius.
//
// A whole-Earth run places every station along the radius onto the mesh's free
// surface. The box tests in surface_projector_test sit a kilometre from the
// origin; here the surface is 6371 km out, where a single-precision coordinate
// carries an error of about half a metre. A station on the Kumamoto 25 s mesh
// (GC031, 27.46 N 166.17 E) was refused this way: "the boundary 'surface'
// stands on end over it".
//
// The chunk below is a piece of the same cubed sphere, with elements of the
// size that mesh has at the surface, and a station is asked for on a fine grid
// of directions across it -- on panel seams, element edges and everywhere in
// between. Every one has to be placed, on the surface and on its own ray.

#include "geo/RadialModel1D.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"
#include "util/SurfaceProjector.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;
using namespace mesher::sphere;

namespace {

Mesh MakeChunk(const Geo::RadialModel1D& model, int n) {
    ChunkMeshOptions options;
    options.angular_width_xi_deg = 40.0;
    options.angular_width_eta_deg = 40.0;
    options.n_xi = n;
    options.n_eta = n;
    options.geometry_order = 2;
    const double r_top = model.SurfaceRadius();
    const RadialLayering layering = RadialLayering::FromInterfaces(
        {r_top - 200000.0, r_top}, {2}, &model);
    return BuildChunkMesh(options, layering, nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    const Geo::PremModel prem;
    // 64 elements over 40 degrees: 70 km at the surface, the 25 s mesh's size.
    Mesh serial = MakeChunk(prem, 64);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mesh.EnsureNodes();

    Array<int> top;
    top.Append(kChunkSurface);
    SurfaceProjector projector(mesh, top, Ray::Radial);

    // The chunk is centred at latitude 0, longitude 0, on the +x axis, and
    // directions within 18 degrees of it are well inside. A grid of 0.375
    // degrees puts stations on and beside every seam the 0.625-degree
    // elements have.
    const double r = prem.SurfaceRadius();
    long asked = 0, placed = 0, off_radius = 0;
    int counts[4] = {0, 0, 0, 0};
    double worst_radius = 0.0;
    for (int i = -48; i <= 48; i++) {
        for (int j = -48; j <= 48; j++) {
            const double a = i * 0.375 * M_PI / 180.0;
            const double b = j * 0.375 * M_PI / 180.0;
            Vector p(3);
            p(0) = 1.0;
            p(1) = std::tan(a);
            p(2) = std::tan(b);
            const double norm = p.Norml2();
            p *= real_t(0.5 * r / norm);   // anywhere on the ray names it
            Vector dir(p);
            dir *= real_t(1.0 / dir.Norml2());

            asked++;
            const ProjectionResult res = projector.Project(p, 0.0);
            counts[static_cast<int>(res)]++;
            if (res != ProjectionResult::Placed) { continue; }
            placed++;
            const double got = p.Norml2();
            worst_radius = std::max(worst_radius, std::fabs(got - r));
            // On its own ray: the placed point is parallel to the direction.
            Vector u(p);
            u *= real_t(1.0 / got);
            u -= dir;
            if (u.Norml2() > 1.0e-5) { off_radius++; }
        }
    }
    if (Mpi::Root()) {
        std::printf("asked %ld, placed %ld (statuses %d/%d/%d/%d), "
                    "worst |r - R| %.3f m, off ray %ld\n",
                    asked, placed, counts[0], counts[1], counts[2], counts[3],
                    worst_radius, off_radius);
    }
    REQUIRE(placed == asked);
    REQUIRE(off_radius == 0);
    // The surface is the mesh's degree-two interpolant of the sphere, inside
    // it by at most a few metres at this element size.
    REQUIRE(worst_radius < 50.0);

    // A ray that misses the chunk is under none of it, including the faces
    // it is nearly parallel to.
    const double misses[][3] = {
        {std::cos(0.5), std::sin(0.5), 0.0},     // 29 degrees off, past an edge
        {std::cos(1.2), 0.0, std::sin(1.2)},     // 69 degrees off
        {0.0, 1.0, 0.0},                         // square to the chunk
        {-1.0, 0.1, 0.1}};                       // the far side
    for (const auto& m : misses) {
        Vector p(3);
        for (int d = 0; d < 3; d++) { p(d) = real_t(0.5 * r * m[d]); }
        const ProjectionResult res = projector.Project(p, 0.0);
        if (Mpi::Root() && res != ProjectionResult::NotUnder) {
            std::printf("ray (%.2f, %.2f, %.2f) gave %d, placed at radius %.1f m\n",
                        m[0], m[1], m[2], static_cast<int>(res), p.Norml2());
        }
        REQUIRE(res == ProjectionResult::NotUnder);
    }
    return 0;
}
