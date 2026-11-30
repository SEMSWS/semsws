// SPDX-License-Identifier: GPL-3.0-or-later
// dump_topography_mesh — two meshes to look at: relief on the free surface,
// and relief on an internal one.
//
// Not a test. The point of the pair is the difference: the seafloor case must
// deform the interface and leave the sea surface flat, which is what the
// two-sided taper is for and what a one-sided one would silently get wrong.

#include "mesher/box/BandedBox.hpp"
#include "mesher/box/ElevationFit.hpp"
#include "mesher/box/ElevationGrid.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using mesher::box::BoxBand;
using mesher::box::BoxSpec;
using mesher::box::SurfaceFit;
using mesher::box::ElevationGrid;
using mfem::real_t;

namespace {

constexpr real_t SX = 4000.0;
constexpr real_t Z_BOTTOM = -2000.0;
constexpr real_t WATER = 600.0;      // the upper band, an ocean
constexpr real_t Z_TOP = Z_BOTTOM + 1400.0 + WATER;
constexpr real_t SEAFLOOR = Z_TOP - WATER;

BoxSpec Box() {
    BoxSpec spec;
    spec.dim = 2;
    spec.origin = {0.0, Z_BOTTOM};
    spec.sx = SX;
    spec.nx = 32;
    spec.geometry_order = 2;
    spec.bands.push_back(BoxBand{WATER, 6, 1, true,  "water"});
    spec.bands.push_back(BoxBand{1400.0, 12, 2, false, "crust"});
    return spec;
}

/// A ridge with a shorter ripple on it, so the taper has something with more
/// than one scale to spread.
ElevationGrid Relief(real_t amplitude) {
    const int n = 129;
    std::vector<real_t> v(n);
    const real_t dx = SX / (n - 1);
    for (int i = 0; i < n; ++i) {
        const real_t x = i * dx;
        v[i] = amplitude * (std::sin(2.0 * M_PI * x / SX) +
                            0.35 * std::sin(6.0 * M_PI * x / SX));
    }
    ElevationGrid g;
    g.Set(std::move(v), n, 1, dx, 1.0, 0.0, 0.0);
    return g;
}

/// Element outlines, traced through the geometry rather than through its
/// control points.
///
/// A curved mesh drawn from its vertices shows straight edges and hides exactly
/// what the taper did. Reconstructing which degrees of freedom lie on which
/// edge means decoding the nodal space's own numbering, which is fragile and
/// beside the point; asking the element transformation where the reference
/// boundary lands is what MFEM is for.
///
/// Format: one element per line, `attr x0 y0 x1 y1 ...` around the outline.
void WriteOutlines(mfem::Mesh& mesh, const std::string& stem, int per_side) {
    std::ofstream out(stem + ".outline");
    out.precision(9);
    mfem::IsoparametricTransformation T;
    mfem::IntegrationPoint ip;
    mfem::Vector p(2);

    // The unit square's boundary, counter-clockwise.
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementTransformation(e, &T);
        out << mesh.GetAttribute(e);
        for (int side = 0; side < 4; ++side) {
            for (int k = 0; k < per_side; ++k) {
                const real_t t = static_cast<real_t>(k) / per_side;
                real_t u = 0.0, v = 0.0;
                switch (side) {
                    case 0: u = t;       v = 0.0;     break;
                    case 1: u = 1.0;     v = t;       break;
                    case 2: u = 1.0 - t; v = 1.0;     break;
                    default: u = 0.0;    v = 1.0 - t; break;
                }
                ip.Set2(u, v);
                T.SetIntPoint(&ip);
                T.Transform(ip, p);
                out << ' ' << p(0) << ' ' << p(1);
            }
        }
        out << '\n';
    }
    std::printf("%s.outline: %d elements, %d points per side\n", stem.c_str(),
                mesh.GetNE(), per_side);
}

void Write(mfem::Mesh& mesh, const std::string& stem) {
    mesh.Save((stem + ".mesh").c_str(), 17);
    WriteOutlines(mesh, stem, 6);
    std::printf("%s.mesh: %d elements, %d vertices\n", stem.c_str(),
                mesh.GetNE(), mesh.GetNV());
}

}  // namespace

int main() {
    std::vector<mesher::box::SurfaceFitReport> rep;

    {   // Relief on the free surface.
        mfem::Mesh mesh = mesher::box::BuildLayeredBox(Box());
        SurfaceFit top;
        top.level = Z_TOP;
        top.taper_depth = 1000.0;
        top.grid = Relief(160.0);
        top.name = "free surface";
        const std::string err = mesher::box::FitSurfaces(mesh, {top}, rep);
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (const auto& r : rep) std::printf("  %s\n", r.note.c_str());
        Write(mesh, "topo_surface");
    }

    {   // The same relief on the seafloor instead. Two-sided, so the sea
        // surface above it stays where it is.
        mfem::Mesh mesh = mesher::box::BuildLayeredBox(Box());
        SurfaceFit sea;
        sea.level = SEAFLOOR;
        sea.taper_depth = 900.0;
        sea.taper_above = WATER;      // dies out exactly at the sea surface
        sea.grid = Relief(160.0);
        sea.name = "seafloor";
        const std::string err = mesher::box::FitSurfaces(mesh, {sea}, rep);
        if (!err.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        for (const auto& r : rep) std::printf("  %s\n", r.note.c_str());
        Write(mesh, "topo_seafloor");
    }

    return 0;
}
