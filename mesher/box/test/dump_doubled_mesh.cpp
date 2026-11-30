// SPDX-License-Identifier: GPL-3.0-or-later
// dump_doubled_mesh — write a doubled box to look at.
//
// Not a test: a small driver that writes an MFEM mesh and a VTK file, so the
// transition can be seen rather than inferred from edge counts. Two doublings,
// so both the block itself and the way one sits above another are visible.

#include "mesher/box/BandedBox.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <fstream>
#include <string>

using mesher::box::BoxBand;
using mesher::box::BoxSpec;

int main(int argc, char* argv[]) {
    const std::string stem = (argc > 1) ? argv[1] : "doubled";
    const bool three_d = (argc > 2) && std::string(argv[2]) == "3d";

    BoxSpec spec;
    if (three_d) {
        spec.dim = 3;
        spec.origin = {0.0, 0.0, -2400.0};
        spec.sx = 3200.0;
        spec.sy = 3200.0;
        spec.nx = 8;
        spec.ny = 8;
        spec.bands.push_back(BoxBand{600.0,  5, 1, false, "sediment", true});
        spec.bands.push_back(BoxBand{1800.0, 6, 2, false, "crust",    true});
        spec.bands.push_back(BoxBand{1200.0, 2, 3, false, "mantle",   false});
    } else {
    spec.dim = 2;
    spec.origin = {0.0, -3000.0};
    spec.sx = 4000.0;
    spec.nx = 16;
    // Top-down. Each `true` puts a transition at that band's base, so the
    // material below it is laterally twice as coarse.
    spec.bands.push_back(BoxBand{600.0,  4, 1, false, "sediment", true});
    spec.bands.push_back(BoxBand{900.0,  4, 2, false, "crust",    true});
    spec.bands.push_back(BoxBand{1500.0, 3, 3, false, "mantle",   false});
    }

    const std::string why = mesher::box::ValidateBoxSpec(spec);
    if (!why.empty()) {
        std::fprintf(stderr, "invalid spec: %s\n", why.c_str());
        return 1;
    }

    mfem::Mesh mesh = mesher::box::BuildLayeredBox(spec);
    mesh.Save((stem + ".mesh").c_str(), 17);

    std::ofstream vtk(stem + ".vtk");
    vtk.precision(17);
    mesh.PrintVTK(vtk);

    std::printf("%s: %d elements, %d vertices, %d boundary\n",
                stem.c_str(), mesh.GetNE(), mesh.GetNV(), mesh.GetNBE());
    return 0;
}
