// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OceanLoadSetup.cpp
 * @brief Turning `boundary.ocean_load` into the operator's callback
 */

#include "simulation/OceanLoadSetup.hpp"

#include "geo/GeoTransform.hpp"
#include "geo/MeshProvenance.hpp"
#include "mesher/sphere/GriddedSurface.hpp"

#include <cstdio>
#include <memory>
#include <vector>
#include <stdexcept>

namespace SEM {

using namespace mesher::sphere;

namespace {

/**
 * @brief Turn the ocean settings into the callback the operator wants.
 *
 * A grid, when there is one, has to outlive this call: the mass is assembled
 * later, inside the operator factory, so the closure owns it rather than
 * pointing at something on a stack that has gone.
 *
 * Sea level is the model's surface radius, and the model has to be the one the
 * mesh was built from -- another would measure every depth against the wrong
 * zero. That is why the ocean load requires a `geographic` section.
 */
/**
 * @brief Which boundary attribute is the free surface.
 *
 * Never assumed. The number is the mesher's choice and nothing guarantees it
 * stays six, so it is read from whichever source still has it, in this order:
 *
 *   1. the config, when it names one. An override for a mesh from elsewhere,
 *      and the only way to say it for a mesh with neither of the below.
 *   2. the mesh's own `free_surface` attribute set, read off the parent mesh.
 *      Not off the space's own: on the solid side of a coupled run that is a
 *      ParSubMesh, which inherits the parent's boundary *numbers* but none of
 *      its names.
 *
 * With neither it stops rather than guessing: an ocean put on the wrong
 * boundary is mass added inside the Earth.
 */
int FreeSurfaceAttribute(const OceanLoadConfig& config, const Mesh& parent) {
    if (config.surface_attribute > 0) { return config.surface_attribute; }

    const char* kSet = "free_surface";
    if (parent.bdr_attribute_sets.AttributeSetExists(kSet)) {
        const Array<int>& surface =
            parent.bdr_attribute_sets.GetAttributeSet(kSet);
        MFEM_VERIFY(surface.Size() == 1,
                    "the mesh's '" << kSet << "' set names " << surface.Size()
                    << " attributes; the ocean goes on one boundary, so name "
                       "it in boundary.ocean_load.surface_attribute");
        return surface[0];
    }

    MFEM_ABORT("boundary.ocean_load needs to know which boundary is the free "
               "surface. This mesh names no '" << kSet << "' attribute set, "
               "which a mesh from gmsh, from Cubit or from mesh.type: internal "
               "does not; name it in boundary.ocean_load.surface_attribute");
    return 0;
}

std::function<OceanLoadReport(Vector&, Vector&)> MakeOceanLoadFor(
    const OceanLoadConfig& config, ParFiniteElementSpace& fes,
    const Geo::GeoTransform& geo, const Mesh& parent) {
    OceanLoadOptions options;
    options.thickness = config.thickness;
    options.density = config.density;
    options.min_depth = config.min_depth;
    options.surface_attribute = FreeSurfaceAttribute(config, parent);
    options.ellipticity = geo.Spheroid();

    std::shared_ptr<const GriddedSurface> grid;
    if (config.source == "grid") {
        options.source = OceanDepthSource::Grid;
        grid = std::make_shared<GriddedSurface>(config.grid_file,
                                                geo.SurfaceRadius());
    } else if (config.source == "constant") {
        options.source = OceanDepthSource::Constant;
    } else {
        options.source = OceanDepthSource::Mesh;
    }

    const Geo::RadialModel1D* model = &geo.Model();
    return [&fes, options, model, grid](Vector& mass, Vector& normal) {
        OceanLoadOptions o = options;
        o.grid = grid.get();
        return AddOceanLoad(mass, fes, *model, o, &normal);
    };
}


}  // namespace

std::function<OceanLoadReport(mfem::Vector&, mfem::Vector&)> MakeOceanLoadForConfig(
    const YamlConfig& config, mfem::ParFiniteElementSpace& fes,
    const mfem::Mesh& parent) {
    const OceanLoadConfig ocean = config.GetOceanLoadConfig();
    if (!ocean.enabled) { return {}; }

    const Geo::GeoTransform* geo = config.GeoTransformOrNull();
    MFEM_VERIFY(geo,
                "boundary.ocean_load needs to know the mesh's ellipticity and "
                "model, from the mesh's record or from mesh.ellipticity");

    return MakeOceanLoadFor(ocean, fes, *geo, parent);
}

void ReportOceanLoad(const OceanLoadReport& report) {
    if (report.wet_points + report.dry_points == 0) { return; }
    if (!mfem::Mpi::Root()) { return; }
    std::printf("\nOcean load\n");
    std::printf("  water          %.1f kg/m^3\n", report.density);
    std::printf("  wet points     %lld of %lld (%.1f%%)\n", report.wet_points,
                report.wet_points + report.dry_points,
                100.0 * static_cast<double>(report.wet_points) /
                    static_cast<double>(report.wet_points + report.dry_points));
    std::printf("  depth          %.1f m mean, %.1f m worst\n",
                report.mean_depth, report.max_depth);
    std::printf("  added mass     %.4e kg\n", report.added_mass);
}

}  // namespace SEM
