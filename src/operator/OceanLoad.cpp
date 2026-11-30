// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file OceanLoad.cpp
 * @brief Integrating the water column onto the free surface
 */

#include "operator/OceanLoad.hpp"

#include "geo/GeoCoords.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace SEM {

namespace {

[[noreturn]] void Invalid(const std::string& what) {
    throw std::invalid_argument("AddOceanLoad: " + what);
}

/**
 * @brief The density of the model's own ocean, if it has one.
 *
 * Asking the model rather than carrying a constant is what makes this work for
 * a model it was not written against: whatever ocean a model declares is the
 * ocean that gets loaded. Returns zero when the model has no water at the top.
 */
double ModelWaterDensity(const Geo::RadialModel1D& model) {
    const double surface = model.SurfaceRadius();
    for (const Geo::RadialLayer& layer : model.Layers()) {
        // The ocean is a fluid layer reaching the surface.
        if (layer.IsFluid() && std::fabs(layer.r_top - surface) < 1.0) {
            return model.At(0.5 * (layer.r_bottom + layer.r_top)).rho;
        }
    }
    return 0.0;
}

}  // namespace

OceanLoadReport AddOceanLoad(Vector& mass, ParFiniteElementSpace& fes,
                             const Geo::RadialModel1D& model,
                             const OceanLoadOptions& options,
                             Vector* normal) {
    ParMesh* mesh = fes.GetParMesh();
    if (mesh == nullptr) { Invalid("the space has no mesh"); }
    if (mesh->Dimension() != 3) {
        Invalid("the ocean load is a three-dimensional idea; this mesh is not");
    }
    if (options.source == OceanDepthSource::Grid && options.grid == nullptr) {
        Invalid("the depth source is a grid, but none was given");
    }

    MFEM_VERIFY(mass.Size() == fes.GetVSize(),
        "AddOceanLoad: the vector has " << mass.Size()
        << " entries and the space has " << fes.GetVSize()
        << "; it has to be a field on that space to be assembled across ranks");
    if (normal != nullptr) {
        MFEM_VERIFY(fes.GetVDim() == 3 && normal->Size() == fes.GetVSize(),
            "AddOceanLoad: the normal is a three-component field on the space; "
            "got " << normal->Size() << " entries on a space of vdim "
            << fes.GetVDim() << " and size " << fes.GetVSize());
        *normal = 0.0;
    }

    OceanLoadReport report;
    report.density = options.density > 0.0 ? options.density
                                           : ModelWaterDensity(model);
    if (report.density <= 0.0) {
        // Neither the model nor the caller said what the water weighs.
        report.density = 1020.0;
    }

    const double sea_level = model.SurfaceRadius();

    Array<int> dofs;
    Vector shape;
    Vector point(3);
    Vector face_normal(3);
    int surface_elements = 0;

    for (int b = 0; b < mesh->GetNBE(); b++) {
        if (mesh->GetBdrAttribute(b) != options.surface_attribute) { continue; }
        surface_elements++;

        const FiniteElement& fe = *fes.GetBE(b);
        ElementTransformation* trans = mesh->GetBdrElementTransformation(b);
        fes.GetBdrElementDofs(b, dofs);
        shape.SetSize(fe.GetDof());

        // The rule that integrates the mass exactly on this face; the same
        // order the mass matrix itself uses.
        const IntegrationRule& rule =
            IntRules.Get(fe.GetGeomType(), 2 * fe.GetOrder());

        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            trans->SetIntPoint(&ip);
            trans->Transform(ip, point);

            // Depth is measured on the sphere the shells were built on. On a
            // spheroidal mesh the physical radius runs 21 km from pole to
            // equator, five times the depth of the ocean, so this is not a
            // refinement but the difference between an answer and noise.
            Geo::Point3 p{point(0), point(1), point(2)};
            if (options.ellipticity != nullptr) {
                p = options.ellipticity->Remove(p);
            }
            const double radius = Geo::Norm(p);

            double depth = 0.0;
            switch (options.source) {
                case OceanDepthSource::Mesh:
                    // Above sea level there is no water, and a negative depth
                    // would subtract mass -- which the inverse mass then turns
                    // into a larger acceleration, not a smaller one.
                    depth = std::max(0.0, sea_level - radius);
                    break;
                case OceanDepthSource::Constant:
                    depth = options.thickness;
                    break;
                case OceanDepthSource::Grid: {
                    // A node is a direction from the centre, so this latitude
                    // is geocentric; the grid is drawn on a map.
                    const Geo::Spherical s = Geo::CartesianToSpherical(p);
                    const Geo::Latitude lat =
                        Geo::Latitude::Geocentric(90.0 - s.theta * Geo::kRadToDeg);
                    const double lon =
                        Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
                    const double elevation =
                        options.grid->RadiusAt(lat, lon) -
                        options.grid->NominalRadius();
                    depth = std::max(0.0, -elevation);
                    break;
                }
            }

            if (depth < options.min_depth) {
                report.dry_points++;
                continue;
            }
            report.wet_points++;
            report.max_depth = std::max(report.max_depth, depth);
            report.mean_depth += depth;

            const double weight = ip.weight * trans->Weight();
            const double column = report.density * depth * weight;
            report.added_mass += column;

            // The outward unit normal of the face here. A boundary element's
            // orientation says nothing about which side is outside, but the
            // free surface faces away from the centre on any Earth mesh.
            if (normal != nullptr) {
                CalcOrtho(trans->Jacobian(), face_normal);
                double len = face_normal.Norml2();
                if (face_normal * point < 0.0) { len = -len; }
                if (len != 0.0) { face_normal /= static_cast<real_t>(len); }
            }

            fe.CalcShape(ip, shape);
            for (int i = 0; i < dofs.Size(); i++) {
                const int d = dofs[i] < 0 ? -1 - dofs[i] : dofs[i];
                mass(fes.DofToVDof(d, 0)) += static_cast<real_t>(column * shape(i));
                if (normal != nullptr) {
                    for (int c = 0; c < 3; c++) {
                        (*normal)(fes.DofToVDof(d, c)) += static_cast<real_t>(
                            weight * shape(i) * face_normal(c));
                    }
                }
            }
        }
    }

    // The loop above is rank-local: the surface faces around a free-surface
    // node on a partition seam are split between the ranks that share it, so
    // each one has added only its own faces' water. Every caller adds this
    // vector straight into a diagonal mass and then takes the reciprocal, so
    // leaving it unassembled puts a different, too-small ocean on each side of
    // every seam -- and since the inverse mass multiplies the assembled
    // right-hand side elementwise, the two ranks compute different
    // accelerations at the same node from the first step. On one rank it is
    // exact, which is why it did not show. The report below is already
    // reduced; the vector has to mean the same thing.
    {
        ParGridFunction water;
        water.MakeRef(&fes, mass, 0);
        Vector shared(fes.GetTrueVSize());
        water.ParallelAssemble(shared);
        water.SetFromTrueDofs(shared);
        water.HostReadWrite();   // back from a device; the callers read it here
    }

    // The normal, likewise: a seam node's faces are split between ranks, and
    // each rank normalising its own share would give each a different
    // direction at the same node. Assembled first, then made unit length.
    if (normal != nullptr) {
        ParGridFunction n_field;
        n_field.MakeRef(&fes, *normal, 0);
        Vector shared(fes.GetTrueVSize());
        n_field.ParallelAssemble(shared);
        n_field.SetFromTrueDofs(shared);
        n_field.HostReadWrite();  // back from a device, for the element access below
        for (int d = 0; d < fes.GetNDofs(); d++) {
            double len2 = 0.0;
            for (int c = 0; c < 3; c++) {
                const double v = (*normal)(fes.DofToVDof(d, c));
                len2 += v * v;
            }
            if (len2 <= 0.0) { continue; }
            const double inv = 1.0 / std::sqrt(len2);
            for (int c = 0; c < 3; c++) {
                (*normal)(fes.DofToVDof(d, c)) *= static_cast<real_t>(inv);
            }
        }
    }

    // Both questions below are about the whole mesh, and a rank holds a piece
    // of it. A partition that misses the surface entirely is ordinary -- the
    // core of the Earth is several of them -- and answering locally turned
    // that into an abort on those ranks and a report that was one rank's
    // share presented as the total.
    const MPI_Comm comm = fes.GetComm();
    long long local[3] = {static_cast<long long>(surface_elements),
                          report.wet_points, report.dry_points};
    long long total[3] = {0, 0, 0};
    MPI_Allreduce(local, total, 3, MPI_LONG_LONG, MPI_SUM, comm);

    double local_d[2] = {report.added_mass, report.mean_depth};
    double total_d[2] = {0.0, 0.0};
    MPI_Allreduce(local_d, total_d, 2, MPI_DOUBLE, MPI_SUM, comm);

    double deepest = 0.0;
    MPI_Allreduce(&report.max_depth, &deepest, 1, MPI_DOUBLE, MPI_MAX, comm);

    if (total[0] == 0) {
        std::ostringstream oss;
        oss << "no boundary element carries attribute "
            << options.surface_attribute << ", so there is no free surface to "
            << "put an ocean on";
        Invalid(oss.str());
    }

    report.wet_points = total[1];
    report.dry_points = total[2];
    report.added_mass = total_d[0];
    report.max_depth = deepest;
    if (report.wet_points > 0) {
        report.mean_depth = total_d[1] / static_cast<double>(report.wet_points);
    } else if (options.source == OceanDepthSource::Mesh) {
        report.mean_depth = 0.0;
        Invalid("the depth comes from the mesh, but no point of the free "
                "surface lies below sea level -- the mesh carries no "
                "bathymetry. Fit it to one, or take the depth from a grid or "
                "a constant instead");
    }

    return report;
}

}  // namespace SEM
