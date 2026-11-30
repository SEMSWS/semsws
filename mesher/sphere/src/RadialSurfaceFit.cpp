// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialSurfaceFit.cpp
 * @brief Tapering mesh shells onto non-spherical surfaces
 */

#include "mesher/sphere/RadialSurfaceFit.hpp"

#include "geo/GeoCoords.hpp"
#include "mesher/sphere/ChunkMesh.hpp"
#include "mesher/common/Taper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

[[noreturn]] void Invalid(const std::string& message) {
    throw std::invalid_argument("FitMeshToSurface: " + message);
}


/// Node radius and direction, from the byNODES nodal grid function.
struct NodeGeometry {
    Geo::Point3 direction;
    double radius = 0.0;   ///< on the sphere the shells were built at
};

/**
 * @brief Where a node is, in the coordinates the shells were defined in.
 *
 * On a spheroidal mesh the physical radius of a surface node runs from 6357 km
 * at the pole to 6378 at the equator, so testing it against a shell radius
 * finds almost nothing: fitting a whole chunk this way picked up two nodes out
 * of nine thousand. The shell is a sphere in the coordinates the mesh was
 * built in, and that is where the test belongs.
 */
NodeGeometry ReadNode(const Vector& x, int i, int n,
                      const Geo::EllipticityModel* ellipticity) {
    Geo::Point3 p{x(i), x(i + n), x(i + 2 * n)};
    if (ellipticity != nullptr) { p = ellipticity->Remove(p); }
    NodeGeometry g;
    g.radius = Geo::Norm(p);
    g.direction = g.radius > 0.0
                      ? Geo::Point3{p.x / g.radius, p.y / g.radius,
                                    p.z / g.radius}
                      : Geo::Point3{0.0, 0.0, 1.0};
    return g;
}

/**
 * @brief A vertex's position, read out of a nodal vector.
 *
 * `Mesh::GetVertex` returns the linear vertex array, which is not the same
 * object as the nodes of a curved mesh and is not what an earlier fit moved.
 * Reading the vertex out of the nodal vector says which frame it is in, which
 * is the whole point here.
 *
 * An H1 space numbers its vertex degrees of freedom first and one per vertex,
 * so the vertex index is the dof index. Asserted rather than assumed.
 */
Geo::Point3 VertexOf(const Mesh& mesh, const Vector& nodes, int v) {
    const int n = nodes.Size() / 3;
    MFEM_ASSERT(mesh.GetNV() <= n, "more vertices than nodal dofs");
    (void)mesh;
    return Geo::Point3{nodes(v), nodes(v + n), nodes(v + 2 * n)};
}

/**
 * @brief How much of a shell's relief the taper gives a node.
 *
 * @param r  the node's radius in the mesh as built -- see
 *           `SurfaceFitOptions::reference_nodes` for why not the current one.
 *
 * One formula, because the reach-versus-room refusal has to predict what the
 * taper will do and the two drifting apart is how that refusal starts either
 * refusing feasible fits or passing impossible ones. It is the box mesher's
 * too (mesher/common/Taper.hpp), along z instead of the radius.
 */
double TaperGamma(double r, double r_shell, double taper_depth,
                  double taper_above) {
    return mesher::common::TaperShare(r, r_shell, taper_depth, taper_above);
}

/**
 * @brief Put a point back where the mesh actually lives.
 *
 * The direction and radius a node is reasoned about in are spherical, because
 * that is where the shells are; the mesh itself is on the spheroid. Building a
 * target position without this step asks every node to move to where it would
 * be on a sphere, which on a whole chunk is a fit error of four kilometres
 * that no amount of optimising removes.
 */
Geo::Point3 Physical(const Geo::Point3& direction, double radius,
                     const Geo::EllipticityModel* ellipticity) {
    Geo::Point3 p{direction.x * radius, direction.y * radius,
                  direction.z * radius};
    if (ellipticity != nullptr) { p = ellipticity->Apply(p); }
    return p;
}

/// The surface radius in the direction of a node.
double TargetRadius(const RadialSurface& surface, const Geo::Point3& d) {
    // A node is a direction from the centre, so the latitude that falls out of
    // it is geocentric.
    const Geo::Spherical s = Geo::CartesianToSpherical(d);
    const Geo::Latitude lat =
        Geo::Latitude::Geocentric(90.0 - s.theta * Geo::kRadToDeg);
    const double lon = Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
    return surface.RadiusAt(lat, lon);
}

}  // namespace

double HarmonicRadialSurface::RadiusAt(Latitude lat, double lon_deg) const {
    // A spherical harmonic is a function of the direction, so this one wants
    // the geocentric angle and not the map's.
    const double colatitude = (90.0 - lat.Geocentric()) * Geo::kDegToRad;
    double value = std::cos(degree_lat_ * colatitude);
    if (degree_lon_ != 0) {
        value *= std::cos(degree_lon_ * lon_deg * Geo::kDegToRad);
    }
    return nominal_ + amplitude_ * value;
}

double SurfaceSagFromTarget(Mesh& mesh, const RadialSurface& surface,
                            const Geo::EllipticityModel* ellipticity,
                            int surface_attribute, double* worst_lat_deg,
                            double* worst_lon_deg, double* mean) {
    if (mesh.GetNodes() == nullptr) { return 0.0; }
    const int order = mesh.GetNodes()->FESpace()->GetMaxElementOrder();

    double worst = 0.0;
    double sum = 0.0;
    long long points = 0;
    int faces = 0;
    Vector point(3);
    for (int b = 0; b < mesh.GetNBE(); b++) {
        if (mesh.GetBdrAttribute(b) != surface_attribute) { continue; }
        faces++;
        ElementTransformation* trans = mesh.GetBdrElementTransformation(b);

        // Denser than the geometry, because the whole point is to look where
        // the geometry's own nodes are not. A rule of twice the order puts
        // points between every pair of them.
        const IntegrationRule& rule =
            IntRules.Get(trans->GetGeometryType(), 2 * order + 2);
        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            trans->SetIntPoint(&ip);
            trans->Transform(ip, point);

            Geo::Point3 p{point(0), point(1), point(2)};
            if (ellipticity != nullptr) { p = ellipticity->Remove(p); }
            const double radius = Geo::Norm(p);
            if (radius <= 0.0) { continue; }
            const Geo::Point3 direction{p.x / radius, p.y / radius,
                                        p.z / radius};
            const double departure =
                std::fabs(radius - TargetRadius(surface, direction));
            sum += departure;
            points++;
            if (departure > worst) {
                worst = departure;
                const Geo::Spherical s = Geo::CartesianToSpherical(direction);
                if (worst_lat_deg != nullptr) {
                    *worst_lat_deg = 90.0 - s.theta * Geo::kRadToDeg;
                }
                if (worst_lon_deg != nullptr) {
                    *worst_lon_deg =
                        Geo::NormalizeLongitude(s.phi * Geo::kRadToDeg);
                }
            }
        }
    }
    // Nothing measured is not the same as nothing found: a zero here would
    // read as a surface that sits exactly where it was asked to.
    if (mean != nullptr) {
        *mean = points > 0 ? sum / static_cast<double>(points) : 0.0;
    }
    return faces > 0 ? worst : -1.0;
}

SurfaceFitReport FitMeshToSurface(Mesh& mesh, const RadialSurface& surface,
                                  const SurfaceFitOptions& options) {
    if (mesh.GetNodes() == nullptr) {
        Invalid("the mesh has no nodes; call SetCurvature first");
    }

    FiniteElementSpace* fes =
        const_cast<FiniteElementSpace*>(mesh.GetNodalFESpace());
    if (fes->GetOrdering() != Ordering::byNODES) {
        Invalid("the nodal space must be ordered byNODES");
    }

    if (options.taper_depth <= 0.0) {
        Invalid("the taper is switched off, so nothing would place "
                "the surface; set taper_depth");
    }

    GridFunction* x = mesh.GetNodes();
    const int n = fes->GetNDofs();

    // Which nodes are where is a statement about the mesh as designed, and the
    // mesh currently in hand is that one only for the first fit. Everything
    // below that identifies a shell or measures a distance from one reads this
    // frame; the displacement is applied to `*x`, so earlier fits are kept.
    // See `SurfaceFitOptions::reference_nodes` for what reading the current
    // frame cost.
    const Vector& as_built =
        options.reference_nodes != nullptr ? *options.reference_nodes : *x;
    if (options.reference_nodes != nullptr) {
        MFEM_VERIFY(as_built.Size() == x->Size(),
            "reference_nodes has " << as_built.Size()
            << " entries and this mesh's nodes have " << x->Size()
            << "; it has to be the same mesh, before it was fitted");
    }

    // ---- which nodes sit on the shell being moved -------------------------
    Array<bool> marker(n);
    marker = false;
    int fitted = 0;
    for (int i = 0; i < n; i++) {
        const NodeGeometry g = ReadNode(as_built, i, n, options.ellipticity);
        if (std::fabs(g.radius - surface.NominalRadius()) <=
            options.shell_tolerance) {
            marker[i] = true;
            fitted++;
        }
    }
    if (fitted == 0) {
        std::ostringstream oss;
        oss << "no node lies within " << options.shell_tolerance
            << " m of radius " << surface.NominalRadius()
            << " m, so there is no shell to fit";
        Invalid(oss.str());
    }

    // Hold the inner shell, so that deforming the surface cannot drag the
    // bottom of the domain with it. The lateral faces are left free unless
    // asked for: they are planes through the origin, so the radial motion the
    // taper applies keeps nodes on them, and freezing them would kink the
    // mesh at the chunk edges instead of holding it.
    //
    // Named explicitly rather than as "everything that is not the free
    // surface": `MarkBandInterfaces` runs before `SetCurvature` in both mesh
    // builders and adds boundary elements on the Moho, the 660 and the
    // core-mantle boundary with attributes past `kChunkSurface`. Pinning those
    // is the case the comment above says must not happen, applied to an
    // interface instead of an edge.
    Array<bool> held(n);
    held = false;
    {
        Array<int> dofs;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            const int attr = mesh.GetBdrAttribute(b);
            const bool hold =
                (attr == kChunkInner) ||
                (options.freeze_lateral_faces &&
                 attr >= kChunkEtaMin && attr <= kChunkXiMin);
            if (!hold) { continue; }
            fes->GetBdrElementDofs(b, dofs);
            for (int k = 0; k < dofs.Size(); k++) {
                const int d = dofs[k] < 0 ? -1 - dofs[k] : dofs[k];
                if (!marker[d]) { held[d] = true; }
            }
        }
        // An interface the taper carries is not held. The taper moves a whole
        // element coherently, so the interface stays a surface -- it just
        // stops being a sphere, which is the point. Holding it instead pins
        // one shell while the nodes a few kilometres above it move by the
        // full relief, and they cross: a 15 km crustal element with 7.7 km of
        // ocean above it turns inside out.
    }

    // ---- can the surface fit between its neighbours at all? ---------------
    // The failure this catches is not subtle in hindsight but MFEM reports it
    // only as an inverted element after the taper, which says nothing about
    // why: a Moho nominally at 24 km depth cannot carry 45 km of relief
    // because it would surface. Check the reach against the nearest shells
    // above and below, found from the mesh itself.
    {
        double reach_up = 0.0, reach_down = 0.0;
        for (int i = 0; i < n; i++) {
            if (!marker[i]) { continue; }
            const NodeGeometry g = ReadNode(as_built, i, n, options.ellipticity);
            const double offset =
                TargetRadius(surface, g.direction) -
                surface.NominalRadius();
            reach_up = std::max(reach_up, offset);
            reach_down = std::max(reach_down, -offset);
        }

        // Room is measured to the nearest *element* shell, so vertices rather
        // than nodes. A high-order node inside an element is not an interface;
        // counting it would report a 9.4 km gap as 2.6 km on an order-3 mesh
        // and refuse fits that are perfectly feasible.
        //
        // Both sides in the designed frame: `reach` is from the nominal
        // radius, so `room` is the designed gap. Room lost to earlier fits is
        // caught after the taper by the inverted-element count.
        double above = std::numeric_limits<double>::max();
        double below = std::numeric_limits<double>::max();
        for (int v = 0; v < mesh.GetNV(); v++) {
            Geo::Point3 q = VertexOf(mesh, as_built, v);
            if (options.ellipticity != nullptr) {
                q = options.ellipticity->Remove(q);
            }
            const double radius = Geo::Norm(q);
            const double d = radius - surface.NominalRadius();
            if (d > options.shell_tolerance) { above = std::min(above, d); }
            if (d < -options.shell_tolerance) { below = std::min(below, -d); }
        }

        // What closes the gap is the RELATIVE motion, not the reach. The taper
        // moves the neighbouring shell too -- that is what it is for -- so
        // comparing the full reach against the room refuses fits that cannot
        // cross anything. A Moho with 10.1 km of relief and a shell 6.4 km
        // above it looks impossible and is not: the taper gives that shell 70
        // per cent of the same relief, so the gap closes by 3.0 km.
        const double r_shell = surface.NominalRadius();
        const auto check = [&](double reach, double room, double neighbour,
                               const char* side) {
            if (room == std::numeric_limits<double>::max()) { return; }
            const double shared = TaperGamma(neighbour, r_shell,
                                             options.taper_depth,
                                             options.taper_above);
            const double closing = reach * (1.0 - shared);
            if (closing < room) { return; }
            std::ostringstream oss;
            oss << "the surface reaches " << reach / 1000.0 << " km " << side
                << " its nominal radius and the next shell " << side
                << " is " << room / 1000.0 << " km away, which the taper "
                << "carries " << 100.0 * shared << " per cent of the way, so "
                << "the gap closes by " << closing / 1000.0
                << " km and the fit would cross it. Move the shell to a "
                << "nominal radius with room on both sides -- this is why "
                << "SPECFEM places its crustal interface at 40 km depth "
                << "rather than at PREM's 24.4 km";
            Invalid(oss.str());
        };
        check(reach_up, above, r_shell + above, "above");
        check(reach_down, below, r_shell - below, "below");
    }

    SurfaceFitReport report;
    report.fitted_nodes = fitted;

    // Fit error, measured directly rather than through the solver: the
    // distance from each marked node to the surface along its own direction.
    const auto measure = [&](double& err_max, double& err_avg) {
        err_max = 0.0;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            if (!marker[i]) { continue; }
            // Where the node actually is: this is the error of the fit, not a
            // statement about the design.
            const NodeGeometry g = ReadNode(*x, i, n, options.ellipticity);
            const double e =
                std::fabs(g.radius -
                          TargetRadius(surface, g.direction));
            err_max = std::max(err_max, e);
            sum += e;
        }
        err_avg = sum / fitted;
    };

    measure(report.fit_error_max_before, report.fit_error_avg_before);

    // ---- SPECFEM's taper ---------------------------------------------------
    // gamma runs from zero at the taper depth to one at the shell, so each
    // element between them takes a share of the relief rather than the
    // outermost one taking all of it.
    {
        const double r_shell = surface.NominalRadius();
        const double r_taper = r_shell - options.taper_depth;
        for (int i = 0; i < n; i++) {
            if (held[i]) { continue; }
            // How much of the relief this node takes is a property of where it
            // sits in the mesh as designed. Read from where it currently is,
            // the falling limb stops dying out at the shell above as soon as
            // that shell has been fitted anywhere below its nominal radius --
            // which under an ocean is everywhere.
            const NodeGeometry ref =
                ReadNode(as_built, i, n, options.ellipticity);
            const NodeGeometry g = ReadNode(*x, i, n, options.ellipticity);
            if (ref.radius <= r_taper) { continue; }

            const double gamma = TaperGamma(ref.radius, r_shell,
                                            options.taper_depth,
                                            options.taper_above);
            // What earlier fits already did to this node. Without subtracting
            // it the shell lands at `target + prior` instead of at `target`,
            // because the displacement is a step from the NOMINAL radius.
            // Zero on a mesh nothing has fitted.
            const double prior = g.radius - ref.radius;
            const double offset =
                TargetRadius(surface, g.direction) - r_shell - prior;
            const double moved = g.radius + gamma * offset;
            const Geo::Point3 p =
                Physical(g.direction, moved, options.ellipticity);
            (*x)(i) = static_cast<real_t>(p.x);
            (*x)(i + n) = static_cast<real_t>(p.y);
            (*x)(i + 2 * n) = static_cast<real_t>(p.z);
        }
        mesh.NodesUpdated();
    }

    measure(report.fit_error_max_after, report.fit_error_avg_after);
    {
        const ChunkMeshQuality after = InspectChunkMesh(mesh, /*full=*/true);
        report.skew_after = after.max_skew_deviation;
        report.min_jacobian_after = after.min_jacobian;
        report.inverted_after = after.inverted_elements;
    }

    return report;
}

}  // namespace mesher::sphere
