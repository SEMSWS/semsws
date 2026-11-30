// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/box/ElevationFit.hpp"

#include "mesher/common/Taper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace mesher::box {

namespace {

/// Share of the relief a node at height `z` takes, for a surface at `level`.
///
/// The rule both meshers share (mesher/common/Taper.hpp), with one difference
/// kept here: with no falling limb (`above` zero) a node over the surface does
/// not move at all, where the shared rule gives it the full share. For the free
/// surface the two agree, since no node is over it.
real_t Gamma(real_t z, real_t level, real_t below, real_t above) {
    if (z > level && above <= 0.0) return 0.0;
    return mesher::common::TaperShare(z, level, below, above);
}

/// Smallest Jacobian determinant over the mesh, at every GLL node.
///
/// The same computation `src/tools/evaluate_mesh.cpp` does, on purpose: the two
/// answer the same question and agreeing with the tool that reports mesh
/// quality is worth more than sharing an implementation across the library
/// boundary the mesher exists on the other side of.
///
/// Sampled at nodes rather than inferred from the corners.
/// `CheckElementOrientation` looks at the element centre alone and cannot
/// repair a hexahedron anyway -- its fix branch for that case is empty -- so an
/// element folded between its nodes would reach the solver intact.
///
/// The order here is the *geometry's*, not a field's: the determinant is a
/// property of the mapping, and the mapping is what the nodal space describes.
real_t MinDetJ(mfem::Mesh& mesh) {
    const int order = mesh.GetNodalFESpace()->GetMaxElementOrder();
    mfem::IntegrationRules gll_rules(0, mfem::Quadrature1D::GaussLobatto);
    mfem::DenseMatrix jacobian;
    real_t worst = std::numeric_limits<real_t>::max();
    for (int e = 0; e < mesh.GetNE(); ++e) {
        const mfem::Geometry::Type geom = mesh.GetElementBaseGeometry(e);
        const mfem::IntegrationRule& ir =
            gll_rules.Get(geom, 2 * order - 1);
        for (int q = 0; q < ir.GetNPoints(); ++q) {
            const mfem::IntegrationPoint& ip = ir.IntPoint(q);
            mesh.GetElementJacobian(e, jacobian, &ip);
            worst = std::min(worst, jacobian.Det());
        }
    }
    return worst;
}

}  // namespace

std::string FitSurfaces(mfem::Mesh& mesh, std::vector<SurfaceFit> surfaces,
                        std::vector<SurfaceFitReport>& reports) {
    reports.clear();
    if (mesh.GetNodes() == nullptr) {
        return "FitSurfaces needs a mesh with nodes: a straight-sided mesh has "
               "no degrees of freedom between its corners, so fitting relief "
               "into it would be a fiction. Build at geometry order 2 or more.";
    }

    // Deepest first. A shallow surface fitted before a deep one would have its
    // nodes displaced again by the deep taper.
    std::sort(surfaces.begin(), surfaces.end(),
              [](const SurfaceFit& a, const SurfaceFit& b) {
                  return a.level < b.level;
              });

    mfem::GridFunction& nodes = *mesh.GetNodes();
    const mfem::FiniteElementSpace& fes = *mesh.GetNodalFESpace();
    const int dim = mesh.Dimension();
    const int ndof = fes.GetNDofs();
    const int zc = dim - 1;

    for (const SurfaceFit& s : surfaces) {
        SurfaceFitReport rep;
        rep.note = s.name;
        if (s.taper_depth <= 0.0) {
            return "surface '" + s.name + "' needs a positive taper_depth";
        }

        // Node coordinates live in the nodal GridFunction, reached through the
        // FE space so the ordering (byVDIM or byNODES) does not matter here.
        std::vector<real_t> xy(dim);
        const real_t surface_eps =
            1e-9 * std::max(real_t(1.0), std::fabs(s.level) + s.taper_depth);
        for (int d = 0; d < ndof; ++d) {
            for (int c = 0; c < dim; ++c) {
                xy[c] = nodes(fes.DofToVDof(d, c));
            }
            const real_t z = xy[zc];
            const real_t g = Gamma(z, s.level, s.taper_depth, s.taper_above);
            if (g == 0.0) continue;

            const real_t h = s.grid.At(xy[0], dim == 3 ? xy[1] : real_t(0.0));
            const real_t move = g * h;
            if (move == 0.0) continue;
            nodes(fes.DofToVDof(d, zc)) = z + move;
            rep.nodes_moved++;
            rep.largest_move = std::max(rep.largest_move, std::fabs(move));

            // A node that started on the surface has gamma exactly one, so it
            // lands exactly on the data. Recording how far it actually ended
            // from it is what checks that -- a taper whose peak had drifted off
            // the surface would still move nodes and still look plausible.
            if (std::fabs(z - s.level) <= surface_eps) {
                rep.worst_fit_error = std::max(
                    rep.worst_fit_error,
                    std::fabs((z + move) - (s.level + h)));
            }
        }

        // The nodes moved in place, so the cached geometric factors are stale.
        // Nothing calls this for us: SetNodes and Transform do, mutating the
        // GridFunction directly does not.
        mesh.NodesUpdated();

        rep.min_detJ = MinDetJ(mesh);

        // The surface as the computation will see it. A node that started on
        // the surface had gamma exactly one, so it now sits at level + h; that
        // identity is what finds them again without having kept a list.
        rep.point_stride = dim;
        for (int d = 0; d < ndof; ++d) {
            for (int c = 0; c < dim; ++c) {
                xy[c] = nodes(fes.DofToVDof(d, c));
            }
            const real_t want = s.level +
                s.grid.At(xy[0], dim == 3 ? xy[1] : real_t(0.0));
            if (std::fabs(xy[zc] - want) > surface_eps) continue;
            for (int c = 0; c < dim; ++c) rep.surface_points.push_back(xy[c]);
        }

        std::ostringstream note;
        real_t lo, hi;
        s.grid.Range(lo, hi);
        note << s.name << ": relief " << lo << " to " << hi << " m, "
             << rep.nodes_moved << " nodes moved, largest " << rep.largest_move
             << " m, min detJ " << rep.min_detJ;
        rep.note = note.str();
        reports.push_back(rep);

        // Reported after the note, so a caller printing the reports sees how
        // far the fit got before it failed.
        if (rep.min_detJ <= 0.0) {
            std::ostringstream err;
            err << "fitting surface '" << s.name << "' inverted an element "
                   "(min detJ = " << rep.min_detJ << "). The relief is too "
                   "steep for the taper depth, or the taper reaches past the "
                   "surface below it.";
            return err.str();
        }
    }
    return {};
}

std::vector<real_t> SampleFittedSurface(mfem::Mesh& mesh, const SurfaceFit& s,
                                        int samples_per_element) {
    MFEM_VERIFY(mesh.GetNodes() != nullptr,
                "SampleFittedSurface needs a mesh with nodes");
    MFEM_VERIFY(samples_per_element >= 2,
                "need at least the two ends of each face");
    const int dim = mesh.Dimension();
    const int zc = dim - 1;
    const real_t eps =
        1e-6 * std::max(real_t(1.0), std::fabs(s.level) + s.taper_depth);

    std::vector<real_t> out;
    mfem::IsoparametricTransformation T;
    mfem::IntegrationPoint ip;
    mfem::Vector p(dim);

    // A surface here is a level set of the vertical coordinate, so the element
    // faces lying on it are the reference faces at w = 0 and w = 1. The lateral
    // ones run up and down and cannot be on it. Deforming the element does not
    // change which reference face maps where.
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementTransformation(e, &T);
        for (int face_w : {0, 1}) {
            // Is this face on the surface? Ask at its centre, once.
            const real_t w = static_cast<real_t>(face_w);
            if (dim == 2) ip.Set2(0.5, w); else ip.Set3(0.5, 0.5, w);
            T.SetIntPoint(&ip);
            T.Transform(ip, p);
            const real_t want = s.level +
                s.grid.At(p(0), dim == 3 ? p(1) : real_t(0.0));
            if (std::fabs(p(zc) - want) > eps) continue;

            const int n = samples_per_element;
            if (dim == 2) {
                for (int k = 0; k < n; ++k) {
                    ip.Set2(static_cast<real_t>(k) / (n - 1), w);
                    T.SetIntPoint(&ip);
                    T.Transform(ip, p);
                    out.push_back(p(0));
                    out.push_back(p(1));
                }
            } else {
                for (int b = 0; b < n; ++b) {
                    for (int a = 0; a < n; ++a) {
                        ip.Set3(static_cast<real_t>(a) / (n - 1),
                                static_cast<real_t>(b) / (n - 1), w);
                        T.SetIntPoint(&ip);
                        T.Transform(ip, p);
                        out.push_back(p(0));
                        out.push_back(p(1));
                        out.push_back(p(2));
                    }
                }
            }
        }
    }
    return out;
}

real_t FilterWidthForSurface(mfem::Mesh& mesh, real_t level,
                             real_t points_per_wavelength,
                             real_t* width_out, real_t* node_spacing_out) {
    MFEM_VERIFY(mesh.GetNodes() != nullptr,
                "FilterWidthForSurface needs a mesh with nodes");
    const mfem::FiniteElementSpace& fes = *mesh.GetNodalFESpace();
    const int order = fes.GetMaxElementOrder();
    const int dim = mesh.Dimension();
    const int zc = dim - 1;

    // The gap comes from the basis, so changing the geometry order changes the
    // filter with no constant edited anywhere.
    const real_t* gll =
        mfem::poly1d.GetPoints(order, mfem::BasisType::GaussLobatto);
    real_t max_gap = 0.0;
    for (int i = 1; i <= order; ++i) {
        max_gap = std::max(max_gap, gll[i] - gll[i - 1]);
    }
    if (max_gap <= 0.0) max_gap = 1.0 / std::max(1, order);

    // The mean lateral width of the elements touching the surface.
    //
    // Mean rather than widest: taking the widest lets one outlier decide the
    // filter for the whole surface, and smooth away relief the rest of the mesh
    // could have carried. For the meshes this mesher builds the two coincide --
    // a surface's elements are all the same width laterally, since a doubling
    // consumes whole element rows and never sits on the surface itself -- so
    // the choice only shows if lateral resolution ever varies along a surface.
    //
    // Elements are found by their own extent rather than by a boundary
    // attribute, because an internal interface -- a seafloor -- carries no
    // boundary attribute at all.
    const real_t eps = 1e-6 * std::max(real_t(1.0), std::fabs(level));
    real_t width_sum = 0.0;
    int touching = 0;
    mfem::Array<int> verts;
    for (int e = 0; e < mesh.GetNE(); ++e) {
        mesh.GetElementVertices(e, verts);
        real_t zlo = mesh.GetVertex(verts[0])[zc];
        real_t zhi = zlo;
        real_t xlo = mesh.GetVertex(verts[0])[0], xhi = xlo;
        real_t ylo = 0.0, yhi = 0.0;
        if (dim == 3) { ylo = yhi = mesh.GetVertex(verts[0])[1]; }
        for (int v = 1; v < verts.Size(); ++v) {
            const real_t* p = mesh.GetVertex(verts[v]);
            zlo = std::min(zlo, p[zc]); zhi = std::max(zhi, p[zc]);
            xlo = std::min(xlo, p[0]);  xhi = std::max(xhi, p[0]);
            if (dim == 3) { ylo = std::min(ylo, p[1]); yhi = std::max(yhi, p[1]); }
        }
        if (std::fabs(zlo - level) > eps && std::fabs(zhi - level) > eps) {
            continue;   // does not touch the surface
        }
        const real_t w = (dim == 3) ? std::max(xhi - xlo, yhi - ylo)
                                    : (xhi - xlo);
        width_sum += w;
        ++touching;
    }
    MFEM_VERIFY(touching > 0,
                "no element touches the surface at z = " << level);
    const real_t width = width_sum / touching;
    if (width_out) *width_out = width;

    // What the geometry's nodes are spaced at, and so the shortest thing they
    // can carry.
    const real_t spacing = max_gap * width;
    if (node_spacing_out) *node_spacing_out = spacing;

    const real_t lambda = points_per_wavelength * spacing;

    // What "removed" means. Not a setting: moving it moves the wavelength that
    // survives, which is what points_per_wavelength already says.
    constexpr real_t kResidual = 0.01;
    return std::sqrt(std::log(1.0 / kResidual)) / (M_PI * std::sqrt(2.0)) *
           lambda;
}

std::vector<char> DryColumns(const ElevationGrid& raw, real_t thickness,
                             real_t x0, real_t sx, int nx) {
    std::vector<char> dry(static_cast<std::size_t>(std::max(nx, 0)), 0);
    for (int u = 0; u < nx; ++u) {
        const real_t xc = x0 + (static_cast<real_t>(u) + 0.5) / nx * sx;
        dry[u] = (thickness - raw.At(xc) <= 0.0) ? 1 : 0;
    }
    return dry;
}

std::string ShapeShoreline(ElevationGrid& grid, const std::vector<char>& dry,
                           real_t x0, real_t sx, real_t thickness,
                           real_t min_thickness) {
    MFEM_VERIFY(grid.Ny() == 1,
                "ShapeShoreline takes the 1D profile of a 2D mesh");
    MFEM_VERIFY(!dry.empty(), "ShapeShoreline needs the band's columns");
    MFEM_VERIFY(min_thickness > 0.0 && min_thickness < thickness,
                "min_thickness must lie strictly between 0 and the band "
                "thickness, got " << min_thickness << " of " << thickness);

    // The sea is the union of the wet columns, edges included: a node on the
    // edge between a wet and a dry column is the foot of the step, and has to
    // keep min_thickness of water like every other node under the sea.
    const int nx = static_cast<int>(dry.size());
    const real_t w = sx / nx;
    std::vector<std::pair<real_t, real_t>> sea;     // [x_lo, x_hi], merged
    for (int u = 0; u < nx; ++u) {
        if (dry[u]) { continue; }
        const real_t lo = x0 + u * w, hi = x0 + (u + 1) * w;
        if (!sea.empty() && u > 0 && !dry[u - 1]) { sea.back().second = hi; }
        else { sea.emplace_back(lo, hi); }
    }
    // Distance from x to the sea; zero inside it.
    auto distance = [&](real_t x) {
        real_t d = std::numeric_limits<real_t>::infinity();
        for (const auto& r : sea) {
            if (x >= r.first && x <= r.second) { return real_t(0.0); }
            d = std::min(d, std::min(std::fabs(x - r.first),
                                     std::fabs(x - r.second)));
        }
        return d;
    };

    const int n = grid.Nx();
    int clamped = 0, land = 0;
    std::vector<real_t> out(n);
    for (int i = 0; i < n; ++i) {
        const real_t x = grid.X0() + i * grid.Dx();
        const real_t h = grid.At(x);
        const real_t d = distance(x);
        if (d == 0.0) {
            // At least min_thickness of water, wherever there is water.
            const real_t cap = thickness - min_thickness;
            if (h > cap) { ++clamped; }
            out[i] = std::min(h, cap);
        } else {
            // Under land the band base is only a mesh line inside rock. It
            // leaves the shore at min_thickness and goes back down at 45
            // degrees, so the rock elements there are not as thin as the
            // thinnest water.
            ++land;
            out[i] = thickness - std::min(thickness, min_thickness + d);
        }
    }
    grid.Set(std::move(out), n, 1, grid.Dx(), grid.Dy(), grid.X0(), grid.Y0());

    std::ostringstream note;
    note << land << " of " << n << " samples are under land; " << clamped
         << " under the sea raised to leave " << min_thickness << " m of water";
    return note.str();
}

}  // namespace mesher::box
