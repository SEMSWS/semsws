// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CerjanABC.cpp
 * @brief Implementation of Cerjan sponge absorbing boundary condition
 */

#include "operator/damping/CerjanABC.hpp"

#include "geo/ChunkMap.hpp"
#include "operator/Operator.hpp"  // For DampingConfig
#include "config/YamlConfig.hpp"  // For ABCConfig

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>

namespace SEM {
namespace damping {

namespace {

/**
 * @brief Refuse a mesh whose absorbing faces are not on the bounding box.
 *
 * The box sponge measures a signed coordinate from a plane of the global
 * bounding box. That is the distance to the absorbing boundary only
 * when the boundary IS that plane. On anything else -- a tilted floor, relief
 * on an absorbing free surface, the inner shell of a spherical chunk -- the
 * sponge becomes a horizontal slab sitting on the lowest point of the whole
 * mesh, and most of the boundary gets no damping at all. Measured on a floor
 * dropping 0.15 per unit of x, two thirds of it had a taper of exactly 1, and
 * on a coarse mesh the element-centre gate removed the sponge entirely.
 *
 * Nothing said so. The run completed, absorbed nothing along most of its
 * boundary, and the reflections came back as signal.
 *
 * So the assumption is checked rather than assumed. One pass over the boundary
 * elements, one reduction, at setup. A curved chunk wants the chunk sponge
 * (`boundary.absorbing.geometry: spherical`); a tilted or deformed absorbing
 * boundary wants neither and needs a sponge that measures distance to the faces
 * themselves.
 *
 * The tolerance is a fraction of the sponge thickness, because that is what
 * makes the profile wrong: a face off its plane by a hundredth of the sponge
 * shifts the taper there by about a hundredth. Faces are sampled at their
 * nodes, not their centres -- a curved face can have its centre on the plane
 * and its ends far off it.
 */
void VerifyAbsorbingFacesAreOnTheBoundingBox(
    ParFiniteElementSpace& fes, const DampingConfig& config, const char* who)
{
    ParMesh& mesh = *fes.GetParMesh();
    const int dim = mesh.Dimension();

    Vector lo, hi;
    mesh.GetBoundingBox(lo, hi);
    Vector bbmin(lo.Size()), bbmax(hi.Size());
    MPI_Allreduce(lo.GetData(), bbmin.GetData(), lo.Size(),
                  MPITypeMap<real_t>::mpi_type, MPI_MIN, fes.GetComm());
    MPI_Allreduce(hi.GetData(), bbmax.GetData(), hi.Size(),
                  MPITypeMap<real_t>::mpi_type, MPI_MAX, fes.GetComm());

    // attribute -> (axis, which end). The same table SpongeRegion uses below.
    auto axis_of = [dim](int attr, int& axis, bool& at_max) {
        if (dim == 2) {
            switch (attr) {
                case 1: axis = 1; at_max = false; return true;   // bottom
                case 2: axis = 0; at_max = true;  return true;   // right
                case 3: axis = 1; at_max = true;  return true;   // top
                case 4: axis = 0; at_max = false; return true;   // left
                default: return false;
            }
        }
        switch (attr) {
            case 1: axis = 2; at_max = false; return true;   // bottom  z-
            case 2: axis = 1; at_max = false; return true;   // front   y-
            case 3: axis = 0; at_max = true;  return true;   // right   x+
            case 4: axis = 1; at_max = true;  return true;   // back    y+
            case 5: axis = 0; at_max = false; return true;   // left    x-
            case 6: axis = 2; at_max = true;  return true;   // top     z+
            default: return false;
        }
    };

    real_t worst = 0.0;
    int worst_attr = 0;
    Vector pt(dim);
    DenseMatrix pts;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        const int attr = mesh.GetBdrAttribute(b);
        bool wanted = false;
        for (std::size_t i = 0; i < config.attrs.size(); i++) {
            if (config.attrs[i] == attr) { wanted = true; break; }
        }
        if (!wanted) { continue; }
        int axis = 0; bool at_max = false;
        if (!axis_of(attr, axis, at_max)) { continue; }

        ElementTransformation* tr = mesh.GetBdrElementTransformation(b);
        const IntegrationRule& nodes = fes.GetBE(b)->GetNodes();
        tr->Transform(nodes, pts);
        const real_t plane = at_max ? bbmax(axis) : bbmin(axis);
        for (int k = 0; k < pts.Width(); k++) {
            const real_t off = std::abs(pts(axis, k) - plane);
            if (off > worst) { worst = off; worst_attr = attr; }
        }
    }

    real_t worst_all = worst;
    MPI_Allreduce(&worst, &worst_all, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MAX, fes.GetComm());

    real_t thickest = 0.0;
    for (std::size_t i = 0; i < config.abc_lengths.size(); i++) {
        thickest = std::max(thickest, config.abc_lengths[i]);
    }
    if (thickest <= 0.0) { return; }   // nothing to be wrong about

    const real_t tol = 0.01 * thickest;
    if (worst_all > tol) {
        // Thrown rather than MFEM_VERIFY'd: this is a configuration that
        // cannot work, not a broken invariant, and the mesh layer reports
        // those by throwing. Every rank has the same reduced value, so every
        // rank throws.
        std::ostringstream oss;
        oss << who << ": an absorbing face lies " << worst_all << " m off the "
            << "bounding-box plane it is measured from (attribute "
            << worst_attr << "; the sponge is " << thickest
            << " m thick, tolerance " << tol << " m). This sponge measures "
               "depth from the bounding box, so it describes only a boundary "
               "that IS a face of that box. On a tilted floor, on relief that "
               "is an absorbing side, or on the shell of a spherical chunk it "
               "becomes a flat slab resting on the lowest point of the mesh, "
               "and most of the boundary gets no damping at all -- silently, "
               "with the reflections coming back as signal. A curved chunk "
               "wants boundary.absorbing.geometry: spherical; anything else "
               "needs a sponge that measures distance to the faces "
               "themselves, which does not exist yet.";
        throw std::invalid_argument(oss.str());
    }
}

}  // namespace

void PrintCerjanStats(
    const Vector& taper,
    MPI_Comm comm,
    const char* label)
{
    real_t local_min = 1.0;
    real_t local_max = 0.0;

    for (int i = 0; i < taper.Size(); i++) {
        local_min = std::min(local_min, taper(i));
        local_max = std::max(local_max, taper(i));
    }

    real_t global_min, global_max;
    MPI_Allreduce(&local_min, &global_min, 1,
                  MPITypeMap<real_t>::mpi_type, MPI_MIN, comm);
    MPI_Allreduce(&local_max, &global_max, 1,
                  MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);

    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        mfem::out << "  " << label << ":" << std::endl;
        mfem::out << "    Min taper: " << global_min
                  << " (at boundary)" << std::endl;
        mfem::out << "    Max taper: " << global_max
                  << " (interior, should be 1.0)" << std::endl;
    }
}

}  // namespace damping
}  // namespace SEM

namespace SEM {
namespace damping {

namespace {

/// The chunk's placement, recovered from the mesh rather than re-declared.
struct ChunkExtent {
    Geo::Rotation3 rotation;
    Geo::Chunk chunk = Geo::Chunk::AB;
    double half_xi = 0.0;
    double half_eta = 0.0;
    double r_bottom = 0.0;
    double r_top = 0.0;
};

/// Reduce a scalar across ranks.
real_t AllReduce(real_t v, MPI_Op op, MPI_Comm comm) {
    real_t out = v;
    MPI_Allreduce(&v, &out, 1, MPITypeMap<real_t>::mpi_type, op, comm);
    return out;
}

/**
 * @brief Work out where the chunk is from the mesh's own vertices.
 *
 * The mean direction gives the centre; un-rotating by it turns every vertex
 * into chunk coordinates, whose extent gives the half-widths. Two passes,
 * because the mean direction of the vertices is not exactly the centre of
 * their chunk-coordinate range.
 */
ChunkExtent RecoverChunkExtent(ParMesh& mesh, MPI_Comm comm) {
    ChunkExtent ext;

    double sx = 0.0, sy = 0.0, sz = 0.0;
    double r_lo = 1.0e30, r_hi = 0.0;
    for (int v = 0; v < mesh.GetNV(); v++) {
        const real_t* p = mesh.GetVertex(v);
        const double r = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (r <= 0.0) { continue; }
        sx += p[0] / r;
        sy += p[1] / r;
        sz += p[2] / r;
        r_lo = std::min(r_lo, r);
        r_hi = std::max(r_hi, r);
    }
    sx = AllReduce(static_cast<real_t>(sx), MPI_SUM, comm);
    sy = AllReduce(static_cast<real_t>(sy), MPI_SUM, comm);
    sz = AllReduce(static_cast<real_t>(sz), MPI_SUM, comm);
    ext.r_bottom = AllReduce(static_cast<real_t>(r_lo), MPI_MIN, comm);
    ext.r_top = AllReduce(static_cast<real_t>(r_hi), MPI_MAX, comm);

    Geo::Point3 mean = Geo::Normalized(Geo::Point3{sx, sy, sz});

    for (int pass = 0; pass < 2; pass++) {
        const Geo::Spherical s = Geo::CartesianToSpherical(mean);
        const double lat_deg = 90.0 - s.theta * Geo::kRadToDeg;
        const double lon_deg = s.phi * Geo::kRadToDeg;

        // The azimuth, which the vertices' mean direction cannot give: a chunk
        // spun about its own centre has the same centre. Un-rotated without
        // it, the xi_max side (attribute 3) of a chunk built with azimuth g
        // is turned by g about the centre from where xi points, and every
        // lateral distance below would be measured to the wrong side. The
        // side's own faces say where it is; xi_min (5) is opposite, and taking
        // both keeps a chunk whose numbering lacks one of them working.
        const Geo::Rotation3 unspun =
            Geo::Rotation3::Euler(lat_deg, lon_deg, 0.0);
        double ax = 0.0, ay = 0.0;
        Array<int> bv;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            const int attr = mesh.GetBdrAttribute(b);
            if (attr != 3 && attr != 5) { continue; }
            const double sign = (attr == 3) ? 1.0 : -1.0;
            mesh.GetBdrElementVertices(b, bv);
            for (int k = 0; k < bv.Size(); k++) {
                const real_t* p = mesh.GetVertex(bv[k]);
                const Geo::Point3 local =
                    unspun.ApplyTranspose(Geo::Point3{p[0], p[1], p[2]});
                const double r = std::sqrt(local.x * local.x +
                                           local.y * local.y +
                                           local.z * local.z);
                if (r <= 0.0) { continue; }
                ax += sign * local.x / r;
                ay += sign * local.y / r;
            }
        }
        ax = AllReduce(static_cast<real_t>(ax), MPI_SUM, comm);
        ay = AllReduce(static_cast<real_t>(ay), MPI_SUM, comm);
        // Measured from where xi points in an unspun chunk, rather than from
        // an axis written down here: the AB chunk's xi runs along +y.
        const Geo::Point3 xi_dir =
            Geo::ChunkToCartesian(Geo::Chunk::AB, 0.1, 0.0, 1.0);
        const double azimuth_deg =
            (ax * ax + ay * ay > 0.0)
                ? (std::atan2(ay, ax) - std::atan2(xi_dir.y, xi_dir.x)) *
                      Geo::kRadToDeg
                : 0.0;
        ext.rotation = Geo::Rotation3::Euler(lat_deg, lon_deg, azimuth_deg);

        double xi_lo = 1.0e30, xi_hi = -1.0e30;
        double eta_lo = 1.0e30, eta_hi = -1.0e30;
        for (int v = 0; v < mesh.GetNV(); v++) {
            const real_t* p = mesh.GetVertex(v);
            const Geo::Point3 local =
                ext.rotation.ApplyTranspose(Geo::Point3{p[0], p[1], p[2]});
            Geo::Chunk c = Geo::Chunk::AB;
            double xi = 0.0, eta = 0.0, r = 0.0;
            if (!Geo::CartesianToChunk(local, c, xi, eta, r)) { continue; }
            if (c != Geo::Chunk::AB) { continue; }
            xi_lo = std::min(xi_lo, xi);
            xi_hi = std::max(xi_hi, xi);
            eta_lo = std::min(eta_lo, eta);
            eta_hi = std::max(eta_hi, eta);
        }
        xi_lo = AllReduce(static_cast<real_t>(xi_lo), MPI_MIN, comm);
        xi_hi = AllReduce(static_cast<real_t>(xi_hi), MPI_MAX, comm);
        eta_lo = AllReduce(static_cast<real_t>(eta_lo), MPI_MIN, comm);
        eta_hi = AllReduce(static_cast<real_t>(eta_hi), MPI_MAX, comm);

        ext.half_xi = 0.5 * (xi_hi - xi_lo);
        ext.half_eta = 0.5 * (eta_hi - eta_lo);

        if (pass == 0) {
            mean = ext.rotation.Apply(Geo::ChunkToCartesian(
                Geo::Chunk::AB, 0.5 * (xi_lo + xi_hi),
                0.5 * (eta_lo + eta_hi), 1.0));
        }
    }
    return ext;
}

}  // namespace

struct SpongeRegion::Impl {
    bool spherical = false;
    // Cartesian: each active face as the axis it is normal to, which end of
    // the bounding box it is, and the thickness the taper reads for it.
    struct Face { int axis; bool at_max; real_t length; };
    std::vector<Face> faces;
    Vector bbmin, bbmax;
    // Spherical: the chunk and which of its boundaries damp.
    ChunkExtent ext;
    bool xi_lo = false, xi_hi = false, eta_lo = false, eta_hi = false;
    bool inner = false;
    real_t len_xi = 0.0, len_eta = 0.0, len_r = 0.0;
};

SpongeRegion::SpongeRegion(ParMesh& mesh, const DampingConfig& config) {
    auto impl = std::make_shared<Impl>();
    impl->spherical = config.spherical_chunk;
    const auto active = [&](int attr) {
        return std::find(config.attrs.begin(), config.attrs.end(), attr) !=
               config.attrs.end();
    };
    if (impl->spherical) {
        impl->ext = RecoverChunkExtent(mesh, mesh.GetComm());
        impl->inner = active(1);
        impl->eta_lo = active(2);
        impl->xi_hi = active(3);
        impl->eta_hi = active(4);
        impl->xi_lo = active(5);
        impl->len_xi = config.abc_lengths[0];
        impl->len_eta = config.abc_lengths[1];
        impl->len_r = config.abc_lengths[2];
    } else {
        Vector lo, hi;
        mesh.GetBoundingBox(lo, hi);
        impl->bbmin.SetSize(lo.Size());
        impl->bbmax.SetSize(hi.Size());
        MPI_Allreduce(lo.GetData(), impl->bbmin.GetData(), lo.Size(),
                      MPITypeMap<real_t>::mpi_type, MPI_MIN, mesh.GetComm());
        MPI_Allreduce(hi.GetData(), impl->bbmax.GetData(), hi.Size(),
                      MPITypeMap<real_t>::mpi_type, MPI_MAX, mesh.GetComm());
        // The box attribute table, the one the bounding-box check above
        // reads, with the thickness each face takes.
        struct Row { int attr; int axis; bool at_max; };
        static const Row rows2[] = {
            {1, 1, false}, {2, 0, true}, {3, 1, true}, {4, 0, false}};
        static const Row rows3[] = {
            {1, 2, false}, {2, 1, false}, {3, 0, true},
            {4, 1, true},  {5, 0, false}, {6, 2, true}};
        const bool two = mesh.Dimension() == 2;
        const Row* rows = two ? rows2 : rows3;
        const int nrows = two ? 4 : 6;
        for (int i = 0; i < nrows; i++) {
            if (active(rows[i].attr)) {
                impl->faces.push_back({rows[i].axis, rows[i].at_max,
                                       config.abc_lengths[rows[i].axis]});
            }
        }
    }
    impl_ = std::move(impl);
}

void SpongeRegion::AxisDepths(const Vector& x, real_t depth[3]) const {
    const Impl& m = *impl_;
    const auto into = [](double gap, real_t length) {
        if (length <= 0.0 || gap >= length) { return 0.0; }
        return std::max(0.0, std::min(1.0, 1.0 - gap / length));
    };
    double d[3] = {0.0, 0.0, 0.0};
    if (m.spherical) {
        const Geo::Point3 local =
            m.ext.rotation.ApplyTranspose(Geo::Point3{x(0), x(1), x(2)});
        Geo::Chunk c = Geo::Chunk::AB;
        double xi = 0.0, eta = 0.0, r = 0.0;
        if (Geo::CartesianToChunk(local, c, xi, eta, r)) {
            // Lateral: the arc distance to the face, which is the angular gap
            // times the radius -- a metre at depth is worth the same as a
            // metre at the surface, but an angle is not.
            if (m.xi_hi)  { d[0] = std::max(d[0], into((m.ext.half_xi - xi) * r, m.len_xi)); }
            if (m.xi_lo)  { d[0] = std::max(d[0], into((xi + m.ext.half_xi) * r, m.len_xi)); }
            if (m.eta_hi) { d[1] = std::max(d[1], into((m.ext.half_eta - eta) * r, m.len_eta)); }
            if (m.eta_lo) { d[1] = std::max(d[1], into((eta + m.ext.half_eta) * r, m.len_eta)); }
            if (m.inner)  { d[2] = into(r - m.ext.r_bottom, m.len_r); }
        }
    } else {
        for (const Impl::Face& f : m.faces) {
            const double gap = f.at_max ? m.bbmax(f.axis) - x(f.axis)
                                        : x(f.axis) - m.bbmin(f.axis);
            d[f.axis] = std::max(d[f.axis], into(gap, f.length));
        }
    }
    for (int k = 0; k < 3; k++) { depth[k] = static_cast<real_t>(d[k]); }
}

real_t SpongeRegion::Depth(const Vector& x) const {
    real_t d[3];
    AxisDepths(x, d);
    return std::max({d[0], d[1], d[2]});
}

void ComputeCerjanTaper(
    ParFiniteElementSpace& fes,
    const DampingConfig& config,
    int ngll,
    Vector& taper)
{
    const int dim = fes.GetMesh()->Dimension();
    const int ne = fes.GetNE();
    int nodes_per_element = 1;
    for (int k = 0; k < dim; k++) { nodes_per_element *= ngll; }
    const int64_t total = static_cast<int64_t>(ne) * nodes_per_element;
    MFEM_VERIFY(total <= INT_MAX,
                "ComputeCerjanTaper size (" << total << ") exceeds int32 limit.");

    taper.SetSize(static_cast<int>(total));
    taper = 1.0;   // interior: no damping

    // A chunk's lateral faces are planes through the origin and its inner
    // boundary is a sphere; everything else is measured from the bounding box,
    // which describes the boundary only when the boundary is that box.
    if (!config.spherical_chunk) {
        VerifyAbsorbingFacesAreOnTheBoundingBox(fes, config, "ComputeCerjanTaper");
    }
    // Collective: every rank takes part in the region's reductions, including
    // one that holds no elements.
    const SpongeRegion region(*fes.GetParMesh(), config);

    // One strength per axis -- x, y, z, or xi, eta, r on a chunk.
    real_t a2[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < static_cast<int>(config.alpha.size()) && k < 3; k++) {
        const real_t a = std::sqrt(-std::log(1.0 - config.alpha[k] / 100.0));
        a2[k] = a * a;
    }

    DenseMatrix points;
    Vector x;
    for (int e = 0; e < ne; e++) {
        // The element's own nodes, not a GLL quadrature rule over it. Both
        // name the same points on a Gauss-Lobatto H1 space and number them
        // differently -- the rule lexicographically, the element in MFEM's
        // nodal order -- and the caller reads this vector against
        // GetElementVDofs, which is the nodal one. Taking the rule stored a
        // right profile against the wrong node: a permutation of the answer,
        // smooth and bounded and absorbing in the wrong place.
        const IntegrationRule& nodes = fes.GetFE(e)->GetNodes();
        MFEM_VERIFY(nodes.GetNPoints() == nodes_per_element,
                    "ComputeCerjanTaper: element " << e << " has "
                    << nodes.GetNPoints() << " nodes, not ngll^dim = "
                    << nodes_per_element);
        // All of an element's nodes in one transformation: fetching it per
        // node rebuilds the element's point matrix every time.
        fes.GetElementTransformation(e)->Transform(nodes, points);

        for (int j = 0; j < nodes_per_element; j++) {
            points.GetColumnReference(j, x);
            real_t d[3];
            region.AxisDepths(x, d);
            // The strongest of the per-axis tapers, which is a corner's.
            real_t value = 1.0;
            for (int k = 0; k < 3; k++) {
                if (d[k] > 0.0) { value = std::min(value, std::exp(-a2[k] * d[k] * d[k])); }
            }
            taper(static_cast<int64_t>(e) * nodes_per_element + j) = value;
        }
    }
}

DampingConfig SpongeConfigFor(const ABCConfig& abc, const std::vector<int>& attrs,
                              int dim) {
    if (attrs.empty()) { return DampingConfig(); }
    DampingConfig config(std::vector<real_t>(dim, abc.thickness),
                         std::vector<real_t>(dim, abc.alpha), attrs);
    config.spherical_chunk = abc.spherical_chunk;
    return config;
}

}  // namespace damping
}  // namespace SEM
