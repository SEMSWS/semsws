// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeoWavefieldWriter.cpp
 * @brief Implementation of GeoWavefieldWriter
 */

#include "io/GeoWavefieldWriter.hpp"
#include "util/Directories.hpp"
#include "io/DivCurl.hpp"
#include "util/SurfaceProjector.hpp"
#include "geo/GeoTransform.hpp"

#include <cerrno>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <sys/stat.h>

namespace SEM {

namespace {

constexpr double kDeg = M_PI / 180.0;

Geo::Point3 VScale(const Geo::Point3& p, double s) { return {p.x * s, p.y * s, p.z * s}; }
Geo::Point3 VAdd(const Geo::Point3& a, const Geo::Point3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
Geo::Point3 VCross(const Geo::Point3& a, const Geo::Point3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double VDot(const Geo::Point3& a, const Geo::Point3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
Geo::Point3 VUnit(const Geo::Point3& p) {
    const double n = std::sqrt(VDot(p, p));
    return n > 0 ? VScale(p, 1.0 / n) : p;
}

/// Depths tried below `first`, shallowest first. The last one is deeper than
/// the deepest trench, so a point over any ocean lands on its floor.
const double kExtraDepths[] = {0.0, 500.0, 1000.0, 2000.0, 4000.0,
                               6000.0, 8000.0, 11500.0};

}  // anonymous namespace

GeoWavefieldWriter::GeoWavefieldWriter(const std::string& output_dir,
                                       int interval, const Options& opts,
                                       const Geo::GeoTransform& geo)
    : output_dir_(output_dir), interval_(interval), opts_(opts), geo_(geo) {
    MFEM_VERIFY(interval_ > 0, "GeoWavefieldWriter: interval must be positive");
    if (opts_.name.empty()) {
        opts_.name = (opts_.layout == Layout::Surface) ? "surface" : "great_circle";
    }
    dir_ = output_dir_ + "/wavefield/" + opts_.name;
}

// =============================================================================
// Init
// =============================================================================

void GeoWavefieldWriter::Init(ParMesh& mesh, int /*total_steps*/, MPI_Comm comm) {
    comm_ = comm;
    MPI_Comm_rank(comm, &rank_);
    dim_ = mesh.Dimension();
    mesh_ = &mesh;
    MFEM_VERIFY(dim_ == 3, "GeoWavefieldWriter: needs a 3D mesh");

    points_.clear(); coords_.clear(); frames_.clear();
    elem_.clear(); owner_.clear(); ref_.clear(); found_global_.clear();
    gather_ = OwnedGather{};

    if (opts_.layout == Layout::Surface) {
        BuildSurface(mesh);
    } else {
        BuildGreatCircle(mesh);
    }

    int any = 0;
    for (int f : found_global_) { any |= f; }
    any_found_ = any != 0;

    if (rank_ == 0 && any_found_) {
        MakeDirectories(dir_);
        WriteInfo();
        std::ofstream(dir_ + "/times.txt", std::ios::trunc) << "# step time[s]\n";
    }
    MPI_Barrier(comm_);
}

void GeoWavefieldWriter::Locate(const std::vector<int>& which) {
    const int n = static_cast<int>(which.size());
    Vector pts(3 * n);
    for (int k = 0; k < n; ++k) {
        const auto& p = points_[which[k]];
        pts(3 * k) = p.x; pts(3 * k + 1) = p.y; pts(3 * k + 2) = p.z;
    }
    std::vector<int> owner, elem;
    std::vector<real_t> ref;
    PointFinder finder(comm_);
    finder.Setup(*mesh_);
    LocateOwned(finder, pts, 3, comm_, owner, elem, ref);
    for (int k = 0; k < n; ++k) {
        if (owner[k] < 0) { continue; }
        const int i = which[k];
        found_global_[i] = 1;
        owner_[i] = owner[k];
        if (owner[k] == rank_) {
            elem_[i] = elem[k];
            for (int d = 0; d < 3; ++d) { ref_[i][d] = ref[3 * k + d]; }
        }
    }
}

void GeoWavefieldWriter::BuildSurface(ParMesh& mesh) {
    const double h = opts_.spacing_deg;
    MFEM_VERIFY(h > 0.0 && h <= 30.0, "surface: spacing must be in (0, 30] degrees");
    ny_ = static_cast<int>(std::lround(180.0 / h)) + 1;   // latitude, -90..90
    nx_ = static_cast<int>(std::lround(360.0 / h));       // longitude, -180..180-h
    const int npts = nx_ * ny_;

    points_.resize(npts);
    coords_.resize(npts);
    frames_.resize(npts);
    elem_.assign(npts, -1); owner_.assign(npts, -1);
    ref_.assign(npts, {0.0, 0.0, 0.0});
    found_global_.assign(npts, 0);
    ncoord_ = 3;
    comp_names_ = {"up", "north", "east"};

    for (int j = 0; j < ny_; ++j) {
        const double lat = -90.0 + j * h;
        for (int i = 0; i < nx_; ++i) {
            const double lon = -180.0 + i * h;
            const int p = j * nx_ + i;
            const Geo::LocalFrame f = geo_.FrameAtGeographic(lat, lon);
            frames_[p] = {f.up, f.north, f.east};
            coords_[p] = {static_cast<float>(lat), static_cast<float>(lon), 0.0f};
        }
    }

    // Shallowest depth that is inside the mesh, point by point: re-search
    // only what is still missing, so the common case costs one pass.
    std::vector<int> missing(npts);
    for (int p = 0; p < npts; ++p) { missing[p] = p; }
    for (double extra : kExtraDepths) {
        if (missing.empty()) { break; }
        const double depth = opts_.depth_m + extra;
        for (int p : missing) {
            points_[p] = geo_.ToCartesian(coords_[p][0], coords_[p][1], depth);
            coords_[p][2] = static_cast<float>(depth);
        }
        Locate(missing);
        std::vector<int> still;
        for (int p : missing) { if (!found_global_[p]) { still.push_back(p); } }
        // A side that holds none of the surface (the fluid core) stops here
        // instead of searching every depth for nothing.
        if (still.size() == missing.size() && extra > 0.0) { break; }
        missing.swap(still);
    }
    for (int p : missing) {
        coords_[p][2] = std::numeric_limits<float>::quiet_NaN();
    }
    ProjectOntoSurface(mesh);
}

void GeoWavefieldWriter::ProjectOntoSurface(ParMesh& mesh) {
    // The depths above are measured from the geometric sphere, and the mesh's
    // surface is a polynomial through nodes on it: between the nodes it sags
    // inside, so a sample at the sphere falls just outside. Here every sample
    // goes where a station goes: along its radius to the free
    // surface, then `depth_m` below it. The surface is searched only in the
    // faces of the element the sample was found in, which is where it is and
    // costs one solve, where a station's search over the whole surface would
    // cost one per face for every sample of the grid. A sample whose element
    // has no free surface -- the solid under an ocean, the fluid core -- stays
    // where the depths above found it.
    const ParMesh* parent = &mesh;
    const Array<int>* parent_elem = nullptr;
    if (ParSubMesh::IsParSubMesh(&mesh)) {
        const ParSubMesh& side = static_cast<const ParSubMesh&>(mesh);
        parent = side.GetParent();
        parent_elem = &side.GetParentElementIDMap();
    }
    if (!parent->bdr_attribute_sets.AttributeSetExists("free_surface")) { return; }
    const SurfaceProjector surface(
        *parent, parent->bdr_attribute_sets.GetAttributeSet("free_surface"),
        Ray::Radial);
    const Array<int> face_to_bdr = parent->GetFaceToBdrElMap();

    // Each sample is projected by the rank that holds it and shared, since
    // finding it again takes the same points on every rank.
    const int npts = static_cast<int>(points_.size());
    std::vector<double> moved(4 * static_cast<size_t>(npts), 0.0);
    Array<int> faces, orient, bdr;
    Vector x(3);
    for (int p = 0; p < npts; ++p) {
        if (owner_[p] != rank_) { continue; }
        const int e = parent_elem ? (*parent_elem)[elem_[p]] : elem_[p];
        parent->GetElementFaces(e, faces, orient);
        bdr.SetSize(0);
        for (int f : faces) { if (face_to_bdr[f] >= 0) { bdr.Append(face_to_bdr[f]); } }
        x(0) = points_[p].x; x(1) = points_[p].y; x(2) = points_[p].z;
        if (bdr.Size() == 0 ||
            surface.ProjectOntoFaces(x, opts_.depth_m, bdr) != ProjectionResult::Placed) {
            continue;
        }
        moved[4 * p] = 1.0;
        for (int d = 0; d < 3; ++d) { moved[4 * p + 1 + d] = x(d); }
    }
    MPI_Allreduce(MPI_IN_PLACE, moved.data(), 4 * npts, MPI_DOUBLE, MPI_SUM, comm_);

    // Found again where they are; one that is not keeps its old place.
    std::vector<int> which;
    for (int p = 0; p < npts; ++p) { if (moved[4 * p] > 0.0) { which.push_back(p); } }
    const auto points = points_;
    const auto coords = coords_;
    const auto owner = owner_;
    const auto elem = elem_;
    const auto ref = ref_;
    for (int p : which) {
        points_[p] = {moved[4 * p + 1], moved[4 * p + 2], moved[4 * p + 3]};
        coords_[p][2] = static_cast<float>(opts_.depth_m);
        found_global_[p] = 0;
    }
    Locate(which);
    for (int p : which) {
        if (found_global_[p]) { continue; }
        found_global_[p] = 1;
        points_[p] = points[p];
        coords_[p] = coords[p];
        owner_[p] = owner[p];
        elem_[p] = elem[p];
        ref_[p] = ref[p];
    }
}

void GeoWavefieldWriter::BuildGreatCircle(ParMesh& /*mesh*/) {
    nx_ = opts_.n_angle;
    ny_ = opts_.n_radius;
    MFEM_VERIFY(nx_ >= 4 && ny_ >= 2, "great_circle: n_angle >= 4 and n_radius >= 2");
    const int npts = nx_ * ny_;

    points_.resize(npts);
    coords_.resize(npts);
    frames_.resize(npts);
    elem_.assign(npts, -1); owner_.assign(npts, -1);
    ref_.assign(npts, {0.0, 0.0, 0.0});
    found_global_.assign(npts, 0);
    ncoord_ = 2;
    comp_names_ = {"radial", "along", "normal"};

    // The circle on the unit sphere: start at the epicentre's direction and
    // leave it along the azimuth. Directions are geocentric; each sample is
    // then placed with the same stretch the mesher used, so the outer ring is
    // the free surface whether or not the mesh is a spheroid.
    const Geo::LocalFrame f0 = geo_.FrameAtGeographic(opts_.latitude, opts_.longitude);
    const double az = opts_.azimuth * kDeg;
    const Geo::Point3 e0 = VUnit(f0.up);
    const Geo::Point3 t0 = VUnit(VAdd(VScale(f0.north, std::cos(az)),
                                    VScale(f0.east, std::sin(az))));
    const Geo::Point3 nrm = VUnit(VCross(e0, t0));
    const double R = geo_.SurfaceRadius();
    // Not quite to the surface: the outermost element face is a polynomial,
    // and a sample on the exact sphere can fall a hair outside it.
    const double top = 1.0 - 500.0 / R;

    for (int i = 0; i < nx_; ++i) {
        const double th = 360.0 * i / nx_;
        const double c = std::cos(th * kDeg), s = std::sin(th * kDeg);
        const Geo::Point3 d = VAdd(VScale(e0, c), VScale(t0, s));
        const Geo::Point3 along = VAdd(VScale(e0, -s), VScale(t0, c));
        const double lat_gc = std::asin(std::max(-1.0, std::min(1.0, d.z))) / kDeg;
        const double lon = std::atan2(d.y, d.x) / kDeg;
        for (int j = 0; j < ny_; ++j) {
            const double frac = top * j / (ny_ - 1);
            const int p = j * nx_ + i;
            points_[p] = geo_.ToCartesian(lat_gc, lon, R * (1.0 - frac), true);
            coords_[p] = {static_cast<float>(th), static_cast<float>(R * frac), 0.0f};
            frames_[p] = {d, along, nrm};
        }
    }
    std::vector<int> all(npts);
    for (int p = 0; p < npts; ++p) { all[p] = p; }
    Locate(all);
}

// =============================================================================
// Output
// =============================================================================

void GeoWavefieldWriter::WriteInfo() const {
    std::ofstream info(dir_ + "/info.txt");
    MFEM_VERIFY(info.good(), "cannot open '" << dir_ << "/info.txt' for writing");
    info << std::setprecision(12);
    if (opts_.layout == Layout::Surface) {
        info << "layout=surface\n"
             << "nlon=" << nx_ << "\nnlat=" << ny_ << "\n"
             << "lon0=-180\nlat0=-90\nspacing=" << opts_.spacing_deg << "\n"
             << "order=lat_major\n"
             << "coords=lat,lon,depth_m\n";
    } else {
        info << "layout=great_circle\n"
             << "n_angle=" << nx_ << "\nn_radius=" << ny_ << "\n"
             << "latitude=" << opts_.latitude << "\nlongitude=" << opts_.longitude
             << "\nazimuth=" << opts_.azimuth << "\n"
             << "surface_radius=" << geo_.SurfaceRadius() << "\n"
             << "order=radius_major\n"
             << "coords=angle_deg,radius_m\n";
    }
    info << "components=" << comp_names_[0] << "," << comp_names_[1] << ","
         << comp_names_[2] << "\n"
         << "dtype=float32_le\n";

    std::ofstream c(dir_ + "/coords.f32", std::ios::binary);
    MFEM_VERIFY(c.good(), "cannot open '" << dir_ << "/coords.f32' for writing");
    for (const auto& q : coords_) {
        c.write(reinterpret_cast<const char*>(q.data()), sizeof(float) * ncoord_);
    }
}

bool GeoWavefieldWriter::ShouldWrite(int step) const {
    return step % interval_ == 0;
}

void GeoWavefieldWriter::WriteField(const ParGridFunction* gf,
                                    const std::string& field, int step) {
    if (!gf) { return; }
    const int vdim = gf->VectorDim();
    const int ncomp = (vdim == 1) ? 1 : 3;
    const int npts = static_cast<int>(points_.size());

    // Every rank evaluates only the samples it owns, and only those travel.
    if (!gather_.Ready()) { gather_.Setup(owner_, comm_); }
    const std::vector<int>& mine = gather_.Mine();
    const size_t nmine = mine.size();
    std::vector<double> local(static_cast<size_t>(ncomp) * nmine, 0.0);
    Vector val(vdim);
    IntegrationPoint ip;
    for (size_t i = 0; i < nmine; ++i) {
        const int p = mine[i];
        if (elem_[p] < 0) { continue; }
        ip.Set3(ref_[p][0], ref_[p][1], ref_[p][2]);
        if (vdim == 1) {
            local[i] = gf->GetValue(elem_[p], ip);
        } else {
            gf->GetVectorValue(elem_[p], ip, val);
            const Geo::Point3 w{val(0), val(1), val(2)};
            for (int k = 0; k < 3; ++k) {
                local[static_cast<size_t>(k) * nmine + i] = VDot(w, frames_[p][k]);
            }
        }
    }
    std::vector<double> global;
    gather_.Gather(local, ncomp, global);
    if (rank_ != 0) { return; }

    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> out(npts);
    for (int k = 0; k < ncomp; ++k) {
        for (int p = 0; p < npts; ++p) {
            out[p] = found_global_[p]
                ? static_cast<float>(global[static_cast<size_t>(k) * npts + p]) : nan;
        }
        std::ostringstream fn;
        fn << dir_ << "/" << field;
        if (ncomp > 1) { fn << "_" << comp_names_[k]; }
        fn << "_" << shot_prefix_ << std::setfill('0') << std::setw(6) << step << ".f32";
        std::ofstream ofs(fn.str(), std::ios::binary);
        MFEM_VERIFY(ofs.good(), "cannot open '" << fn.str() << "' for writing");
        ofs.write(reinterpret_cast<const char*>(out.data()), sizeof(float) * npts);
    }
}

void GeoWavefieldWriter::Write(int step, real_t time,
                               const ParGridFunction* u,
                               const ParGridFunction* v,
                               const ParGridFunction* a,
                               int source_id) {
    if (!any_found_) { return; }
    shot_prefix_ = ShotPrefix(source_id);
    if (opts_.write_displacement) { WriteField(u, "DISP", step); }
    if (opts_.write_pressure)     { WriteField(PressureField(a, pressure_), "PS", step); }
    if (opts_.write_velocity)     { WriteField(v, "VEL", step); }
    if (opts_.write_acceleration) { WriteField(a, "ACC", step); }
    if ((opts_.write_divergence || opts_.write_curl) && v) { WriteDivCurl(*v, step); }
    if (rank_ == 0) {
        std::ofstream(dir_ + "/times.txt", std::ios::app)
            << step << " " << std::setprecision(10) << time << "\n";
    }
}

void GeoWavefieldWriter::WriteDivCurl(const ParGridFunction& v, int step) {
    ParFiniteElementSpace* fes = v.ParFESpace();
    if (!scalar_fes_) {
        scalar_fes_ = std::make_unique<ParFiniteElementSpace>(
            fes->GetParMesh(), fes->FEColl());
        vector_fes_ = std::make_unique<ParFiniteElementSpace>(
            fes->GetParMesh(), fes->FEColl(), 3, Ordering::byNODES);
        div_ = std::make_unique<ParGridFunction>(scalar_fes_.get());
        curl_ = std::make_unique<ParGridFunction>(vector_fes_.get());
    }
    if (v.VectorDim() == 3) {
        ProjectDivergenceAndCurl(v, *div_, *curl_);
        if (opts_.write_divergence) { WriteField(div_.get(), "DIV", step); }
        if (opts_.write_curl)       { WriteField(curl_.get(), "CURL", step); }
    } else if (opts_.write_divergence) {
        // The fluid: v is the rate of the potential, and every wave in it is
        // P. Its Laplacian is rho div v_fluid -- exact where the density is
        // uniform -- and is written as the fluid's DIV.
        ProjectLaplacian(v, *curl_, *div_);
        WriteField(div_.get(), "DIV", step);
    }
}

void GeoWavefieldWriter::Finalize() {}

}  // namespace SEM
