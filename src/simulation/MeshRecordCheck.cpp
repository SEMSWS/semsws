// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MeshRecordCheck.cpp
 * @brief The mesh-record check shared by the single-physics and coupled setups.
 */

#include "simulation/MeshRecordCheck.hpp"

#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include "config/YamlConfig.hpp"
#include "geo/DataPath.hpp"
#include "geo/MeshProvenance.hpp"
#include "config/H5Read.hpp"
#include "config/H5Util.hpp"
#include "config/HDF5SourceReceiverReader.hpp"
#include "config/ObservationSchema.hpp"

#include <mfem.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace SEM {

namespace {

/// `crust1` is a name for the bundled model wherever a directory is read.
std::string ResolveCrust1Name(const std::string& dir) {
    if (dir != "crust1") { return dir; }
    try {
        return Geo::BundledCrust1();
    } catch (const std::runtime_error&) {
        return dir;  // the material loader says where it looked
    }
}

void AddDirectory(std::vector<std::string>& dirs, const std::string& dir) {
    if (dir.empty()) { return; }
    for (const std::string& d : dirs) {
        if (SameDirectory(d, dir)) { return; }
    }
    dirs.push_back(dir);
}

void AddBands(std::vector<std::string>& dirs, const MaterialConfig& mc) {
    for (const AttributeMaterialEntry& e : mc.attribute_entries) {
        if (e.mode == "crust1") { AddDirectory(dirs, e.crust1.directory); }
    }
}

}  // namespace

std::string Crust1DirectoryOfRun(const YamlConfig& config) {
    std::vector<std::string> dirs;
    AddDirectory(dirs, ResolveCrust1Name(config.GetCrust1Config().directory));

    // The bands. Which of them are crust is written per band, so a config
    // can ask for CRUST1.0 without a top-level `material.crust1` at all.
    if (config.IsCoupledMaterial()) {
        const CoupledMaterialConfig coupled = config.GetCoupledMaterialConfig();
        AddBands(dirs, coupled.fluid);
        AddBands(dirs, coupled.solid);
    } else if (config.GetMaterialFormat() == "by_attribute_mixed") {
        MaterialConfig mc;
        LoadAttributeMixedFromYaml(config.GetMaterialByAttributeFile(),
                                   mc.attribute_entries);
        AddBands(dirs, mc);
    }

    if (dirs.empty()) { return std::string(); }
    if (dirs.size() == 1) { return dirs[0]; }
    std::ostringstream all;
    all << "several (";
    for (std::size_t i = 0; i < dirs.size(); i++) {
        all << (i ? ", " : "") << dirs[i];
    }
    all << ")";
    return all.str();
}

/**
 * @brief Stop when the mesh on disk was not built for the run about to use it.
 *
 * One config states each of these once, but the mesh on disk can still be
 * older than the config describing it. Nothing in a mesh file records the model
 * it was cut
 * against or whether it was stretched onto the spheroid, so nothing else can
 * catch that. The record written beside it can.
 *
 * The failure it exists for is silent. A station placed on the sphere against a
 * spheroidal mesh is out by up to 14 km, which is more than a crustal element
 * is thick, so it lands in the wrong layer and every waveform comes out wrong
 * in a way that looks like physics.
 *
 * A mesh that carries a record is checked against it, whatever its type says
 * (a partitioned mesh is `type: prepart_mfem`).
 *
 * A cubed-sphere mesh must carry one. Any other type may be a mesh from
 * anywhere, and one without a record is simply not checked.
 */
void CheckMeshWasBuiltForThisRun(const YamlConfig& config, MPI_Comm comm) {
    const std::string mesh_file = config.MeshRecordPath();
    const bool must_have = config.GetMeshType() == "cubed_sphere";
    if (mesh_file.empty()) { return; }

    const std::optional<MeshProvenance>& record = config.MeshRecord();
    if (!record) {
        if (!must_have) { return; }
        MFEM_ABORT("no record beside " << mesh_file << ": expected "
                   << PlanPathForMesh(mesh_file) << ", which sphere_mesh writes "
                      "and partition_mesh, refine_mesh and combine_mesh carry "
                      "forward.\nBuild it with:\n    sphere_mesh --config "
                      "<the config the mesh is described in>");
    }
    const MeshProvenance& built = *record;
    if (!built.recorded && !must_have) { return; }
    if (!built.recorded) {
        // Not the same thing as a mesh built on the sphere: `ellipticity`
        // defaults to true, so reading an absent record as its defaults would
        // wave through exactly the mismatch this exists to catch.
        MFEM_ABORT(PlanPathForMesh(mesh_file) << " predates the build record, "
                   "so what the mesh was built from is unknown -- and unknown "
                   "is not the same as the defaults.\nRebuild it with:\n"
                   "    sphere_mesh --config "
                   "<the config the mesh is described in>");
    }

    // Only what the config states. `mesh.model` and `mesh.ellipticity` describe
    // how the mesh was built, which the mesh itself records, so a run that
    // leaves them out is taking the mesh's word rather than disagreeing with
    // it. Stating them is still allowed and still checked -- that is what the
    // rest of this function is.
    MeshProvenance wanted;
    wanted.model = config.HasMeshModel() ? config.GetMeshModel() : built.model;
    wanted.ellipticity = config.HasMeshEllipticity()
                             ? config.GetMeshEllipticity() : built.ellipticity;
    wanted.order = config.GetOrder();
    wanted.crust1 = Crust1DirectoryOfRun(config);

    // The order is reported, not refused: the mesh is the same mesh, sized to
    // resolve at the order it was planned for, and running it at another --
    // a convergence study, say -- is a legitimate thing to do on purpose.
    const std::string order_note = MeshOrderMismatch(built, wanted);
    if (!order_note.empty()) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0) {
            mfem::out << "Warning: " << mesh_file << ": " << order_note
                      << "; it resolves the frequency it was planned for "
                         "only at that order.\n";
        }
    }

    const std::vector<std::string> bad = MeshProvenanceMismatch(built, wanted);
    if (bad.empty()) { return; }

    std::ostringstream why;
    why << mesh_file << " was not built for this run:";
    for (const std::string& line : bad) { why << "\n    " << line; }
    why << "\nEither rebuild the mesh from the config that describes it, or "
           "put this one\nback to what the mesh was built from.";
    MFEM_ABORT(why.str());
}

std::string MeshIdentity(mfem::ParMesh& mesh) {
    const int dim = mesh.Dimension();
    double sums[5] = {static_cast<double>(mesh.GetNE()), 0.0, 0.0, 0.0, 0.0};
    mfem::Vector c(dim);
    for (int e = 0; e < mesh.GetNE(); e++) {
        const double vol = mesh.GetElementVolume(e);
        sums[1] += vol;
        mesh.GetElementCenter(e, c);
        for (int d = 0; d < dim; d++) { sums[2 + d] += vol * c(d); }
    }
    double all[5];
    MPI_Allreduce(sums, all, 5, MPI_DOUBLE, MPI_SUM, mesh.GetComm());
    char buf[256];
    std::snprintf(buf, sizeof(buf), "ne=%.0f vol=%.12e m1=%.12e,%.12e,%.12e", all[0], all[1],
                  all[2], all[3], all[4]);
    return buf;
}

namespace {

/// ne, vol, m1x, m1y, m1z of a MeshIdentity text; empty when it is not one.
std::vector<double> IdentityNumbers(const std::string& id) {
    double v[5];
    if (std::sscanf(id.c_str(), "ne=%lf vol=%lf m1=%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3],
                    &v[4]) != 5) {
        return {};
    }
    return std::vector<double>(v, v + 5);
}

}  // namespace

void CheckObservationFileMesh(const YamlConfig& config, mfem::ParMesh& mesh) {
    namespace OS = ObservationSchema;
    const std::string path = config.GetSourceFile();
    if (path.empty() || !HDF5SourceReceiverReader::IsObservationFile(path)) { return; }
    std::string recorded;
    {
        H5Id f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
        if (f.id >= 0 && H5Read::HasAttr(f, OS::kAttrMeshId)) {
            recorded = H5Read::AttrText(f, OS::kAttrMeshId);
        }
    }
    if (recorded.empty()) { return; }
    const std::string mine = MeshIdentity(mesh);
    const std::vector<double> a = IdentityNumbers(recorded), b = IdentityNumbers(mine);
    bool same = a.size() == 5 && b.size() == 5 && a[0] == b[0];
    for (size_t k = 1; same && k < 5; k++) {
        const double scale = std::max({std::abs(a[1]), std::abs(b[1]), 1e-300}) *
                             (k == 1 ? 1.0 : std::max(1.0, std::abs(a[k]) / std::abs(a[1])));
        same = std::abs(a[k] - b[k]) <= 1e-6 * scale;
    }
    if (!same) {
        throw std::invalid_argument(
            path + " was placed on another mesh than this run's: it records " + recorded +
            ", the run's mesh is " + mine + ". Place it on this mesh: make_observation "
            "--config <this run's yaml> --in " + path + " --out <observation.h5>");
    }
}

}  // namespace SEM
