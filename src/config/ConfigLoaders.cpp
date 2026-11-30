// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigLoaders.cpp
 * @brief Implementation of configuration loaders for SEMSWS
 */

#include "common/AnisotropicModuli.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigError.hpp"
#include "config/ConfigSchema.hpp"
#include "config/YamlKeys.hpp"
#include "util/CoupledPartition.hpp"
#include "util/MeshPartWriter.hpp"
#include "common/BoundaryUtils.hpp"
#include "geo/DataPath.hpp"
#include "geo/LayeredModel.hpp"
#include "geo/MeshProvenance.hpp"
#include "geo/RadialModel1D.hpp"
#include "common/Types.hpp"
#include <fstream>
#include <map>
#include <memory>
#include <iostream>
#include <set>
#include <sstream>
#include <cmath>
#include <stdexcept>

namespace SEM {

using namespace mfem;

// =============================================================================
// Source Configuration Reading (Pure data extraction)
// =============================================================================

void VerifyBundleStatesHeight(bool has, const char* key,
                              const std::string& who) {
    SEM_CONFIG_REQUIRE(has,
                key << ".relative_to was asked for, but " << who
                << " in this bundle carries no height_above_boundary -- the "
                "run that wrote it did not place against a boundary, so there "
                "is no offset to measure from one now. Its positions are "
                "coordinates; drop the key, or rebuild the bundle from a run "
                "that states a datum.");
}

bool TakeDepthBelow(real_t depth, real_t& height, bool& has) {
    // Zero is no offset of its own: it is how a station is written when
    // depth_below is meant to give the depth, so overriding it says nothing.
    const bool other = has && height != 0 && height != -depth;
    height = -depth;
    has = true;
    return other;
}

namespace {

void SetMoment(SourceConfig::MomentTensorSource2D& src, const real_t* M) {
    src.Mxx = M[0];
    src.Myy = M[1];
    src.Mxy = M[3];
}

void SetMoment(SourceConfig::MomentTensorSource3D& src, const real_t* M) {
    src.Mxx = M[0];
    src.Myy = M[1];
    src.Mzz = M[2];
    src.Mxy = M[3];
    src.Mxz = M[4];
    src.Myz = M[5];
}

/// What every kind takes from the def. The offset the config asked for goes
/// along only under a datum; where it came from -- a config's vertical
/// coordinate, a geographic depth, a bundle's record -- was settled when the
/// def was read.
template <typename Src>
Src SourceFrom(const SourceDef& def, int dim) {
    Src src;
    static_cast<Placed&>(src) = def;
    src.location.resize(dim);
    src.id = def.id;
    src.wavelet = def.wavelet;
    if (def.relative_to.IsProjected()) {
        VerifyBundleStatesHeight(def.has_height_above_boundary, "sources",
                                 "source " + std::to_string(def.id));
    } else {
        src.height_above_boundary = 0.0;
        src.has_height_above_boundary = false;
    }
    return src;
}

template <typename ConfigT, typename MomentT>
ConfigT LoadSourceConfig(const YamlConfig& config, int dim) {
    using namespace SourceConfig;
    ConfigT result;
    for (const SourceDef& def : config.GetAllSources()) {
        const KindInfo* kind = FindKind(def.type);
        SEM_CONFIG_REQUIRE(kind, "Source '" << def.name << "' has type '" << def.type
                           << "', which is none of " << KindNames());
        // A bundle's sources are known only here; the list's are checked
        // when the config is.
        const std::string no = SourceKindRefusal(def.type, config.GetMaterialType());
        SEM_CONFIG_REQUIRE(no.empty(), "Source " << def.id << ": " << no);
        if (kind->kind == Kind::Force) {
            ForceSource src = SourceFrom<ForceSource>(def, dim);
            src.direction = def.direction;
            src.direction.resize(dim);
            result.forces.push_back(std::move(src));
        } else if (kind->kind == Kind::Pressure) {
            result.pressures.push_back(SourceFrom<PressureSource>(def, dim));
        } else if (kind->kind == Kind::MomentTensor) {
            MomentT src = SourceFrom<MomentT>(def, dim);
            SetMoment(src, def.M);
            result.moment_tensors.push_back(std::move(src));
        } else {
            SEM_CONFIG_REFUSE("Source '" << def.name << "': nothing builds a source of type '"
                              << def.type << "'");
        }
    }
    return result;
}

}  // namespace

SourceConfig::Config2D LoadSourceConfig2D(const YamlConfig& config) {
    return LoadSourceConfig<SourceConfig::Config2D, SourceConfig::MomentTensorSource2D>(config, 2);
}

SourceConfig::Config3D LoadSourceConfig3D(const YamlConfig& config) {
    return LoadSourceConfig<SourceConfig::Config3D, SourceConfig::MomentTensorSource3D>(config, 3);
}


// =============================================================================
// Material Configuration Reading (Pure data extraction)
// =============================================================================

namespace {

/// The mesh's record, or an unrecorded one when there is no plan beside it.
MeshProvenance ProvenanceOfMesh(const YamlConfig& config) {
    // A mesh from anywhere else has no plan.
    return config.MeshRecord().value_or(MeshProvenance{});
}

/**
 * @brief Refuse an entry written for an attribute the mesh does not have.
 *
 * The builder already stops when an element's attribute has no entry. The
 * other direction was silent, so a number mistyped in a materials file --
 * or a file written for a whole Earth and used on a chunk -- left the band it
 * was meant for taking whatever the rest of the file said, or nothing.
 *
 * Checked against the mesher's record rather than against the mesh, because
 * a rank holds only part of the mesh and the record holds all of it.
 */
void VerifyEntriesMatchTheMesh(const std::vector<AttributeMaterialEntry>& entries,
                               const std::vector<std::string>& layers) {
    if (layers.empty()) { return; }
    for (const AttributeMaterialEntry& entry : entries) {
        const bool present =
            entry.attribute >= 1 &&
            entry.attribute <= static_cast<int>(layers.size()) &&
            !layers[entry.attribute - 1].empty();
        if (present) { continue; }
        std::ostringstream oss;
        oss << "material: an entry is written for attribute "
            << entry.attribute << ", which this mesh does not have. It has "
            << layers.size() << " attributes:";
        for (std::size_t i = 0; i < layers.size(); i++) {
            if (!layers[i].empty()) {
                oss << " " << i + 1 << "=" << layers[i];
            }
        }
        throw std::invalid_argument(oss.str());
    }
}

/**
 * @brief Refuse a fluid/solid split that disagrees with the model.
 *
 * Which bands are fluid is not a choice: the model says so, and the mesher
 * recorded which band each attribute is. Listing the wrong ones ran happily
 * -- the facade checks only that each side has at least one element -- and
 * solved a fluid outer core with an elastic operator, or a solid mantle with
 * an acoustic one, at full cost and with no shear waves.
 */
void VerifyFluidSolidSplit(const CoupledMaterialConfig& coupled,
                           const MeshProvenance& built) {
    if (built.layer_of_attribute.empty() || built.model.empty()) { return; }
    const std::unique_ptr<Geo::RadialModel1D> model = Geo::MakeRadialModelOrFile(built.model);

    auto Check = [&](const std::vector<int>& attributes, bool want_fluid,
                     const char* side) {
        for (int attribute : attributes) {
            if (attribute < 1 ||
                attribute > static_cast<int>(built.layer_of_attribute.size())) {
                continue;   // reported against the entries instead
            }
            const std::string& name = built.layer_of_attribute[attribute - 1];
            if (name.empty()) { continue; }
            for (const Geo::RadialLayer& layer : model->Layers()) {
                if (layer.name != name) { continue; }
                if (layer.IsFluid() == want_fluid) { break; }
                std::ostringstream oss;
                oss << "material: attribute " << attribute << " is the model's '"
                    << name << "' band, which is "
                    << (layer.IsFluid() ? "fluid" : "solid")
                    << ", but it is listed under material." << side;
                throw std::invalid_argument(oss.str());
            }
        }
    };

    Check(coupled.fluid_attributes, true, "fluid");
    Check(coupled.solid_attributes, false, "solid");
}

/**
 * @brief Put the mesh's own facts into a material config.
 *
 * A mesh without a record -- one not built here -- says nothing, and then it is
 * what the config says: mesh.ellipticity, which places the stations too, or
 * the block's own `ellipticity` (validation refuses two that disagree), or the
 * sphere. Reading only the block's, and that on a coupled side alone, put the
 * model on the sphere under stations on the spheroid.
 *
 * Whether the mesh carries the spheroidal stretch is a property of the mesh,
 * not of what fills it, and the mesh records it. Reading it from the config
 * meant every place that built a material had to be told separately -- and
 * `by_attribute_mixed` never was, so its entries ran with the default `false`
 * whatever the mesh was, evaluating a 1D model at the physical radius on a
 * mesh stretched by up to 14 km.
 *
 * A config may still state it; `VerifyStatedEllipticity` refuses a value that
 * disagrees, so saying it is an assertion rather than a second source.
 */
void ApplyMeshRecord(MaterialConfig& mat, const MeshProvenance& built,
                     const YamlConfig& config) {
    if (built.recorded) {
        mat.radial_ellipticity = built.ellipticity;
    } else if (config.HasMeshEllipticity()) {
        mat.radial_ellipticity = config.GetMeshEllipticity();
    }
    for (AttributeMaterialEntry& entry : mat.attribute_entries) {
        entry.radial_ellipticity = mat.radial_ellipticity;
    }
}

}  // namespace

CoupledMaterialConfig LoadCoupledMaterialConfig(const YamlConfig& config) {
    SEM_CONFIG_REQUIRE(config.IsCoupledMaterial(),
                "LoadCoupledMaterialConfig called but material.type != 'coupled'");
    CoupledMaterialConfig coupled = config.GetCoupledMaterialConfig();
    const MeshProvenance built = ProvenanceOfMesh(config);
    VerifyFluidSolidSplit(coupled, built);

    // Both sides read the same record. The nested configs are built inside
    // YamlConfig, which does not know where the mesh is; without this the one
    // case the record was written for -- a whole Earth, whose core is fluid
    // and so is always coupled -- was the one case that never saw it.
    config.VerifyStatedEllipticity(built);
    ApplyMeshRecord(coupled.fluid, built, config);
    ApplyMeshRecord(coupled.solid, built, config);
    coupled.fluid.layer_of_attribute = built.layer_of_attribute;
    coupled.solid.layer_of_attribute = built.layer_of_attribute;
    VerifyEntriesMatchTheMesh(coupled.fluid.attribute_entries,
                              built.layer_of_attribute);
    VerifyEntriesMatchTheMesh(coupled.solid.attribute_entries,
                              built.layer_of_attribute);
    return coupled;
}

MaterialConfig LoadMaterialConfig(const YamlConfig& config) {
    // Parsed by the reader each side of a coupled material goes through too.
    MaterialConfig mat_config = config.GetMaterialConfig();

    // The formats that place an Earth model on the mesh take what the mesh's
    // record says about it: whether it carries the spheroidal stretch, and
    // which layer each attribute is.
    const std::string& format = mat_config.format;
    if (format == "by_attribute_mixed" || format == "radial_1d"
        || format == "geographic_grid") {
        const MeshProvenance built = ProvenanceOfMesh(config);
        config.VerifyStatedEllipticity(built);
        ApplyMeshRecord(mat_config, built, config);
        mat_config.layer_of_attribute = built.layer_of_attribute;
        if (format == "by_attribute_mixed") {
            VerifyEntriesMatchTheMesh(mat_config.attribute_entries,
                                      mat_config.layer_of_attribute);
        }
    }
    return mat_config;
}

// =============================================================================
// Mesh Loading
// =============================================================================

Mesh* MakeInternalMesh(int dim, const real_t origin[3], const real_t size[3],
                       const int elements[3]) {
    Mesh* mesh = nullptr;
    if (dim == 2) {
        mesh = new Mesh(Mesh::MakeCartesian2D(
            elements[0], elements[1],
            Element::QUADRILATERAL,
            true, size[0], size[1]));
    } else {
        mesh = new Mesh(Mesh::MakeCartesian3D(
            elements[0], elements[1], elements[2],
            Element::HEXAHEDRON,
            size[0], size[1], size[2]));
    }
    bool shifted = false;
    for (int d = 0; d < dim; d++) { shifted = shifted || origin[d] != 0.0; }
    if (shifted) {
        for (int vi = 0; vi < mesh->GetNV(); vi++) {
            real_t* v = mesh->GetVertex(vi);
            for (int d = 0; d < dim; d++) { v[d] += origin[d]; }
        }
    }
    return mesh;
}

Mesh* LoadMesh(const YamlConfig& config) {
    std::string mesh_type = config.GetMeshType();
    int dim = config.GetDimension();

    if (mesh_type == "internal") {
        real_t origin[3], size[3];
        int elements[3];

        config.GetMeshOrigin(origin);
        config.GetMeshSize(size);
        config.GetMeshElements(elements);

        return MakeInternalMesh(dim, origin, size, elements);

    } else {
        std::string mesh_file = config.GetMeshFile();
        // The two meshes a config can describe are built by programs of their
        // own, on purpose: a whole Earth costs minutes and hundreds of
        // megabytes, is reused across every shot and every FWI iteration, and
        // can want more memory than the machine has. Building it here would
        // find that out after the queue. So the run does not build one -- but
        // it can say which command makes it, rather than leaving MFEM to
        // report a missing file and stop there.
        const bool sphere = mesh_type == "cubed_sphere";
        if (sphere || mesh_type == "box") {
            std::ifstream probe(mesh_file.c_str());
            if (!probe) {
                SEM_CONFIG_REFUSE("mesh.file " << mesh_file << " does not exist. "
                           "It is built by:\n    " << (sphere ? "sphere_mesh" : "box_mesh")
                           << " --config <the config the mesh is described in>"
                              "\nThis run does not build one: a large mesh costs minutes and"
                              " can want more memory than the machine has, which is not"
                              " something to discover inside an allocated job.");
            }
        }
        Mesh* mesh = new Mesh(mesh_file.c_str(), 1, 1);
        return mesh;
    }
}

namespace {

/// A partition's text, which an int count caps at 2 GiB: the length goes as
/// 64 bits and the bytes in pieces an int can count.
constexpr long long kTextChunk = 1LL << 30;

/**
 * @brief One partition on its way to its rank, without waiting for it.
 *
 * Rank 0 extracts the partitions one after another, and a blocking send made
 * it wait for each transfer before it could start on the next part, so the
 * ranks received their meshes strictly in turn with rank 0 idle on the wire.
 * Posted rather than sent, the transfer of one part runs while the next is
 * extracted. At most two parts are held at once -- the one in flight and the
 * one being written -- because a scatter of all of them would hold the whole
 * partitioned mesh in text on rank 0.
 */
struct TextInFlight {
    std::string text;
    long long size = 0;
    std::vector<MPI_Request> requests;

    void Post(std::string data, int to, MPI_Comm comm) {
        text = std::move(data);
        size = static_cast<long long>(text.size());
        requests.assign(1, MPI_REQUEST_NULL);
        MPI_Isend(&size, 1, MPI_LONG_LONG, to, 0, comm, &requests[0]);
        for (long long at = 0; at < size; at += kTextChunk) {
            const int n = static_cast<int>(std::min(kTextChunk, size - at));
            requests.emplace_back();
            MPI_Isend(text.data() + at, n, MPI_CHAR, to, 1, comm, &requests.back());
        }
    }

    void Wait() {
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                    MPI_STATUSES_IGNORE);
        requests.clear();
        std::string().swap(text);
    }
};

std::string ReceiveText(int from, MPI_Comm comm) {
    long long size = 0;
    MPI_Recv(&size, 1, MPI_LONG_LONG, from, 0, comm, MPI_STATUS_IGNORE);
    std::string text(static_cast<size_t>(size), '\0');
    for (long long at = 0; at < size; at += kTextChunk) {
        const int n = static_cast<int>(std::min(kTextChunk, size - at));
        MPI_Recv(&text[at], n, MPI_CHAR, from, 1, comm, MPI_STATUS_IGNORE);
    }
    return text;
}

}  // namespace

ParMesh* LoadParMeshFromPartition(const YamlConfig& config, MPI_Comm comm) {
    return LoadParMeshFromPartition(config.GetPartitionDirectory(),
                                    config.GetPartitionCount(), comm);
}

ParMesh* LoadParMeshFromPartition(const std::string& directory, int nparts,
                                  MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    // One part per rank: a part names its neighbours by rank, so at any other
    // count MPI is asked for ranks that do not exist.
    SEM_CONFIG_REQUIRE(nparts == nprocs,
        "Partition count (" << nparts << ", in " << directory
        << ") must equal number of MPI ranks (" << nprocs << "). Run with "
        << nparts << " ranks, or re-partition the mesh with -n " << nprocs);

    const std::string filename = MeshPartPath(directory, rank);

    // Read file in batches to avoid overwhelming Lustre MDS
    // at large rank counts (2000+). Each rank reads its file into
    // a string buffer; ParMesh construction happens after all reads.
    const int batch_size = 256;
    int num_batches = (nprocs + batch_size - 1) / batch_size;
    std::string mesh_data;

    for (int batch = 0; batch < num_batches; batch++) {
        int batch_start = batch * batch_size;
        int batch_end = std::min(batch_start + batch_size, nprocs);

        if (rank >= batch_start && rank < batch_end) {
            std::ifstream ifs(filename);
            SEM_CONFIG_REQUIRE(ifs.good(),
                "Cannot open partition file: " << filename
                << " (rank " << rank << ")");
            std::ostringstream buf;
            buf << ifs.rdbuf();
            mesh_data = buf.str();
        }

        MPI_Barrier(comm);
    }

    // Construct ParMesh from buffered data (all ranks simultaneously)
    std::istringstream iss(mesh_data);
    ParMesh* pmesh = new ParMesh(comm, iss);

    return pmesh;
}

void UseMeshGeometry(Mesh& mesh) {
    if (mesh.GetNodes() == nullptr) {
        mesh.SetCurvature(1, true, mesh.Dimension(), Ordering::byNODES);
    }
}

ParMesh* LoadParMesh(const YamlConfig& config, MPI_Comm comm) {
    // Check for pre-partitioned mesh first (most memory efficient)
    if (config.UsePartitionedMesh()) {
        return LoadParMeshFromPartition(config, comm);
    }

    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);


    // Rank 0 distribution: Only rank 0 loads serial mesh, partitions,
    // and distributes via MPI. This saves memory for large meshes.
    // Based on https://github.com/mfem/mfem/pull/2669
    std::string mesh_data;

    if (rank == 0) {
        Mesh* serial_mesh = LoadMesh(config);

        std::string partition_method = config.GetMeshPartitionMethod();
        int* partitioning = nullptr;
        CoupledPartition coupled;

        if (partition_method == "cartesian") {
            int nxyz[3] = {1, 1, 1};
            config.GetPartitionGrid(nxyz);

            int dim = serial_mesh->Dimension();
            int total = 1;
            for (int i = 0; i < dim; i++) total *= nxyz[i];
            SEM_CONFIG_REQUIRE(total == nprocs,
                "partition_grid product (" << total << ") must equal nprocs (" << nprocs << ")");

            partitioning = serial_mesh->CartesianPartitioning(nxyz);
        } else if (partition_method == "metis_coupled") {
            coupled = PartitionCoupled(*serial_mesh, nprocs, config.GetFluidAttributes());
            const std::string warning = coupled.Warning();
            if (!warning.empty()) { std::cerr << "WARNING: " << warning << "\n"; }
        }

        // With no partition given, MeshPartitioner makes MFEM's METIS one.
        MeshPartitioner partitioner(*serial_mesh, nprocs,
                                    coupled.part.empty() ? partitioning : coupled.part.data());

        TextInFlight in_flight;
        for (int r = 0; r < nprocs; r++) {
            MeshPart mesh_part;
            partitioner.ExtractPart(r, mesh_part);

            // Not MeshPart::Print. That writes v1.2, which has no place for
            // the named attribute sets, and there is no unpartitioned path --
            // even a single-rank run comes through here -- so printing it
            // plainly is why the names the mesher gave the mesh never reached
            // the solver at any rank count.
            std::ostringstream oss;
            PrintMeshPartWithSets(*serial_mesh, mesh_part, oss);
            std::string data = oss.str();

            if (r == 0) {
                mesh_data = std::move(data);
            } else {
                in_flight.Wait();
                in_flight.Post(std::move(data), r, comm);
            }
        }
        in_flight.Wait();

        delete[] partitioning;
        delete serial_mesh;
    } else {
        mesh_data = ReceiveText(0, comm);
    }

    std::istringstream iss(mesh_data);
    ParMesh* pmesh = new ParMesh(comm, iss);

    return pmesh;
}


// =============================================================================
// Utility Functions
// =============================================================================

// ParseBoundarySide is in common/BoundaryUtils.hpp

namespace {

/// The six side names the fixed numbering knows. A mesh that carries no named
/// sets -- `mesh.type: internal` builds through MakeCartesian, and a gmsh or
/// Exodus file whose groups are unnamed -- still resolves these, because every
/// config written before named sets existed uses them.
bool IsSideName(const std::string& s) {
    return s == "bottom" || s == "top" || s == "left" || s == "right" ||
           s == "front" || s == "back";
}

std::string SetNames(const mfem::Mesh& mesh) {
    std::string out;
    for (const auto& n : mesh.bdr_attribute_sets.GetAttributeSetNames()) {
        if (!out.empty()) out += ", ";
        out += n;
    }
    return out.empty() ? "(none)" : out;
}

/// Resolve one boundary name against the mesh, then the fixed numbering, then
/// -- for Dirichlet only -- a bare integer.
///
/// A name that resolves to nothing aborts rather than being dropped: a
/// misspelt side would otherwise leave a boundary condition out silently.
}  // namespace

int ResolveBoundaryName(const std::string& name, const mfem::Mesh& mesh,
                        int dim, bool allow_integer, Array<int>& out) {
    if (mesh.bdr_attribute_sets.AttributeSetExists(name)) {
        const Array<int>& s = mesh.bdr_attribute_sets.GetAttributeSet(name);
        for (int i = 0; i < s.Size(); ++i) out.Append(s[i]);
        return s.Size();
    }
    if (IsSideName(name)) {
        const int attr = ParseBoundarySide(name, dim);
        SEM_CONFIG_REQUIRE(attr > 0,
                    "boundary side '" << name << "' has no meaning in "
                    << dim << "D");
        // The fixed number is a guess at what the mesh means by the word. When
        // the mesh names that face as another side, the guess is wrong: in a
        // gmsh file whose physical 3 is "left", `top` would be the left face.
        // Other names on it (free_surface, absorbing) are aliases and fine.
        for (const std::string& other : mesh.bdr_attribute_sets.GetAttributeSetNames()) {
            if (other == name || !IsSideName(other)) { continue; }
            const Array<int>& s = mesh.bdr_attribute_sets.GetAttributeSet(other);
            SEM_CONFIG_REQUIRE(s.Find(attr) < 0,
                "boundary '" << name << "' is not a named set on this mesh, so it "
                "would be read as its fixed number " << attr << "; but the mesh "
                "names boundary attribute " << attr << " '" << other << "'. Name '"
                << name << "' in the mesh, or write the set or the number you mean.");
        }
        out.Append(attr);
        return 1;
    }
    if (allow_integer) {
        const int attr = ParseBoundaryAttributeValue(name, dim);
        if (attr > 0) { out.Append(attr); return 1; }
    }
    SEM_CONFIG_REFUSE("boundary '" << name << "' is neither a named set on this mesh "
               "nor one of the six side names. The mesh carries these sets: "
               << SetNames(mesh) << ". Names like 'absorbing' and 'outer' come "
               "from the mesh: box_mesh and sphere_mesh write them, gmsh "
               "$PhysicalNames and Exodus block and sideset names are read "
               "as sets, and mesh.type: internal carries none.");
    return 0;
}


Array<int> GetABCBoundaryAttributes(const ABCConfig& abc, int dim,
                                    const mfem::Mesh& mesh) {
    Array<int> attrs;
    for (const auto& side : abc.sides) {
        ResolveBoundaryName(side, mesh, dim, /*allow_integer=*/false, attrs);
    }
    attrs.Sort();
    attrs.Unique();
    return attrs;
}


void VerifySpongeGeometry(const YamlConfig& config, const ABCConfig& abc) {
    if (abc.sides.empty()) { return; }
    const MeshProvenance built = ProvenanceOfMesh(config);
    if (!built.recorded) { return; }

    if (SpongeGeometryMatchesDomain(built.domain, abc.spherical_chunk)) {
        return;
    }
    const bool mesh_is_spherical =
        (built.domain == "ball" || built.domain == "chunk");

    if (mesh_is_spherical) {
        SEM_CONFIG_REFUSE("boundary.absorbing.geometry is cartesian (the default) and "
                   "the mesh is a " << built.domain << ". A chunk's lateral "
                   "faces are planes through the origin and its inner boundary "
                   "is a sphere, so bounding-box distances describe none of "
                   "them and the sponge would absorb in the wrong place. Write "
                   "`geometry: spherical`.");
    }
    SEM_CONFIG_REFUSE("boundary.absorbing.geometry is spherical and the mesh is not a "
               "ball or a chunk (its plan says `" << built.domain << "`). The "
               "spherical taper measures a radius and two great-circle angles, "
               "which a box has none of.");
}

std::vector<DirichletEntry> GetDirichletEntries(const YamlConfig& config, int dim,
                                                const mfem::Mesh& mesh) {
    // A bare integer resolves to itself, so check that the mesh has it;
    // otherwise the condition would match no boundary element.
    std::set<int> present;
    for (int a : mesh.bdr_attributes) { present.insert(a); }

    std::vector<DirichletEntry> entries;
    // Integers are allowed here and not for absorbing, which is how it already
    // was: ABC sides went through ParseBoundarySide and Dirichlet through
    // ParseBoundaryAttributeValue.
    for (const std::string& name : config.GetDirichletAttributes()) {
        DirichletEntry entry{name, {}};
        ResolveBoundaryName(name, mesh, dim, /*allow_integer=*/true, entry.attrs);
        for (int a : entry.attrs) {
            if (present.count(a)) { continue; }
            std::ostringstream have;
            for (auto it = present.begin(); it != present.end(); ++it) {
                if (it != present.begin()) { have << ", "; }
                have << *it;
            }
            SEM_CONFIG_REFUSE("boundary.dirichlet names attribute " << a
                << ", which is not on this mesh. It carries " << have.str()
                << ". A condition on a boundary that is not there is not a "
                   "stricter run, it is the condition missing.");
        }
        entries.push_back(entry);
    }
    return entries;
}

Array<int> GetDirichletBoundaryAttributes(const YamlConfig& config, int dim,
                                          const mfem::Mesh& mesh) {
    Array<int> attrs;
    for (const DirichletEntry& entry : GetDirichletEntries(config, dim, mesh)) {
        attrs.Append(entry.attrs);
    }
    attrs.Sort();
    attrs.Unique();
    return attrs;
}

Array<int> GetBoundaryVDofs(ParFiniteElementSpace& fes, const Array<int>& attrs) {
    Array<int> vdofs;
    const ParMesh* mesh = fes.GetParMesh();
    if (attrs.Size() == 0 || mesh->bdr_attributes.Size() == 0) { return vdofs; }

    Array<int> marked(mesh->bdr_attributes.Max());
    marked = 0;
    for (int a : attrs) {
        if (a > 0 && a <= marked.Size()) { marked[a - 1] = 1; }
    }
    // Marks this rank's faces' DOFs, then every copy of a shared one.
    Array<int> on_boundary;
    fes.GetEssentialVDofs(marked, on_boundary);
    for (int i = 0; i < on_boundary.Size(); i++) {
        if (on_boundary[i]) { vdofs.Append(i); }
    }
    return vdofs;
}

// =============================================================================
// Mixed Attribute YAML Loading
// =============================================================================

void LoadAttributeMixedFromYaml(
    const std::string& yaml_path,
    std::vector<AttributeMaterialEntry>& entries)
{
    YAML::Node root;
    try {
        root = YAML::LoadFile(yaml_path);
    } catch (const YAML::Exception& e) {
        SEM_CONFIG_REFUSE("Failed to load mixed attribute YAML file: " << yaml_path
                   << "\nError: " << e.what());
    }

    YAML::Node attrs = root["attributes"];
    SEM_CONFIG_REQUIRE(attrs && attrs.IsMap(),
        "Mixed attribute YAML must contain 'attributes' map: " << yaml_path);

    // Get directory of the YAML file for relative path resolution
    std::string yaml_dir;
    size_t last_slash = yaml_path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        yaml_dir = yaml_path.substr(0, last_slash + 1);
    }

    entries.clear();

    for (auto it = attrs.begin(); it != attrs.end(); ++it) {
        AttributeMaterialEntry entry;
        entry.attribute = it->first.as<int>();

        YAML::Node val = it->second;
        SEM_CONFIG_REQUIRE(val["mode"],
            "Attribute " << entry.attribute << " missing 'mode' field");

        entry.mode = val["mode"].as<std::string>();

        // `model` names the data for the two modes this branch adds. The
        // modes semsws already had keep the spellings semsws already uses --
        // `file` for a grid, `vp_file` and its siblings for adios2 -- because
        // this file format is shared and a config written for one has to work
        // in the other.
        auto resolve = [&yaml_dir](const std::string& path) {
            if (path.empty() || path[0] == '/') { return path; }
            return yaml_dir + path;
        };
        const std::string model =
            val["model"] ? val["model"].as<std::string>() : std::string();

        // Each mode takes a fixed set of keys, so a mistyped one is refused
        // rather than read as absent. `constant` takes whatever numbers the
        // material needs and `adios2` any `<name>_file`; both are checked in
        // their branches below.
        static const std::map<std::string, std::set<std::string>> kModeKeys = {
            {"grid", {"mode", "file"}},
            {"radial_1d", {"mode", "model"}},
            {"crust1", {"mode", "model"}},
            {"geographic_grid", {"mode", "model"}},
        };
        const std::string context = "attribute " + std::to_string(entry.attribute)
            + " (" + entry.mode + ") of " + yaml_path;
        if (const auto keys = kModeKeys.find(entry.mode); keys != kModeKeys.end()) {
            std::string err;
            SEM_CONFIG_REQUIRE(CheckKnownKeys(val, keys->second, context, err), err);
        }

        if (entry.mode == "constant") {
            // Read all numeric fields into params map (material_type agnostic)
            // Common fields: vp, vs, rho, qkappa, qmu
            // VTI fields: vp0, vs0, epsilon, delta, gamma (future)
            // The Loader will extract the fields it needs based on material_type
            for (auto field_it = val.begin(); field_it != val.end(); ++field_it) {
                std::string key = field_it->first.as<std::string>();
                if (key == "mode") continue;  // Skip mode field

                // Every other key is a property, and a property is a number.
                // One that does not parse is a mistake, not a key to skip.
                real_t value = 0;
                SEM_CONFIG_REQUIRE(field_it->second.IsScalar()
                            && YAML::convert<real_t>::decode(field_it->second, value),
                    "`" << key << "` in " << context << " is not a number");
                entry.params[key] = value;
            }

            // Basic validation: rho is always required
            SEM_CONFIG_REQUIRE(entry.params.count("rho") > 0,
                "Attribute " << entry.attribute
                << " (constant) must have 'rho' field");
        }
        else if (entry.mode == "grid") {
            SEM_CONFIG_REQUIRE(val["file"],
                "Attribute " << entry.attribute
                << " (grid) must have 'file' field");

            std::string grid_file = val["file"].as<std::string>();
            // Resolve relative path from YAML directory
            if (!grid_file.empty() && grid_file[0] != '/') {
                entry.grid_file = yaml_dir + grid_file;
            } else {
                entry.grid_file = grid_file;
            }
        }
        else if (entry.mode == "radial_1d") {
            // A reference model by name, evaluated at the quadrature points.
            // The layers keep their gradients, which a constant per attribute
            // cannot: PREM's outer core moves 22% across one band.
            SEM_CONFIG_REQUIRE(!model.empty(),
                "Attribute " << entry.attribute
                << " (radial_1d) must name a model in 'model', such as 'prem'");
            entry.radial_model = model;
        }
        else if (entry.mode == "crust1") {
            // The band is crust, and its properties come from CRUST1.0 rather
            // than from the 1D model. Saying which bands are crust is the
            // point: the alternative infers it from "above the Moho".
            //
            // `crust1` is a name, the way `prem` is -- the model is bundled,
            // so nothing has to say where it is. A path is still accepted, for
            // a copy kept elsewhere.
            entry.crust1.directory =
                (model.empty() || model == "crust1") ? Geo::BundledCrust1()
                                                     : resolve(model);
        }
        else if (entry.mode == "geographic_grid") {
            // A tomographic model over this band, on its own lattice of
            // longitude, latitude and depth. Unlike `crust1` there is nothing
            // bundled to fall back on -- the model is the run's own data --
            // so an absent `model` is refused rather than defaulted, as
            // `radial_1d` refuses one above.
            SEM_CONFIG_REQUIRE(!model.empty(),
                "Attribute " << entry.attribute
                << " (geographic_grid) must name a file in 'model'. It is the"
                   " only key this mode takes, and there is no model bundled"
                   " with the code to fall back on.");
            entry.grid_file = resolve(model);
            std::ifstream probe(entry.grid_file.c_str());
            SEM_CONFIG_REQUIRE(probe,
                "Attribute " << entry.attribute
                << " (geographic_grid): cannot read " << entry.grid_file
                << ". A relative path is taken from the directory holding "
                << yaml_path << ", not from the working directory.");
        }
        else if (entry.mode == "adios2") {
            // Per-field BP file paths. vp_file/rho_file mandatory; others optional.
            // material_type-aware fields (vs only matters for elastic, qmu likewise).
            auto resolve_path = [&yaml_dir](const std::string& p) {
                if (p.empty() || p[0] == '/') return p;
                return yaml_dir + p;
            };
            // Every `<name>_file`, for an anisotropic band; the isotropic
            // loader checks vp_file and rho_file are among them.
            for (auto f = val.begin(); f != val.end(); ++f) {
                const std::string key = f->first.as<std::string>();
                if (key == "mode") { continue; }
                const std::string suffix = "_file";
                SEM_CONFIG_REQUIRE(key.size() > suffix.size()
                    && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0,
                    "Unknown key `" << key << "` in " << context
                    << " (allowed: mode and <name>_file)");
                entry.adios2_files[key.substr(0, key.size() - suffix.size())] =
                    resolve_path(f->second.as<std::string>());
            }
            SEM_CONFIG_REQUIRE(val["rho_file"],
                "Attribute " << entry.attribute
                << " (adios2) must have 'rho_file' field");
            if (val["vp_file"]) {
                entry.adios2_vp_file = resolve_path(val["vp_file"].as<std::string>());
            }
            entry.adios2_rho_file = resolve_path(val["rho_file"].as<std::string>());
            if (val["vs_file"])
                entry.adios2_vs_file = resolve_path(val["vs_file"].as<std::string>());
            SEM_CONFIG_REQUIRE(!val["qkappa_file"] && !val["qmu_file"],
                "Attribute " << entry.attribute << ": `qkappa_file` /"
                " `qmu_file` are now `qinv_kappa_file` / `qinv_mu_file`, and"
                " the .bp files they name hold 1/Q rather than Q. Re-export the"
                " model with semsws_export_model. See Q_PARAMETERISATION.md.");
            if (val["qinv_kappa_file"])
                entry.adios2_qinv_kappa_file =
                    resolve_path(val["qinv_kappa_file"].as<std::string>());
            if (val["qinv_mu_file"])
                entry.adios2_qinv_mu_file =
                    resolve_path(val["qinv_mu_file"].as<std::string>());
        }
        else {
            SEM_CONFIG_REFUSE("Unknown mode '" << entry.mode
                       << "' for attribute " << entry.attribute
                       << ". Supported: 'constant', 'grid', 'radial_1d',"
                          " 'crust1', 'geographic_grid', 'adios2'");
        }

        entries.push_back(entry);
    }

    SEM_CONFIG_REQUIRE(!entries.empty(),
        "No attribute entries found in YAML file: " << yaml_path);
}


// =============================================================================
// SemSpace
// =============================================================================

SemSpace LoadSemSpace(const YamlConfig& config, MPI_Comm comm, int vdim) {
    SemSpace out;
    out.order = config.GetOrder();
    out.dim   = config.GetDimension();

    out.mesh.reset(LoadParMesh(config, comm));
    UseMeshGeometry(*out.mesh);

    out.fec = std::make_unique<H1_FECollection>(out.order, out.dim,
                                                BasisType::GaussLobatto);
    out.fes = std::make_unique<ParFiniteElementSpace>(out.mesh.get(),
                                                      out.fec.get(), vdim);
    return out;
}

}  // namespace SEM
