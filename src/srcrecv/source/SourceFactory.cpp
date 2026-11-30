// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SourceFactory.cpp
 * @brief PointSourceCollection::FromConfig factory methods
 *
 * Each factory:
 *   1. Add*() to register all sources (position only, no STF)
 *   2. Setup() for batch PointFinder
 *   3. SetSTF() for local sources only (zero allocation on non-local ranks)
 */

#include "srcrecv/Source.hpp"

#include "common/BoundaryUtils.hpp"
#include "config/ConfigLoaders.hpp"
#include "srcrecv/DatumPlacement.hpp"
#include "util/SurfaceProjector.hpp"

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

// =============================================================================
// PointSourceCollection Factory Methods
// =============================================================================

namespace {

/// The mesh that carries the boundary names: the parent where there is one.
ParMesh& NamesOn(ParFiniteElementSpace* fes, const ParMesh* parent) {
    return parent ? *const_cast<ParMesh*>(parent) : *fes->GetParMesh();
}

/**
 * @brief Every source's position, each moved onto the boundary its config
 *        named, if it named one; in registration order.
 *
 * The placement itself is `PlaceOnDatum`, shared with the receivers, one
 * collective per boundary named. What is left here is the part
 * that is a source's own: a source that cannot be placed stops the run rather
 * than being dropped, because a shot that silently moved or vanished is not a
 * shot, and each one says where it went.
 *
 * `names_on` is the parent mesh in a coupled run. A `ParSubMesh` carries none
 * of the mesh's boundary names, and the fluid-solid interface is a boundary of
 * the parent, so a source asking for `ground` has to be told about the whole
 * mesh rather than the side it will end up on. `ray` is the line a source
 * drops along: the last axis in a box, the radius on a globe.
 */
template <int Dim, typename ConfigT>
std::vector<Vector> PlacedPositions(const ConfigT& config, ParMesh& names_on,
                                    Ray ray) {
    std::vector<Vector> pos;
    std::vector<const VerticalReference*> datum;
    std::vector<int> id;
    std::vector<const real_t*> height;
    auto collect = [&](const auto& src) {
        Vector p(Dim);
        for (int d = 0; d < Dim; d++) { p[d] = src.location[d]; }
        pos.push_back(p);
        datum.push_back(&src.relative_to);
        id.push_back(src.id);
        height.push_back(&src.height_above_boundary);
    };
    SourceConfig::ForEachInOrder(config, collect);

    std::vector<DatumRequest> requests;
    std::vector<size_t> which;
    for (size_t i = 0; i < pos.size(); i++) {
        if (!datum[i]->IsProjected()) { continue; }
        requests.push_back({&pos[i], datum[i], "source " + std::to_string(id[i]),
                            height[i]});
        which.push_back(i);
    }
    std::map<std::string, std::unique_ptr<SurfaceProjector>> made;
    const std::vector<real_t> moved = PlaceOnDatum(requests, names_on, made, ray);
    for (size_t k = 0; k < which.size(); k++) {
        if (Mpi::Root() && moved[k] > 0.0) {
            std::cout << "  Source " << id[which[k]] << " placed on '"
                      << datum[which[k]]->text << "', moved " << moved[k]
                      << " m" << std::endl;
        }
    }
    return pos;
}

/// The configured moment tensor, symmetric by construction.
DenseMatrix MomentOf(const SourceConfig::MomentTensorSource2D& src) {
    DenseMatrix moment(2, 2);
    moment(0, 0) = src.Mxx;
    moment(1, 1) = src.Myy;
    moment(0, 1) = moment(1, 0) = src.Mxy;
    return moment;
}

DenseMatrix MomentOf(const SourceConfig::MomentTensorSource3D& src) {
    DenseMatrix moment(3, 3);
    moment(0, 0) = src.Mxx;
    moment(1, 1) = src.Myy;
    moment(2, 2) = src.Mzz;
    moment(0, 1) = moment(1, 0) = src.Mxy;
    moment(0, 2) = moment(2, 0) = src.Mxz;
    moment(1, 2) = moment(2, 1) = src.Myz;
    return moment;
}

/// The wavelet spread over the components by `weights`.
template <int Dim>
SourceTimeFunction VectorSTF(const SourceConfig::WaveletConfig& wavelet,
                             int nt, real_t dt,
                             const std::vector<real_t>& weights) {
    SourceTimeFunction base = SourceTimeFunction::FromConfig(wavelet, nt, dt);
    DenseMatrix data(nt, Dim);
    for (int t = 0; t < nt; t++) {
        const real_t val = base.GetValue(t, 0);
        for (int d = 0; d < Dim; d++) { data(t, d) = val * weights[d]; }
    }
    return SourceTimeFunction(data, dt);
}

/// Every source of a collection on one side is a kind that side carries
/// (KindInfo::fluid). The loader refuses the others with what to write; one
/// that got here would be injected as something it is not.
template <typename ConfigT>
void VerifyKinds(const ConfigT& config, bool fluid) {
    SourceConfig::ForEachInOrder(config, [&](const auto& src) {
        const SourceConfig::KindInfo& kind = SourceConfig::InfoOf(SourceConfig::KindOf(src));
        MFEM_VERIFY(kind.fluid == fluid, "source " << src.id << " is a " << kind.name
                    << ", which a " << (fluid ? "fluid" : "solid") << " does not carry");
    });
}

/**
 * @brief The time functions rank 0 kept, sent to the ranks that own them.
 *
 * A bundle is read on rank 0 of MPI_COMM_WORLD, which keeps every source's
 * samples and sends the others only the geometry (ReadSourcesOnRoot): until the
 * sources are located nobody knows who needs which STF. Now it is known, so
 * each owner gets its own sources' samples point to point and no other rank
 * gets any. Collective over @a comm; the walk is SourceConfig::ForEachInOrder's, so
 * index i is the collection's source i.
 *
 * @return per source, the wavelet with its samples for a source this rank owns
 *         and was sent; an empty wavelet otherwise (use the config's own)
 */
template <typename ConfigT>
std::vector<SourceConfig::WaveletConfig> DeliverRootSamples(
    const ConfigT& config, const PointSourceCollection& collection, MPI_Comm comm) {
    std::vector<const SourceConfig::WaveletConfig*> wavelet;
    auto collect = [&](const auto& src) { wavelet.push_back(&src.wavelet); };
    SourceConfig::ForEachInOrder(config, collect);
    const int n = static_cast<int>(wavelet.size());
    std::vector<SourceConfig::WaveletConfig> delivered(static_cast<size_t>(n));

    // Every rank holds the same flags: they came with the geometry.
    std::vector<int> flagged;
    for (int i = 0; i < n; i++) {
        if (wavelet[static_cast<size_t>(i)]->stf_on_root) { flagged.push_back(i); }
    }
    if (flagged.empty()) { return delivered; }

    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Group world_group, group;
    MPI_Comm_group(MPI_COMM_WORLD, &world_group);
    MPI_Comm_group(comm, &group);
    const int world_root = 0;
    int root = MPI_UNDEFINED;
    MPI_Group_translate_ranks(world_group, 1, &world_root, group, &root);
    MPI_Group_free(&world_group);
    MPI_Group_free(&group);
    MFEM_VERIFY(root != MPI_UNDEFINED,
                "the HDF5 sources were read on world rank 0, which is not in "
                "the communicator the sources are built on");

    const int m = static_cast<int>(flagged.size());
    std::vector<int> mine(static_cast<size_t>(m), -1);
    for (int k = 0; k < m; k++) {
        if (collection.GetSource(flagged[static_cast<size_t>(k)])->IsLocal()) {
            mine[static_cast<size_t>(k)] = rank;
        }
    }
    std::vector<int> owner(static_cast<size_t>(m), -1);
    MPI_Reduce(mine.data(), owner.data(), m, MPI_INT, MPI_MAX, root, comm);

    const MPI_Datatype type = MPITypeMap<real_t>::mpi_type;
    if (rank == root) {
        std::vector<MPI_Request> sent;
        for (int k = 0; k < m; k++) {
            const int to = owner[static_cast<size_t>(k)];
            if (to < 0 || to == root) { continue; }
            const std::vector<real_t>& samples =
                wavelet[static_cast<size_t>(flagged[static_cast<size_t>(k)])]->stf_samples;
            sent.emplace_back();
            MPI_Isend(samples.data(), static_cast<int>(samples.size()), type, to,
                      k, comm, &sent.back());
        }
        MPI_Waitall(static_cast<int>(sent.size()), sent.data(), MPI_STATUSES_IGNORE);
        return delivered;
    }
    for (int k = 0; k < m; k++) {
        if (mine[static_cast<size_t>(k)] < 0) { continue; }
        const size_t i = static_cast<size_t>(flagged[static_cast<size_t>(k)]);
        MPI_Status status;
        MPI_Probe(root, k, comm, &status);
        int count = 0;
        MPI_Get_count(&status, type, &count);
        delivered[i] = *wavelet[i];
        delivered[i].stf_samples.resize(static_cast<size_t>(count));
        MPI_Recv(delivered[i].stf_samples.data(), count, type, root, k, comm,
                 MPI_STATUS_IGNORE);
    }
    return delivered;
}

/// The wavelet to build source @a i from: the one DeliverRootSamples received,
/// when it received one, and the config's otherwise.
const SourceConfig::WaveletConfig& WaveletOf(
    const SourceConfig::WaveletConfig& configured,
    const std::vector<SourceConfig::WaveletConfig>& delivered, int i) {
    const SourceConfig::WaveletConfig& d = delivered[static_cast<size_t>(i)];
    return d.stf_samples.empty() ? configured : d;
}

/// Elastic: forces and moment tensors. 2D and 3D differ only in the tensor's
/// components, which `Dim` already carries.
template <int Dim, typename ConfigT>
std::unique_ptr<PointSourceCollection> BuildElastic(
    const ConfigT& config, ParFiniteElementSpace* fes,
    int nt, real_t dt, MPI_Comm comm, const ParMesh* parent, Ray ray) {

    VerifyKinds(config, /*fluid=*/false);
    auto collection = std::make_unique<PointSourceCollection>(fes, comm);
    ParMesh& names_on = NamesOn(fes, parent);

    // Phase 1: register every source, position only.
    const std::vector<Vector> placed = PlacedPositions<Dim>(config, names_on, ray);
    size_t at = 0;
    const auto none = [](const auto&) {};   // no pressure: VerifyKinds
    SourceConfig::ForEachInOrder(config,
        [&](const auto& src) { collection->AddSingleForce(src.id, placed[at++]); },
        none,
        [&](const auto& src) {
            collection->AddMomentTensor(src.id, placed[at++], MomentOf(src));
        });

    // Phase 2: one batch PointFinder for all of them.
    collection->Setup();

    // Phase 3: STF for local sources only. The wavelet is built inside the
    // locality test, so a rank that owns none of them allocates nothing.
    const std::vector<SourceConfig::WaveletConfig> delivered =
        DeliverRootSamples(config, *collection, comm);
    int src_idx = 0;
    auto set_stf_if_local = [&](auto&& make_stf) {
        if (collection->GetSource(src_idx)->IsLocal()) {
            collection->SetSTF(src_idx, make_stf());
        }
        src_idx++;
    };

    SourceConfig::ForEachInOrder(config,
        [&](const auto& src) {
            set_stf_if_local([&] {
                return VectorSTF<Dim>(WaveletOf(src.wavelet, delivered, src_idx),
                                      nt, dt, src.direction);
            });
        },
        none,
        [&](const auto& src) {
            set_stf_if_local([&] {
                return SourceTimeFunction::FromConfig(
                    WaveletOf(src.wavelet, delivered, src_idx), nt, dt);
            });
        });

    return collection;
}

/// Acoustic: pressures, each a single force scaled by kappa, phi-integrated
/// where the run asks for it.
template <int Dim, typename ConfigT, typename KappaT>
std::unique_ptr<PointSourceCollection> BuildAcoustic(
    const ConfigT& config, ParFiniteElementSpace* fes, const KappaT& kappa,
    int nt, real_t dt, MPI_Comm comm, bool phi_integrate,
    const ParMesh* parent, Ray ray) {

    VerifyKinds(config, /*fluid=*/true);
    auto collection = std::make_unique<PointSourceCollection>(fes, comm);
    ParMesh& names_on = NamesOn(fes, parent);

    // Phase 1: register every source, position only.
    const std::vector<Vector> placed = PlacedPositions<Dim>(config, names_on, ray);
    size_t at = 0;
    auto add = [&](const auto& src) {
        collection->AddSingleForceAcoustic(src.id, placed[at++], kappa);
    };
    SourceConfig::ForEachInOrder(config, add);

    // Phase 2: one batch PointFinder for all of them.
    collection->Setup();

    // Phase 3: STF for local sources only.
    const std::vector<SourceConfig::WaveletConfig> delivered =
        DeliverRootSamples(config, *collection, comm);
    int src_idx = 0;
    auto set_stf_if_local = [&](const SourceConfig::WaveletConfig& wavelet,
                                bool apply_phi) {
        if (collection->GetSource(src_idx)->IsLocal()) {
            SourceTimeFunction stf = SourceTimeFunction::FromConfig(
                WaveletOf(wavelet, delivered, src_idx), nt, dt);
            if (apply_phi) { stf.ApplyPhiIntegration(); }
            collection->SetSTF(src_idx, std::move(stf));
        }
        src_idx++;
    };

    SourceConfig::ForEachInOrder(config, [&](const auto& src) {
        set_stf_if_local(src.wavelet, phi_integrate);
    });

    return collection;
}

}  // namespace

std::unique_ptr<PointSourceCollection> PointSourceCollection::FromConfig(
    const SourceConfig::Config2D& config,
    ParFiniteElementSpace* fes,
    int nt, real_t dt, MPI_Comm comm,
    const ParMesh* parent, Ray ray) {
    return BuildElastic<2>(config, fes, nt, dt, comm, parent, ray);
}

std::unique_ptr<PointSourceCollection> PointSourceCollection::FromConfig(
    const SourceConfig::Config3D& config,
    ParFiniteElementSpace* fes,
    int nt, real_t dt, MPI_Comm comm,
    const ParMesh* parent, Ray ray) {
    return BuildElastic<3>(config, fes, nt, dt, comm, parent, ray);
}

std::unique_ptr<PointSourceCollection> PointSourceCollection::FromConfigAcoustic(
    const SourceConfig::Config2D& config,
    ParFiniteElementSpace* fes,
    const MaterialField& kappa,
    int nt, real_t dt, MPI_Comm comm, bool phi_integrate,
    const ParMesh* parent, Ray ray) {
    return BuildAcoustic<2>(config, fes, kappa, nt, dt, comm, phi_integrate,
                            parent, ray);
}

std::unique_ptr<PointSourceCollection> PointSourceCollection::FromConfigAcoustic(
    const SourceConfig::Config3D& config,
    ParFiniteElementSpace* fes,
    const MaterialField3D& kappa,
    int nt, real_t dt, MPI_Comm comm, bool phi_integrate,
    const ParMesh* parent, Ray ray) {
    return BuildAcoustic<3>(config, fes, kappa, nt, dt, comm, phi_integrate,
                            parent, ray);
}

}  // namespace SEM
