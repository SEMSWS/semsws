// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SrcRecvLoaders.cpp
 * @brief Source/Receiver loader implementations
 *
 * Separated from ConfigLoaders.cpp to break circular dependency.
 */

#include "srcrecv/SrcRecvLoaders.hpp"
#include <algorithm>
#include <memory>
#include <map>
#include "common/BoundaryUtils.hpp"
#include "config/ConfigLoaders.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/DatumPlacement.hpp"
#include "srcrecv/FibreLayout.hpp"
#include "config/H5Read.hpp"
#include "config/HDF5SourceReceiverReader.hpp"
#include "config/ObservationSchema.hpp"
#include "srcrecv/ObservedTypes.hpp"
#include "util/SurfaceProjector.hpp"
#include "common/Types.hpp"
#include <cmath>
#include <limits>
#include <iostream>

namespace SEM {

// =============================================================================
// Dimension Validation
// =============================================================================

static void ValidateReceiverDimensions(const std::vector<ReceiverDef>& defs, int dim, int rank) {
    if (rank != 0) return;

    if (dim == 2) {
        for (size_t i = 0; i < defs.size(); i++) {
            const auto& def = defs[i];
            if (std::abs(def.location[2]) > 1e-10) {
                std::cerr << "WARNING: Receiver " << i << " (" << def.name
                          << ") has z-coordinate " << def.location[2]
                          << " but simulation is 2D. Z-coordinate will be ignored.\n";
            }
        }
    }
}

// =============================================================================
// Source Time Function
// =============================================================================

// =============================================================================
// DAS fibres
// =============================================================================

namespace {

/**
 * @brief An observation file's DAS channels for a shot: those its records
 *        name, recording what they hold; with no records (a forward run's
 *        input), every channel, recording strain rate.
 */
std::vector<DasChannel> ObservationDas(const std::string& path, int shot_id, int dim,
                                       std::vector<ReceiverType>& types) {
    namespace OS = ObservationSchema;
    H5Id file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    MFEM_VERIFY(file.id >= 0, "cannot open " << path);
    std::map<long long, DasChannel> all = ReadObservationDas(file, dim);
    std::map<long long, ReceiverType> recorded;
    const std::string data = std::string(OS::kGroupShots) + "/" + std::to_string(shot_id)
                             + "/" + OS::kGroupData;
    bool any = false;
    if (H5Read::Has(file, data)) {
        H5Id dg(H5Gopen2(file, data.c_str(), H5P_DEFAULT), H5Id::Group);
        for (const std::string& key : H5Read::Children(dg)) {
            H5Id kg(H5Gopen2(dg, key.c_str(), H5P_DEFAULT), H5Id::Group);
            any = true;
            const ReceiverType t = ParseObservedType(key);
            if (!IsFibreReceiverType(t)) { continue; }
            for (long long row : H5Read::Longs(kg, OS::kDatasetRow)) { recorded[row] = t; }
        }
    }
    std::vector<DasChannel> out;
    for (auto& [row, ch] : all) {
        const auto it = recorded.find(row);
        if (any && it == recorded.end()) { continue; }
        types.push_back(any ? it->second : ReceiverType::DasStrainRate);
        out.push_back(std::move(ch));
    }
    return out;
}

/**
 * @brief The channels of every fibre, each fibre placed as its stations are.
 *
 * - A path's vertices are positions as a station's are: under a datum their
 *   vertical coordinate is a height above it (or depth_below's), never
 *   positive. The path is drawn as LayFibres draws it -- chords refined until
 *   none is further from the surface than a hundredth of the gauge, every
 *   point placed -- and the channels are laid out along the placed curve,
 *   whose arc length and tangents include its slope.
 * - A fibre given by its channels' positions is the path through them, in
 *   order, placed the same way; each channel sits at its own position's arc
 *   length on the placed curve, so channels need not be evenly spaced.
 * - A file's channels are the ones a run wrote, operator and all.
 */
std::vector<DasChannel> MakeDasChannels(
    const YamlConfig& config, ParFiniteElementSpace& fes, MPI_Comm comm,
    ParMesh& names_on, std::map<std::string, std::unique_ptr<SurfaceProjector>>& projectors,
    Ray ray, std::vector<ReceiverType>& types) {
    const int dim = config.GetDimension();
    std::vector<DasChannel> out;
    // An adjoint run's channels are its bundle's, gauges and all (ConfigSchema
    // says the key is not read).
    if (config.RunsAdjoint()) { return out; }
    const std::vector<ReceiverConfig::DasFibreDef> fibres = config.GetDasFibres();
    const std::string bundle = config.GetSourceFile();
    if (!bundle.empty() && HDF5SourceReceiverReader::IsObservationFile(bundle)) {
        MFEM_VERIFY(fibres.empty(), "receivers.das: the observation file " << bundle
                    << " holds the fibres, placed; give them there, not in the YAML");
        return ObservationDas(bundle, config.GetSourceShotId(), dim, types);
    }
    if (fibres.empty()) { return out; }
    std::vector<FibreGeometry> geometry;
    for (size_t f = 0; f < fibres.size(); f++) {
        const auto& fib = fibres[f];
        if (!fib.file.empty()) { continue; }
        FibreGeometry g;
        g.name = fib.name;
        g.channels_at_points = fib.path.empty();
        g.points = g.channels_at_points ? fib.channels : fib.path;
        g.channel_spacing = fib.channel_spacing;
        g.first_channel_at = fib.first_channel_at;
        g.n_channels = fib.n_channels;
        g.gauge_length = fib.gauge_length;
        g.anchor = ParseGaugeAnchor(fib.gauge_anchor);
        g.response.pulse_length = fib.pulse_length;
        g.response.average_points = fib.spatial_average;
        g.response.average_spacing = fib.average_spacing > 0.0 ? fib.average_spacing
                                                               : fib.channel_spacing;
        geometry.push_back(std::move(g));
    }
    std::vector<std::vector<DasChannel>> made_all;
    if (!geometry.empty()) {
        made_all = LayFibres(geometry, dim, FibreStep(*fes.GetParMesh(), comm), names_on,
                             projectors, ray);
    }
    size_t next = 0;
    for (size_t f = 0; f < fibres.size(); f++) {
        const auto& fib = fibres[f];
        const ReceiverType type = fib.quantity == "strain"
            ? ReceiverType::DasStrain : ReceiverType::DasStrainRate;
        std::vector<DasChannel> made = fib.file.empty()
            ? std::move(made_all[next++]) : ReadDasChannels(fib.file, dim, fib.name);
        for (auto& ch : made) {
            out.push_back(std::move(ch));
            types.push_back(type);
        }
    }
    return out;
}

}  // namespace

// =============================================================================
// Receiver Loading
// =============================================================================

ReceiverArray* LoadReceivers(
    const YamlConfig& config,
    ParFiniteElementSpace& fes,
    MPI_Comm comm,
    DomainType domain,
    int nt,
    real_t dt,
    const mfem::ParMesh* parent) {

    int dim = config.GetDimension();
    ParMesh& names_on = parent ? *const_cast<ParMesh*>(parent)
                               : *fes.GetParMesh();
    // A globe's vertical is radial and is a different direction at every
    // station, so it cannot be an axis. Which one this mesh is is what the
    // geographic transform answers.
    const Ray ray = config.GeoTransformOrNull() ? Ray::Radial : Ray::LastAxis;
    ReceiverArray* receivers = new ReceiverArray(fes, comm, domain);

    // External file and line expansion are handled by GetAllReceivers()
    // (YamlConfig::ParseReceivers loads from receivers.file if specified)

    const std::vector<ReceiverDef>& rec_list = config.GetAllReceivers();

    // Validate receiver dimensions
    int rank;
    MPI_Comm_rank(comm, &rank);
    ValidateReceiverDimensions(rec_list, dim, rank);

    // One projector per boundary asked for, built only when something asks.
    // Building it walks the boundary and cuts a submesh, which is not worth
    // doing for a run that places its stations by coordinate as before.
    std::map<std::string, std::unique_ptr<SurfaceProjector>> projectors;

    // Every station's position first, then all the projections in one
    // collective, then the receivers.
    const size_t nrec = rec_list.size();
    std::vector<Vector> positions(nrec, Vector(dim));
    std::vector<real_t> heights(nrec, 0.0);
    std::vector<DatumRequest> requests;
    for (size_t i = 0; i < nrec; i++) {
        const auto& rec_def = rec_list[i];
        for (int d = 0; d < dim; d++) {
            positions[i](d) = rec_def.location[d];
        }

        // What the config asked for, kept before the projection overwrites it.
        // The placed position cannot give it back: an offset computed from a
        // point already on the boundary is zero, and applying it returns the
        // same point. The bundle records it so a later run -- on this mesh or a
        // finer one -- can place the station again rather than inherit a
        // coordinate that was only ever true of one mesh.
        if (rec_def.relative_to.IsProjected()) {
            // Recorded when the entry was read, whatever it was read from:
            // a config's vertical coordinate, a geographic depth, or a
            // bundle's own record. Absent means a bundle that never placed
            // anything, and that is refused rather than re-read as an offset.
            VerifyBundleStatesHeight(rec_def.has_height_above_boundary,
                                     "receivers",
                                     "station '" + rec_def.name + "'");
            heights[i] = rec_def.height_above_boundary;
            requests.push_back({&positions[i], &rec_def.relative_to,
                                "receiver '" + rec_def.name + "'", &heights[i]});
        }
    }
    const int projected = static_cast<int>(requests.size());
    real_t furthest = 0.0;
    for (real_t moved : PlaceOnDatum(requests, names_on, projectors, ray)) {
        furthest = std::max(furthest, moved);
    }

    for (size_t i = 0; i < nrec; i++) {
        const auto& rec_def = rec_list[i];
        const Vector& position = positions[i];
        const bool has_height = rec_def.relative_to.IsProjected();
        const real_t& height = heights[i];

        // Filter receiver types by domain compatibility. Pressure is
        // fluid-only; displacement/velocity/acceleration/strain are
        // solid-only. Without this filter a coupled simulation would
        // try to locate a solid-domain station in the fluid submesh
        // (or vice versa) and abort with "Receiver not found in mesh".
        // For single-physics runs every receiver's types already match
        // the simulation's domain, so the filter is a no-op and does
        // not change behavior.
        bool any_added = false;
        for (const auto& type_str : rec_def.types) {
            ReceiverType rec_type = StringToReceiverType(type_str);
            const DomainType type_domain =
                IsAcousticReceiverType(rec_type) ? DomainType::Fluid
                                                 : DomainType::Solid;
            if (type_domain != domain) continue;
            receivers->AddReceiver(rec_def.name, position, rec_type,
                                   rec_def.weight,
                                   has_height ? &height : nullptr);
            any_added = true;
        }
        (void)any_added;  // silent skip is fine — station is on the other side
    }

    // A fibre is laid in the solid: the fluid side of a coupled run takes
    // none, and a gauge that reaches the water stops the run (Setup).
    if (domain == DomainType::Solid) {
        if (parent) { receivers->SetFluidSideMesh(const_cast<ParMesh*>(parent)); }
        std::vector<ReceiverType> das_types;
        std::vector<DasChannel> das = MakeDasChannels(config, fes, comm, names_on,
                                                      projectors, ray, das_types);
        for (size_t i = 0; i < das.size(); i++) {
            receivers->AddDasChannel(std::make_shared<const DasChannel>(std::move(das[i])),
                                     das_types[i]);
        }
        if (!das.empty() && rank == 0) {
            std::cout << "  DAS channels: " << das.size() << std::endl;
        }
    }

    if (projected > 0 && rank == 0) {
        std::cout << "  Receivers placed on a boundary: " << projected
                  << ", moved up to " << furthest << " m" << std::endl;
    }

    receivers->Setup(nt, dt);
    return receivers;
}

}  // namespace SEM
