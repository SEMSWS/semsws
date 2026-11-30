// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SimulationIONew.cpp
 * @brief Implementation of SimulationIO template class
 */

#include "simulation/SimulationIO.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"
#include "srcrecv/HDF5SourceReceiverWriter.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>

namespace SEM {

// =============================================================================
// Output names
// =============================================================================

std::string SummaryPath(const YamlConfig& config)
{
    std::string outdir = config.GetOutputDirectory();
    if (!outdir.empty() && outdir.back() != '/') { outdir += '/'; }
    const std::string summary = config.GetSummaryFile();
    if (summary.empty()) {
        return outdir.empty() ? std::string{} : outdir + "summary.txt";
    }
    return summary[0] == '/' ? summary : outdir + summary;
}

template<int Dim>
void SaveShotReceivers(ReceiverArray& receivers, const YamlConfig& config,
                       int nt, real_t dt, real_t t0,
                       const PointSourceCollection* sources,
                       const PointSourceCollection* pressures)
{
    const int shot_id = config.GetSourceShotId();
    receivers.SetShotId(shot_id);

    // The sources as the config wrote them, STF samples from
    // SourceTimeFunction::FromConfig (deterministic), on the traces' times.
    std::vector<HDF5SourceWriteEntry> entries;
    if constexpr (Dim == 2) {
        entries = BuildSourceWriteEntries(LoadSourceConfig2D(config), nt, dt, t0);
    } else {
        entries = BuildSourceWriteEntries(LoadSourceConfig3D(config), nt, dt, t0);
    }

    // The entries carry what the config wrote, which for a source placed
    // against a boundary is an offset and not a position at all -- the
    // receivers have always written where the station ended up, and the two
    // sides disagreeing under one attribute name is worse than either
    // convention. So the placed position replaces it; the offset the config
    // asked for rides along separately, exactly as on the receiver side.
    //
    // Registration order is the config's -- forces, pressures, then moment
    // tensors -- so in one collection entry i is source i. Split by side, a
    // pressure is the next of the fluid's and anything else the next of the
    // solid's, which registers its forces before its moment tensors.
    int next_solid = 0, next_fluid = 0;
    const Vector* first = nullptr;
    for (std::size_t i = 0; i < entries.size(); i++) {
        const SourceConfig::KindInfo* kind = SourceConfig::FindKind(entries[i].type);
        const bool pressure = pressures && kind && kind->fluid;
        const PointSourceCollection* from = pressure ? pressures : sources;
        const int k = pressures ? (pressure ? next_fluid++ : next_solid++)
                                : static_cast<int>(i);
        if (!from || k >= from->NumSources()) { continue; }
        const Vector& placed = from->GetSource(k)->Position();
        if (i == 0) { first = &placed; }
        if (placed.Size() != Dim) { continue; }
        for (int d = 0; d < Dim; d++) { entries[i].position[d] = placed(d); }
    }
    receivers.SetOutputSourceContext(std::move(entries));
    receivers.Save(shot_id, t0, first);
}

void SaveShotTraces(ReceiverArray& receivers, const std::string& dir,
                    const std::string& name, int shot_id, real_t t0)
{
    receivers.SetOutputConfig("hdf5", dir, name);
    receivers.SetShotId(shot_id);
    receivers.Save(shot_id, t0, nullptr);
}

template void SaveShotReceivers<2>(ReceiverArray&, const YamlConfig&, int, real_t,
                                   real_t, const PointSourceCollection*,
                                   const PointSourceCollection*);
template void SaveShotReceivers<3>(ReceiverArray&, const YamlConfig&, int, real_t,
                                   real_t, const PointSourceCollection*,
                                   const PointSourceCollection*);

// =============================================================================
// Constructor
// =============================================================================

template<int Dim>
SimulationIO<Dim>::SimulationIO(MPI_Comm comm)
    : comm_(comm)
{
    MPI_Comm_rank(comm_, &rank_);
}

// =============================================================================
// Diagnostics
// =============================================================================

template<int Dim>
void SimulationIO<Dim>::PrintSummary(std::ostream& os,
                                      const SimulationComponents<Dim>& components,
                                      const MaterialBase* material,
                                      real_t dt, int nt, int num_procs,
                                      const PointSourceCollection* sources,
                                      const ReceiverArray* receivers) const {
    // Gather MPI collective data BEFORE the IsRoot() check
    // GlobalTrueVSize() is an MPI collective - all ranks must call it
    HYPRE_BigInt global_dofs = 0;
    if (components.HasFESpaces()) {
        global_dofs = components.FES().GlobalTrueVSize();
    }
    long long global_ne = 0;
    if (components.HasMesh()) {
        global_ne = components.Mesh().GetGlobalNE();
    }

    // Now only root prints the rest
    if (!IsRoot()) return;

    os << "\n";
    os << "========================================\n";
    os << "        SEMSWS " << Dim << "D Simulation\n";
    os << "========================================\n";
    os << "\n";

    if (material) {
        os << "Material: " << MaterialTypeToString(material->GetType()) << "\n";
        // Velocity range
        real_t vmax = material->GetMaxVelocity();
        real_t vmin = material->GetMinVelocity();
        os << std::fixed << std::setprecision(2);
        os << "  Vmax: " << vmax << " m/s, Vmin: " << vmin << " m/s\n";
        // Attenuation info
        if (material->HasAttenuation()) {
            os << "  Attenuation: enabled (f0=" << material->AttenuationF0()
               << " Hz, " << material->AttenuationNumUnits() << " SLS units)\n";
        } else {
            os << "  Attenuation: disabled\n";
        }
        os << std::defaultfloat;
    }

    os << "\nDiscretization:\n";
    os << "  Order: " << components.Order() << "\n";
    if (components.HasMesh()) {
        os << "  Elements: " << global_ne << "\n";
    }
    if (global_dofs > 0) {
        os << "  DOFs: " << global_dofs << "\n";
    }

    // Sources information
    if (sources && sources->NumSources() > 0) {
        os << "\nSources: " << sources->NumSources() << " total\n";
    }

    // Receivers information
    if (receivers && receivers->NumReceivers() > 0) {
        os << "\nReceivers: " << receivers->NumReceivers() << " total\n";

        // Count by type
        const auto& all_receivers = receivers->GetAllReceivers();
        std::vector<std::pair<std::string, int>> type_counts;
        for (const auto& entry : all_receivers) {
            int count = static_cast<int>(entry.second.size());
            if (count > 0) {
                type_counts.push_back({ReceiverTypeToString(entry.first), count});
            }
        }
        if (!type_counts.empty()) {
            os << "  Types: ";
            for (size_t i = 0; i < type_counts.size(); ++i) {
                if (i > 0) os << ", ";
                os << type_counts[i].second << " " << type_counts[i].first;
            }
            os << "\n";
        }
    }

    os << "\nTime stepping:\n";
    os << "  dt: " << dt << " s\n";
    os << "  nt: " << nt << "\n";
    os << "  Total time: " << dt * nt << " s\n";

    os << "\nMPI:\n";
    os << "  Processes: " << num_procs << "\n";

    os << "========================================\n\n";
}

// =============================================================================
// Explicit Template Instantiations
// =============================================================================

template class SimulationIO<2>;
template class SimulationIO<3>;

}  // namespace SEM
