// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SpongeCheck.cpp
 * @brief Refuse a source or receiver placed inside the absorbing sponge.
 */

#include "simulation/SpongeCheck.hpp"

#include "operator/WaveOperator.hpp"
#include "operator/damping/CerjanABC.hpp"
#include "srcrecv/Receiver.hpp"
#include "srcrecv/Source.hpp"

#include <algorithm>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>

namespace SEM {

namespace {

std::string Coordinates(const mfem::Vector& x) {
    std::ostringstream oss;
    oss << "(";
    for (int i = 0; i < x.Size(); i++) {
        oss << (i ? ", " : "") << x(i);
    }
    oss << ")";
    return oss.str();
}

/// A station an inversion has weighted to zero everywhere takes no part in
/// the misfit, so what the sponge does to its trace changes nothing. A
/// forward run's stations weigh what the config gave, 1 unless it said.
bool ZeroWeighted(const ReceiverData& r) { return r.Weight() == 0.0; }

/// Every rank's lines, concatenated in rank order, on every rank. On every
/// rank and not only on rank 0, because each rank stops and the first to
/// reach MPI_Abort ends the job: a list held by rank 0 alone was lost
/// whenever another rank got there first.
std::string AllGatherText(const std::string& mine, MPI_Comm comm) {
    int size = 0;
    MPI_Comm_size(comm, &size);
    const int n = static_cast<int>(mine.size());
    std::vector<int> counts(size), displs(size);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    int total = 0;
    for (int r = 0; r < size; r++) { displs[r] = total; total += counts[r]; }
    std::string all(total, '\0');
    MPI_Allgatherv(mine.data(), n, MPI_CHAR, &all[0], counts.data(),
                   displs.data(), MPI_CHAR, comm);
    return all;
}

}  // namespace

void CheckPointsOutsideSponge(const WaveOperator& op, mfem::ParMesh& mesh,
                              const PointSourceCollection* sources,
                              const ReceiverArray* receivers, bool allow,
                              MPI_Comm comm, const std::string& side) {
    const DampingConfig* sponge = op.SpongeConfig();
    if (!sponge) { return; }
    const damping::SpongeRegion region(mesh, *sponge);

    real_t thickness = 0.0;
    for (real_t l : sponge->abc_lengths) { thickness = std::max(thickness, l); }

    // Each point is judged on the rank that owns it, so it is named once.
    long long count = 0;
    std::ostringstream lines;
    const auto judge = [&](const std::string& what, const mfem::Vector& x) {
        const real_t d = region.Depth(x);
        if (d <= 0.0) { return; }
        count++;
        lines << "  " << what << " at " << Coordinates(x) << " is "
              << d * thickness << " m into the sponge\n";
    };
    if (sources) {
        for (int i = 0; i < sources->NumSources(); i++) {
            const PointSourceBase* s = sources->GetSource(i);
            if (!s->IsLocal()) { continue; }
            judge("source " + std::to_string(s->ExternalId()), s->Position());
        }
    }
    if (receivers) {
        // A station recorded as several quantities appears once per type.
        std::set<std::string> seen;
        for (const auto& kv : receivers->GetAllReceivers()) {
            for (const ReceiverData& r : kv.second) {
                const std::string name =
                    r.Name().empty() ? std::to_string(r.Id()) : r.Name();
                if (!r.IsLocal() || ZeroWeighted(r) ||
                    !seen.insert(name + Coordinates(r.Position())).second) {
                    continue;
                }
                if (const DasChannel* das = r.Das()) {
                    // The whole gauge is what the channel averages: each of
                    // its points is judged, not only the channel's position.
                    const int dim = r.Position().Size();
                    for (int m = 0; m < das->NumPoints(dim); m++) {
                        mfem::Vector x(dim);
                        for (int d = 0; d < dim; d++) { x(d) = das->points[m * dim + d]; }
                        judge("DAS channel " + name + " gauge point " + std::to_string(m + 1), x);
                    }
                    continue;
                }
                judge("receiver " + name, r.Position());
            }
        }
    }

    long long total = 0;
    MPI_Allreduce(&count, &total, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (total == 0) { return; }

    const std::string where = side.empty() ? "" : " (" + side + " side)";
    std::ostringstream msg;
    msg << total << " source/receiver point(s)" << where
        << " lie inside the absorbing sponge (boundary.absorbing.thickness "
        << thickness << " m), where the Cerjan taper damps the wavefield every "
           "step:\n"
        << AllGatherText(lines.str(), comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (allow) {
        if (rank == 0) {
            std::cerr << "Warning: " << msg.str()
                      << "Continuing because boundary.absorbing."
                         "allow_points_inside is true." << std::endl;
        }
        return;
    }
    msg << "A receiver there records a field the taper has reduced and a "
           "source there radiates into a damped medium; in an inversion the "
           "difference is blamed on the model. Move the points out of the "
           "sponge, make it thinner, or set boundary.absorbing."
           "allow_points_inside: true to run anyway.";
    MFEM_ABORT(msg.str());
}

}  // namespace SEM
