// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReceiverFactory.cpp
 * @brief ReceiverArray constructor, AddReceiver, Setup, FromConfig
 */

#include "srcrecv/Receiver.hpp"
#include "config/ConfigTypes.hpp"
#include "util/Profiler.hpp"

namespace SEM {

// StringToReceiverType is in common/Types.hpp (included via Receiver.hpp)

// =============================================================================
// ReceiverArray - Construction and Setup
// =============================================================================

ReceiverArray::ReceiverArray(const ParFiniteElementSpace& fes,
                             MPI_Comm comm,
                             DomainType domain)
    : fes_(fes), comm_(comm), domain_(domain)
{
    MPI_Comm_rank(comm_, &local_rank_);
    MPI_Comm_size(comm_, &num_procs_);
    space_dim_ = fes_.GetParMesh()->SpaceDimension();
}

void ReceiverArray::AddReceiver(const std::string& name,
                                 const Vector& position,
                                 ReceiverType type,
                                 real_t weight,
                                 const real_t* height_above_boundary) {
    // Check domain type compatibility - filter incompatible types
    const bool is_solid_receiver = !IsAcousticReceiverType(type);

    if (domain_ == DomainType::Solid && !is_solid_receiver) {
        // Log filtered receiver (acoustic type in elastic simulation)
        filtered_log_.push_back({name, ReceiverTypeToString(type),
            "acoustic receiver type in elastic domain"});
        return;  // Skip this receiver
    }
    if (domain_ == DomainType::Fluid && is_solid_receiver) {
        // Log filtered receiver (elastic type in acoustic simulation)
        filtered_log_.push_back({name, ReceiverTypeToString(type),
            "elastic receiver type in acoustic domain"});
        return;  // Skip this receiver
    }

    const int ncomp = ReceiverNumComponents(type, space_dim_);

    // Create receiver (nt_/dt_ will be set in Setup())
    ReceiverData rec(name, position, type, 1, 0.0, ncomp);
    rec.SetWeight(weight);
    if (height_above_boundary != nullptr) {
        rec.SetHeightAboveBoundary(*height_above_boundary);
    }

    receivers_[type].push_back(std::move(rec));
    num_total_++;
}

void ReceiverArray::AddDasChannel(std::shared_ptr<const DasChannel> channel,
                                  ReceiverType type) {
    MFEM_VERIFY(channel && IsFibreReceiverType(type), "AddDasChannel: "
                << ReceiverTypeToString(type) << " is not a fibre channel type");
    // A fibre is strained by the solid it is laid in or on. A fluid has no
    // shear strain to pass to it, and its unknown is a potential: there is no
    // displacement here to difference.
    MFEM_VERIFY(domain_ == DomainType::Solid, "DAS channel " << channel->name
                << " is in a fluid domain: a fibre records the strain of the "
                "solid around it. Lay it in or on the solid (relative_to: "
                "seafloor or ground, with depth_below >= 0).");
    Vector pos(space_dim_);
    for (int d = 0; d < space_dim_; d++) { pos[d] = channel->position[d]; }
    ReceiverData rec(channel->name, pos, type, 1, 0.0,
                     ReceiverNumComponents(type, space_dim_));
    rec.SetDas(std::move(channel));
    receivers_[type].push_back(std::move(rec));
    num_total_++;
}

void ReceiverArray::Setup(int nt, real_t dt) {
    PROFILE_REGION("Setup:ReceiverSetup");

    nt_ = nt;
    dt_ = dt;

    // The packed buffers index the local receivers located below.
    record_.clear();
    record_ready_ = false;
    parts_.clear();
    parts_pending_ = false;

    // Assign global IDs to all receivers (before LocateReceivers)
    int id = 0;
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            rec.SetId(id++);
        }
    }

    {
        PROFILE_REGION("Setup:LocateReceivers");
        LocateReceivers();
    }
    {
        PROFILE_REGION("Setup:PrecomputeInterpolation");
        PrecomputeInterpolation();
    }

    // Update nt/dt and allocate data storage only for local receivers (after LocateReceivers)
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            rec.Resize(nt, dt);  // Update nt_ and dt_ in each receiver
            if (rec.IsLocal()) {
                rec.AllocateDataStorage();
            } else if (!rec.LocalPoints().empty()) {
                // A part of a channel another rank owns: recorded here, kept
                // apart from the traces, which only owners hold.
                DenseMatrix& part = parts_[rec.Id()];
                part.SetSize(nt, rec.NumComponents());
                part = 0.0;
            }
        }
    }
}

std::map<ReceiverType, std::vector<ReceiverData>>& ReceiverArray::GetAllReceivers() {
    return receivers_;
}

const std::map<ReceiverType, std::vector<ReceiverData>>& ReceiverArray::GetAllReceivers() const {
    return receivers_;
}

void ReceiverArray::ResetData() {
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            if (rec.HasDataStorage()) {
                rec.ResetData();
            }
        }
    }
    for (auto& [id, part] : parts_) { part = 0.0; }
    parts_pending_ = false;

    // Samples still buffered belong to the run just discarded.
    for (auto& [type, rb] : record_) {
        rb.buffer = 0.0;
        rb.filled = 0;
    }
}

void ReceiverArray::Init() {
    for (auto& entry : receivers_) {
        entry.second.clear();
    }
    receivers_.clear();
    record_.clear();
    record_ready_ = false;
    parts_.clear();
    parts_pending_ = false;
    num_total_ = 0;
    output_sources_.clear();
}

// =============================================================================
// ReceiverArray - FromConfig Factory
// =============================================================================

std::unique_ptr<ReceiverArray> ReceiverArray::FromConfig(
    const ReceiverConfig::Config& config,
    const ParFiniteElementSpace& fes,
    int nt, real_t dt,
    MPI_Comm comm,
    DomainType domain) {

    auto array = std::make_unique<ReceiverArray>(fes, comm, domain);

    int dim = fes.GetParMesh()->SpaceDimension();

    for (size_t i = 0; i < config.receivers.size(); i++) {
        const auto& rec = config.receivers[i];
        Vector pos(dim);
        for (int d = 0; d < dim; d++) {
            pos[d] = rec.location[d];
        }

        // AddReceiver for each type
        for (const auto& type_str : rec.types) {
            ReceiverType rtype = StringToReceiverType(type_str);
            array->AddReceiver(rec.name, pos, rtype, rec.weight);
        }
    }

    array->Setup(nt, dt);
    return array;
}

}  // namespace SEM
