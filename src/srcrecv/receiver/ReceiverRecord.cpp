// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReceiverRecord.cpp
 * @brief ReceiverArray recording: one packed path for host and device
 */

#include "srcrecv/Receiver.hpp"
#include <mfem.hpp>
#include "util/Profiler.hpp"

namespace SEM {

// =============================================================================
// ReceiverArray - Recording
// =============================================================================

void ReceiverArray::SetFields(ParGridFunction* u,
                              ParGridFunction* udot,
                              ParGridFunction* udot2) {
    u_ = u;
    udot_ = udot;
    udot2_ = udot2;
}

// Every receiver type is sampled the same way: interpolate one field at the
// station's point from its element's dofs, sum_k shape_k * field[vdof_k], one
// sum per component, back to SI with the field's unit. Record() does that for
// all local receivers of a type in one forall that writes one buffer slot,
// and FlushRecordBuffer() moves the filled slots into the traces at the steps
// they were recorded for. On the host the flush follows every Record, so the
// traces are current whenever Record returns, as callers reading Data() on a
// CPU run expect; a device keeps up to `buffer_steps` slots between copies.

ParGridFunction* ReceiverArray::RecordedField(ReceiverType type,
                                              real_t& unit) const {
    ParGridFunction* const fields[3] = {u_, udot_, udot2_};
    const ReceiverField f = ReceiverTypeInfoOf(type).field;
    if (f != ReceiverField::None) {
        const int n = static_cast<int>(f);
        unit = unit_[n];
        return fields[n];
    }
    MFEM_ABORT("receiver type " << ReceiverTypeToString(type)
               << " is not recorded: no field is sampled for it");
    return nullptr;
}

void ReceiverArray::InitRecording(int max_buffer_steps) {
    const bool device = Device::Allows(Backend::DEVICE_MASK);
    for (auto& [type, receivers] : receivers_) {
        if (receivers.empty()) continue;
        // Every rank reaches this for every type, local stations or not, so
        // an unrecordable type stops all of them alike.
        real_t unit_unused = 1.0;
        RecordedField(type, unit_unused);

        RecordBuffer& rb = record_[type];
        rb = RecordBuffer{};
        rb.ncomp = ReceiverNumComponents(type, space_dim_);
        const int ncomp = rb.ncomp;
        // A station is recorded by its owner; a DAS channel by every rank
        // that holds some of its gauge, the owner into its trace, the others
        // into their part.
        int nterms = 0;
        for (auto& rec : receivers) {
            if (rec.Das()) {
                if (rec.IsLocal()) {
                    rb.traces.push_back(&rec.Data());
                } else if (!rec.LocalPoints().empty()) {
                    rb.traces.push_back(&parts_.at(rec.Id()));
                } else {
                    continue;
                }
                nterms += static_cast<int>(rec.TermVDofs().size());
            } else {
                if (!rec.IsLocal()) continue;
                MFEM_VERIFY(rec.NumComponents() == ncomp,
                            "receivers of type " << ReceiverTypeToString(type)
                            << " disagree on their component count");
                rb.traces.push_back(&rec.Data());
                nterms += rec.CachedShape().Size() * ncomp;
            }
            rb.num_local++;
        }
        if (rb.num_local == 0) continue;

        rb.depth = !device ? 1
                 : (max_buffer_steps <= 0 || max_buffer_steps > nt_)
                   ? nt_ : max_buffer_steps;
        const int width = rb.num_local * ncomp;

        rb.weights.SetSize(nterms);
        rb.vdofs.SetSize(nterms);
        rb.offsets.SetSize(width + 1);
        rb.buffer.SetSize(rb.depth * width);
        rb.weights.UseDevice(true);
        rb.vdofs.GetMemory().UseDevice(true);
        rb.offsets.GetMemory().UseDevice(true);
        rb.buffer.UseDevice(true);
        rb.steps.assign(rb.depth, -1);

        // Pressure is minus the interpolated udot2. Negating the weights
        // rather than the sum keeps every partial sum the one the per-receiver
        // loop formed, -(a*b) being exact, down to the sign of a zero sample.
        const real_t sign = ReceiverTypeInfoOf(type).sign < 0 ? -1.0 : 1.0;
        real_t* h_w = rb.weights.HostWrite();
        int* h_vdofs = rb.vdofs.HostWrite();
        int* h_offsets = rb.offsets.HostWrite();
        int col = 0, at = 0;
        h_offsets[0] = 0;
        for (const auto& rec : receivers) {
            if (rec.Das()) {
                if (!rec.IsLocal() && rec.LocalPoints().empty()) continue;
                const std::vector<int>& v = rec.TermVDofs();
                const std::vector<real_t>& w = rec.TermWeights();
                for (size_t j = 0; j < v.size(); j++) {
                    h_vdofs[at] = v[j];
                    h_w[at++] = sign * w[j];
                }
                h_offsets[++col] = at;
                continue;
            }
            if (!rec.IsLocal()) continue;
            const int ndof = rec.CachedShape().Size();
            MFEM_VERIFY(rec.CachedVDofs().Size() == ndof * ncomp,
                        "receiver " << rec.Name() << ": "
                        << rec.CachedVDofs().Size() << " dofs for " << ndof
                        << " shape values and " << ncomp << " components");
            const real_t* shape = rec.CachedShape().HostRead();
            const int* vdofs = rec.CachedVDofs().HostRead();
            // GetElementVDofs orders by component: [c * ndof + k].
            for (int c = 0; c < ncomp; c++) {
                for (int k = 0; k < ndof; k++) {
                    const int v = vdofs[c * ndof + k];
                    MFEM_VERIFY(v >= 0, "receiver " << rec.Name()
                                << ": a signed dof index cannot be sampled");
                    h_vdofs[at] = v;
                    h_w[at++] = sign * shape[k];
                }
                h_offsets[++col] = at;
            }
        }
        rb.buffer = 0.0;

        if (device) {
            const double mb = static_cast<double>(rb.buffer.Size())
                            * sizeof(real_t) / (1024.0 * 1024.0);
            mfem::out << "Receiver GPU buffer [" << ReceiverTypeToString(type)
                      << "]: " << rb.num_local << " receivers, " << ncomp
                      << " comp, " << rb.depth << " steps/flush, " << mb
                      << " MB\n";
        }
    }
    record_ready_ = true;
}

void ReceiverArray::Record(int step, int buffer_steps) {
    PROFILE_REGION("ReceiverRecord");

    MFEM_VERIFY(step >= 0 && step < nt_,
                "receiver step " << step << " outside [0, " << nt_ << ")");
    if (!record_ready_) { InitRecording(buffer_steps); }

    for (auto& [type, rb] : record_) {
        if (rb.num_local == 0) continue;
        if (rb.filled == rb.depth) { FlushRecordBuffer(type, rb); }

        real_t unit = 1.0;
        ParGridFunction* field = RecordedField(type, unit);
        MFEM_VERIFY(field, "receivers of type " << ReceiverTypeToString(type)
                    << " are recorded, but SetFields gave no field for them");

        const int width = rb.num_local * rb.ncomp;
        const int slot = rb.filled;
        const real_t* f = field->Read();
        const real_t* w = rb.weights.Read();
        const int* vdofs = rb.vdofs.Read();
        const int* offsets = rb.offsets.Read();
        real_t* out = rb.buffer.ReadWrite() + static_cast<size_t>(slot) * width;

        mfem::forall(width, [=] MFEM_HOST_DEVICE (int i) {
            real_t sum = 0.0;
            for (int j = offsets[i]; j < offsets[i + 1]; j++) {
                sum += f[vdofs[j]] * w[j];
            }
            out[i] = sum * unit;
        });

        rb.steps[slot] = step;
        rb.filled++;
    }
    if (!parts_.empty()) { parts_pending_ = true; }

    if (!Device::Allows(Backend::DEVICE_MASK)) { FlushDeviceBuffer(); }
}

void ReceiverArray::FlushDeviceBuffer() {
    for (auto& [type, rb] : record_) {
        FlushRecordBuffer(type, rb);
    }
}

void ReceiverArray::FlushRecordBuffer(ReceiverType, RecordBuffer& rb) {
    if (rb.num_local == 0 || rb.filled == 0) return;

    const int ncomp = rb.ncomp;
    const int width = rb.num_local * ncomp;
    const real_t* h = rb.buffer.HostRead();
    for (int slot = 0; slot < rb.filled; slot++) {
        const int step = rb.steps[slot];
        const real_t* row = h + static_cast<size_t>(slot) * width;
        for (int r = 0; r < rb.num_local; r++) {
            DenseMatrix& data = *rb.traces[r];
            for (int c = 0; c < ncomp; c++) {
                data(step, c) = row[r * ncomp + c];
            }
        }
    }
    rb.filled = 0;
}

void ReceiverArray::SumChannelParts() {
    // Every rank knows every channel's owner and part ranks (LocateReceivers),
    // so each pair posts the same messages in the same order: one per channel
    // part, owner from part rank, in the map's order.
    // The traces are read below and after: what a device holds goes first.
    FlushDeviceBuffer();
    int pending = parts_pending_ ? 1 : 0, any = 0;
    MPI_Allreduce(&pending, &any, 1, MPI_INT, MPI_MAX, comm_);
    if (any == 0) { return; }

    constexpr int kTag = 7401;
    std::vector<MPI_Request> requests;
    std::vector<std::pair<DenseMatrix*, std::unique_ptr<DenseMatrix>>> incoming;
    for (auto& [type, receivers] : receivers_) {
        if (!IsFibreReceiverType(type)) continue;
        for (auto& rec : receivers) {
            if (rec.PartRanks().empty()) continue;
            const int n = nt_ * rec.NumComponents();
            if (rec.IsLocal()) {
                for (int r : rec.PartRanks()) {
                    auto buf = std::make_unique<DenseMatrix>(nt_, rec.NumComponents());
                    requests.emplace_back();
                    MPI_Irecv(buf->GetData(), n, MPITypeMap<real_t>::mpi_type, r,
                              kTag, comm_, &requests.back());
                    incoming.emplace_back(&rec.Data(), std::move(buf));
                }
            } else if (!rec.LocalPoints().empty()) {
                requests.emplace_back();
                MPI_Isend(parts_.at(rec.Id()).GetData(), n,
                          MPITypeMap<real_t>::mpi_type, rec.OwnerRank(), kTag,
                          comm_, &requests.back());
            }
        }
    }
    MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                MPI_STATUSES_IGNORE);
    for (auto& [trace, part] : incoming) { *trace += *part; }
    // Added once: the parts start again from zero, as a fresh recording would.
    for (auto& [id, part] : parts_) { part = 0.0; }
    parts_pending_ = false;
}

// =============================================================================
// Device Initialization
// =============================================================================

void ReceiverArray::DeviceInit(int max_buffer_steps) {
    if (!record_ready_) { InitRecording(max_buffer_steps); }
}

}  // namespace SEM
