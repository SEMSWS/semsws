// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SourceCollection.cpp
 * @brief PointSourceCollection: batch PointFinder setup + assembly
 *
 * Workflow:
 *   1. Add*() — register sources (stores metadata, no PointFinder)
 *   2. Setup() — one batch PointFinder, compute shape/DOF for local only
 *   3. SetSTF() — for local sources
 *   4. Assemble() — inject all of them into the RHS in one forall
 */

#include "srcrecv/Source.hpp"
#include "srcrecv/Receiver.hpp"
#include "util/PointFinder.hpp"
#include "util/Profiler.hpp"
#include <algorithm>
#include <iostream>
#include <map>

namespace SEM {

// =============================================================================
// PointSourceCollection
// =============================================================================

PointSourceCollection::PointSourceCollection(ParFiniteElementSpace* fes, MPI_Comm comm)
    : fes_(fes), comm_(comm)
{
}

// =============================================================================
// Source registration (Phase 1: no PointFinder)
// =============================================================================

void PointSourceCollection::AddSingleForce(int id, const Vector& position)
{
    sources_.push_back(std::make_unique<SingleForceSource>(
        id, fes_, position));
    setup_done_ = false;
    pack_.ready = false;
}

void PointSourceCollection::AddSingleForceAcoustic(int id, const Vector& position,
                                                    const MaterialField& kappa)
{
    sources_.push_back(std::make_unique<SingleForceSource>(
        id, fes_, position, kappa));
    setup_done_ = false;
    pack_.ready = false;
}

void PointSourceCollection::AddSingleForceAcoustic(int id, const Vector& position,
                                                   const MaterialField3D& kappa)
{
    sources_.push_back(std::make_unique<SingleForceSource>(
        id, fes_, position, kappa));
    setup_done_ = false;
    pack_.ready = false;
}

void PointSourceCollection::AddMomentTensor(int id, const Vector& position,
                                             const DenseMatrix& moment)
{
    sources_.push_back(std::make_unique<MomentTensorSource>(
        id, fes_, position, moment));
    setup_done_ = false;
    pack_.ready = false;
}

void PointSourceCollection::AddStationForce(int id, const ReceiverData& station)
{
    sources_.push_back(std::make_unique<SingleForceSource>(
        id, fes_, station.Position()));
    sources_.back()->SetLocation(station);
    setup_done_ = false;
    pack_.ready = false;
}

void PointSourceCollection::AddChannelForce(int id, const ReceiverData& channel)
{
    sources_.push_back(std::make_unique<GaugeForceSource>(id, fes_, channel));
    setup_done_ = false;
    pack_.ready = false;
}

// =============================================================================
// Setup (Phase 2: batch PointFinder + local-only initialization)
// =============================================================================

void PointSourceCollection::Setup() {
    std::vector<int> sought;   // registration indices
    for (int i = 0; i < NumSources(); i++) {
        if (!sources_[i]->IsLocated()) { sought.push_back(i); }
    }
    mass_.ready = false;   // the sources' dofs are new
    if (sought.empty()) {
        setup_done_ = true;
        return;
    }

    int dim = fes_->GetParMesh()->SpaceDimension();
    int nsrc = static_cast<int>(sought.size());

    // Gather all source positions into one Vector [dim * nsrc]
    Vector all_positions(dim * nsrc);
    for (int i = 0; i < nsrc; i++) {
        const Vector& pos = sources_[sought[i]]->Position();
        for (int d = 0; d < dim; d++) {
            all_positions[dim * i + d] = pos[d];
        }
    }

    // One batch PointFinder call (collective)
    fes_->GetParMesh()->EnsureNodes();
    PointFinder finder(comm_);
    finder.Setup(*fes_->GetParMesh());
    finder.FindPoints(all_positions);

    const Array<unsigned int>& code_arr = finder.GetCode();
    const Vector& ref_pos = finder.GetReferencePosition();

    int local_rank;
    MPI_Comm_rank(comm_, &local_rank);

    // A source on an element face sits where the basis gradients jump, so
    // move it into the element the finder chose, by 0.1% of that element in
    // reference coordinates: the move is along the element's own axes, which
    // a curved or rotated element does not share with x, y, z. The element
    // and its owner stay as found, so nothing is searched again.
#ifdef MFEM_USE_SINGLE
    const real_t boundary_tol = 1e-4;
#else
    const real_t boundary_tol = 1e-6;
#endif
    // The reference position is the owner's alone (PointFinder::FindPoints),
    // so the owner moves the source and says so.
    const real_t inset = 1e-3;
    Vector final_ref(ref_pos);
    const Array<unsigned int>& owner_arr = finder.GetProc();
    for (int i = 0; i < nsrc; i++) {
        if (code_arr[i] == 2) continue;
        if (static_cast<int>(owner_arr[i]) != local_rank) continue;
        bool moved = false;
        for (int d = 0; d < dim; d++) {
            real_t& r = final_ref[i * dim + d];
            if (r < boundary_tol)            { r = inset;       moved = true; }
            else if (r > 1.0 - boundary_tol) { r = 1.0 - inset; moved = true; }
        }
        if (moved) {
            // Routine for a source written on a grid line, and harmless, so
            // reported and not warned about.
            std::cout << "Source #" << sought[i] << " (external id "
                      << sources_[sought[i]]->ExternalId() << ")"
                      << " is on an element boundary; moved " << inset
                      << " of its element inward." << std::endl;
        }
    }

    const Array<unsigned int>& final_elem = finder.GetElem();
    const Array<unsigned int>& final_rank = finder.GetProc();

    // Set location for each source
    for (int i = 0; i < nsrc; i++) {
        PointSourceBase& src = *sources_[sought[i]];
        if (code_arr[i] == 2) {
            const Vector& spos = src.Position();
            MFEM_ABORT("Source not found in mesh: #" << sought[i] << " (external id "
                       << src.ExternalId() << ")"
                       << " at position [" << spos[0]
                       << (dim > 1 ? ", " + std::to_string(spos[1]) : "")
                       << (dim > 2 ? ", " + std::to_string(spos[2]) : "")
                       << "]");
        }

        Vector ref_pos_i(dim);
        for (int d = 0; d < dim; d++) {
            ref_pos_i[d] = final_ref[i * dim + d];
        }

        bool is_local = (static_cast<int>(final_rank[i]) == local_rank);
        src.SetLocation(final_elem[i], final_rank[i], ref_pos_i, is_local);

        // Compute shape functions and type-specific initialization for local sources
        if (is_local) {
            src.ComputeShapeFunctions();
            src.ApplyAcousticScaling();

            // MomentTensorSource needs equivalent force computation
            auto* mt = dynamic_cast<MomentTensorSource*>(&src);
            if (mt) {
                mt->ComputeEquivalentForces();
            }
        }
    }

    setup_done_ = true;
    pack_.ready = false;
}

void PointSourceCollection::SetSTF(int i, SourceTimeFunction stf) {
    MFEM_VERIFY(i >= 0 && i < NumSources(),
        "SetSTF: index=" << i << " out of range [0, " << NumSources() << ")");
    sources_[i]->SetSTF(std::move(stf));
    pack_.ready = false;
}

// =============================================================================
// Runtime methods
// =============================================================================

// Every source type injects the same way: weight * stf(step, column) added to
// one dof per term. The pack holds all local sources' terms back to back, in
// registration order and each source's own order, so a forall over it on the
// host forms exactly the sums the per-source, per-component loop formed. The
// STF samples are packed too, step-major, so a step reads them on the device
// and nothing crosses the bus.
void PointSourceCollection::PackInjection() {
    InjectionPack& p = pack_;
    p = InjectionPack{};
    const int nsrc = NumSources();
    std::vector<int> vdof, column;
    std::vector<real_t> weight;
    std::vector<int> col_begin(nsrc + 1, 0);
    p.begin.assign(nsrc + 1, 0);
    for (int i = 0; i < nsrc; i++) {
        const PointSourceBase& src = *sources_[i];
        const size_t first = column.size();
        src.AppendTerms(vdof, weight, column);
        int ncol = 0;
        for (size_t t = first; t < column.size(); t++) {
            ncol = std::max(ncol, column[t] + 1);
            column[t] += p.ncol;
        }
        // A source with no STF injects nothing, as a zero STF would.
        if (column.size() > first) {
            p.nt = std::max(p.nt, src.GetSTF().NumTimeSteps());
        }
        col_begin[i] = p.ncol;
        p.ncol += ncol;
        p.begin[i + 1] = static_cast<int>(column.size());
    }
    col_begin[nsrc] = p.ncol;

    const int nterm = static_cast<int>(column.size());
    p.vdof.SetSize(nterm);
    p.weight.SetSize(nterm);
    p.column.SetSize(nterm);
    p.stf.SetSize(p.nt * p.ncol);
    p.vdof.GetMemory().UseDevice(true);
    p.weight.UseDevice(true);
    p.column.GetMemory().UseDevice(true);
    p.stf.UseDevice(true);

    int* h_vdof = p.vdof.HostWrite();
    real_t* h_weight = p.weight.HostWrite();
    int* h_column = p.column.HostWrite();
    for (int t = 0; t < nterm; t++) {
        MFEM_VERIFY(vdof[t] >= 0, "a source on a signed dof index cannot be injected");
        h_vdof[t] = vdof[t];
        h_weight[t] = weight[t];
        h_column[t] = column[t];
    }

    real_t* h_stf = p.stf.HostWrite();
    p.live.assign(p.nt, 0);
    for (int i = 0; i < nsrc; i++) {
        const SourceTimeFunction& stf = sources_[i]->GetSTF();
        for (int c = 0; c < col_begin[i + 1] - col_begin[i]; c++) {
            const int col = col_begin[i] + c;
            for (int step = 0; step < p.nt; step++) {
                const real_t v = stf.GetValue(step, c);
                h_stf[static_cast<size_t>(step) * p.ncol + col] = v;
                if (v != 0.0) { p.live[step] = 1; }
            }
        }
    }

    if (Device::Allows(Backend::DEVICE_MASK) && nterm > 0) {
        const double mb = (static_cast<double>(p.stf.Size() + nterm) * sizeof(real_t)
                           + 2.0 * nterm * sizeof(int)) / (1024.0 * 1024.0);
        mfem::out << "Source GPU pack: " << nterm << " terms, " << p.ncol
                  << " STF columns, " << p.nt << " steps, " << mb << " MB\n";
    }
    p.ready = true;
}

void PointSourceCollection::Assemble(int step, ParGridFunction& rhs) {
    PROFILE_REGION("SourceAssemble");
    MFEM_VERIFY(setup_done_, "PointSourceCollection::Setup() must be called before Assemble()");
    if (!pack_.ready) { PackInjection(); }
    if (step < 0 || step >= pack_.nt) return;

    int begin = 0;
    int end = pack_.begin.back();
    if (active_source_index_ >= 0) {
        begin = pack_.begin[active_source_index_];
        end = pack_.begin[active_source_index_ + 1];
    } else if (!pack_.live[step]) {
        return;
    }
    if (end == begin) return;

    const int ncol = pack_.ncol;
    real_t* r = rhs.ReadWrite();
    const int* vdof = pack_.vdof.Read() + begin;
    const real_t* weight = pack_.weight.Read() + begin;
    const int* column = pack_.column.Read() + begin;
    const real_t* stf = pack_.stf.Read() + static_cast<size_t>(step) * ncol;

    // A zero sample adds nothing, as the per-source loop skipped it.
    mfem::forall(end - begin, [=] MFEM_HOST_DEVICE (int t) {
        const real_t s = stf[column[t]];
        if (s == 0.0) return;
        AtomicAdd(r[vdof[t]], weight[t] * s);
    });
}

bool PointSourceCollection::HasModulusScaledSource() const {
    for (size_t i = 0; i < sources_.size(); i++) {
        if (active_source_index_ >= 0 && static_cast<int>(i) != active_source_index_) continue;
        if (sources_[i]->IsModulusScaled()) { return true; }
    }
    return false;
}

// The plan, built once the sources' dofs are known. The local part is the
// pack's terms of the modulus-scaled sources, grouped by dof with the source
// order kept, so a dof's sum is formed in the order the per-source loop added
// it. The seam part pairs each shared dof of those terms with the ranks that
// hold a copy, by its global true dof: the ranks tell each other how many they
// send (the one collective), then which, and each receiver finds its own copy.
void PointSourceCollection::PlanMassScaled() {
    MassScaledPlan& m = mass_;
    m = MassScaledPlan{};
    MFEM_VERIFY(!fes_->Nonconforming() && fes_->GetVDim() == 1,
        "SubtractMassScaledSource: a modulus-scaled source on a nonconforming "
        "or vector space, whose assembly is not a sum over copies");
    std::map<int, std::vector<int>> terms;   // dof -> pack terms, source order
    std::vector<int> term_source(static_cast<size_t>(pack_.begin.back()), -1);
    for (int i = 0; i < NumSources(); i++) {
        if (!sources_[i]->IsModulusScaled()) continue;
        const int* vdof = pack_.vdof.HostRead();
        for (int t = pack_.begin[i]; t < pack_.begin[i + 1]; t++) {
            terms[vdof[t]].push_back(t);
            term_source[static_cast<size_t>(t)] = i;
        }
    }

    // Which ranks share each of these dofs, from the space's groups.
    const mfem::GroupCommunicator& gc = fes_->GroupComm();
    const mfem::GroupTopology& gt = gc.GetGroupTopology();
    const mfem::Table& group_ldof = gc.GroupLDofTable();
    int nranks = 0;
    MPI_Comm_size(comm_, &nranks);
    std::vector<std::vector<HYPRE_BigInt>> out(static_cast<size_t>(nranks));
    std::vector<std::vector<int>> out_dof(static_cast<size_t>(nranks));
    for (int g = 1; g < group_ldof.Size(); g++) {
        for (int e = group_ldof.GetI()[g]; e < group_ldof.GetI()[g + 1]; e++) {
            const int d = group_ldof.GetJ()[e];
            if (!terms.count(d)) continue;
            const int* lproc = gt.GetGroup(g);
            for (int k = 0; k < gt.GetGroupSize(g); k++) {
                if (lproc[k] == 0) continue;   // this rank
                const int r = gt.GetNeighborRank(lproc[k]);
                out[static_cast<size_t>(r)].push_back(fes_->GetGlobalTDofNumber(d));
                out_dof[static_cast<size_t>(r)].push_back(d);
            }
        }
    }
    std::vector<int> nout(static_cast<size_t>(nranks)), nin(static_cast<size_t>(nranks));
    for (int r = 0; r < nranks; r++) { nout[r] = static_cast<int>(out[r].size()); }
    MPI_Alltoall(nout.data(), 1, MPI_INT, nin.data(), 1, MPI_INT, comm_);
    std::vector<std::vector<HYPRE_BigInt>> in(static_cast<size_t>(nranks));
    std::vector<MPI_Request> req;
    for (int r = 0; r < nranks; r++) {
        if (nin[r] == 0) continue;
        in[r].resize(static_cast<size_t>(nin[r]));
        req.emplace_back();
        MPI_Irecv(in[r].data(), nin[r], HYPRE_MPI_BIG_INT, r, 0, comm_, &req.back());
    }
    for (int r = 0; r < nranks; r++) {
        if (nout[r] == 0) continue;
        req.emplace_back();
        MPI_Isend(out[r].data(), nout[r], HYPRE_MPI_BIG_INT, r, 0, comm_, &req.back());
    }
    MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);

    // This rank's copies of what it receives.
    std::map<HYPRE_BigInt, int> own;
    for (int r = 0; r < nranks; r++) {
        for (HYPRE_BigInt g : in[r]) { own[g] = -1; }
    }
    if (!own.empty()) {
        for (int g = 1; g < group_ldof.Size(); g++) {
            for (int e = group_ldof.GetI()[g]; e < group_ldof.GetI()[g + 1]; e++) {
                const int d = group_ldof.GetJ()[e];
                const auto it = own.find(fes_->GetGlobalTDofNumber(d));
                if (it != own.end()) { it->second = d; }
            }
        }
    }

    // The dofs reached here, their terms, and the slots of what they receive.
    std::map<int, std::vector<int>> slots;
    int slot = 0;
    for (int r = 0; r < nranks; r++) {
        if (nin[r] == 0) continue;
        m.recv_rank.push_back(r);
        m.recv_count.push_back(nin[r]);
        for (HYPRE_BigInt g : in[r]) {
            const int d = own.at(g);
            MFEM_VERIFY(d >= 0, "SubtractMassScaledSource: rank " << r
                        << " shares a dof this rank holds no copy of");
            slots[d].push_back(slot++);
        }
    }
    std::map<int, int> index;
    for (const auto& kv : terms) { index.emplace(kv.first, 0); }
    for (const auto& kv : slots) { index.emplace(kv.first, 0); }
    const int nd = static_cast<int>(index.size());
    m.dof.SetSize(nd);
    m.begin.SetSize(nd + 1);
    m.recv_begin.SetSize(nd + 1);
    m.begin[0] = m.recv_begin[0] = 0;
    std::vector<int> term, source, recv_slot;
    int k = 0;
    for (auto& kv : index) {
        kv.second = k;
        m.dof[k] = kv.first;
        const auto t = terms.find(kv.first);
        if (t != terms.end()) {
            for (int x : t->second) {
                term.push_back(x);
                source.push_back(term_source[static_cast<size_t>(x)]);
            }
        }
        const auto s = slots.find(kv.first);
        if (s != slots.end()) {
            recv_slot.insert(recv_slot.end(), s->second.begin(), s->second.end());
        }
        m.begin[k + 1] = static_cast<int>(term.size());
        m.recv_begin[k + 1] = static_cast<int>(recv_slot.size());
        k++;
    }
    m.term.SetSize(static_cast<int>(term.size()));
    m.source.SetSize(static_cast<int>(source.size()));
    m.recv_slot.SetSize(static_cast<int>(recv_slot.size()));
    std::copy(term.begin(), term.end(), m.term.HostWrite());
    std::copy(source.begin(), source.end(), m.source.HostWrite());
    std::copy(recv_slot.begin(), recv_slot.end(), m.recv_slot.HostWrite());
    std::vector<int> send;
    for (int r = 0; r < nranks; r++) {
        if (nout[r] == 0) continue;
        m.send_rank.push_back(r);
        m.send_count.push_back(nout[r]);
        for (int d : out_dof[r]) { send.push_back(index.at(d)); }
    }
    m.send.SetSize(static_cast<int>(send.size()));
    std::copy(send.begin(), send.end(), m.send.HostWrite());
    for (Array<int>* a : {&m.dof, &m.begin, &m.term, &m.source, &m.recv_begin,
                          &m.recv_slot, &m.send}) {
        a->GetMemory().UseDevice(true);
    }
    for (Vector* v : {&m.sum, &m.send_buf, &m.recv}) { v->UseDevice(true); }
    m.sum.SetSize(nd);
    m.send_buf.SetSize(m.send.Size());
    m.recv.SetSize(slot);
    m.ready = true;
}

void PointSourceCollection::SubtractMassScaledSource(
    int step, const Vector& m_inv, Vector& field)
{
    MFEM_VERIFY(setup_done_,
        "PointSourceCollection::Setup() must be called before "
        "SubtractMassScaledSource()");
    // IsModulusScaled is the same on every rank, so either all of them return
    // here or none does: the plan below is built collectively.
    if (!HasModulusScaledSource()) return;
    if (!pack_.ready) { PackInjection(); }
    if (!mass_.ready) { PlanMassScaled(); }
    MassScaledPlan& m = mass_;
    const int nd = m.dof.Size();

    // This rank's sum at each dof, its terms in source order from zero, as the
    // per-source loop added them into a zeroed vector. A zero sample, a step
    // past the samples and a source the filter leaves out add nothing.
    if (nd > 0) {
        const bool in_range = step >= 0 && step < pack_.nt;
        const int ncol = pack_.ncol, active = active_source_index_;
        const int* begin = m.begin.Read();
        const int* term = m.term.Read();
        const int* source = m.source.Read();
        const int* vdof = pack_.vdof.Read();
        const real_t* weight = pack_.weight.Read();
        const int* column = pack_.column.Read();
        const real_t* stf = in_range ? pack_.stf.Read() + static_cast<size_t>(step) * ncol
                                     : nullptr;
        const real_t* minv = m_inv.Read();
        real_t* sum = m.sum.Write();
        mfem::forall(nd, [=] MFEM_HOST_DEVICE (int k) {
            real_t l = 0.0;
            for (int x = begin[k]; x < begin[k + 1]; x++) {
                const int t = term[x];
                if (!stf || (active >= 0 && source[x] != active)) continue;
                const real_t s = stf[column[t]];
                if (s == 0.0) continue;
                l += -minv[vdof[t]] * weight[t] * s;
            }
            sum[k] = l;
        });
    }

    // The sums at shared dofs, to the ranks that hold a copy.
    std::vector<MPI_Request> req;
    if (!m.send_rank.empty() || !m.recv_rank.empty()) {
        const MPI_Datatype type = MPITypeMap<real_t>::mpi_type;
        if (m.send.Size() > 0) {
            const int* send = m.send.Read();
            const real_t* sum = m.sum.Read();
            real_t* buf = m.send_buf.Write();
            mfem::forall(m.send.Size(), [=] MFEM_HOST_DEVICE (int i) {
                buf[i] = sum[send[i]];
            });
        }
        real_t* recv = m.recv.HostWrite();
        for (size_t r = 0, at = 0; r < m.recv_rank.size(); at += m.recv_count[r], r++) {
            req.emplace_back();
            MPI_Irecv(recv + at, m.recv_count[r], type, m.recv_rank[r], 1, comm_, &req.back());
        }
        const real_t* buf = m.send_buf.HostRead();
        for (size_t r = 0, at = 0; r < m.send_rank.size(); at += m.send_count[r], r++) {
            req.emplace_back();
            MPI_Isend(buf + at, m.send_count[r], type, m.send_rank[r], 1, comm_, &req.back());
        }
        MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
    }
    if (nd == 0) return;

    // l_d: this rank's sum and then the others', in rank order, added once.
    // A dof no term reached this step keeps its value as it is.
    const int* dof = m.dof.Read();
    const int* recv_begin = m.recv_begin.Read();
    const int* recv_slot = m.recv_slot.Read();
    const real_t* sum = m.sum.Read();
    const real_t* recv = m.recv.Read();
    real_t* f = field.ReadWrite();
    mfem::forall(nd, [=] MFEM_HOST_DEVICE (int k) {
        real_t l = sum[k];
        for (int x = recv_begin[k]; x < recv_begin[k + 1]; x++) { l += recv[recv_slot[x]]; }
        if (l != 0.0) { f[dof[k]] += l; }
    });
}

const Vector& PointSourceCollection::InternalAcceleration(
    int step, const Vector* m_inv, const Vector& a, Vector& scratch)
{
    if (!m_inv || !HasModulusScaledSource()) { return a; }
    scratch.UseDevice(true);
    scratch = a;
    SubtractMassScaledSource(step, *m_inv, scratch);
    return scratch;
}

real_t PointSourceCollection::PeakLoad() const {
    real_t peak = 0.0;
    for (const auto& src : sources_) { peak = std::max(peak, src->PeakLoad()); }
    return peak;
}

void PointSourceCollection::ScaleAmplitude(real_t s) {
    for (auto& src : sources_) { src->ScaleAmplitude(s); }
    pack_.ready = false;
}

void PointSourceCollection::Reset() {
    sources_.clear();
    setup_done_ = false;
    pack_.ready = false;
    mass_.ready = false;
}

void PointSourceCollection::SetActiveSource(int index) {
    MFEM_VERIFY(index >= 0 && index < NumSources(),
        "SetActiveSource: index=" << index << " out of range [0, " << NumSources() << ")");
    active_source_index_ = index;
}

void PointSourceCollection::ClearActiveSource() {
    active_source_index_ = -1;
}

}  // namespace SEM
