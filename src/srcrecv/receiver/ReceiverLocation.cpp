// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReceiverLocation.cpp
 * @brief ReceiverArray location and interpolation methods
 */

#include "srcrecv/Receiver.hpp"
#include "util/PointFinder.hpp"
#include <cmath>
#include <limits>
#include <map>
#include <sstream>

namespace SEM {

namespace {

/**
 * @brief Pull points that missed the mesh a hair toward its middle.
 *
 * A station is normally given at the free surface, and on a curved mesh the
 * free surface is a polynomial through its nodes rather than the surface
 * itself. It therefore wanders either side of the nominal radius by a few
 * metres, and about half of a set of sea-level stations land just outside the
 * mesh and are dropped. On a whole Earth that is most of the network.
 *
 * The retry moves a missed point one thousandth of the smallest element toward
 * the centre of the mesh's bounding box, which is inward from any face of a
 * convex domain. A point genuinely outside the mesh moves by metres and is
 * still not found, so the diagnostic that matters is not weakened.
 *
 * @return true if any point was moved, leaving @a positions updated
 */
bool NudgeMissedPointsInward(ParMesh& mesh, const Array<unsigned int>& code,
                             int space_dim, MPI_Comm comm, Vector& positions)
{
    int missed = 0;
    for (int i = 0; i < code.Size(); i++) {
        if (code[i] == 2) { missed++; }
    }
    int missed_any = 0;
    MPI_Allreduce(&missed, &missed_any, 1, MPI_INT, MPI_MAX, comm);
    if (missed_any == 0) { return false; }

    // Bounding box centre and smallest element, both over all ranks.
    Vector lo(space_dim), hi(space_dim);
    mesh.GetBoundingBox(lo, hi);
    Vector lo_all(space_dim), hi_all(space_dim);
    MPI_Allreduce(lo.GetData(), lo_all.GetData(), space_dim,
                  MPITypeMap<real_t>::mpi_type, MPI_MIN, comm);
    MPI_Allreduce(hi.GetData(), hi_all.GetData(), space_dim,
                  MPITypeMap<real_t>::mpi_type, MPI_MAX, comm);

    real_t h_min = std::numeric_limits<real_t>::max();
    for (int e = 0; e < mesh.GetNE(); e++) {
        h_min = std::min(h_min, mesh.GetElementSize(e));
    }
    real_t h_min_all = h_min;
    MPI_Allreduce(&h_min, &h_min_all, 1, MPITypeMap<real_t>::mpi_type,
                  MPI_MIN, comm);
    const real_t step = h_min_all * 0.001;

    for (int i = 0; i < code.Size(); i++) {
        if (code[i] != 2) { continue; }
        Vector inward(space_dim);
        real_t norm = 0.0;
        for (int d = 0; d < space_dim; d++) {
            inward[d] = 0.5 * (lo_all[d] + hi_all[d]) -
                        positions[space_dim * i + d];
            norm += inward[d] * inward[d];
        }
        norm = std::sqrt(norm);
        if (norm <= 0.0) { continue; }
        for (int d = 0; d < space_dim; d++) {
            positions[space_dim * i + d] += step * inward[d] / norm;
        }
    }
    return true;
}

}  // namespace

// =============================================================================
// ReceiverArray - Location and Interpolation
// =============================================================================

void ReceiverArray::LocateReceivers() {
    // Every point to find: a station's position, or each point of a DAS
    // channel's gauge. first[i] is receiver i's first point, in map order.
    std::vector<int> first;
    int npts = 0;
    for (const auto& entry : receivers_) {
        for (const auto& rec : entry.second) {
            first.push_back(npts);
            npts += rec.Das() ? rec.Das()->NumPoints(space_dim_) : 1;
        }
    }
    first.push_back(npts);
    Vector rec_posi(space_dim_ * npts);
    int count = 0;
    for (const auto& entry : receivers_) {
        for (const auto& rec : entry.second) {
            const int at = first[count++];
            if (const DasChannel* das = rec.Das()) {
                for (size_t j = 0; j < das->points.size(); j++) {
                    rec_posi[space_dim_ * at + static_cast<int>(j)] = das->points[j];
                }
                continue;
            }
            for (int d = 0; d < space_dim_; d++) {
                rec_posi[space_dim_ * at + d] = rec.Position()[d];
            }
        }
    }

    // Use custom PointFinder (GSLIB-independent, works with any precision)
    fes_.GetParMesh()->EnsureNodes();
    PointFinder finder(comm_);
    finder.Setup(*fes_.GetParMesh());
    finder.FindPoints(rec_posi);

    // Stations given at sea level land on the mesh's curved free surface, so
    // rounding decides whether they are in or out. Retry the misses one step
    // inward before giving up on them.
    if (NudgeMissedPointsInward(*fes_.GetParMesh(), finder.GetCode(),
                                space_dim_, comm_, rec_posi)) {
        finder.FindPoints(rec_posi);
    }

    // PointFinder returns results on all ranks after FindPoints
    // - GetElem(): local element index on the owning processor
    // - GetProc(): MPI rank that owns the element
    // - GetCode(): 0=inside, 1=on boundary, 2=not found
    // - GetReferencePosition(): reference coordinates within the element
    const Array<unsigned int>& elem_arr = finder.GetElem();
    const Array<unsigned int>& code_arr = finder.GetCode();
    const Array<unsigned int>& rank_arr = finder.GetProc();
    const Vector& ref_posi = finder.GetReferencePosition();

    RefuseDasPointsInTheFluid(first, code_arr, rec_posi);

    // Update receiver data — each kept receiver is assigned to its owning
    // rank. Receivers whose position lies outside the mesh are silently
    // dropped and recorded in filtered_log_ so the user can audit which
    // stations were excluded (typical case: coupled fluid-solid sim where
    // a fluid receiver position lies in the solid submesh).
    count = 0;
    for (auto& entry : receivers_) {
        std::vector<ReceiverData> kept;
        kept.reserve(entry.second.size());
        for (auto& rec : entry.second) {
            const int idx = first[count];
            const int n = first[count + 1] - idx;
            count++;
            if (rec.Das()) {
                LocateDasChannel(rec, idx, n, elem_arr, code_arr, rank_arr, ref_posi);
                kept.push_back(std::move(rec));
                continue;
            }
            const unsigned int code = code_arr[idx];
            if (code == 2) {
                std::ostringstream pos_str;
                pos_str << "[" << rec.Position()[0];
                for (int d = 1; d < space_dim_; ++d) {
                    pos_str << ", " << rec.Position()[d];
                }
                pos_str << "]";
                filtered_log_.push_back({rec.Name(),
                                         ReceiverTypeToString(rec.Type()),
                                         "outside mesh at " + pos_str.str()});
                num_total_--;
                continue;
            }

            Vector ref_pos(space_dim_);
            for (int d = 0; d < space_dim_; d++) {
                ref_pos[d] = ref_posi[idx * space_dim_ + d];
            }

            bool is_local = (static_cast<int>(rank_arr[idx]) == local_rank_);
            rec.SetLocation(elem_arr[idx], rank_arr[idx], ref_pos, is_local);
            kept.push_back(std::move(rec));
        }
        entry.second = std::move(kept);
    }
}

void ReceiverArray::RefuseDasPointsInTheFluid(const std::vector<int>& first,
                                              const Array<unsigned int>& code,
                                              const Vector& points) {
    if (!fluid_side_) { return; }
    // The gauge points this mesh did not find, the same list on every rank.
    std::vector<int> missed;
    int count = 0;
    for (const auto& entry : receivers_) {
        for (const auto& rec : entry.second) {
            if (rec.Das()) {
                for (int j = first[count]; j < first[count + 1]; j++) {
                    if (code[j] == 2) { missed.push_back(j); }
                }
            }
            count++;
        }
    }
    if (missed.empty()) { return; }
    Vector x(space_dim_ * static_cast<int>(missed.size()));
    for (size_t i = 0; i < missed.size(); i++) {
        for (int d = 0; d < space_dim_; d++) {
            x[space_dim_ * static_cast<int>(i) + d] = points[space_dim_ * missed[i] + d];
        }
    }
    PointFinder whole(comm_);
    fluid_side_->EnsureNodes();
    whole.Setup(*fluid_side_);
    whole.FindPoints(x);
    for (size_t i = 0; i < missed.size(); i++) {
        if (whole.GetCode()[static_cast<int>(i)] == 2) { continue; }
        std::ostringstream at;
        at << "[" << x[space_dim_ * static_cast<int>(i)];
        for (int d = 1; d < space_dim_; ++d) { at << ", " << x[space_dim_ * static_cast<int>(i) + d]; }
        at << "]";
        // Every rank has the same answer, so all of them stop here.
        MFEM_ABORT("a DAS gauge reaches " << at.str() << ", which is in the "
                   "water: a fibre records the strain of the solid around it, "
                   "and the fluid has no shear strain to pass to it and no "
                   "displacement to sample (its unknown is a potential). Lay the "
                   "fibre on or below the seafloor (relative_to: seafloor, "
                   "depth_below >= 0) so that no gauge crosses into the fluid.");
    }
}

void ReceiverArray::LocateDasChannel(ReceiverData& rec, int first, int n,
                                     const Array<unsigned int>& elem,
                                     const Array<unsigned int>& code,
                                     const Array<unsigned int>& proc,
                                     const Vector& ref) {
    // A gauge that leaves the mesh has nothing to sample there. Dropping the
    // channel would leave fewer channels than the data has, with nothing but
    // a count to show for it, so the run stops and says where. Every rank
    // holds every result, so all of them stop here.
    for (int j = 0; j < n; j++) {
        if (code[first + j] != 2) { continue; }
        std::ostringstream at;
        at << "[" << rec.Das()->points[space_dim_ * j];
        for (int d = 1; d < space_dim_; ++d) {
            at << ", " << rec.Das()->points[space_dim_ * j + d];
        }
        at << "]";
        MFEM_ABORT("DAS channel " << rec.Name() << ": gauge point " << j + 1 << " at "
                   << at.str() << " is outside the mesh. A fibre records the strain "
                   "of the solid around it: lay it on or below the surface "
                   "(relative_to: surface or ground, height <= 0), or move it into "
                   "the mesh.");
    }
    // The owner holds the most points (the lowest rank of a tie), so the
    // fewest parts travel when they are added up.
    std::map<int, int> held;
    for (int j = 0; j < n; j++) { held[static_cast<int>(proc[first + j])]++; }
    int owner = held.begin()->first;
    for (const auto& [r, k] : held) {
        if (k > held[owner]) { owner = r; }
    }
    std::vector<int> parts;
    for (const auto& [r, k] : held) {
        if (r != owner) { parts.push_back(r); }
    }
    rec.SetPartRanks(std::move(parts));

    std::vector<ReceiverData::LocalPoint> mine;
    for (int j = 0; j < n; j++) {
        if (static_cast<int>(proc[first + j]) != local_rank_) { continue; }
        ReceiverData::LocalPoint p{j, static_cast<int>(elem[first + j]), {0, 0, 0}};
        for (int d = 0; d < space_dim_; d++) {
            p.ref[d] = ref[(first + j) * space_dim_ + d];
        }
        mine.push_back(p);
    }
    rec.SetLocalPoints(std::move(mine));

    // The channel's own element and reference point are not used: what it
    // records is its terms (CacheDasTerms).
    Vector none(space_dim_);
    none = 0.0;
    rec.SetLocation(-1, owner, none, owner == local_rank_);
}

void ReceiverArray::PrecomputeInterpolation() {
    // Precompute shape functions and DOF indices for each local receiver.
    // This is done ONCE during setup, avoiding repeated CalcShape() calls
    // at every time step (major performance improvement).

    int ne_local = fes_.GetNE();  // Number of local elements

    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            if (rec.Das()) {
                CacheDasTerms(rec);
                continue;
            }
            if (!rec.IsLocal()) continue;

            int elem = rec.ElementIndex();

            // Check if element index is valid for this rank
            MFEM_VERIFY(elem >= 0 && elem < ne_local,
                "Invalid element index " << elem << " for receiver " << rec.Name()
                << " on rank " << local_rank_ << " (ne_local=" << ne_local << ")");

            const FiniteElement& fe = *fes_.GetFE(elem);
            int ndof = fe.GetDof();

            // Compute shape functions at receiver reference position
            IntegrationPoint ip;
            ip.Set(rec.RefPosition().GetData(), space_dim_);

            Vector shape(ndof);
            fe.CalcShape(ip, shape);

            // Get element DOF indices
            Array<int> vdofs;
            fes_.GetElementVDofs(elem, vdofs);

            // Cache for reuse at every time step
            rec.CacheInterpolation(shape, vdofs);
        }
    }
}

void ReceiverArray::PolishReference(int elem, const real_t* target,
                                    IntegrationPoint& ip) const {
    // PointFinder accepts a point once the map misses it by 1e-4 of the
    // element's diagonal in single precision (1e-10 in double): loose on
    // purpose, so that no station is dropped for want of digits, and harmless
    // to a station, which is off by that much of an element. A DAS channel
    // divides by its gauge, so it is off by miss / l of its strain: 3e-4 for a
    // 90 m gauge in 280 m elements. Newton steps on until the miss stops
    // shrinking, which leaves what the coordinates themselves resolve,
    // |x| * eps.
    ElementTransformation& T = *fes_.GetParMesh()->GetElementTransformation(elem);
    const Geometry::Type geom = fes_.GetParMesh()->GetElementGeometry(elem);
    Vector x(space_dim_), r(space_dim_), delta(space_dim_);
    DenseMatrix Jinv(space_dim_);
    real_t ref[3] = {real_t(ip.x), real_t(ip.y), real_t(ip.z)};
    real_t miss = std::numeric_limits<real_t>::max();
    for (int it = 0; it < 10; it++) {
        IntegrationPoint trial;
        trial.Set(ref, space_dim_);
        T.SetIntPoint(&trial);
        T.Transform(trial, x);
        for (int d = 0; d < space_dim_; d++) { r[d] = target[d] - x[d]; }
        const real_t now = r.Norml2();
        if (!(now < miss)) { break; }
        miss = now;
        ip = trial;
        if (now == 0.0) { break; }
        CalcInverse(T.Jacobian(), Jinv);
        Jinv.Mult(r, delta);
        for (int d = 0; d < space_dim_; d++) { ref[d] += delta[d]; }
        // A point on a face stays on it: the reference element is the domain.
        if (geom == Geometry::SQUARE || geom == Geometry::CUBE) {
            for (int d = 0; d < space_dim_; d++) {
                ref[d] = std::min(real_t(1), std::max(real_t(0), ref[d]));
            }
        }
    }
}

void ReceiverArray::CacheDasTerms(ReceiverData& rec) {
    // sum_m w_m . u(x_m) over this rank's points, with u(x_m) interpolated as
    // a station's is: sum_k shape_k(x_m) u[vdof(i, k)] per component i. The
    // terms of one field index are added (in double) into one, so a gauge
    // whose points share an element costs that element's dofs once a step.
    const DasChannel& das = *rec.Das();
    std::map<int, double> terms;
    Vector shape;
    Array<int> vdofs;
    for (const auto& p : rec.LocalPoints()) {
        MFEM_VERIFY(p.elem >= 0 && p.elem < fes_.GetNE(), "DAS channel "
                    << rec.Name() << ": element " << p.elem << " is not on rank "
                    << local_rank_);
        const FiniteElement& fe = *fes_.GetFE(p.elem);
        const int ndof = fe.GetDof();
        IntegrationPoint ip;
        ip.Set(p.ref, space_dim_);
        PolishReference(p.elem, &das.points[static_cast<size_t>(p.index) * space_dim_], ip);
        shape.SetSize(ndof);
        fe.CalcShape(ip, shape);
        fes_.GetElementVDofs(p.elem, vdofs);
        MFEM_VERIFY(vdofs.Size() == ndof * space_dim_, "DAS channel "
                    << rec.Name() << ": a vector field has " << space_dim_
                    << " components per dof");
        const real_t* w = &das.weights[static_cast<size_t>(p.index) * space_dim_];
        for (int i = 0; i < space_dim_; i++) {
            if (w[i] == 0.0) { continue; }
            for (int k = 0; k < ndof; k++) {
                const int v = vdofs[i * ndof + k];
                MFEM_VERIFY(v >= 0, "DAS channel " << rec.Name()
                            << ": a signed dof index cannot be sampled");
                terms[v] += static_cast<double>(w[i]) * static_cast<double>(shape[k]);
            }
        }
    }
    std::vector<int> idx;
    std::vector<real_t> wts;
    idx.reserve(terms.size());
    wts.reserve(terms.size());
    for (const auto& [v, w] : terms) {
        idx.push_back(v);
        wts.push_back(static_cast<real_t>(w));
    }
    rec.CacheTerms(std::move(idx), std::move(wts));
}

}  // namespace SEM
