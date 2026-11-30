// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SourceLocation.cpp
 * @brief Source location, shape function computation, and assembly
 *
 * PointSourceBase, SingleForceSource, MomentTensorSource implementations.
 * Injection itself is PointSourceCollection::Assemble's, from the terms
 * each source appends here.
 * Source location is done externally by PointSourceCollection::Setup()
 * via batch PointFinder (one collective call for all sources).
 */

#include "srcrecv/Source.hpp"
#include "srcrecv/Receiver.hpp"
#include "material/Material.hpp"
#include <mfem.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace SEM {

// =============================================================================
// Helper: Compute lexicographic ordering for a single element
// =============================================================================

static Array<int> ComputeLexOrdering(int order, int dim)
{
    const int ngll = order + 1;
    const int total = dim == 2 ? ngll * ngll : ngll * ngll * ngll;

    H1_QuadrilateralElement quad_fe(order, BasisType::GaussLobatto);
    H1_HexahedronElement hex_fe(order, BasisType::GaussLobatto);
    const NodalFiniteElement* nodal_fe =
        dim == 2 ? static_cast<const NodalFiniteElement*>(&quad_fe) : &hex_fe;
    const Array<int>& lex_ref = nodal_fe->GetLexicographicOrdering();

    Array<int> lex_ordering(total);
    for (int i = 0; i < total; i++) {
        lex_ordering[i] = lex_ref.Size() > 0 ? lex_ref[i] : i;
    }
    return lex_ordering;
}

// =============================================================================
// PointSourceBase
// =============================================================================

PointSourceBase::PointSourceBase(int id, ParFiniteElementSpace* fes,
                                 const Vector& position)
    : external_id_(id), fes_(fes), position_(position)
{
    dim_ = fes_->GetParMesh()->SpaceDimension();
}

void PointSourceBase::SetLocation(int elem, int owner_rank,
                                   const Vector& ref_pos, bool is_local) {
    elem_ = elem;
    owner_rank_ = owner_rank;
    ref_position_ = ref_pos;
    is_local_ = is_local;
    is_found_ = true;
}

void PointSourceBase::SetLocation(const ReceiverData& station) {
    SetLocation(station.ElementIndex(), station.OwnerRank(), station.RefPosition(),
                station.IsLocal());
    if (!is_local_) return;
    shape_ = station.CachedShape();
    source_dofs_ = station.CachedVDofs();
    ndof_ = shape_.Size();
}

void PointSourceBase::ComputeShapeFunctions() {
    if (!is_local_) return;

    const FiniteElement& fe = *fes_->GetFE(elem_);
    ndof_ = fe.GetDof();

    if (Mpi::Root()) {
        std::cout << "Source " << external_id_
                  << ": owner_rank=" << owner_rank_
                  << ", elem=" << elem_
                  << ", ref=(";
        for (int d = 0; d < dim_; d++) {
            if (d > 0) std::cout << ", ";
            std::cout << ref_position_[d];
        }
        std::cout << ")" << std::endl;
    }

    IntegrationPoint ip;
    ip.Set(ref_position_.GetData(), dim_);

    shape_.SetSize(ndof_);
    fe.CalcShape(ip, shape_);

    fes_->GetElementVDofs(elem_, source_dofs_);

    // Enable device memory for GPU-compatible source injection
    shape_.UseDevice(true);
    source_dofs_.GetMemory().UseDevice(true);

    // Force host→device sync for GPU builds
    shape_.Read();
    source_dofs_.Read();
}


// =============================================================================
// SingleForceSource
// =============================================================================

SingleForceSource::SingleForceSource(int id, ParFiniteElementSpace* fes,
                                     const Vector& position)
    : PointSourceBase(id, fes, position), is_acoustic_(false)
{
}

SingleForceSource::SingleForceSource(int id, ParFiniteElementSpace* fes,
                                     const Vector& position,
                                     const MaterialField& kappa)
    : PointSourceBase(id, fes, position),
      is_acoustic_(true), kappa_(&kappa.Data()),
      kappa_n_{kappa.NumGLLx(), kappa.NumGLLy(), 1}
{
}

SingleForceSource::SingleForceSource(int id, ParFiniteElementSpace* fes,
                                     const Vector& position,
                                     const MaterialField3D& kappa)
    : PointSourceBase(id, fes, position),
      is_acoustic_(true), kappa_(&kappa.Data()),
      kappa_n_{kappa.NumGLLx(), kappa.NumGLLy(), kappa.NumGLLz()}
{
}

void SingleForceSource::ApplyAcousticScaling() {
    if (!is_acoustic_ || !is_local_ || !is_found_) return;

    const FiniteElement& fe = *fes_->GetFE(elem_);
    const int order = fe.GetOrder();
    const int ngll = order + 1;
    const int ngll_z = dim_ == 3 ? ngll : 1;

    real_t* shape_data = shape_.HostReadWrite();

    if (kappa_) {
        Array<int> lex_ordering = ComputeLexOrdering(order, dim_);
        const real_t* kappa = kappa_->HostRead();
        const int nx = kappa_n_[0], ny = kappa_n_[1], nz = kappa_n_[2];

        for (int iz = 0; iz < ngll_z; iz++) {
            for (int iy = 0; iy < ngll; iy++) {
                for (int ix = 0; ix < ngll; ix++) {
                    int lex_idx = ix + (iy + iz * ngll) * ngll;
                    int dof_idx = lex_ordering[lex_idx];
                    real_t kappa_val = kappa[ix + nx * (iy + ny * (iz + nz * elem_))];
                    if (kappa_val > 0.0) {
                        shape_data[dof_idx] /= kappa_val;
                    }
                }
            }
        }
    }

    // Force host→device sync after modification
    shape_.Read();

    // Clear the kappa pointer (no longer needed after scaling)
    kappa_ = nullptr;
}

void SingleForceSource::AppendTerms(std::vector<int>& vdof,
                                    std::vector<real_t>& weight,
                                    std::vector<int>& column) const {
    if (!is_local_ || !is_found_) return;
    const real_t* shape = shape_.HostRead();
    const int* dofs = source_dofs_.HostRead();
    // Acoustic: one scalar term per dof, scaled by the first STF column.
    // Elastic: component c of the force on dof c * ndof + i, one column each;
    // columns beyond the space's vdim inject nothing.
    const int ncomp = is_acoustic_ ? 1
                    : std::min(stf_.NumComponents(), fes_->GetVDim());
    for (int c = 0; c < ncomp; c++) {
        for (int i = 0; i < ndof_; i++) {
            vdof.push_back(dofs[c * ndof_ + i]);
            weight.push_back(shape[i]);
            column.push_back(c);
        }
    }
}


// =============================================================================
// GaugeForceSource
// =============================================================================

GaugeForceSource::GaugeForceSource(int id, ParFiniteElementSpace* fes,
                                   const ReceiverData& channel)
    : PointSourceBase(id, fes, channel.Position())
{
    MFEM_VERIFY(channel.Das(), "GaugeForceSource: " << channel.Name()
                << " is not a DAS channel");
    // Located with its receiver; local wherever a part of the gauge is, which
    // is where its terms are.
    const std::vector<int>& vdofs = channel.TermVDofs();
    const std::vector<real_t>& weights = channel.TermWeights();
    SetLocation(-1, channel.OwnerRank(), channel.RefPosition(), !vdofs.empty());
    if (!is_local_) return;
    ndof_ = static_cast<int>(vdofs.size());
    source_dofs_.SetSize(ndof_);
    shape_.SetSize(ndof_);
    for (int j = 0; j < ndof_; j++) {
        source_dofs_[j] = vdofs[j];
        shape_[j] = weights[j];
    }
}

void GaugeForceSource::AppendTerms(std::vector<int>& vdof,
                                   std::vector<real_t>& weight,
                                   std::vector<int>& column) const {
    if (!is_local_ || !is_found_) return;
    const real_t* w = shape_.HostRead();
    const int* dofs = source_dofs_.HostRead();
    for (int j = 0; j < ndof_; j++) {
        vdof.push_back(dofs[j]);
        weight.push_back(w[j]);
        column.push_back(0);
    }
}

// =============================================================================
// MomentTensorSource
// =============================================================================

MomentTensorSource::MomentTensorSource(int id, ParFiniteElementSpace* fes,
                                       const Vector& position,
                                       const DenseMatrix& moment)
    : PointSourceBase(id, fes, position), moment_(moment)
{
}

void MomentTensorSource::ComputeEquivalentForces() {
    if (!is_local_ || !is_found_) return;

    const FiniteElement& fe = *fes_->GetFE(elem_);
    ElementTransformation* trans = fes_->GetElementTransformation(elem_);

    IntegrationPoint ip;
    ip.Set(ref_position_.GetData(), dim_);

    trans->SetIntPoint(&ip);

    DenseMatrix dshape_phys(ndof_, dim_);
    fe.CalcPhysDShape(*trans, dshape_phys);

    equivalent_force_.SetSize(ndof_ * dim_);
    equivalent_force_ = 0.0;

    for (int i = 0; i < ndof_; i++) {
        for (int d = 0; d < dim_; d++) {
            real_t force = 0.0;
            for (int j = 0; j < dim_; j++) {
                force += moment_(d, j) * dshape_phys(i, j);
            }
            equivalent_force_[d * ndof_ + i] = force;
        }
    }
}

void MomentTensorSource::AppendTerms(std::vector<int>& vdof,
                                     std::vector<real_t>& weight,
                                     std::vector<int>& column) const {
    if (!is_local_ || !is_found_) return;
    const real_t* force = equivalent_force_.HostRead();
    const int* dofs = source_dofs_.HostRead();
    for (int idx = 0; idx < ndof_ * dim_; idx++) {
        vdof.push_back(dofs[idx]);
        weight.push_back(force[idx]);
        column.push_back(0);
    }
}

// =============================================================================
// Peak load (simulation.scaling)
// =============================================================================

namespace {

real_t MaxAbs(const real_t* d, int n) {
    real_t m = 0.0;
    for (int i = 0; i < n; i++) { m = std::max(m, std::abs(d[i])); }
    return m;
}

}  // namespace

real_t PointSourceBase::PeakLoad() const {
    if (!is_local_ || !is_found_) return 0.0;
    const DenseMatrix& stf = stf_.Data();
    return MaxAbs(shape_.HostRead(), shape_.Size()) *
           MaxAbs(stf.HostRead(), stf.Height() * stf.Width());
}

real_t MomentTensorSource::PeakLoad() const {
    if (!is_local_ || !is_found_) return 0.0;
    const DenseMatrix& stf = stf_.Data();
    return MaxAbs(equivalent_force_.HostRead(), equivalent_force_.Size()) *
           MaxAbs(stf.HostRead(), stf.Height() * stf.Width());
}

}  // namespace SEM
