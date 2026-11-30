// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PointFinder.cpp
 * @brief Custom point location implementation (replaces FindPointsGSLIB)
 *
 * This implementation works with any MFEM precision (single or double)
 * and does not depend on GSLIB.
 */

#include "util/PointFinder.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace {

/// How small the miss has to be next to the element holding the point. Loose
/// enough that the arithmetic can always reach it, and tight enough that a
/// point found in the wrong element cannot pass: a wrong element is a whole
/// element away, not a fraction of a millionth of one.
///
/// **One number per precision, because "always reachable" is three decades
/// apart.** A double resolves a coordinate to about 2e-16 of itself, a float
/// to about 1.2e-7. Given the double's 1e-10, a single-precision build cannot
/// converge to it at any mesh scale: `newton_tol_` (1e-5 metres there) wins
/// the max below, the element-relative term never binds, and the residual
/// floor -- set by the coordinate's own representation, 1.5e-2 m at
/// x = 1.2e5 -- sits three decades above the test.
#ifdef MFEM_USE_SINGLE
constexpr mfem::real_t kRelativeTol = 1.0e-4;
#else
constexpr mfem::real_t kRelativeTol = 1.0e-10;
#endif

/// The least the containment test will tolerate, in reference coordinates,
/// however accurately the solve went. A floor only: the test below is set by
/// what the solve actually achieved.
#ifdef MFEM_USE_SINGLE
constexpr mfem::real_t kInsideTolFloor = 1.0e-4;
#else
constexpr mfem::real_t kInsideTolFloor = 1.0e-6;
#endif

/// Room on top of the first-order bound below. The bound is linear in the
/// residual and so ignores the curvature of the map, and the residual itself
/// is only known to the rounding the transform was evaluated with; four leaves
/// a factor of two for each, and is still a ten-thousandth of an element.
constexpr mfem::real_t kInsideSafety = 4.0;

/// Fewest metres the element gains per unit of reference coordinate, in the
/// worst direction: the smallest singular value of its Jacobian. The caller
/// must have set the integration point.
mfem::real_t SmallestJacobianScale(mfem::ElementTransformation& T, int dim) {
    return T.Jacobian().CalcSingularvalue(dim - 1);
}

/// How far outside the reference element a point may land and still be this
/// element's.
///
/// **The two tests have to be in the same currency.** Convergence is judged as
/// a length and containment as a reference coordinate. With separate
/// constants, in single precision a point lying *on* a face can solve to
/// 1.0001 and be rejected by every element touching that face.
///
/// The Jacobian is what converts between the two: a residual of `res` metres
/// can leave the reference coordinate wrong by at most `res` over the smallest
/// singular value of J. Deriving the tolerance from that keeps the margin in
/// any precision and at any mesh scale, instead of pinning it to a constant
/// that happens to suit one of them.
mfem::real_t InsideTol(mfem::ElementTransformation& T, mfem::real_t res_norm,
                       mfem::real_t resolvable, int dim) {
    const mfem::real_t scale = SmallestJacobianScale(T, dim);
    if (!(scale > mfem::real_t(0))) { return kInsideTolFloor; }
    return std::max(kInsideTolFloor,
                    kInsideSafety * (res_norm + resolvable) / scale);
}

}  // namespace

namespace SEM {

// =============================================================================
// PointFinder
// =============================================================================

PointFinder::PointFinder(MPI_Comm comm)
    : comm_(comm)
{
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &num_procs_);
}

void PointFinder::Setup(ParMesh& pmesh, real_t newton_tol, int newton_max_iter) {
    pmesh_ = &pmesh;
    dim_ = pmesh.SpaceDimension();
    newton_tol_ = newton_tol;
    newton_max_iter_ = newton_max_iter;

    // Ensure mesh has nodes for high-order geometry
    pmesh_->EnsureNodes();

    // Precompute element bounding boxes for quick rejection
    int ne = pmesh_->GetNE();
    elem_bb_min_.resize(ne);
    elem_bb_max_.resize(ne);

    elem_center_.resize(ne);
    for (int e = 0; e < ne; e++) {
        elem_bb_min_[e].SetSize(dim_);
        elem_bb_max_[e].SetSize(dim_);
        GetElementBBox(e, elem_bb_min_[e], elem_bb_max_[e]);
        // The tie-break key: where the element is, which no partition changes
        // (its global number does -- ParMesh numbers elements rank by rank).
        ElementTransformation* T = pmesh_->GetElementTransformation(e);
        const IntegrationPoint& c = Geometries.GetCenter(pmesh_->GetElementBaseGeometry(e));
        T->SetIntPoint(&c);
        elem_center_[e].SetSize(dim_);
        T->Transform(c, elem_center_[e]);
    }
    bbox_computed_ = true;
    BuildGrid();
}

// A uniform grid over this rank's elements, cells about an element across.
// Each cell lists, in ascending order, every element whose bounding box,
// widened by newton_tol_ exactly as the rejection test in SearchLocalMesh
// widens it, reaches into the cell. Cell indices are floor((x - lo) / h),
// monotone in x, so a point that passes an element's rejection test falls in
// one of the cells the element was entered in: the grid hands SearchLocalMesh
// every element the full scan would have tried, in the order it tried them,
// and only those near the point.
void PointFinder::BuildGrid() {
    const int ne = pmesh_->GetNE();
    cell_start_.assign(1, 0);
    cell_elems_.clear();
    for (int d = 0; d < 3; d++) {
        grid_n_[d] = 1; grid_lo_[d] = 0.0; grid_hi_[d] = 0.0; grid_h_[d] = 1.0;
    }
    if (ne == 0) return;

    std::vector<real_t> lo(dim_), hi(dim_), mean(dim_, 0.0);
    for (int d = 0; d < dim_; d++) {
        lo[d] = std::numeric_limits<real_t>::max();
        hi[d] = std::numeric_limits<real_t>::lowest();
    }
    for (int e = 0; e < ne; e++) {
        for (int d = 0; d < dim_; d++) {
            const real_t a = elem_bb_min_[e][d] - newton_tol_;
            const real_t b = elem_bb_max_[e][d] + newton_tol_;
            lo[d] = std::min(lo[d], a);
            hi[d] = std::max(hi[d], b);
            mean[d] += (b - a) / ne;
        }
    }
    // About one cell per element along each axis, and never more cells in all
    // than a few per element, so a thin shell in a large box stays small.
    double ncells = 1.0;
    std::vector<double> n(dim_);
    for (int d = 0; d < dim_; d++) {
        const double extent = double(hi[d]) - double(lo[d]);
        n[d] = (mean[d] > 0.0 && extent > 0.0) ? std::ceil(extent / mean[d]) : 1.0;
        ncells *= n[d];
    }
    const double cap = 4.0 * ne + 1.0;
    if (ncells > cap) {
        const double shrink = std::pow(ncells / cap, 1.0 / dim_);
        for (int d = 0; d < dim_; d++) { n[d] = std::max(1.0, std::floor(n[d] / shrink)); }
    }
    for (int d = 0; d < dim_; d++) {
        grid_n_[d] = static_cast<int>(n[d]);
        grid_lo_[d] = lo[d];
        grid_hi_[d] = hi[d];
        const real_t h = (hi[d] - lo[d]) / grid_n_[d];
        grid_h_[d] = h > 0.0 ? h : real_t(1.0);
    }

    // Two passes, counting then filling, so each cell's list is in element
    // order without sorting.
    const int total = grid_n_[0] * grid_n_[1] * grid_n_[2];
    cell_start_.assign(total + 1, 0);
    auto each_cell = [&](int e, auto&& visit) {
        int a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
        for (int d = 0; d < dim_; d++) {
            a[d] = CellOf(elem_bb_min_[e][d] - newton_tol_, d);
            b[d] = CellOf(elem_bb_max_[e][d] + newton_tol_, d);
        }
        for (int k = a[2]; k <= b[2]; k++) {
            for (int j = a[1]; j <= b[1]; j++) {
                for (int i = a[0]; i <= b[0]; i++) {
                    visit(i + grid_n_[0] * (j + grid_n_[1] * k));
                }
            }
        }
    };
    for (int e = 0; e < ne; e++) {
        each_cell(e, [&](int c) { cell_start_[c + 1]++; });
    }
    for (int c = 0; c < total; c++) { cell_start_[c + 1] += cell_start_[c]; }
    cell_elems_.resize(cell_start_[total]);
    std::vector<int> fill(cell_start_.begin(), cell_start_.end() - 1);
    for (int e = 0; e < ne; e++) {
        each_cell(e, [&](int c) { cell_elems_[fill[c]++] = e; });
    }
}

int PointFinder::CellOf(real_t x, int d) const {
    const real_t r = std::floor((x - grid_lo_[d]) / grid_h_[d]);
    if (!(r > 0)) return 0;
    return r >= grid_n_[d] ? grid_n_[d] - 1 : static_cast<int>(r);
}

void PointFinder::FindPoints(const Vector& points) {
    FindPointsLocal(points);
    ResolveOwners();
}

void PointFinder::FindPointsLocal(const Vector& points) {
    MFEM_VERIFY(pmesh_ != nullptr, "PointFinder::Setup must be called first");

    int npts = points.Size() / dim_;

    // Allocate result arrays
    elem_.SetSize(npts);
    proc_.SetSize(npts);
    code_.SetSize(npts);
    ref_pos_.SetSize(npts * dim_);
    depth_.SetSize(npts);
    tol_.SetSize(npts);
    center_.SetSize(npts * dim_);
    depth_ = 0.0;
    tol_ = 0.0;
    center_ = 0.0;

    // Initialize with "not found"
    for (int i = 0; i < npts; i++) {
        elem_[i] = 0;
        proc_[i] = 0;
        code_[i] = 2;  // Not found
    }
    ref_pos_ = 0.0;

    // For each point, search local mesh
    for (int i = 0; i < npts; i++) {
        Vector phys_pt(dim_);
        for (int d = 0; d < dim_; d++) {
            phys_pt[d] = points[i * dim_ + d];
        }

        int local_elem;
        Vector local_ref(dim_);
        real_t depth = 0.0, tol = 0.0;

        if (SearchLocalMesh(phys_pt, local_elem, local_ref, depth, tol)) {
            elem_[i] = local_elem;
            proc_[i] = rank_;
            code_[i] = 0;  // Found inside
            depth_[i] = depth;
            tol_[i] = tol;
            for (int d = 0; d < dim_; d++) {
                center_[i * dim_ + d] = elem_center_[local_elem][d];
            }
            for (int d = 0; d < dim_; d++) {
                ref_pos_[i * dim_ + d] = local_ref[d];
            }
        }
    }

}

void PointFinder::ResolveOwners() {
    const int npts = elem_.Size();
    if (num_procs_ == 1) return;

    // Which ranks hold each point: the lowest and the highest, in one
    // reduction of two integers a point. Every rank needs the owner of every
    // point, and that is all it gets.
    constexpr int kNone = std::numeric_limits<int>::max();
    std::vector<int> key(2 * static_cast<size_t>(npts));
    for (int i = 0; i < npts; i++) {
        const bool found = code_[i] != 2;
        key[i] = found ? rank_ : kNone;
        key[npts + i] = found ? -rank_ : kNone;
    }
    MPI_Allreduce(MPI_IN_PLACE, key.data(), 2 * npts, MPI_INT, MPI_MIN, comm_);

    // A point held by more than one rank sits on a seam between partitions.
    // The lowest of its ranks chooses, by the rule SearchLocalMesh applies
    // within a rank -- deepest, and of those within the solve's accuracy of
    // the deepest, the lowest element centre, not the lowest rank, which is
    // the partition's -- folded over the ranks in ascending order, as the
    // all-gather this replaces folded them. Only seam points travel, and
    // only to the rank choosing, point to point.
    std::vector<int> seam;  // contested point indices, the same on every rank
    for (int i = 0; i < npts; i++) {
        if (key[i] != kNone && key[i] != -key[npts + i]) { seam.push_back(i); }
    }
    std::vector<int> owner(npts, -1);
    for (int i = 0; i < npts; i++) {
        if (key[i] != kNone) { owner[i] = key[i]; }
    }

    if (!seam.empty()) {
        // A candidate: the point, then the rank's depth, tolerance and centre.
        const int width = 2 + dim_;
        std::vector<int> n_send(num_procs_, 0), n_recv(num_procs_);
        for (int i : seam) {
            if (code_[i] != 2 && key[i] != rank_) { n_send[key[i]]++; }
        }
        MPI_Alltoall(n_send.data(), 1, MPI_INT, n_recv.data(), 1, MPI_INT, comm_);

        std::vector<int> sd(num_procs_ + 1, 0), rd(num_procs_ + 1, 0);
        for (int r = 0; r < num_procs_; r++) {
            sd[r + 1] = sd[r] + n_send[r];
            rd[r + 1] = rd[r] + n_recv[r];
        }
        std::vector<int> send_idx(sd[num_procs_]), recv_idx(rd[num_procs_]);
        std::vector<real_t> send_val(static_cast<size_t>(sd[num_procs_]) * width);
        std::vector<int> at(sd.begin(), sd.end() - 1);
        for (int i : seam) {
            if (code_[i] == 2 || key[i] == rank_) continue;
            const int k = at[key[i]]++;
            send_idx[k] = i;
            real_t* v = send_val.data() + static_cast<size_t>(k) * width;
            v[0] = depth_[i];
            v[1] = tol_[i];
            for (int d = 0; d < dim_; d++) { v[2 + d] = center_[i * dim_ + d]; }
        }
        MPI_Alltoallv(send_idx.data(), n_send.data(), sd.data(), MPI_INT,
                      recv_idx.data(), n_recv.data(), rd.data(), MPI_INT, comm_);
        std::vector<int> n_send_v(num_procs_), n_recv_v(num_procs_);
        std::vector<int> sd_v(num_procs_), rd_v(num_procs_);
        for (int r = 0; r < num_procs_; r++) {
            n_send_v[r] = n_send[r] * width;  n_recv_v[r] = n_recv[r] * width;
            sd_v[r] = sd[r] * width;          rd_v[r] = rd[r] * width;
        }
        std::vector<real_t> recv_val(static_cast<size_t>(rd[num_procs_]) * width);
        MPI_Alltoallv(send_val.data(), n_send_v.data(), sd_v.data(),
                      MPITypeMap<real_t>::mpi_type,
                      recv_val.data(), n_recv_v.data(), rd_v.data(),
                      MPITypeMap<real_t>::mpi_type, comm_);

        // The receive buffer is in ascending source rank, and each source's
        // candidates in ascending point order, so taking them in buffer order
        // folds every point's ranks in ascending order. This rank, the lowest
        // holding the point, is the first of them.
        std::map<int, int> best;  // point -> rank chosen so far
        std::map<int, const real_t*> best_val;
        std::vector<real_t> mine(static_cast<size_t>(seam.size()) * width);
        for (size_t s = 0; s < seam.size(); s++) {
            const int i = seam[s];
            if (key[i] != rank_) continue;
            real_t* v = mine.data() + s * width;
            v[0] = depth_[i];
            v[1] = tol_[i];
            for (int d = 0; d < dim_; d++) { v[2 + d] = center_[i * dim_ + d]; }
            best[i] = rank_;
            best_val[i] = v;
        }
        for (int r = 0; r < num_procs_; r++) {
            for (int k = rd[r]; k < rd[r + 1]; k++) {
                const int i = recv_idx[k];
                const real_t* c = recv_val.data() + static_cast<size_t>(k) * width;
                const real_t* b = best_val.at(i);
                const real_t tie = std::max(c[1], b[1]);
                const bool deeper = c[0] > b[0] + tie;
                const bool level = std::abs(c[0] - b[0]) <= tie;
                if (deeper || (level && CenterBefore(c + 2, b + 2, dim_))) {
                    best[i] = r;
                    best_val[i] = c;
                }
            }
        }

        // The choice, to every rank: one integer per seam point.
        std::vector<int> chosen(seam.size(), -1);
        for (size_t s = 0; s < seam.size(); s++) {
            const auto it = best.find(seam[s]);
            if (it != best.end()) { chosen[s] = it->second; }
        }
        MPI_Allreduce(MPI_IN_PLACE, chosen.data(), static_cast<int>(chosen.size()),
                      MPI_INT, MPI_MAX, comm_);
        for (size_t s = 0; s < seam.size(); s++) { owner[seam[s]] = chosen[s]; }
    }

    // Element and reference position stay on the owner, which is the only
    // rank that reads them.
    for (int i = 0; i < npts; i++) {
        if (owner[i] < 0) {
            code_[i] = 2;
            continue;
        }
        code_[i] = 0;
        proc_[i] = owner[i];
        if (owner[i] != rank_) {
            elem_[i] = 0;
            for (int d = 0; d < dim_; d++) { ref_pos_[i * dim_ + d] = 0.0; }
        }
    }
}

bool PointFinder::SearchLocalMesh(const Vector& phys_pt, int& elem, Vector& ref_pt,
                                  real_t& depth, real_t& tol) {
    bool found = false;
    Vector cand(dim_);
    if (cell_elems_.empty()) return false;

    // The grid cell the point is in; outside the grid no element can hold it.
    int cell = 0;
    for (int d = dim_ - 1; d >= 0; d--) {
        const real_t x = phys_pt[d];
        if (!(x >= grid_lo_[d] && x <= grid_hi_[d])) return false;
        cell = cell * grid_n_[d] + CellOf(x, d);
    }

    for (int k = cell_start_[cell]; k < cell_start_[cell + 1]; k++) {
        const int e = cell_elems_[k];
        // Quick bounding box rejection test
        bool outside = false;
        for (int d = 0; d < dim_; d++) {
            if (phys_pt[d] < elem_bb_min_[e][d] - newton_tol_ ||
                phys_pt[d] > elem_bb_max_[e][d] + newton_tol_) {
                outside = true;
                break;
            }
        }
        if (outside) continue;

        // Newton iteration to find reference coordinates
        real_t d = 0.0, t = 0.0;
        if (!NewtonSolve(e, phys_pt, cand, &d, &t)) continue;
        bool take = !found;
        if (found) {
            const real_t tie = std::max(t, tol);
            take = d > depth + tie ||
                   (std::abs(d - depth) <= tie &&
                    CenterBefore(elem_center_[e].GetData(),
                                 elem_center_[elem].GetData(), dim_));
        }
        if (take) {
            found = true;
            elem = e;
            ref_pt = cand;
            depth = d;
            tol = t;
        }
    }

    return found;
}

bool PointFinder::CenterBefore(const real_t* a, const real_t* b, int dim) {
    for (int d = 0; d < dim; d++) {
        if (a[d] != b[d]) return a[d] < b[d];
    }
    return false;
}

real_t PointFinder::Depth(const Vector& r, Geometry::Type geom) {
    switch (geom) {
        case Geometry::SEGMENT:
            return std::min(r[0], 1 - r[0]);
        case Geometry::SQUARE:
            return std::min({r[0], 1 - r[0], r[1], 1 - r[1]});
        case Geometry::CUBE:
            return std::min({r[0], 1 - r[0], r[1], 1 - r[1], r[2], 1 - r[2]});
        case Geometry::TRIANGLE:
            return std::min({r[0], r[1], 1 - r[0] - r[1]});
        case Geometry::TETRAHEDRON:
            return std::min({r[0], r[1], r[2], 1 - r[0] - r[1] - r[2]});
        case Geometry::PRISM:
            return std::min({r[0], r[1], 1 - r[0] - r[1], r[2], 1 - r[2]});
        default:
            return 0.0;
    }
}

bool PointFinder::NewtonSolve(int elem, const Vector& phys_pt, Vector& ref_pt,
                              real_t* depth, real_t* tol) {
    ElementTransformation* T = pmesh_->GetElementTransformation(elem);
    Geometry::Type geom = pmesh_->GetElementGeometry(elem);

    // Initialize reference point at element center
    const IntegrationRule& ir = IntRules.Get(geom, 1);
    IntegrationPoint ip;
    ip.x = ip.y = ip.z = 0.0;

    // Get center of reference element
    for (int i = 0; i < ir.GetNPoints(); i++) {
        const IntegrationPoint& ip_i = ir.IntPoint(i);
        ip.x += ip_i.x;
        ip.y += ip_i.y;
        ip.z += ip_i.z;
    }
    ip.x /= ir.GetNPoints();
    ip.y /= ir.GetNPoints();
    ip.z /= ir.GetNPoints();

    Vector x_ref(dim_);
    x_ref[0] = ip.x;
    if (dim_ >= 2) x_ref[1] = ip.y;
    if (dim_ >= 3) x_ref[2] = ip.z;

    Vector x_phys(dim_);
    Vector residual(dim_);
    DenseMatrix J(dim_);
    DenseMatrix Jinv(dim_);

    // What "close enough" means has to be a length, and `newton_tol_` is one:
    // 1e-12 metres. That is reachable inside a box a few kilometres across and
    // unreachable on a globe, where the coordinates are 6.4e6 and a double
    // resolves them to about 1.4e-9 m.
    //
    // So the test is made relative to the element the point is being sought
    // in. The element's own diagonal is the length that matters -- it is what
    // "this point is where I asked" is measured against -- and it carries the
    // scale of the mesh with it, so one number means the same thing in a box
    // and on a planet.
    //
    // The element's diagonal is not the only length in play. The residual is a
    // difference of two coordinates, and neither is known better than its own
    // representation: at x = 1.2e5 m a float holds it to 1.5e-2 m, so nothing
    // the loop does can push the residual below that however small the element
    // is. Asking for less is asking the loop to reach past the arithmetic, and
    // it answers by dropping the station. So the coordinate's own resolution is
    // a floor on the test. The factor of eight is the room the transform's own
    // arithmetic needs on top of one rounding; in double this term is 2e-10 m
    // at the same coordinate, far below the element-relative one, so it changes
    // nothing there.
    real_t span2 = 0.0;
    for (int d = 0; d < dim_; d++) {
        const real_t w = elem_bb_max_[elem][d] - elem_bb_min_[elem][d];
        span2 += w * w;
    }
    const real_t resolvable =
        real_t(8) * std::numeric_limits<real_t>::epsilon() * phys_pt.Norml2();
    const real_t near_enough = std::max({newton_tol_,
                                         kRelativeTol * std::sqrt(span2),
                                         resolvable});

    // Newton iteration
    for (int iter = 0; iter < newton_max_iter_; iter++) {
        // Set integration point
        ip.x = x_ref[0];
        if (dim_ >= 2) ip.y = x_ref[1];
        if (dim_ >= 3) ip.z = x_ref[2];

        T->SetIntPoint(&ip);

        // Get physical coordinates at current reference point
        T->Transform(ip, x_phys);

        // Compute residual: r = x_target - x(xi)
        subtract(phys_pt, x_phys, residual);

        // Check convergence
        real_t res_norm = residual.Norml2();
        if (res_norm < near_enough) {
            ref_pt = x_ref;
            // Check if inside reference element, to the accuracy this solve
            // reached, and evaluate on the face rather than past it.
            const real_t in_tol = InsideTol(*T, res_norm, resolvable, dim_);
            if (!IsInsideReferenceElement(ref_pt, geom, in_tol)) {
                return false;
            }
            if (depth) { *depth = Depth(ref_pt, geom); }
            if (tol) { *tol = in_tol; }
            ClampToReferenceElement(ref_pt, geom);
            return true;
        }

        // Get Jacobian
        const DenseMatrix& Jac = T->Jacobian();
        J = Jac;

        // Invert Jacobian
        CalcInverse(J, Jinv);

        // Newton update: xi_new = xi + J^{-1} * r
        Vector delta(dim_);
        Jinv.Mult(residual, delta);
        x_ref += delta;

        // Clamp to reasonable bounds to prevent divergence
        for (int d = 0; d < dim_; d++) {
            x_ref[d] = std::max(real_t(-2.0), std::min(real_t(2.0), x_ref[d]));
        }
    }

    // Out of steps. The last reference point can still sit inside the element
    // while mapping nowhere near the point asked for, and accepting it puts
    // the station wherever the iteration gave up -- the same failure
    // SurfaceProjector::FootOnElement carries a note about, where it placed
    // four stations of seventeen on a face 87 degrees away. The caller stops
    // at the first element that says yes, so a false yes is not merely wrong:
    // it keeps the right element from being tried.
    //
    // One last look at where the final point actually maps, since the residual
    // above belongs to the step before it.
    ip.x = x_ref[0];
    if (dim_ >= 2) ip.y = x_ref[1];
    if (dim_ >= 3) ip.z = x_ref[2];
    T->SetIntPoint(&ip);
    T->Transform(ip, x_phys);
    subtract(phys_pt, x_phys, residual);
    const real_t res_norm = residual.Norml2();
    if (res_norm >= near_enough) { return false; }

    ref_pt = x_ref;
    const real_t in_tol = InsideTol(*T, res_norm, resolvable, dim_);
    if (!IsInsideReferenceElement(ref_pt, geom, in_tol)) {
        return false;
    }
    if (depth) { *depth = Depth(ref_pt, geom); }
    if (tol) { *tol = in_tol; }
    ClampToReferenceElement(ref_pt, geom);
    return true;
}

bool PointFinder::IsInsideReferenceElement(const Vector& ref_pt,
                                           Geometry::Type geom,
                                           real_t tol) const {
    switch (geom) {
        case Geometry::SEGMENT:
            return (ref_pt[0] >= -tol && ref_pt[0] <= 1.0 + tol);

        case Geometry::TRIANGLE:
            return (ref_pt[0] >= -tol && ref_pt[1] >= -tol &&
                    ref_pt[0] + ref_pt[1] <= 1.0 + tol);

        case Geometry::SQUARE:
            return (ref_pt[0] >= -tol && ref_pt[0] <= 1.0 + tol &&
                    ref_pt[1] >= -tol && ref_pt[1] <= 1.0 + tol);

        case Geometry::TETRAHEDRON:
            return (ref_pt[0] >= -tol && ref_pt[1] >= -tol && ref_pt[2] >= -tol &&
                    ref_pt[0] + ref_pt[1] + ref_pt[2] <= 1.0 + tol);

        case Geometry::CUBE:
            return (ref_pt[0] >= -tol && ref_pt[0] <= 1.0 + tol &&
                    ref_pt[1] >= -tol && ref_pt[1] <= 1.0 + tol &&
                    ref_pt[2] >= -tol && ref_pt[2] <= 1.0 + tol);

        case Geometry::PRISM:
            return (ref_pt[0] >= -tol && ref_pt[1] >= -tol &&
                    ref_pt[0] + ref_pt[1] <= 1.0 + tol &&
                    ref_pt[2] >= -tol && ref_pt[2] <= 1.0 + tol);

        case Geometry::PYRAMID:
            // Pyramid has more complex bounds
            {
                real_t z = ref_pt[2];
                real_t bound = 1.0 - z;
                return (ref_pt[0] >= -tol && ref_pt[0] <= bound + tol &&
                        ref_pt[1] >= -tol && ref_pt[1] <= bound + tol &&
                        ref_pt[2] >= -tol && ref_pt[2] <= 1.0 + tol);
            }

        default:
            return false;
    }
}

void PointFinder::ClampToReferenceElement(Vector& ref_pt, Geometry::Type geom) const {
    auto unit = [&ref_pt](int d) {
        ref_pt[d] = std::max(real_t(0.0), std::min(real_t(1.0), ref_pt[d]));
    };
    // A simplex is left by one face at a time here, by a rounding at most, so
    // scaling the coordinates back onto the plane they crossed moves the point
    // by that same rounding and keeps it in the element.
    auto onto_simplex = [&ref_pt](int n) {
        real_t sum = 0.0;
        for (int d = 0; d < n; d++) {
            ref_pt[d] = std::max(real_t(0.0), ref_pt[d]);
            sum += ref_pt[d];
        }
        if (sum > real_t(1.0)) {
            for (int d = 0; d < n; d++) { ref_pt[d] /= sum; }
        }
    };

    switch (geom) {
        case Geometry::SEGMENT:
            unit(0);
            break;

        case Geometry::TRIANGLE:
            onto_simplex(2);
            break;

        case Geometry::SQUARE:
            unit(0); unit(1);
            break;

        case Geometry::TETRAHEDRON:
            onto_simplex(3);
            break;

        case Geometry::CUBE:
            unit(0); unit(1); unit(2);
            break;

        case Geometry::PRISM:
            onto_simplex(2);
            unit(2);
            break;

        case Geometry::PYRAMID: {
            unit(2);
            const real_t bound = real_t(1.0) - ref_pt[2];
            for (int d = 0; d < 2; d++) {
                ref_pt[d] = std::max(real_t(0.0), std::min(bound, ref_pt[d]));
            }
            break;
        }

        default:
            break;
    }
}

void PointFinder::GetElementBBox(int elem, Vector& bb_min, Vector& bb_max) {
    Array<int> verts;
    pmesh_->GetElementVertices(elem, verts);

    // Initialize with first vertex
    for (int d = 0; d < dim_; d++) {
        bb_min[d] = std::numeric_limits<real_t>::max();
        bb_max[d] = std::numeric_limits<real_t>::lowest();
    }

    // Get vertex coordinates
    for (int i = 0; i < verts.Size(); i++) {
        const real_t* v = pmesh_->GetVertex(verts[i]);
        for (int d = 0; d < dim_; d++) {
            bb_min[d] = std::min(bb_min[d], v[d]);
            bb_max[d] = std::max(bb_max[d], v[d]);
        }
    }

    // For curved elements, also check interior nodes
    if (pmesh_->GetNodes()) {
        const GridFunction* nodes = pmesh_->GetNodes();
        const FiniteElementSpace* fes = nodes->FESpace();
        // HostRead: the operators read the nodes on the device, after which
        // operator[] reads a host copy that may no longer be the valid one.
        const real_t* nd = nodes->HostRead();
        Array<int> dofs;
        fes->GetElementDofs(elem, dofs);

        for (int i = 0; i < dofs.Size(); i++) {
            int dof = dofs[i];
            if (dof < 0) dof = -1 - dof;  // Handle negative DOF indices

            for (int d = 0; d < dim_; d++) {
                real_t coord = nd[fes->DofToVDof(dof, d)];
                bb_min[d] = std::min(bb_min[d], coord);
                bb_max[d] = std::max(bb_max[d], coord);
            }
        }
    }

    // Add small margin for numerical tolerance
    real_t margin = newton_tol_ * 10;
    for (int d = 0; d < dim_; d++) {
        bb_min[d] -= margin;
        bb_max[d] += margin;
    }
}

}  // namespace SEM
