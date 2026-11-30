// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file HelmholtzSmoothing.cpp
 * @brief Helmholtz smoothing implementation
 *
 * Solve: (M + σ²K) u_s = M u
 * With normalize → smooth → restore for numerical stability.
 *
 * When restrict_attrs is non-empty, M and K are assembled only on
 * elements whose attribute is in the set -- both integrators carry a
 * coefficient that is zero on every other element -- and the DOFs that
 * belong exclusively to the other elements are held at their input values.
 * A DOF on the boundary of the region is free: the region sees a natural
 * (no-flux) boundary there, and nothing diffuses across it either way.
 */

#include "fwi/HelmholtzSmoothing.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include "material/AttributeMask.hpp"
#include <iostream>
#include <cmath>
#include <set>

namespace SEM {

using namespace mfem;

// =============================================================================
// Helper: collect DOFs belonging to restricted elements
// =============================================================================

static std::set<int> GetRestrictedDofs(ParFiniteElementSpace& fes,
                                       const std::vector<int>& restrict_attrs) {
    std::set<int> attr_set(restrict_attrs.begin(), restrict_attrs.end());
    ParMesh* pmesh = fes.GetParMesh();

    mfem::Vector inside(fes.GetVSize());
    inside = 0.0;
    for (int i = 0; i < pmesh->GetNE(); i++) {
        if (!attr_set.count(pmesh->GetAttribute(i))) { continue; }
        Array<int> dofs;
        fes.GetElementDofs(i, dofs);
        for (int j = 0; j < dofs.Size(); j++) {
            inside(dofs[j] >= 0 ? dofs[j] : -1 - dofs[j]) = 1.0;
        }
    }

    // Agree across ranks: a shared DOF is inside if any rank's element is.
    KeepMaxOnSharedDofs(fes, inside);

    std::set<int> dof_set;
    const real_t* inside_h = inside.HostRead();
    for (int i = 0; i < inside.Size(); i++) {
        if (inside_h[i] > 0.5) { dof_set.insert(i); }
    }
    return dof_set;
}

// =============================================================================
// Helper: get non-restricted TRUE-DOF Array (the essential true DOFs:
// FormSystemMatrix / EliminateBC)
// =============================================================================

static Array<int> GetNonRestrictedTrueDofs(ParFiniteElementSpace& fes,
                                            const std::vector<int>& restrict_attrs) {
    std::set<int> ldof_set = GetRestrictedDofs(fes, restrict_attrs);

    // Project a marker from local DOFs to true DOFs (host accessors: `= 0.0`
    // may run on the device).
    Vector marker_l(fes.GetVSize());
    marker_l = 0.0;
    real_t* marker_h = marker_l.HostReadWrite();
    for (int d : ldof_set) marker_h[d] = 1.0;

    // ldof_set is already agreed across ranks, so R (a selection) is safe.

    Vector marker_t(fes.GetTrueVSize());
    marker_t = 0.0;
    const auto* R = fes.GetRestrictionMatrix();
    if (R) {
        R->Mult(marker_l, marker_t);
    } else {
        marker_t = marker_l;
    }

    // Collect true DOFs NOT in restricted set
    Array<int> non_restricted;
    const real_t* marker_t_h = marker_t.HostRead();
    for (int i = 0; i < marker_t.Size(); i++) {
        if (marker_t_h[i] < 0.5) {
            non_restricted.Append(i);
        }
    }
    return non_restricted;
}

// =============================================================================
// Coefficient classes
// =============================================================================

/// Coefficient class for σ(x)² = (α/f)² · Vp(x)²
class VpSquaredCoefficient : public Coefficient {
public:
    VpSquaredCoefficient(const ParGridFunction& vp_gf, real_t alpha_over_f)
        : vp_coeff_(&vp_gf),
          scale_(alpha_over_f * alpha_over_f) {}

    real_t Eval(ElementTransformation& T,
                const IntegrationPoint& ip) override {
        real_t vp = vp_coeff_.Eval(T, ip);
        return scale_ * vp * vp;
    }

private:
    GridFunctionCoefficient vp_coeff_;
    real_t scale_;
};

/// MatrixCoefficient for anisotropic variable σ: D = diag((α_i/f)²·Vp²)
///
/// Sized from the space dimension (DiffusionIntegrator requires it).
class AnisoVpSquaredCoefficient : public MatrixCoefficient {
public:
    AnisoVpSquaredCoefficient(const ParGridFunction& vp_gf, int dim,
                              const real_t* alpha_over_f)
        : MatrixCoefficient(dim), vp_coeff_(&vp_gf), dim_(dim) {
        for (int d = 0; d < dim_; d++) {
            scale_[d] = alpha_over_f[d] * alpha_over_f[d];
        }
    }

    void Eval(DenseMatrix& K, ElementTransformation& T,
              const IntegrationPoint& ip) override {
        real_t vp = vp_coeff_.Eval(T, ip);
        real_t vp2 = vp * vp;
        K.SetSize(dim_, dim_);
        K = 0.0;
        for (int d = 0; d < dim_; d++) { K(d, d) = scale_[d] * vp2; }
    }

private:
    GridFunctionCoefficient vp_coeff_;
    int dim_;
    real_t scale_[3] = {0.0, 0.0, 0.0};
};

/// MatrixCoefficient for anisotropic constant σ: D = diag(σ_i²), sized from dim
class AnisoConstantCoefficient : public MatrixCoefficient {
public:
    AnisoConstantCoefficient(int dim, const real_t* sigma)
        : MatrixCoefficient(dim), dim_(dim) {
        for (int d = 0; d < dim_; d++) { sigma2_[d] = sigma[d] * sigma[d]; }
    }

    void Eval(DenseMatrix& K, ElementTransformation& T,
              const IntegrationPoint& ip) override {
        K.SetSize(dim_, dim_);
        K = 0.0;
        for (int d = 0; d < dim_; d++) { K(d, d) = sigma2_[d]; }
    }

private:
    int dim_;
    real_t sigma2_[3] = {0.0, 0.0, 0.0};
};


/// D in the coordinates (x_h, eta = s(x_h) - z), as a tensor in (x_h, z):
/// K = J D J^T, J = [[I, 0], [grad s, -1]]. See SmoothWidths::surface in
/// HelmholtzSmoothing.hpp.
class SurfaceFollowingCoefficient : public MatrixCoefficient {
public:
    SurfaceFollowingCoefficient(MatrixCoefficient& base, const SurfaceSlope& slope,
                                int dim)
        : MatrixCoefficient(dim), base_(base), slope_(slope), dim_(dim) {}

    void Eval(DenseMatrix& K, ElementTransformation& T,
              const IntegrationPoint& ip) override {
        DenseMatrix D;
        base_.Eval(D, T, ip);
        Vector x(dim_);
        T.Transform(ip, x);
        real_t g[2] = {0.0, 0.0};
        slope_(x.GetData(), g);
        DenseMatrix J(dim_, dim_);
        J = 0.0;
        const int v = dim_ - 1;
        for (int d = 0; d < v; d++) {
            J(d, d) = 1.0;
            J(v, d) = g[d];
        }
        J(v, v) = -1.0;
        DenseMatrix JD(dim_, dim_);
        Mult(J, D, JD);
        K.SetSize(dim_, dim_);
        MultABt(JD, J, K);
    }

private:
    MatrixCoefficient& base_;
    const SurfaceSlope& slope_;
    int dim_;
};

/// CG with the given preconditioner.
///
/// Relative tolerance max(1e-12, 1e2 eps^2): below that `(B r, r)` is
/// round-off in single precision.
static void SolveCG(const Operator& A, Solver& prec, const Vector& b,
                    Vector& x, MPI_Comm comm) {
    const real_t eps = std::numeric_limits<real_t>::epsilon();
    const real_t rel_tol = std::max(real_t(1e-12), real_t(1e2) * eps * eps);

    CGSolver cg(comm);
    cg.SetOperator(A);
    cg.SetPreconditioner(prec);
    cg.SetRelTol(rel_tol);
    cg.SetMaxIter(200);
    cg.SetPrintLevel(1);
    cg.Mult(b, x);
}

// =============================================================================
// The operator and the solve
// =============================================================================
//
// `precond` also chooses whether the matrix is assembled (Jacobi: matrix-free).
// Both solve the same system to the same tolerance.

// One on the elements of `restrict_attrs`, zero on the rest. Multiplies both
// integrators, so the operator is the region's own.
// Without it a region DOF on the edge stays coupled to the held outside values.
static PWConstCoefficient RegionIndicator(ParFiniteElementSpace& fes,
                                          const std::vector<int>& restrict_attrs) {
    ParMesh* pmesh = fes.GetParMesh();
    int max_attr = 1;
    for (int e = 0; e < pmesh->GetNE(); e++) {
        max_attr = std::max(max_attr, pmesh->GetAttribute(e));
    }
    for (int a : restrict_attrs) { max_attr = std::max(max_attr, a); }
    Vector on(max_attr);
    on = 0.0;
    for (int a : restrict_attrs) {
        if (a >= 1) { on(a - 1) = 1.0; }
    }
    return PWConstCoefficient(on);
}

struct HelmholtzSmoother::Impl {
    Impl(ParFiniteElementSpace& space, const SmoothWidths& widths,
         const std::vector<int>& restrict_attrs, SmoothPrecond precond);

    void Smooth(ParGridFunction& gf);
    void Smooth(const Vector& element_local, ParGridFunction& gf);
    /// Solve (M + sigma^2 K) X = B, held DOFs at X's values, into gf.
    void Solve(Vector& X, Vector& B, ParGridFunction& gf);

    ParFiniteElementSpace& fes;
    const bool restricted;
    /// Local DOFs of the region, and the true DOFs held still: everything
    /// outside it. Empty when the whole domain is smoothed, the usual case.
    std::set<int> region_dofs;
    Array<int> ess_tdofs;

    /// rhs = M u needs the mass action on its own.
    ParBilinearForm m;
    OperatorPtr M;
    /// M + sigma^2 K: adding two integrators to one form costs one pass over
    /// the quadrature data instead of two matrices and a sum. Partially
    /// assembled for kJacobi, for kAmg the matrix it is assembled into.
    ParBilinearForm a;
    OperatorPtr A;
    std::unique_ptr<HypreParMatrix> matrix;
    std::unique_ptr<Solver> prec;
};

HelmholtzSmoother::Impl::Impl(ParFiniteElementSpace& space,
                              const SmoothWidths& widths,
                              const std::vector<int>& restrict_attrs,
                              SmoothPrecond precond)
    : fes(space), restricted(!restrict_attrs.empty()), m(&space), a(&space)
{
    if (restricted) {
        region_dofs = GetRestrictedDofs(fes, restrict_attrs);
        ess_tdofs = GetNonRestrictedTrueDofs(fes, restrict_attrs);
    }

    const int dim = fes.GetMesh()->SpaceDimension();
    real_t scale[3];
    for (int d = 0; d < 3; d++) {
        scale[d] = widths.vp ? widths.width[d] / widths.freq : widths.width[d];
    }
    // Scalar for one width, a tensor for one per axis.
    std::unique_ptr<Coefficient> sigma2;
    std::unique_ptr<MatrixCoefficient> tensor, follow;
    if (!widths.per_axis) {
        if (widths.vp) { sigma2 = std::make_unique<VpSquaredCoefficient>(*widths.vp, scale[0]); }
        else { sigma2 = std::make_unique<ConstantCoefficient>(scale[0] * scale[0]); }
    } else {
        if (widths.vp) {
            tensor = std::make_unique<AnisoVpSquaredCoefficient>(*widths.vp, dim, scale);
        } else {
            tensor = std::make_unique<AnisoConstantCoefficient>(dim, scale);
        }
        if (widths.surface) {
            follow = std::move(tensor);
            tensor = std::make_unique<SurfaceFollowingCoefficient>(
                *follow, *widths.surface, dim);
        }
    }

    PWConstCoefficient region = RegionIndicator(fes, restrict_attrs);
    std::unique_ptr<Coefficient> sigma2_in_region;
    std::unique_ptr<MatrixCoefficient> tensor_in_region;
    if (restricted && sigma2) {
        sigma2_in_region = std::make_unique<ProductCoefficient>(region, *sigma2);
    } else if (restricted) {
        tensor_in_region =
            std::make_unique<ScalarMatrixProductCoefficient>(region, *tensor);
    }
    auto mass_integ = [&]() {
        return restricted ? new MassIntegrator(region) : new MassIntegrator();
    };
    auto diff_integ = [&]() {
        if (sigma2) {
            return new DiffusionIntegrator(restricted ? *sigma2_in_region : *sigma2);
        }
        return new DiffusionIntegrator(restricted ? *tensor_in_region : *tensor);
    };

    m.SetAssemblyLevel(AssemblyLevel::PARTIAL);
    m.AddDomainIntegrator(mass_integ());
    m.Assemble();
    Array<int> no_ess;
    m.FormSystemMatrix(no_ess, M);

    a.AddDomainIntegrator(mass_integ());
    a.AddDomainIntegrator(diff_integ());
    if (precond == SmoothPrecond::kJacobi) {
        a.SetAssemblyLevel(AssemblyLevel::PARTIAL);
        a.Assemble();
        a.FormSystemMatrix(ess_tdofs, A);
        // From the constrained operator: a held DOF has a zero diagonal in
        // the form's.
        Vector diag(fes.GetTrueVSize());
        A->AssembleDiagonal(diag);
        prec = std::make_unique<OperatorJacobiSmoother>(diag, ess_tdofs);
    } else {
        // Zeros kept (skip_zeros = 0), so the held rows below have their
        // diagonal entry to set.
        const int keep_zeros = restricted ? 0 : 1;
        a.Assemble(keep_zeros);
        a.Finalize(keep_zeros);
        // Held rows are empty; put a one on their diagonal so it survives the
        // parallel assembly on a GPU (EliminateBC resets it to one).
        if (restricted) {
            SparseMatrix& S = a.SpMat();
            S.HostReadWriteData();
            for (int v = 0; v < fes.GetVSize(); v++) {
                if (!region_dofs.count(v)) { S.Set(v, v, 1.0); }
            }
        }
        matrix.reset(a.ParallelAssemble());
        // EliminateBC runs where hypre's data lives (EliminateRowsCols is
        // host-only).
        if (restricted) {
            matrix->EliminateBC(ess_tdofs, Operator::DiagonalPolicy::DIAG_ONE);
        }
        auto amg = std::make_unique<HypreBoomerAMG>(*matrix);
        amg->SetPrintLevel(0);
        prec = std::move(amg);
    }
}

/// max|x| over every rank's values.
static real_t GlobalMaxAbs(const Vector& v, MPI_Comm comm) {
    // Through HostRead, not operator(). The field arrives here on whichever
    // side the caller last touched it, and on a device that is the device;
    // operator() hands back the host pointer either way. Read stale zeros and
    // the maximum is zero, and the early return in the callers hands the field
    // straight back unsmoothed -- no error, no warning, just a gradient that
    // was never smoothed. That is what smooth_kernel did under cuda: 64x the
    // reference in relative L2, while the other six tools agreed to the last
    // digits.
    const real_t* h = v.HostRead();
    real_t local_max = 0.0;
    for (int i = 0; i < v.Size(); i++) {
        local_max = std::max(local_max, std::abs(h[i]));
    }
    real_t global_max = 0.0;
    MPI_Allreduce(&local_max, &global_max, 1, MFEM_MPI_REAL_T, MPI_MAX, comm);
    return global_max;
}

void HelmholtzSmoother::Impl::Smooth(ParGridFunction& gf)
{
    // Normalized to [-1, 1] for the solve, and scaled back after.
    const real_t global_max = GlobalMaxAbs(gf, fes.GetComm());
    if (global_max == 0.0) return;  // skip zero field
    gf /= global_max;

    // Save original values for non-restricted DOFs
    Vector gf_orig;
    if (restricted) { gf_orig = gf; }

    Vector X(fes.GetTrueVSize()), B(fes.GetTrueVSize());
    gf.ParallelProject(X);
    M->Mult(X, B);
    Solve(X, B, gf);

    // Restore original values for non-restricted DOFs (belt-and-suspenders)
    if (restricted) {
        real_t* gf_rw = gf.HostReadWrite();
        const real_t* orig_h = gf_orig.HostRead();
        for (int i = 0; i < gf.Size(); i++) {
            if (!region_dofs.count(i)) {
                gf_rw[i] = orig_h[i];
            }
        }
    }

    gf *= global_max;
}

void HelmholtzSmoother::Impl::Smooth(const Vector& element_local,
                                     ParGridFunction& gf)
{
    const Operator* R = fes.GetElementRestriction(ElementDofOrdering::LEXICOGRAPHIC);
    MFEM_VERIFY(element_local.Size() == R->Height(),
        "HelmholtzSmoother: " << element_local.Size() << " element-local "
        "values where the space has " << R->Height());

    const real_t global_max = GlobalMaxAbs(element_local, fes.GetComm());
    gf = 0.0;
    if (global_max == 0.0) return;

    // B = P^T R^T (element mass action on each element's own values): both
    // sides of a jump contribute, independent of the partition.
    Vector E(element_local);
    E /= global_max;
    Vector ME(E.Size()), L(fes.GetVSize());
    ME = 0.0;
    for (BilinearFormIntegrator* integ : *m.GetDBFI()) { integ->AddMultPA(E, ME); }
    R->MultTranspose(ME, L);
    Vector X(fes.GetTrueVSize()), B(fes.GetTrueVSize());
    fes.GetProlongationMatrix()->MultTranspose(L, B);
    // Held DOFs (outside the region) are held at zero.
    X = 0.0;
    Solve(X, B, gf);

    if (restricted) {
        real_t* gf_rw = gf.HostReadWrite();
        for (int i = 0; i < gf.Size(); i++) {
            if (!region_dofs.count(i)) { gf_rw[i] = 0.0; }
        }
    }
    gf *= global_max;
}

void HelmholtzSmoother::Impl::Solve(Vector& X, Vector& B, ParGridFunction& gf)
{
    MPI_Comm comm = fes.GetComm();
    if (!matrix) {
        // Subtract the held columns' contribution, then put the held values
        // on the right-hand side so the solve reproduces them
        // (ConstrainedOperator::EliminateRHS, operator.cpp:559).
        if (restricted) {
            if (auto* cop = A.As<ConstrainedOperator>()) {
                cop->EliminateRHS(X, B);
            }
        }
        X = 0.0;
        SolveCG(*A, *prec, B, X, comm);
    } else {
        // hypre's matrix works on hypre vectors (hypre.hpp:890), so this
        // branch works in them and hands the answer back.
        HypreParVector hx(comm, fes.GlobalTrueVSize(), fes.GetTrueDofOffsets());
        HypreParVector hb(comm, fes.GlobalTrueVSize(), fes.GetTrueDofOffsets());
        // HypreParVector's own operator= hides the base one, so say which.
        hb.Vector::operator=(B);
        // The held values on the right-hand side. Their columns hold nothing
        // to subtract: a held DOF touches no element of the region.
        if (restricted) {
            Vector held;
            X.GetSubVector(ess_tdofs, held);
            hb.SetSubVector(ess_tdofs, held);
        }
        hx = 0.0;
        SolveCG(*matrix, *prec, hb, hx, comm);
        X = static_cast<const Vector&>(hx);
    }
    gf.Distribute(X);
}

HelmholtzSmoother::HelmholtzSmoother(ParFiniteElementSpace& fes,
                                     const SmoothWidths& widths,
                                     const std::vector<int>& restrict_attrs,
                                     SmoothPrecond precond)
    : impl_(std::make_unique<Impl>(fes, widths, restrict_attrs, precond)) {}

HelmholtzSmoother::~HelmholtzSmoother() = default;

void HelmholtzSmoother::Smooth(ParGridFunction& gf) { impl_->Smooth(gf); }

void HelmholtzSmoother::Smooth(const Vector& element_local, ParGridFunction& gf) {
    impl_->Smooth(element_local, gf);
}

}  // namespace SEM
