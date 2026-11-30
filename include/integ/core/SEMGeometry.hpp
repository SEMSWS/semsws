// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMGeometry.hpp
 * @brief Dimension-templated geometry data structures for SEM integrators
 *
 * Provides SEMGeometry<Dim>, which stores all geometric data needed
 * for SEM integration: inverse Jacobian, determinant, shape derivatives,
 * quadrature weights, and lexicographic ordering.
 */

#ifndef SEM_GEOMETRY_HPP
#define SEM_GEOMETRY_HPP

#include <mfem.hpp>
#include <memory>
#include <vector>
#include "integ/core/PerSpace.hpp"
#include "integ/core/PointView.hpp"

namespace SEM {


using namespace mfem;

/**
 * @brief Geometry of a tensor-product GLL mesh in Dim dimensions
 *
 * The inverse Jacobian and detJ, packed per point for memory bandwidth, and
 * the 1D tables of the GLL rule, which are the same in every direction:
 *   invJ_packed[kInvJComps, ngll, ngll[, ngll], ne], the component fastest
 *
 * 3D, 10 components: 0-8 = invJ, row-major (j00 j01 j02 j10 ... j22), 9 = detJ.
 *
 * 2D, 5 components: 0=dxi/dx, 1=deta/dy, 2=dxi/dy, 3=deta/dx, 4=detJ. That is
 * the diagonal first and then the off-diagonal, the order the 2D kernels
 * consume them in. Row-major -- what the 3D layout is -- would be (dxi/dx,
 * dxi/dy, deta/dx, deta/dy) instead, so slots 1, 2 and 3 all differ between
 * the two.
 *
 * Written as j00/j01/j10/j11 it reads as row-major and is wrong. What that
 * costs is worth stating, because it is not symmetric. A kernel written from
 * the row-major reading forms
 *
 *   du/dx = u_xi * slot0 + u_eta * slot2   -- right on an axis-aligned mesh,
 *                                             since both stray terms vanish;
 *                                             wrong on a deformed one
 *   du/dy = u_xi * slot1 + u_eta * slot3   -- wrong on every mesh: it
 *                                             multiplies the xi-derivative by
 *                                             the eta metric
 *
 * so the mislabelling breaks loudly in y and quietly in x.
 */
template <int Dim>
struct SEMGeometry {
    static constexpr int kInvJComps = (Dim == 2) ? 5 : 10;
    static constexpr int kDetJ = kInvJComps - 1;

    Vector invJ_packed;

    // 1D shape function derivatives, plain and weighted by quadrature, and
    // the 1D quadrature weights: [ngll * ngll] and [ngll]
    Vector dxshape, dxshape_w;
    Vector wgll;

    int order = 0;
    int ngll = 0;
    int ne = 0;

    /// Compute geometry from finite element space
    void Compute(const FiniteElementSpace& fes);

    /// Whether this is the geometry of `fes` (PerSpace).
    bool Fits(const FiniteElementSpace& fes) const;

    /// Check if geometry has been computed
    bool IsValid() const { return invJ_packed.Size() > 0; }

    /// Enable GPU memory for all vectors
    void EnableDevice() {
        for (Vector* v : {&invJ_packed, &dxshape, &dxshape_w, &wgll}) { v->UseDevice(true); }
    }

    /// Force host→device sync (call after EnableDevice)
    void SyncToDevice() {
        for (Vector* v : {&invJ_packed, &dxshape, &dxshape_w, &wgll}) { v->Read(); }
    }

    /// invJ_packed of the space; a step of Compute, public for nvcc.
    void ComputeInverseJacobian(const FiniteElementSpace& fes);

    // =========================================================================
    // View Factory Methods (Zero-Overhead MFEM-style access)
    // =========================================================================

    /// Shape derivative view [ngll, ngll]
    /// Data stored row-major: data[i * ngll + k]
    /// MFEM Reshape column-major: view(a, b) = data[a + b * ngll]
    /// Phase 1 gradient: need data[ix * ngll + k] → use dshape(k, ix)
    /// Phase 2 scatter:  need data[k * ngll + ix] → use dshape_w(ix, k)
    /// Note: Same shape derivatives for every direction (tensor product element)
    auto ViewDShape() const { return Reshape(dxshape.Read(), ngll, ngll); }
    auto ViewDShapeW() const { return Reshape(dxshape_w.Read(), ngll, ngll); }

    /// Quadrature weight view [ngll], the same for every direction
    auto ViewWgll() const { return Reshape(wgll.Read(), ngll); }

    /// (comp, ix, iy[, iz], e); see the class for the components
    auto ViewInvJPacked() const {
        return CompPointView<Dim>(invJ_packed.Read(), kInvJComps, ngll, ne);
    }

    /// The same view over host memory.
    ///
    /// `Read()` returns a device pointer under a CUDA or HIP backend; a loop
    /// over `HostRead` data beside it wants this one. On a CPU build the two
    /// are the same pointer, so taking the wrong one has never shown there.
    auto HostViewInvJPacked() const {
        return CompPointView<Dim>(invJ_packed.HostRead(), kInvJComps, ngll, ne);
    }
};

using SEMGeometry2D = SEMGeometry<2>;
using SEMGeometry3D = SEMGeometry<3>;


/**
 * @brief The quadrature measure `w_q detJ_q` at every GLL point of `fes`
 *
 * In the MaterialField layout, `ix + iy*ngll (+ iz*ngll^2) + e*ngll^dim`, and
 * from the same geometry the kernels integrate with. A sensitivity kernel is
 * stored as a density, so `w detJ` is what turns it into a gradient: field_dot
 * contracts with it, lbfgs_direction pairs with it and field_raw writes it
 * for the Python side. One definition, so the three cannot disagree.
 * Products are taken in double.
 */
std::vector<double> GllMeasure(const FiniteElementSpace& fes);

/// The same from a geometry already computed (a stiffness integrator's).
template <int Dim>
std::vector<double> GllMeasure(const SEMGeometry<Dim>& geom);

/**
 * @brief Volume-weighted means at the local DOFs of fields given per GLL point
 *
 * Field l at point p is `per_point[p + npts*l]` (the GllMeasure layout); its
 * mean at local DOF i over the points that share it, weighted by `measure`
 * (GllMeasure's `w detJ`), is
 * `out[i + vsize*l]`, and the weight summed there is `vol[i]`. The sums run
 * over every rank sharing a DOF, so all copies of one agree.
 */
void NodalMeans(const mfem::ParFiniteElementSpace& fes, const int* gather_map,
                const std::vector<double>& measure, const real_t* per_point,
                int n_fields, Vector& out, Vector& vol);

/**
 * @brief The acoustic flux metric D = detJ (1/rho) invJ invJ^T at every point
 *
 * The weak form of div((1/rho) grad p) needs the reference gradient only
 * through this symmetric matrix: the reference flux is D times the reference
 * gradient. A scalar kernel that reads D streams 3 reals a point in 2D and 6
 * in 3D, where invJ, detJ and 1/rho are 6 and 11. Formed in double from the
 * packed geometry and `inv_rho` (point order ix, iy[, iz], e) and rounded
 * once. Interleaved per point like invJ_packed, (comp, ix, iy[, iz], e):
 *   2D  0 = D_xi_xi, 1 = D_eta_eta, 2 = D_xi_eta
 *   3D  0 = D_xi_xi, 1 = D_eta_eta, 2 = D_zeta_zeta,
 *       3 = D_xi_eta, 4 = D_xi_zeta, 5 = D_eta_zeta
 * D depends on 1/rho, so it belongs to the integrator built on that 1/rho,
 * not to the shared geometry.
 */
void AcousticFluxMetric(const SEMGeometry2D& geom, const Vector& inv_rho, Vector& metric);
void AcousticFluxMetric(const SEMGeometry3D& geom, const Vector& inv_rho, Vector& metric);

/// The geometry of `fes` to hold (PerSpace).
template <int Dim>
std::shared_ptr<SEMGeometry<Dim>> GeometryOf(const mfem::FiniteElementSpace& fes)
{
    return HoldOnSpace<SEMGeometry<Dim>>(fes);
}

/// The geometry an integrator holds for `fes`, else `own`, computed for it.
template <int Dim>
const SEMGeometry<Dim>* SharedGeometry(const mfem::FiniteElementSpace& fes,
                                       SEMGeometry<Dim>& own)
{
    return SharedOnSpace(fes, own);
}

/// The tensor GLL rule of `order` in `dim` dimensions, one per (dim, order)
/// for the whole run. MFEM caches what it computes on a rule -- a mesh's
/// geometric factors, a space's quadrature interpolators -- keyed by the
/// rule's address, so a rule made on the stack left a dangling key behind:
/// a later rule at the same address was handed the stale entry, or read
/// through it.
const mfem::IntegrationRule& GllTensorRule(int dim, int order);

}  // namespace SEM

#endif  // SEM_GEOMETRY_HPP
