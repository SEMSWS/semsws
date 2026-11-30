// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file HelmholtzSmoothing.hpp
 * @brief Helmholtz smoothing for sensitivity kernels
 *
 * Solves (M + σ²K) u_s = M u by CG, matrix-free by default.
 *
 * Variable σ(x) = α · Vp(x) / f:
 *   σ(x)² = (α/f)² · Vp(x)²
 *   K_σ² = ∫ σ(x)² ∇φ·∇ψ dx  (DiffusionIntegrator with Vp² coefficient)
 *
 * Constant σ (simpler case):
 *   K_σ² = σ² · ∫ ∇φ·∇ψ dx  (standard DiffusionIntegrator)
 *
 * restrict_attrs: if non-empty, M and K are assembled only on elements
 * with attribute in the set, so the region's boundary is a free (no-flux)
 * one. DOFs outside the restricted region keep their input values unchanged.
 *
 * The preconditioner is a choice, not a detail, once the mesh is 3D. See
 * SmoothPrecond below and test/unit/helmholtz_precond_test.cpp.
 */

#ifndef SEM_HELMHOLTZ_SMOOTHING_HPP
#define SEM_HELMHOLTZ_SMOOTHING_HPP

#include <mfem.hpp>
#include <functional>
#include <memory>
#include <vector>

namespace SEM {

/// Which strategy the smoothing solve uses.
///
/// `kJacobi`: matrix-free (partial assembly), CG with OperatorJacobiSmoother
/// on the assembled diagonal. Fast and small; the iteration count grows with
/// sigma/h.
///
/// `kAmg`: assembles M + sigma^2 K and preconditions CG with BoomerAMG.
/// Iterations independent of sigma and h, but in 3D at high order the
/// assembled matrix dominates time and memory.
///
/// Both solve the same system to the same tolerance.
enum class SmoothPrecond { kAmg, kJacobi };

/// The horizontal gradient of a surface z = s(x) (2D: ds/dx in grad[0]; 3D:
/// ds/dx, ds/dy), at the horizontal coordinates of point x.
using SurfaceSlope = std::function<void(const mfem::real_t* x, mfem::real_t* grad)>;

/// How far a field is smoothed. Everything pointed at is read while the
/// smoother is built and not after.
struct SmoothWidths {
    /// One width for every axis, or one per axis: the diffusion tensor is
    /// sized from the space dimension, so the last is read in 3D and ignored
    /// in 2D.
    bool per_axis = false;
    mfem::real_t width[3] = {0.0, 0.0, 0.0};

    /// Null: the widths are in metres. Otherwise the widths are
    /// width * vp(x) / freq.
    const mfem::ParGridFunction* vp = nullptr;
    mfem::real_t freq = 1.0;

    /// When given (per axis only), the widths follow the surface: the last
    /// (vertical) width is taken along depth below it, eta = s(x_h) - z, and
    /// the others along the horizontal coordinates at fixed depth -- the
    /// coordinates (x_h, eta) a smoother on "depth below a sloping surface"
    /// works in. The diffusion tensor becomes J D J^T with
    /// J = d(x_h, eta)/d(x_h, z), which is its own inverse and has determinant
    /// -1, so the operator is the one of those coordinates exactly. Flat
    /// ground (grad s = 0) is the plain tensor.
    const SurfaceSlope* surface = nullptr;
};

/**
 * @class HelmholtzSmoother
 * @brief The smoothing operator, built once and applied to any number of
 *        fields, any number of times.
 *
 * Building it -- the two forms, the held DOFs, the preconditioner and, with
 * kAmg, the matrix and its hierarchy -- does not depend on the field.
 */
class HelmholtzSmoother {
public:
    HelmholtzSmoother(mfem::ParFiniteElementSpace& fes, const SmoothWidths& widths,
                      const std::vector<int>& restrict_attrs = {},
                      SmoothPrecond precond = SmoothPrecond::kJacobi);
    ~HelmholtzSmoother();

    /// Smooth @a gf in place. A field that is zero everywhere stays so.
    void Smooth(mfem::ParGridFunction& gf);

    /// Smooth an element-local field (the MaterialField layout: each
    /// element's GLL values, lexicographic) into @a gf. The right-hand side
    /// M u is assembled from each element's own values, so a field that is
    /// discontinuous between elements is taken as it is, independently of
    /// the partition; a continuous one gives what Smooth(gf) gives.
    void Smooth(const mfem::Vector& element_local, mfem::ParGridFunction& gf);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace SEM

#endif  // SEM_HELMHOLTZ_SMOOTHING_HPP
