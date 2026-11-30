// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CerjanABC.hpp
 * @brief Cerjan sponge absorbing boundary condition utilities
 *
 * Implements the multiplicative taper method from:
 *   Cerjan et al., 1985, A nonreflecting boundary condition for discrete
 *   acoustic and elastic wave equations, Geophysics, 50(4), 705-708.
 *
 * The taper profile is:
 *   taper = exp(-a² · d²)
 *   a = sqrt(-log(1 - alpha/100))
 *
 * where:
 *   - d = normalized distance from interior boundary [0, 1]
 *   - alpha = per cent taken off a step where d = 1 (alpha in the config)
 *   - taper = 1.0 at interior (no damping), small at domain boundary
 *
 * Applied as a multiplicative factor on all state vectors (u, v, a)
 * after each complete time step.
 *
 * Ordering of the output vector, which every one of these functions owes its
 * caller: entry `e * ngll^d + j` is the taper at local node `j` of element
 * `e`, numbered as `FiniteElementSpace::GetFE(e)->GetNodes()` numbers it --
 * MFEM's nodal order, the one `GetElementVDofs` hands back. A Gauss-Lobatto
 * quadrature rule over the same element visits the same points in
 * tensor-product order instead, and writing that is a permutation of the right
 * answer: bounded, smooth, and absorbing in the wrong place.
 */

#ifndef SEM_OPERATOR_DAMPING_CERJAN_ABC_HPP
#define SEM_OPERATOR_DAMPING_CERJAN_ABC_HPP

#include <mfem.hpp>
#include <memory>
#include <vector>

namespace SEM {


using namespace mfem;

// Forward declaration
struct DampingConfig;
struct ABCConfig;

namespace damping {

/**
 * @brief The Cerjan taper at every node, for any sponge a run can describe.
 *
 * Computes taper = exp(-a_k^2 d_k^2) on each axis k at each node and keeps
 * the smallest, so a corner takes the strongest. `d_k` is SpongeRegion's
 * depth on that axis: distance to the bounding-box faces of a box mesh, or to
 * the chunk's own boundaries -- arc distance to xi, eta = +-half_width and
 * radial distance above r_bottom -- when `config.spherical_chunk` is set. The
 * chunk's placement is recovered from the mesh, so no description of the
 * geometry is repeated in the config. Its free surface is the outer radius and
 * is never damped.
 *
 * A box mesh whose absorbing faces are not on the bounding box is refused.
 *
 * Collective on the space's communicator.
 *
 * @param fes    Parallel finite element space
 * @param config Damping configuration (abc_lengths, alpha in per cent, attrs)
 * @param ngll   GLL points per direction
 * @param taper  Output: taper value at each node
 */
void ComputeCerjanTaper(
    ParFiniteElementSpace& fes,
    const DampingConfig& config,
    int ngll,
    Vector& taper);

/**
 * @brief Print Cerjan taper statistics (min/max values)
 *
 * @param taper Taper vector
 * @param comm MPI communicator
 * @param label Label for output
 */
void PrintCerjanStats(
    const Vector& taper,
    MPI_Comm comm,
    const char* label = "Cerjan taper");

/**
 * @brief Where the sponge lies, as a question about a point.
 *
 * ComputeCerjanTaper asks it at every node; anyone can ask it at an
 * arbitrary position, with the same distances -- bounding-box faces for the
 * Cartesian sponge, chunk boundaries for the spherical one -- so a source or
 * receiver can be checked against the sponge itself rather than against the
 * nodal taper interpolated to it, which a Lagrange basis smears across the
 * element straddling the sponge's inner edge.
 *
 * Construction is collective on the mesh's communicator (the extent is
 * reduced); `Depth` is local and the same on every rank.
 */
/// The sponge a run's `boundary.absorbing` block describes, on the boundary
/// attributes `attrs` (already resolved from its sides): one thickness and
/// one strength per axis, and the chunk geometry when the block asks for it.
/// What the operator applies, and what SpongeRegion locates; the tools build
/// it here too, so that they cannot measure a different sponge.
DampingConfig SpongeConfigFor(const ABCConfig& abc, const std::vector<int>& attrs,
                              int dim);

class SpongeRegion {
public:
    SpongeRegion(ParMesh& mesh, const DampingConfig& config);

    /// How far into the sponge `x` lies, as a fraction of its thickness:
    /// 0 outside it or on its inner edge, 1 on the absorbing boundary. The
    /// deepest of the active sides, which is where the taper takes its min.
    real_t Depth(const Vector& x) const;

    /// The same depth on each axis the sponge's thickness and strength are
    /// given for: x, y, z on a box (z unused in 2D), xi, eta, r on a chunk.
    void AxisDepths(const Vector& x, real_t depth[3]) const;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

}  // namespace damping
}  // namespace SEM

#endif  // SEM_OPERATOR_DAMPING_CERJAN_ABC_HPP
