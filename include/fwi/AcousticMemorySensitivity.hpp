// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AcousticMemorySensitivity.hpp
 * @brief The attenuating fluid's memory multipliers, shared by the 2D and 3D
 *        acoustic sensitivity kernels.
 *
 * The fluid's memory relaxes the assembled right-hand side at every node
 * (SEMVisco_IsotropicAcousticIntegrator::RelaxAssembledRHS), so the multiplier
 * on its constraint is nodal as well:
 *
 *     xi_l^n = alpha_l xi_l^{n+1} - lambda^n
 *     S_l^n  = xi_l^n + xi_l^{n+1},    Xi^n = sum_l c_l S_l^n
 *
 * c_l are the nodes' strain coefficients, rebuilt here from Q the way
 * GeneralizedZener builds the points' and taken to the nodes by the same
 * NodalMeans the integrator uses, so the kernel does not depend on the
 * integrator's packing. The fit band is ApplyAttenuationCorrection's.
 */

#ifndef SEM_ACOUSTIC_MEMORY_SENSITIVITY_HPP
#define SEM_ACOUSTIC_MEMORY_SENSITIVITY_HPP

#include <mfem.hpp>
#include <vector>

namespace SEM {

using mfem::Vector;
using mfem::real_t;

class AcousticMemoryMultipliers {
public:
    /// The tables, from Qkappa at the GLL points (host), their measure
    /// (GllMeasure) and the time step; with `q`, r_l sc_l at every point for
    /// the Q kernel too.
    void Build(const mfem::ParFiniteElementSpace& fes, const int* gather_map,
               const std::vector<double>& measure, const real_t* qk, int n_units,
               real_t f0, real_t dt, bool q);
    bool Built() const { return n_nodes_ > 0; }

    /// xi is a per-sweep quantity: its terminal condition is zero at t = T.
    void Reset() { if (Built()) { xi = 0.0; } }

    /// One step of the recursion, from the step's adjoint (an L-vector):
    /// xi, S and Xi at every node. Public for CUDA extended lambda.
    void Advance(const Vector& adj_p);

    int NumNodes() const { return n_nodes_; }

    Vector alpha;   ///< [n_units]
    Vector cn;      ///< [n_nodes*n_units], the nodes' strain coefficients
    Vector vol;     ///< [n_nodes], the volume each node's mean is over
    Vector xi;      ///< [n_nodes*n_units], xi at the live index
    Vector S;       ///< [n_nodes*n_units], xi_l + xi_l one index later
    Vector X;       ///< [n_nodes], Xi = sum_l c_l S_l
    Vector rsc;     ///< [n_points*n_units], r_l sc_l (the Q kernel only)

private:
    int n_nodes_ = 0;
    int n_units_ = 0;
};

}  // namespace SEM

#endif  // SEM_ACOUSTIC_MEMORY_SENSITIVITY_HPP
