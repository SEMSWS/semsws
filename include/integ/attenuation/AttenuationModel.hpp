// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AttenuationModel.hpp
 * @brief The memory variables of an attenuating medium and their coefficients
 *
 * One buffer holds what evolves, [M ; old strain], and two hold what does not.
 * The storage knows neither the dimension nor the physics; the viscoelastic
 * and viscoacoustic memories put the kernels' views on it. Component-first
 * arrays, for GPU coalescing.
 */

#ifndef SEM_ATTENUATION_MODEL_HPP
#define SEM_ATTENUATION_MODEL_HPP

#include <mfem.hpp>
#include "integ/core/PointView.hpp"

namespace SEM {


using namespace mfem;

/**
 * @class RelaxationMemory
 * @brief `state_comps` memory variables and `moduli` relaxing moduli per GLL
 *        point and mechanism.
 */
class RelaxationMemory {
    Vector state_;
    const Vector* step_from_ = nullptr;

public:
    RelaxationMemory(const RelaxationMemory&) = delete;
    RelaxationMemory& operator=(const RelaxationMemory&) = delete;

    /// The evolving state, [M ; old strain] in one buffer -- the layout the
    /// operators' Get/SetAttenuationState pack. The kernels reach the two
    /// parts through the View accessors, at offsets 0 and MSize() of the
    /// buffer's own pointer: no MFEM alias, so a swap of the buffer never
    /// leaves a view with validity flags of its own out of step.
    Vector& State() { return state_; }
    const Vector& State() const { return state_; }
    int MSize() const { return m_size_; }
    int OldSize() const { return state_.Size() - m_size_; }
    /// Exchange the state with `other` (same size) without copying: the
    /// buffers trade places and the views follow. The adjoint sweep keeps the
    /// forward and adjoint memory this way on one operator.
    void SwapState(Vector& other);
    /// Step from `old` (State()'s size and layout) instead of in place: a step
    /// reads the old state there, leaves it as it is, and writes the new one
    /// to State(). nullptr, the default, steps in place. The adjoint sweep
    /// keeps the state one step behind this way, without copying it.
    void StepFrom(const Vector* old) { step_from_ = old; }
    bool StepsInPlace() const { return step_from_ == nullptr; }
    const real_t* FromRead() { return step_from_ ? step_from_->Read() : state_.ReadWrite(); }

    void Reset() { state_ = 0.0; }
    bool IsInitialized() const { return n_units_ > 0; }
    int NumUnits() const { return n_units_; }
    /// Relaxing moduli, each with its own Q: kappa and mu, or kappa.
    int NumModuli() const { return moduli_; }
    /// GLL points over this rank's elements.
    int NumPoints() const { return n_points_; }

    /// Force host→device sync of the coefficients
    void SyncToDevice() {
        coeffs_packed.Read();
        alpha.Read();
    }

    /// Crank-Nicolson strain coefficients [moduli, points..., ne, n_units]
    /// (the decay factors: alpha)
    Vector coeffs_packed;
    /// The decay factor of each mechanism [moduli, n_units] (constant over the
    /// mesh; GeneralizedZener PutAlpha)
    Vector alpha;

protected:
    RelaxationMemory(int ne, int ngll, int points_per_element, int state_comps, int moduli,
                     int n_units);

    /// Give the state another size (zeroed): memory variables of `m_size`
    /// entries and the driving term's previous value after them.
    void ResizeState(int m_size, int total);

    int ne_, ngll_, n_units_, moduli_, n_points_, m_size_;
};

/**
 * @class ViscoelasticMemory
 * @brief Memory variables of the strain trace and deviator
 *
 * 2D: 3 components, bulk, d11, d12. 3D: 6, bulk, d11, d22, d12, d13, d23.
 * Moduli: 0 = kappa, 1 = mu.
 */
template <int Dim>
class ViscoelasticMemory : public RelaxationMemory {
public:
    static constexpr int kComps = (Dim == 2) ? 3 : 6;
    static constexpr bool kStepsFrom = true;   ///< its kernels step from another buffer

    ViscoelasticMemory(int ne, int ngll, int n_units)
        : RelaxationMemory(ne, ngll, PointsPerElement<Dim>(ngll), kComps, 2, n_units) {}

    /// Memory variables (comp, ix, iy[, iz], e, unit)
    auto ViewMWrite() { return CompPointView<Dim>(State().ReadWrite(), kComps, ngll_, ne_, n_units_); }
    /// Old strain (comp, ix, iy[, iz], e)
    auto ViewStrainOldWrite() { return CompPointView<Dim>(State().ReadWrite() + m_size_, kComps, ngll_, ne_); }

    // The same two in the state the step reads (StepFrom)
    auto ViewMFrom() { return CompPointView<Dim>(FromRead(), kComps, ngll_, ne_, n_units_); }
    auto ViewStrainFrom() { return CompPointView<Dim>(FromRead() + m_size_, kComps, ngll_, ne_); }

    /// Strain coefficients (0=kappa | 1=mu, ix, iy[, iz], e, unit)
    auto ViewCoeffs() const { return CompPointView<Dim>(coeffs_packed.Read(), 2, ngll_, ne_, n_units_); }
    /// Decay factors (0=kappa | 1=mu, unit)
    auto ViewAlpha() const { return Reshape(alpha.Read(), 2, n_units_); }
};

/**
 * @class ViscoacousticMemory
 * @brief One memory variable per mechanism at every local DOF, driven by the
 *        whole assembled right-hand side; the one modulus is kappa.
 *
 * A fluid relaxes its bulk modulus, (1/kappa(w)) phi_tt = R with R everything
 * on the right (stiffness, source, interface): phi_tt / kappa_U = r(w) R. So
 * the memory acts on the assembled R at each node, after every term is in,
 * and not on the stiffness output alone -- that would leave the source and
 * the interface unrelaxed and make the fluid one of complex density instead.
 * The strain coefficients are built per GLL point from its Q, as for a solid,
 * and taken to the nodes as volume-weighted means (NodalCoeffs).
 */
template <int Dim>
class ViscoacousticMemory : public RelaxationMemory {
public:
    static constexpr bool kStepsFrom = false;  ///< steps in place only

    ViscoacousticMemory(int ne, int ngll, int n_units, int n_nodes)
        : RelaxationMemory(ne, ngll, PointsPerElement<Dim>(ngll), 1, 1, n_units),
          n_nodes_(n_nodes)
    {
        ResizeState(n_units * n_nodes, n_units * n_nodes + n_nodes);
    }

    int NumNodes() const { return n_nodes_; }

    /// Strain coefficient per GLL point (ix, iy[, iz], e, unit), as built
    auto ViewCoeffs() const { return PointView<Dim>(coeffs_packed.Read(), ngll_, ne_, n_units_); }
    /// Decay factor (unit)
    auto ViewAlpha() const { return Reshape(alpha.Read(), n_units_); }

    /// Strain coefficient per local DOF [node + n_nodes * unit], the
    /// volume-weighted mean of the points' at each node; empty until built.
    Vector nodal_coeffs;

private:
    int n_nodes_;
};

using ViscoelasticMemory2D = ViscoelasticMemory<2>;
using ViscoelasticMemory3D = ViscoelasticMemory<3>;
using ViscoacousticMemory2D = ViscoacousticMemory<2>;
using ViscoacousticMemory3D = ViscoacousticMemory<3>;

}  // namespace SEM

#endif  // SEM_ATTENUATION_MODEL_HPP
