// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PotentialDFT2D.hpp
 * @brief Running DFT of the acoustic potential at every GLL point (2D)
 *
 * The acoustic counterpart of StrainDFT2D, for an explicit Jacobian built by
 * reciprocity. The state is the potential phi (P = -phi_tt), stepped as
 *
 *   M a + K phi = F,   M_jj = m_j / kappa_u,j,   F_j = N_j s / kappa_u,j
 *
 * with K = div((1/rho) grad). Six quantities are transformed,
 *
 *   q = 0     phi
 *   q = 1, 2  dphi/dx, dphi/dy
 *   q = 3, 4  dv/dx, dv/dy with v = phi_t
 *   q = 5     a - M^-1 F, the acceleration of the internal force alone
 *
 * with the same X_q(f) = sum_n x_q(t_n) exp(-i 2 pi f t_n) stride dt and the
 * same t_n as StrainDFT2D. A perturbation of 1/kappa contracts against the
 * last: the source is divided by kappa too, and kappa cancels in M^-1 F
 * (Q_KERNEL.md section 10), so d(M a - F)/d(1/kappa) = dM (a - M^-1 F) --
 * the same correction AdjointSide::TakeForward makes to its forward snapshot. A
 * perturbation of 1/rho contracts grad phi of the shot with grad phi of the
 * receiver's run.
 *
 * Why the velocity's gradient too: in 2D phi has not died away by the end of
 * a record when the source is phi-integrated (as an inversion's pressure
 * shots are), and its truncated transform was 10% to 100% off
 * -omega^2 Phi = A away from the source. Its time derivative has died away.
 * So a shot contributes grad V = i omega grad Phi, and the Jacobian puts the
 * 1/(i omega) on the receiver's run, whose source is not integrated and whose
 * phi has died away.
 *
 * Lossless media only: the viscoacoustic memory multiplies the stiffness
 * output node by node, which breaks the plain reciprocity the Jacobian uses.
 *
 * Layout and output follow StrainDFT2D (DFTFile.hpp), and so does the
 * accumulation: where the fields are, copied to the host once by Write.
 */

#ifndef SEM_POTENTIAL_DFT_2D_HPP
#define SEM_POTENTIAL_DFT_2D_HPP

#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"

#include "material/MaterialFwd.hpp"

#include <mfem.hpp>

#include <string>
#include <vector>

namespace SEM {

using namespace mfem;

class PotentialDFT2D {
public:
    static constexpr int kNumQuantities = 6;

    /// @param fes     scalar GLL space of the forward run
    /// @param freqs   frequencies in Hz
    /// @param stride  accumulate every `stride`-th step (>= 1)
    PotentialDFT2D(ParFiniteElementSpace& fes, std::vector<double> freqs, int stride);

    /// A scaled run's units of phi and of time; Write returns to SI with
    /// them.
    void SetUnits(double phi_unit, double time_unit) {
        phi_unit_ = phi_unit;
        time_unit_ = time_unit;
    }

    /// Add one step: `phi` the state, `vel` its time derivative, `a_int` its
    /// acceleration less M^-1 F.
    void Accumulate(int step, double t, double dt, const Vector& phi,
                    const Vector& vel, const Vector& a_int);

    /// Gather to rank 0 and write one HDF5 file. Collective. With `material`,
    /// kappa_u, rho and c_kappa are written beside the transforms.
    void Write(const std::string& path, double dt,
               const AcousticMaterialBase2D* material) const;

private:
    ParFiniteElementSpace* fes_;
    double phi_unit_ = 1.0, time_unit_ = 1.0;
    SEMGeometry2D geom_;
    // The stiffness integrator's gather map for this space when it has one
    // (SharedDofs); own_dofs_ only otherwise.
    SEMDofOrdering2D own_dofs_;
    const SEMDofOrdering2D* dofs_ = nullptr;
    std::vector<double> freqs_;
    int stride_ = 1;
    int ngll_ = 0;
    int ne_ = 0;
    int npts_ = 0;
    int n_accumulated_ = 0;

    Array<double> omega_;                // 2 pi f [f]
    Array<double> phase_;                // this step's weights (DFTPhases)
    Array<double> re_, im_;              // [q][f][loc], on the device
    Array<double> host_q_;               // host runs only (AccumulateDFT)
};

}  // namespace SEM

#endif  // SEM_POTENTIAL_DFT_2D_HPP
