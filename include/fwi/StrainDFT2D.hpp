// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file StrainDFT2D.hpp
 * @brief Running DFT of the strain field at every GLL point (2D elastic)
 *
 * A Gauss-Newton inversion with an explicit Jacobian needs, for every source
 * and every receiver, the wavefield at every point -- but only at the handful
 * of frequencies in the inversion band. This accumulates exactly that during
 * an ordinary forward run, so nothing is stored per time step:
 *
 *   X_q(f) = sum_n x_q(t_n) exp(-i 2 pi f t_n) * stride * dt
 *
 * over every `stride`-th step, t_n being the time the step callback reports
 * (the same t_n = n*dt as receiver sample n). Six quantities are kept, in the
 * notation of IsotropicElasticSensitivity2D:
 *
 *   q = 0..2  (ekk - sum m1, 2 d11 - sum m2, 2 d12 - sum m3)   "effective"
 *   q = 3..5  (ekk,          d11,            d12)              "plain"
 *
 * with ekk = div u, d11 = e_xx - ekk/2, d12 = e_xy and m the attenuation
 * memory. Without attenuation the effective strains are the plain ones (the
 * deviatoric pair doubled). The memory is transformed at the same time as the
 * strain it is subtracted from: the stress of a step reads that step's memory,
 * which is what the operator holds at the callback. The moduli kernels are,
 * per GLL point,
 *
 *   K_lambda = -E0 P0
 *   K_mu     = -(E0 P0 + 2 E1 P1 + 2 E2 P2)
 *
 * with E from the run whose source is the shot and P from the run whose source
 * sits at the receiver -- the same contraction AccumulateKernel forms, memory
 * term included, in the time domain, where the adjoint field
 * enters only through its plain strain.
 *
 * Layout follows MaterialField: loc = ix + iy*ngll + e*ngll^2, ranks
 * concatenated in rank order on output, which is the order SaveFieldBP uses.
 * Accumulators are double whatever real_t is (DFTFile.hpp).
 *
 * Accumulated where the fields are (AccumulateDFT), on a device one thread a
 * GLL point: nothing crosses to the host until Write copies the transforms
 * once. They take 2 * 8 * nf * npts bytes a quantity there (6 strains; 2 more
 * with the displacement, 3 with the Q memory).
 */

#ifndef SEM_STRAIN_DFT_2D_HPP
#define SEM_STRAIN_DFT_2D_HPP

#include "integ/core/SEMGeometry.hpp"
#include "integ/core/SEMDofOrdering.hpp"

#include "material/MaterialFwd.hpp"

#include <mfem.hpp>

#include <string>
#include <vector>

namespace SEM {

using namespace mfem;

class StrainDFT2D {
public:
    static constexpr int kNumQuantities = 6;

    /// @param fes     vdim=2 GLL space of the forward run
    /// @param freqs   frequencies in Hz
    /// @param stride  accumulate every `stride`-th step (>= 1)
    StrainDFT2D(ParFiniteElementSpace& fes, std::vector<double> freqs,
                int stride);

    /// Also transform the displacement (u_x, u_y) at every GLL point, the
    /// factor of the density kernel: written as `disp_re` / `disp_im`,
    /// [2][nf][point], with the same t_n and weights as the strains. Off by
    /// default, and the strain output is the same either way.
    void EnableDisplacement();

    /// Also transform the 1/Q-weighted memory sums of the shot run,
    ///   R0 = sum_l rk_l m1_l,  R1 = sum_l rm_l m2_l,  R2 = sum_l rm_l m3_l,
    /// rk/rm [point * n_units + l] = (dnorm_l/d(1/Q)) / norm_l of Q_kappa /
    /// Q_mu at the point: the memory a 1/Q perturbation moves (the Born run's
    /// r_l q' M_l). Written as `qmem_re` / `qmem_im`, [3][nf][point], at the
    /// memory's own time offset, with dc_kappa/dq and dc_mu/dq in `material`.
    void EnableQMemory(std::vector<double> rk, std::vector<double> rm,
                       std::vector<double> dck, std::vector<double> dcm);

    /// A scaled run (simulation.scaling) hands Accumulate the state in the
    /// run's displacement unit; this is it, and Write returns to SI with it.
    void SetFieldUnit(double unit) { field_unit_ = unit; }

    /// Add one step. `att_state` is the operator's attenuation state
    /// ([M (3*ngll^2*ne*n_units) | strain_old (3*ngll^2*ne)]) or empty.
    /// `step` is the 0-based step index the callback reports.
    void Accumulate(int step, double t, double dt, const Vector& u,
                    const Vector& att_state);

    /// Gather to rank 0 and write one HDF5 file. Collective.
    /// `material` may be null; when given, the moduli the kernels
    /// differentiate (unrelaxed lambda, mu, rho and the corrections) are
    /// written beside the transforms so the chain rule to (Vp, Vs) can be
    /// applied downstream exactly as IsotropicElasticSensitivity2D::Save does.
    void Write(const std::string& path, double dt,
               const IsotropicElasticMaterial* material) const;

    const std::vector<double>& Frequencies() const { return freqs_; }

private:
    ParFiniteElementSpace* fes_;
    double field_unit_ = 1.0;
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

    // Device-resident, double whatever real_t is.
    Array<double> omega_;        // 2 pi f [f]
    Array<double> phase_;        // this step's weights [f][c, s, c at t+dt, s at t+dt]
    Array<double> re_, im_;      // [q][f][loc]
    Array<double> host_q_;       // host runs only (AccumulateDFT)

    bool qmemory_ = false;
    int qmem_units_ = 0;
    Array<double> rk_, rm_;              // [loc*n_units + l]
    std::vector<double> dck_, dcm_;      // [loc], written only
    Array<double> qmem_re_, qmem_im_;    // [c][f][loc], when enabled

    bool displacement_ = false;
    Array<double> disp_re_, disp_im_;    // [c][f][loc], when enabled
};

}  // namespace SEM

#endif  // SEM_STRAIN_DFT_2D_HPP
