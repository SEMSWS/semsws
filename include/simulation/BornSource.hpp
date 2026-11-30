// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BornSource.hpp
 * @brief The secondary source of a Born (linearised) run, for any isotropic
 *        medium the solver steps.
 *
 * The scattered field du of a perturbation dm obeys the background's own
 * equation with the point sources off and
 *
 *     M ddu + K du = -(dK u0 + dM ddu0),
 *
 * u0 the background field. This class turns a perturbation given in the
 * inverted parameters -- dvp, dvs, drho, each a .bp field on the run's mesh
 * (or on a coupled run's parent mesh), any of them absent for zero -- into dK
 * and dM for the medium at hand, and adds -(dK u0 + dM a0) to an operator's
 * right-hand side, in the operator's own convention (its stiffness integrators
 * add -K u to the RHS before the parallel assembly).
 *
 * The parameter-to-modulus conversion is kept apart from the operators, which
 * are the existing integrators applied to the perturbed moduli:
 *
 *   elastic   lambda = rho (vp^2 - 2 vs^2), mu = rho vs^2, M from rho:
 *               dmu     = 2 rho vs dvs + vs^2 drho
 *               dlambda = 2 rho vp dvp + vp^2 drho - 2 dmu
 *               dM      = drho (per component)
 *   anisotropic the perturbation is given in the medium's own parameters,
 *             d<name> and drho, and taken to the moduli by the
 *             parameterization's Jacobian, dC = (dc/dp) dp: dK is the
 *             general-stiffness integrator on dC, dM = drho (per component)
 *   acoustic  K from 1/rho, M from 1/kappa, kappa = rho vp^2:
 *               d(1/rho)   = -drho / rho^2
 *               d(1/kappa) = -(2 rho vp dvp + vp^2 drho) / kappa^2
 *             (an acoustic medium has no vs; a dvs given for one is refused)
 *
 * dK is the medium's own stiffness integrator (StiffnessIntegratorFactory)
 * built on the perturbed moduli, so it brings the medium's physics along.
 * With attenuation that integrator keeps its own memory variables, driven by
 * u0 as the background's are: the recursion is linear in the strain and
 * independent of the moduli, so they equal the background's, and dK u0 is
 * dC_u : (strain(u0) - memory(u0)) -- the exact derivative of the
 * attenuating step at fixed Q. The stored moduli are then unrelaxed
 * (kappa_u = c_kappa kappa, mu_u = c_mu mu, the factors fixed by Q), and vp,
 * vs are the user's at f0, so
 *               dkappa_u = c_kappa (dlambda + (2/Dim) dmu),  dmu_u = c_mu dmu,
 *               d(1/kappa_u) = -c dkappa / kappa_u^2         (acoustic)
 * with dlambda, dmu and dkappa as above on the user's moduli. The scattered
 * field's own memory variables are the stepping operator's business.
 *
 * A 1/Q perturbation q' moves the unrelaxed factor, c' = (dc/dq) q', which
 * goes into dC_u above, and the memory's strain coefficients, sc_l' =
 * r_l q' sc_l with r_l = (dnorm_l/dq)/norm_l; alpha_l carries no Q. The
 * memory recursion is linear in its drive, so the perturbed memory is
 * r_l q' M_l(u0) and the stress gains -C_u sum_l r_l q' M_l. That is two more
 * applications of the medium's own integrators: one attenuating, on the
 * moduli C_u q' with each sc_l scaled by r_l (its memory is r_l M_l), less
 * one without attenuation on the same moduli (its C_u q' strain). That
 * scaling works because the elastic memory is driven by the strain at each
 * point.
 *
 * A fluid relaxes its assembled right-hand side instead, M a = r(R) + F,
 * R = -K u (+ interface), the point sources F unrelaxed. dM/M is nodal, so it
 * commutes with r, and dM a = r(dM/M R) + dM/M F, whose second term cancels
 * dF: the mass term goes in before the relaxation as -dM M^-1 R0, on the
 * unrelaxed force (ForceAcceleration), and the operator relaxes it with the
 * rest. A 1/Q perturbation adds dr(R0), the
 * background's R0 through a memory with the coefficients c_l' = r_l q' c_l,
 * after the relaxation (AddUnrelaxed), where no inverse of r is needed.
 */

#ifndef SEM_SIMULATION_BORN_SOURCE_HPP
#define SEM_SIMULATION_BORN_SOURCE_HPP

#include <mfem.hpp>
#include <array>
#include <memory>
#include <string>

namespace SEM {

class MaterialBase;

struct BornPerturbation {
    std::string dvp, dvs, drho;   ///< .bp paths; empty: that parameter is not perturbed
    /// 1/Q perturbations (an attenuating medium only); empty: not perturbed
    std::string dqinv_kappa, dqinv_mu;
    /// Perturbations of an anisotropic medium's own parameters (d<name> for
    /// the names of its parameterization, AnisotropicParameterNames, in that
    /// order, rho excepted); drho perturbs its density.
    std::array<std::string, 21> dc;
    bool Empty() const {
        bool none = dvp.empty() && dvs.empty() && drho.empty() && dqinv_kappa.empty()
                    && dqinv_mu.empty();
        for (const auto& d : dc) { none = none && d.empty(); }
        return none;
    }
};

template <int Dim>
class BornSource {
public:
    /**
     * @param mat          the medium (isotropic elastic or acoustic, with or without attenuation)
     * @param fes          the field's space (vector for elastic, scalar for acoustic)
     * @param p            the perturbation
     * @param dt           the run's time step in seconds (the attenuation's coefficients)
     * @param parent_elems for a submesh, its element -> parent element map; the
     *                     fields are then on the parent mesh of @a ne_parent elements
     * @param stiffness_factor, mass_factor  multiply dK and dM (a scaled run's units)
     */
    BornSource(const MaterialBase& mat, mfem::ParFiniteElementSpace& fes,
               const BornPerturbation& p, MPI_Comm comm, mfem::real_t dt,
               const mfem::Array<int>* parent_elems = nullptr, int ne_parent = -1,
               mfem::real_t stiffness_factor = 1, mfem::real_t mass_factor = 1);

    /// rhs += -(dK u0 + dM a0), before the operator's parallel assembly.
    /// Once per step, in step order: with attenuation dK carries memory.
    void AddTo(const mfem::ParGridFunction& u0, const mfem::Vector& a0,
               mfem::ParGridFunction& rhs) const;

    /// The acceleration dM multiplies, before the source's M^-1 F comes out
    /// of it: a0; but for an attenuating fluid, whose a0 is relaxed while dM
    /// perturbs the unrelaxed system, M^-1 R0, which is already without F.
    /// R0 is the background's assembled right-hand side before its
    /// relaxation and its sources, the tail of its memory state `bg_state`.
    const mfem::Vector& ForceAcceleration(const mfem::Vector& bg_state,
                                          const mfem::Vector& m_inv,
                                          const mfem::Vector& a0, mfem::Vector& out) const;
    bool RelaxesFluid() const { return relaxes_fluid_; }

    /// rhs += the perturbed relaxation of R0, after the operator's own
    /// relaxation (WaveOperator::SetUnrelaxedTerm); a fluid's 1/Q only.
    /// Once per step, in step order: it carries memory.
    void AddUnrelaxed(const mfem::Vector& bg_state, mfem::Vector& rhs) const;
    bool HasUnrelaxed() const { return dq_relax_ != nullptr; }

private:
    /// Null where dK = 0 on this rank: an acoustic dvp moves the mass alone.
    std::unique_ptr<mfem::BilinearFormIntegrator> dk_;
    /// The 1/Q terms, when one is perturbed: the attenuating integrator with
    /// scaled strain coefficients, and the lossless one subtracted.
    std::unique_ptr<mfem::BilinearFormIntegrator> dq_mem_, dq_plain_;
    /// A fluid's 1/Q: the attenuating integrator with the coefficients c_l',
    /// for its relaxation alone (AddUnrelaxed).
    std::unique_ptr<mfem::BilinearFormIntegrator> dq_relax_;
    mutable mfem::Vector relaxed_;   ///< scratch of AddUnrelaxed
    bool relaxes_fluid_ = false;
    mfem::Vector dm_;            ///< dM on the local DOFs (unassembled), empty if drho = 0
};

}  // namespace SEM

#endif  // SEM_SIMULATION_BORN_SOURCE_HPP
