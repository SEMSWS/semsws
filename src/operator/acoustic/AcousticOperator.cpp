// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AcousticOperator.cpp
 * @brief Implementation of the acoustic wave operator
 */

#include "operator/acoustic/AcousticOperator.hpp"
#include "integ/StiffnessIntegratorFactory.hpp"
#include "util/Profiler.hpp"

namespace SEM {

template <int Dim>
AcousticOperator<Dim>::AcousticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const AcousticMaterialBaseT<Dim>& material)
    : WaveOperatorBase(fes, order), material_(material)
{
}

template <int Dim>
AcousticOperator<Dim>& AcousticOperator<Dim>::SetupMass() {
    // 1/kappa; a viscoacoustic kappa is already the unrelaxed value
    // (IsotropicAcousticMaterial::ApplyAttenuationCorrection).
    const int total = NumPoints();
    Vector inv_kappa_coef(total);
    const real_t* kappa_src = material_.Kappa().Data().HostRead();
    real_t* inv_kappa_dst = inv_kappa_coef.HostWrite();
    for (int i = 0; i < total; i++) {
        inv_kappa_dst[i] = 1.0 / kappa_src[i];
    }

    AssembleDiagonalMass(inv_kappa_coef);
    return *this;
}

template <int Dim>
AcousticOperator<Dim>& AcousticOperator<Dim>::SetupStiffness() {
    domain_integs_.push_back(CreateAcousticStiffnessIntegrator<Dim>(
        material_, fes_, dt_, inv_stiffness_unit_));
    return *this;
}

template <int Dim>
void AcousticOperator<Dim>::HoldDofs(const Array<int>& dofs)
{
    const int* held = dofs.HostRead();
    real_t* m = M_inv_->HostReadWrite();
    for (int k = 0; k < dofs.Size(); k++) {
        m[held[k]] = 0.0;
        if (fes_.GetLocalTDofNumber(held[k]) >= 0) { held_dofs_++; }
    }
    M_inv_->Read();
}

template <int Dim>
void AcousticOperator<Dim>::PrintInfo(std::ostream& os) const {
    os << "AcousticOperator" << Dim << "D:\n";
    os << "  Local DOFs: " << fes_.GetTrueVSize() << "\n";
    os << "  Local Elements: " << fes_.GetParMesh()->GetNE() << "\n";
    os << "  Domain integrators: " << domain_integs_.size() << "\n";
    PrintSponge(os);
    os << "  Viscoacoustic: " << (HasViscoelasticity() ? "enabled" : "disabled") << "\n";
    os << "  Dirichlet DOFs: " << held_dofs_ << "\n";
}

template class AcousticOperator<2>;
template class AcousticOperator<3>;

}  // namespace SEM
