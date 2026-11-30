// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElasticOperator.cpp
 * @brief Implementation of the elastic wave operator
 */

#include "operator/elastic/ElasticOperator.hpp"
#include "integ/StiffnessIntegratorFactory.hpp"
#include "util/Profiler.hpp"

namespace SEM {

template <int Dim>
ElasticOperator<Dim>::ElasticOperator(
    ParFiniteElementSpace& fes,
    int order,
    const ElasticMaterialBaseT<Dim>& material)
    : WaveOperatorBase(fes, order), material_(material)
{
}

template <int Dim>
ElasticOperator<Dim>& ElasticOperator<Dim>::SetupMass() {
    // A copy, for the assembly alone: read on a device, the material's own
    // density would stay there.
    const int total = NumPoints();
    Vector rho_coef(total);
    const real_t* rho_src = material_.Rho().Data().HostRead();
    real_t* rho_dst = rho_coef.HostWrite();
    for (int i = 0; i < total; i++) {
        rho_dst[i] = rho_src[i];
    }

    AssembleDiagonalMass(rho_coef);
    return *this;
}

template <int Dim>
ElasticOperator<Dim>& ElasticOperator<Dim>::SetupStiffness() {
    PROFILE_REGION("Setup:SetupStiffness");
    domain_integs_.push_back(CreateElasticStiffnessIntegrator<Dim>(
        material_, fes_, dt_, inv_stiffness_unit_));
    return *this;
}

template <int Dim>
void ElasticOperator<Dim>::PrintInfo(std::ostream& os) const {
    os << "ElasticOperator" << Dim << "D:\n";
    os << "  Local DOFs: " << fes_.GetTrueVSize() << "\n";
    os << "  Local Elements: " << fes_.GetParMesh()->GetNE() << "\n";
    os << "  Material type: ";
    switch (material_.GetType()) {
        case MaterialType::IsotropicElastic: os << "IsotropicElastic"; break;
        case MaterialType::AnisotropicElastic: os << "AnisotropicElastic"; break;
        default: os << "Unknown"; break;
    }
    os << "\n";
    os << "  Domain integrators: " << domain_integs_.size() << "\n";
    PrintSponge(os);
    os << "  Viscoelasticity: " << (HasViscoelasticity() ? "enabled" : "disabled") << "\n";
}

template class ElasticOperator<2>;
template class ElasticOperator<3>;

}  // namespace SEM
