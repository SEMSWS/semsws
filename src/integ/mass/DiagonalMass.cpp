// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DiagonalMass.cpp
 * @brief See DiagonalMass.hpp.
 */

#include "integ/mass/DiagonalMass.hpp"

#include "integ/core/SEMDofOrdering.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "util/FESOrder.hpp"

namespace SEM {

using namespace mfem;

/// VDim components of one dimension's points: both are compile-time numbers, so
/// that the sum on each component is contracted as the hand-written loops were.
template <int Dim, int VDim>
void AddDiagonalMassImpl(const FiniteElementSpace& fes, const Array<int>& map, int off,
                         const Vector& coef, Vector& diag)
{
    Mesh* mesh = fes.GetMesh();
    const int order = SafeFESOrder(fes);
    const int n = order + 1;
    const int points = PointsPerElement<Dim>(n);

    // Our own factors, freed on return, not the mesh's cached ones (SEMGeometry).
    mesh->EnsureNodes();
    const GeometricFactors geom(mesh, GllTensorRule(Dim, order),
                                GeometricFactors::DETERMINANTS);

    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& rule = gll.Get(Geometry::SEGMENT, 2 * order - 1);
    Vector weights(n);
    weights.UseDevice(true);
    real_t* hw = weights.HostWrite();
    for (int i = 0; i < n; i++) { hw[i] = rule.IntPoint(i).weight; }

    const auto c = coef.Read();
    const auto detJ = geom.detJ.Read();
    const auto w = weights.Read();
    const auto g = map.Read();
    auto d = diag.ReadWrite();
    mfem::forall(points * mesh->GetNE(), [=] MFEM_HOST_DEVICE (int k) {
        const int q = k % points;
        const int ix = q % n, iy = (q / n) % n, iz = q / (n * n);
        const real_t val = (Dim == 2) ? c[k] * detJ[k] * w[ix] * w[iy]
                                      : c[k] * detJ[k] * w[ix] * w[iy] * w[iz];
        for (int a = 0; a < VDim; a++) { AtomicAdd(d[g[k] + a * off], val); }
    });
    MFEM_DEVICE_SYNC;   // the factors and the weights go with this scope
}

template <int Dim>
void AddDiagonalMassIn(const FiniteElementSpace& fes, const Vector& coef, Vector& diag)
{
    const auto dofs = DofsOf<Dim>(fes);
    const auto add = fes.GetVDim() == 1 ? &AddDiagonalMassImpl<Dim, 1>
                                        : &AddDiagonalMassImpl<Dim, Dim>;
    add(fes, dofs->gather_map, dofs->ComponentOffset(), coef, diag);
}

void AddDiagonalMass(const FiniteElementSpace& fes, const Vector& coef, Vector& diag)
{
    if (fes.GetMesh()->Dimension() == 2) { AddDiagonalMassIn<2>(fes, coef, diag); }
    else { AddDiagonalMassIn<3>(fes, coef, diag); }
}

}  // namespace SEM
