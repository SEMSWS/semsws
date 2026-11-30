// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SEMGeometry.cpp
 * @brief Implementation of geometry computation for SEM integrators
 */

#include "integ/core/SEMGeometry.hpp"
#include "util/FESOrder.hpp"
#include <mfem.hpp>

#include <map>
#include <memory>

namespace SEM {

const IntegrationRule& GllTensorRule(int dim, int order) {
    static std::map<std::pair<int, int>, std::unique_ptr<IntegrationRule>> rules;
    std::unique_ptr<IntegrationRule>& r = rules[{dim, order}];
    if (!r) {
        IntegrationRules gll(0, Quadrature1D::GaussLobatto);
        IntegrationRule ir1 = gll.Get(Geometry::SEGMENT, 2 * order - 1);
        r = dim == 2 ? std::make_unique<IntegrationRule>(ir1, ir1)
                     : std::make_unique<IntegrationRule>(ir1, ir1, ir1);
    }
    return *r;
}

template <int Dim>
void SEMGeometry<Dim>::Compute(const FiniteElementSpace& fes)
{
    Mesh* mesh = fes.GetMesh();
    ne = mesh->GetNE();
    VerifySEMBasis(fes);
    order = SafeFESOrder(fes);
    ngll = order + 1;

    // Quadrilaterals or hexahedra only. The GLL rule is a tensor product and
    // the DOF gather map comes from the tensor H1 element, so a simplex
    // produces a wrong map rather than an error: a conforming mesh of the
    // wrong element type would run and be silently wrong.
    constexpr Geometry::Type cell = (Dim == 2) ? Geometry::SQUARE : Geometry::CUBE;
    for (int e = 0; e < ne; e++) {
        MFEM_VERIFY(mesh->GetElementBaseGeometry(e) == cell,
                    "SEMGeometry requires " << (Dim == 2 ? "quadrilateral" : "hexahedral")
                    << " elements; element " << e << " is geometry type "
                    << mesh->GetElementBaseGeometry(e));
    }

    const int64_t packed_size = (int64_t)kInvJComps * ne * PointsPerElement<Dim>(ngll);
    MFEM_VERIFY(packed_size <= INT_MAX, "SEMGeometry: " << packed_size
                << " values exceed the int32 limit of one vector (" << ne << " elements of "
                << ngll << " GLL points a side, at most "
                << INT_MAX / (kInvJComps * PointsPerElement<Dim>(ngll))
                << "); use fewer elements per rank");
    invJ_packed.SetSize(static_cast<int>(packed_size));
    dxshape.SetSize(ngll * ngll);
    dxshape_w.SetSize(ngll * ngll);
    wgll.SetSize(ngll);

    // The 1D tables, from the x direction at the first point of the others.
    // Through HostWrite(), so that Read() syncs them to the device.
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    const IntegrationRule& rule = gll.Get(Geometry::SEGMENT, 2 * order - 1);
    real_t* w = wgll.HostWrite();
    for (int i = 0; i < ngll; i++) { w[i] = rule.IntPoint(i).weight; }

    const H1TensorElement<Dim> fe(order, BasisType::GaussLobatto);
    const Array<int>& lex = fe.GetLexicographicOrdering();
    DenseMatrix dshape_mat(fe.GetDof(), Dim);
    real_t* dshape = dxshape.HostWrite();
    real_t* dshape_weighted = dxshape_w.HostWrite();
    for (int i = 0; i < ngll; i++) {
        fe.CalcDShape(GllTensorRule(Dim, order).IntPoint(i), dshape_mat);
        for (int j = 0; j < ngll; j++) {
            dshape[i * ngll + j] = dshape_mat(lex[j], 0);
            dshape_weighted[i * ngll + j] = dshape_mat(lex[j], 0) * rule.IntPoint(i).weight;
        }
    }

    ComputeInverseJacobian(fes);
    EnableDevice();
    SyncToDevice();
}

template <>
void SEMGeometry<2>::ComputeInverseJacobian(const FiniteElementSpace& fes)
{
    const IntegrationRule& ir2d = GllTensorRule(2, order);
    real_t* packed_data = invJ_packed.HostWrite();
    for (int e = 0; e < ne; e++) {
        ElementTransformation* Tr = fes.GetElementTransformation(e);

        for (int iy = 0; iy < ngll; iy++) {
            for (int ix = 0; ix < ngll; ix++) {
                int ip_idx = iy * ngll + ix;
                const IntegrationPoint& ip = ir2d.IntPoint(ip_idx);
                Tr->SetIntPoint(&ip);

                const DenseMatrix& Jinv = Tr->InverseJacobian();
                const real_t w = Tr->Weight();

                // Packed layout: [5, ngll, ngll, ne] column-major
                // packed(comp, ix, iy, e) = data[comp + 5*(ix + ngll*(iy + ngll*e))]
                int packed_base = 5 * (ix + ngll * (iy + ngll * e));
                packed_data[packed_base + 0] = Jinv(0, 0);  // dxi/dx
                packed_data[packed_base + 1] = Jinv(1, 1);  // deta/dy
                packed_data[packed_base + 2] = Jinv(0, 1);  // dxi/dy
                packed_data[packed_base + 3] = Jinv(1, 0);  // deta/dx
                packed_data[packed_base + 4] = w;           // detJ
            }
        }
    }
}

template <>
void SEMGeometry<3>::ComputeInverseJacobian(const FiniteElementSpace& fes)
{
    Mesh* mesh = fes.GetMesh();
    invJ_packed.UseDevice(true);

    // Get Jacobian matrix J and detJ from GeometricFactors (GPU-computed)
    // A GeometricFactors of our own, freed when this returns: the mesh's
    // GetGeometricFactors keeps every result for the whole run (J and detJ,
    // 10 values a point, host and device). Not the mesh's cache cleared after
    // use: an MFEM integrator assembled on the mesh may hold a pointer into it.
    mesh->EnsureNodes();   // as GetGeometricFactors did: the factors come from the nodes
    const GeometricFactors geom_own(
        mesh, GllTensorRule(3, order), GeometricFactors::JACOBIANS | GeometricFactors::DETERMINANTS);
    const GeometricFactors* geom = &geom_own;

    // Compute inverse Jacobian on GPU from J matrix, write directly to packed layout
    // GeometricFactors::J layout: [NQ x SDIM x DIM x NE] = [ngll^3 x 3 x 3 x ne]
    const int NQ = ngll * ngll * ngll;
    const int NE = ne;
    const auto d_J = Reshape(geom->J.Read(), NQ, 3, 3, NE);
    const auto d_detJ = geom->detJ.Read();
    auto d_packed = invJ_packed.Write();

    mfem::forall(NE * NQ, [=] MFEM_HOST_DEVICE (int idx)
    {
        const int e = idx / NQ;
        const int q = idx % NQ;

        // Load Jacobian matrix from GeometricFactors
        // J layout is column-major: J(q, row, col, e)
        const real_t J00 = d_J(q, 0, 0, e), J01 = d_J(q, 0, 1, e), J02 = d_J(q, 0, 2, e);
        const real_t J10 = d_J(q, 1, 0, e), J11 = d_J(q, 1, 1, e), J12 = d_J(q, 1, 2, e);
        const real_t J20 = d_J(q, 2, 0, e), J21 = d_J(q, 2, 1, e), J22 = d_J(q, 2, 2, e);

        // Compute determinant
        const real_t det = J00 * (J11 * J22 - J12 * J21)
                         - J01 * (J10 * J22 - J12 * J20)
                         + J02 * (J10 * J21 - J11 * J20);
        const real_t inv_det = 1.0 / det;

        // Compute inverse Jacobian (adjugate / det) and store directly to packed layout
        // Packed layout: base = 10 * idx, comp 0-8 = invJ, comp 9 = detJ
        const int base = 10 * idx;
        d_packed[base + 0] = (J11 * J22 - J12 * J21) * inv_det;
        d_packed[base + 1] = (J02 * J21 - J01 * J22) * inv_det;
        d_packed[base + 2] = (J01 * J12 - J02 * J11) * inv_det;
        d_packed[base + 3] = (J12 * J20 - J10 * J22) * inv_det;
        d_packed[base + 4] = (J00 * J22 - J02 * J20) * inv_det;
        d_packed[base + 5] = (J02 * J10 - J00 * J12) * inv_det;
        d_packed[base + 6] = (J10 * J21 - J11 * J20) * inv_det;
        d_packed[base + 7] = (J01 * J20 - J00 * J21) * inv_det;
        d_packed[base + 8] = (J00 * J11 - J01 * J10) * inv_det;
        d_packed[base + 9] = d_detJ[idx];
    });
    MFEM_DEVICE_SYNC;   // geom_own goes with this scope; the kernel read it
}

template <int Dim>
bool SEMGeometry<Dim>::Fits(const FiniteElementSpace& fes) const
{
    return ne == fes.GetMesh()->GetNE() && ngll == SafeFESOrder(fes) + 1;
}

template struct SEMGeometry<2>;
template struct SEMGeometry<3>;

void AcousticFluxMetric(const SEMGeometry2D& geom, const Vector& inv_rho, Vector& metric)
{
    const int n = geom.ne * geom.ngll * geom.ngll;
    MFEM_VERIFY(inv_rho.Size() == n, "AcousticFluxMetric: " << inv_rho.Size()
                << " values of 1/rho for " << n << " points");
    const real_t* g = geom.invJ_packed.HostRead();
    const real_t* ir = inv_rho.HostRead();
    metric.SetSize(3 * n);
    real_t* d = metric.HostWrite();
    for (int i = 0; i < n; i++) {
        // Packed slots: 0=dxi/dx, 1=deta/dy, 2=dxi/dy, 3=deta/dx, 4=detJ, so
        // the xi row of invJ is (j0, j2) and the eta row (j3, j1).
        const double j0 = g[5 * i + 0], j1 = g[5 * i + 1];
        const double j2 = g[5 * i + 2], j3 = g[5 * i + 3];
        const double w = static_cast<double>(g[5 * i + 4]) * static_cast<double>(ir[i]);
        d[3 * i + 0] = static_cast<real_t>((j0 * j0 + j2 * j2) * w);
        d[3 * i + 1] = static_cast<real_t>((j3 * j3 + j1 * j1) * w);
        d[3 * i + 2] = static_cast<real_t>((j0 * j3 + j2 * j1) * w);
    }
    metric.UseDevice(true);
    metric.Read();
}

void AcousticFluxMetric(const SEMGeometry3D& geom, const Vector& inv_rho, Vector& metric)
{
    const int64_t n64 = static_cast<int64_t>(geom.ne) * geom.ngll * geom.ngll * geom.ngll;
    MFEM_VERIFY(6 * n64 <= INT_MAX, "AcousticFluxMetric size (" << 6 * n64
                << ") exceeds int32 limit.");
    const int n = static_cast<int>(n64);
    MFEM_VERIFY(inv_rho.Size() == n, "AcousticFluxMetric: " << inv_rho.Size()
                << " values of 1/rho for " << n << " points");
    const real_t* g = geom.invJ_packed.HostRead();
    const real_t* ir = inv_rho.HostRead();
    metric.SetSize(6 * n);
    real_t* d = metric.HostWrite();
    for (int i = 0; i < n; i++) {
        // Row-major invJ, invJ[a][c] = j_{3a+c}; D_ab = w sum_c invJ[a][c] invJ[b][c].
        double j[9];
        for (int c = 0; c < 9; c++) { j[c] = g[10 * i + c]; }
        const double w = static_cast<double>(g[10 * i + 9]) * static_cast<double>(ir[i]);
        auto row = [&j](int a, int b) {
            return j[3 * a] * j[3 * b] + j[3 * a + 1] * j[3 * b + 1] + j[3 * a + 2] * j[3 * b + 2];
        };
        d[6 * i + 0] = static_cast<real_t>(row(0, 0) * w);
        d[6 * i + 1] = static_cast<real_t>(row(1, 1) * w);
        d[6 * i + 2] = static_cast<real_t>(row(2, 2) * w);
        d[6 * i + 3] = static_cast<real_t>(row(0, 1) * w);
        d[6 * i + 4] = static_cast<real_t>(row(0, 2) * w);
        d[6 * i + 5] = static_cast<real_t>(row(1, 2) * w);
    }
    metric.UseDevice(true);
    metric.Read();
}

template <int Dim>
std::vector<double> GllMeasure(const SEMGeometry<Dim>& geom)
{
    const int n = geom.ngll;
    const int points = PointsPerElement<Dim>(n);
    const real_t* invJ = geom.invJ_packed.HostRead();
    const real_t* w = geom.wgll.HostRead();
    std::vector<double> m(static_cast<size_t>(geom.ne) * points);
    for (size_t k = 0; k < m.size(); ++k) {
        const int q = static_cast<int>(k % points);
        double weight = static_cast<double>(w[q % n]) * static_cast<double>(w[(q / n) % n]);
        if (Dim == 3) { weight *= static_cast<double>(w[q / (n * n)]); }
        m[k] = weight * static_cast<double>(invJ[geom.kInvJComps * k + geom.kDetJ]);
    }
    return m;
}

template std::vector<double> GllMeasure<2>(const SEMGeometry<2>&);
template std::vector<double> GllMeasure<3>(const SEMGeometry<3>&);

template <int Dim>
static std::vector<double> GllMeasureIn(const FiniteElementSpace& fes)
{
    SEMGeometry<Dim> geom;
    geom.Compute(fes);
    return GllMeasure(geom);
}

std::vector<double> GllMeasure(const FiniteElementSpace& fes) {
    return fes.GetMesh()->Dimension() == 2 ? GllMeasureIn<2>(fes) : GllMeasureIn<3>(fes);
}

void NodalMeans(const mfem::ParFiniteElementSpace& fes, const int* gather_map,
                const std::vector<double>& measure, const real_t* per_point,
                int n_fields, Vector& out, Vector& vol)
{
    const int n = fes.GetVSize();
    const size_t npts = measure.size();
    // Each shared DOF's sum over the ranks holding it, through the space's
    // group communicator on the local DOFs: once, at setup, and with no
    // prolongation matrix, which would stay allocated (on the device too,
    // with a unified-memory hypre) for the life of the space.
    MFEM_VERIFY(fes.Conforming(), "NodalMeans: a conforming space only");
    const mfem::GroupCommunicator& gc = fes.GroupComm();
    Vector acc(n);
    acc.UseDevice(false);
    auto assemble = [&]() {
        real_t* d = acc.HostReadWrite();
        gc.Reduce<real_t>(d, mfem::GroupCommunicator::Sum<real_t>);
        gc.Bcast<real_t>(d);
    };

    acc = 0.0;
    for (size_t p = 0; p < npts; p++) { acc(gather_map[p]) += measure[p]; }
    assemble();
    vol = acc;

    out.SetSize(n * n_fields);
    for (int l = 0; l < n_fields; l++) {
        acc = 0.0;
        for (size_t p = 0; p < npts; p++) {
            acc(gather_map[p]) += measure[p] * per_point[p + npts * l];
        }
        assemble();
        for (int i = 0; i < n; i++) {
            out(i + n * l) = vol(i) > 0 ? acc(i) / vol(i) : real_t(0);
        }
    }
}

}  // namespace SEM
