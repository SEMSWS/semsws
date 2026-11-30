// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file visco_adjoint_transpose_test.cpp
 * @brief The adjoint sweep must apply the exact discrete transpose of the
 *        forward viscoelastic operator.
 *
 * The adjoint sweep reuses the forward operator, and `WaveOperator.hpp` long
 * carried a note saying viscoelastic operators "must override" that because
 * the memory coupling makes them non-self-adjoint. That note was wrong, and
 * this test is what settled it.
 *
 * The concern is real as far as it goes. Over an N-step run from rest the map
 * {u^n} -> {f^n} is linear and causal, f^n = sum_{m<=n} T_nm u^m, and the
 * block map (u, M) -> (f, M') is genuinely not symmetric: the stress reads M
 * at one point in time while the memory recursion is driven at two
 * (Crank-Nicolson). Deriving the adjoint by introducing a multiplier on the
 * memory constraint does swap those two stencils.
 *
 * But the swap cancels in the composite. Writing out the coefficient of
 * lambda^m in g^k for m > k, both arrangements give
 *
 *     -S^T C sc [alpha^(m-k-1) + alpha^(m-k-2)] S
 *
 * and alpha, sc and C are all diagonal in space and constant in time, so they
 * commute and the two orderings are the same operator. Running the forward
 * kernel backwards therefore *is* T^T -- exactly, not to leading order.
 *
 * That is a statement about the current discretisation, not a law. It relies
 * on the coefficients commuting; a scheme with a time-varying dt, or with
 * coefficients that depend on the state, would break it and would need a
 * separate adjoint kernel after all. Hence this test rather than a comment.
 *
 * Two controls, because the identity is easy to satisfy vacuously:
 *
 *   - forward order. The identity is anti-causal, so sweeping the adjoint
 *     forwards must break it. It does, by ~1e-4 here. That is what proves the
 *     memory term is active and the check has teeth.
 *   - AddMultPA in place of AddMultTransposePA, reported for reference. These
 *     agree today for the reason above; if a future scheme makes them differ,
 *     this line is where it will show.
 */

#include "integ/SEMVisco_IsotropicElasticIntegrator.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>

using mfem::real_t;
using mfem::Vector;
using mfem::Mesh;
using mfem::ParMesh;
using mfem::H1_FECollection;
using mfem::ParFiniteElementSpace;

#include "Require.hpp"
namespace {

constexpr int kOrder = 3;
constexpr int kNx = 3, kNy = 3;
constexpr int kNSteps = 12;
constexpr int kNUnits = 3;
constexpr real_t kF0 = 20.0;
constexpr real_t kDt = 3.9e-5;
constexpr real_t kQ = 20.0;          // strong attenuation: large memory term
constexpr real_t kVp = 3000.0, kVs = 1732.0, kRho = 2500.0;

void FillRandom(Vector& v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    real_t* h = v.HostWrite();
    for (int i = 0; i < v.Size(); i++) h[i] = static_cast<real_t>(dist(rng));
}

double Dot(const Vector& a, const Vector& b) {
    const real_t* ha = a.HostRead();
    const real_t* hb = b.HostRead();
    double s = 0.0;
    for (int i = 0; i < a.Size(); i++) {
        s += static_cast<double>(ha[i]) * static_cast<double>(hb[i]);
    }
    return s;
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();

    Mesh serial = Mesh::MakeCartesian2D(kNx, kNy, mfem::Element::QUADRILATERAL,
                                        false, 2000.0, 2000.0);
    ParMesh pmesh(MPI_COMM_WORLD, serial);

    H1_FECollection fec(kOrder, 2, mfem::BasisType::GaussLobatto);
    // Vector space: the elastic integrator acts on a 2-component field.
    ParFiniteElementSpace vfes(&pmesh, &fec, 2, mfem::Ordering::byNODES);
    ParFiniteElementSpace sfes(&pmesh, &fec, 1);

    const int ngll = kOrder + 1;
    const int ne = pmesh.GetNE();
    const int npts = ne * ngll * ngll;

    const real_t mu_val = kRho * kVs * kVs;
    const real_t kappa_val = kRho * kVp * kVp - mu_val;  // 2D: kappa = lambda + mu

    Vector kappa_vec(npts), mu_vec(npts), qk(npts), qm(npts);
    kappa_vec = kappa_val;
    mu_vec = mu_val;
    qk = kQ;
    qm = kQ;

    SEM::SEMVisco_IsotropicElasticIntegrator2D integ(kappa_vec, mu_vec);
    integ.AssemblePA(vfes);
    integ.GetAttenuation().EnableAttenuation(
        ne, ngll, qk, qm, kF0, kNUnits, kDt);
    REQUIRE(integ.GetAttenuation().IsInitialized());
    {
        const auto* mem = integ.GetAttenuation().GetMemory();
        REQUIRE(mem != nullptr);
        std::printf("n_units=%d  M=%d  coeffs=%d  |coeffs|=%.6g\n",
                    mem->NumUnits(), mem->MSize(),
                    mem->coeffs_packed.Size(), mem->coeffs_packed.Norml2());
    }

    const int n = vfes.GetVSize();

    // Two independent random trajectories.
    std::vector<Vector> u(kNSteps), lam(kNSteps);
    for (int k = 0; k < kNSteps; k++) {
        u[k].SetSize(n);   FillRandom(u[k], 1000 + k);
        lam[k].SetSize(n); FillRandom(lam[k], 7000 + k);
    }

    // Forward sweep, from rest.
    integ.ResetAttenuationState();
    double lhs = 0.0;
    Vector f(n);
    for (int k = 0; k < kNSteps; k++) {
        f = 0.0;
        integ.AddMultPA(u[k], f);
        lhs += Dot(f, lam[k]);
    }

    // Transposed sweep, from rest, in reverse.
    integ.ResetAttenuationState();
    double rhs = 0.0;
    Vector g(n);
    for (int k = kNSteps - 1; k >= 0; k--) {
        g = 0.0;
        integ.AddMultTransposePA(lam[k], g);
        rhs += Dot(u[k], g);
    }

    // Same sweep with the forward kernel, still reversed.
    integ.ResetAttenuationState();
    double rhs_untransposed = 0.0;
    for (int k = kNSteps - 1; k >= 0; k--) {
        g = 0.0;
        integ.AddMultPA(lam[k], g);
        rhs_untransposed += Dot(u[k], g);
    }

    // Sensitivity control: the identity is anti-causal, so sweeping the
    // adjoint in FORWARD order must break it. If this passes too, the memory
    // term is inert and neither check above means anything.
    integ.ResetAttenuationState();
    double rhs_wrong_order = 0.0;
    for (int k = 0; k < kNSteps; k++) {
        g = 0.0;
        integ.AddMultTransposePA(lam[k], g);
        rhs_wrong_order += Dot(u[k], g);
    }

    const double scale = std::max(std::abs(lhs), std::abs(rhs));
    REQUIRE(scale > 0.0);
    const double rel = std::abs(lhs - rhs) / scale;
    const double rel_untransposed = std::abs(lhs - rhs_untransposed) / scale;
    const double rel_wrong_order = std::abs(lhs - rhs_wrong_order) / scale;

    // Machine precision, with room for the reduction order over ~1e4 dofs.
    const double tol = (sizeof(real_t) == sizeof(float)) ? 1e-5 : 1e-11;

    std::printf("<Lu,lambda> = %.17g\n", lhs);
    std::printf("<u,L^T lambda> = %.17g   rel err %.3g\n", rhs, rel);
    std::printf("<u,L lambda>   = %.17g   rel err %.3g  (forward kernel, "
                "expected to agree -- see header)\n",
                rhs_untransposed, rel_untransposed);
    std::printf("forward order  = %.17g   rel err %.3g  (sensitivity control)\n",
                rhs_wrong_order, rel_wrong_order);

    if (rel > tol) {
        std::fprintf(stderr,
                     "FAIL adjoint identity: relative error %.6g exceeds %.3g. "
                     "The adjoint kernel is not the transpose of the forward "
                     "one.\n", rel, tol);
        return 1;
    }

    // Measured against the identity's own tolerance, not a fixed size: the
    // stress reads the memory of its own step, so the only asymmetry left is
    // the memory's history, ~1e-4 here (it was ~3e-3 while the stress read
    // the previous step's memory).
    if (rel_wrong_order <= 5.0 * tol) {
        std::fprintf(stderr,
                     "FAIL sensitivity control: sweeping the adjoint in "
                     "forward order also satisfies the identity to %.6g. The "
                     "memory term must be inert, so the check above is "
                     "vacuous.\n", rel_wrong_order);
        return 1;
    }

    std::printf("visco_adjoint_transpose_test: all checks passed\n");
    return 0;
}
