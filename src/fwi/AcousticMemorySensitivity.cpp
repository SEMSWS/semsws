// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AcousticMemorySensitivity.cpp
 * @brief The fluid's memory multipliers (AcousticMemorySensitivity.hpp).
 */

#include "fwi/AcousticMemorySensitivity.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include <cmath>
#include <vector>

namespace SEM {

void AcousticMemoryMultipliers::Build(
    const mfem::ParFiniteElementSpace& fes, const int* gather_map,
    const std::vector<double>& measure, const real_t* qk, int n_units, real_t f0,
    real_t dt, bool q)
{
    n_units_ = n_units;
    const size_t np = measure.size();
    const int n_points = static_cast<int>(np);
    std::vector<real_t> sc(np * n_units);
    alpha.SetSize(n_units);
    real_t* h_alpha = alpha.HostWrite();
    for (int l = 0; l < n_units; ++l) { h_alpha[l] = std::nan(""); }
    if (q) { rsc.SetSize(n_points * n_units); }
    real_t* h_rsc = q ? rsc.HostWrite() : nullptr;

    QFitMemo fit(n_units, QFitBandMin(f0), QFitBandMax(f0));
    for (size_t i = 0; i < np; ++i) {
        const QFitMemo& f = fit.At(qk[i]);
        const QFit& p = f.p;
        real_t sum_beta = 0.0;
        for (int l = 0; l < n_units; ++l) {
            sum_beta += p.tau_epsilon[l] / p.tau_sigma[l];
        }
        for (int l = 0; l < n_units; ++l) {
            const real_t beta = p.tau_epsilon[l] / p.tau_sigma[l] - 1.0;
            const real_t tauinv = 1.0 / p.tau_sigma[l];
            const real_t norm_factor = (beta * tauinv) / sum_beta;
            const real_t half_eta = 0.5 * dt * tauinv;
            const real_t a = (1.0 - half_eta) / (1.0 + half_eta);
            if (std::isnan(h_alpha[l])) { h_alpha[l] = a; }
            MFEM_VERIFY(h_alpha[l] == a, "acoustic memory multipliers: a "
                        "mechanism's decay differs between points");
            sc[i + np * l] = ((dt / 2.0) / (1.0 + half_eta)) * norm_factor;
        }
        // r_l = (dsc_l/d(1/Q))/sc_l. strain_coeff carries no Q, so it cancels
        // and the ratio reduces to (dnorm/d(1/Q))/norm -- no dt, and nothing
        // O(1/Q) in the denominator.
        if (!h_rsc) { continue; }
        for (int l = 0; l < n_units; ++l) {
            const real_t r = (f.norm[l] != 0.0) ? f.dnorm[l] / f.norm[l] : real_t{0};
            h_rsc[i * n_units + l] = r * sc[i + np * l];
        }
    }
    NodalMeans(fes, gather_map, measure, sc.data(), n_units, cn, vol);

    n_nodes_ = fes.GetVSize();
    for (Vector* v : {&alpha, &cn, &vol, &xi, &S, &X, &rsc}) { v->UseDevice(true); }
    xi.SetSize(n_nodes_ * n_units);
    S.SetSize(n_nodes_ * n_units);
    X.SetSize(n_nodes_);
    xi = 0.0;
    alpha.Read();   // host -> device once
    cn.Read();
    vol.Read();
    if (q) { rsc.Read(); }
}

void AcousticMemoryMultipliers::Advance(const Vector& adj_p) {
    const int n = n_nodes_;
    const int nu = n_units_;
    const real_t* lam = adj_p.Read();
    const real_t* a = alpha.Read();
    const real_t* c = cn.Read();
    real_t* x = xi.ReadWrite();
    real_t* s = S.Write();
    real_t* sum_out = X.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) {
        real_t sum = 0.0;
        for (int l = 0; l < nu; l++) {
            const int k = i + n * l;
            const real_t v = a[l] * x[k] - lam[i];
            s[k] = v + x[k];
            x[k] = v;
            sum += c[k] * s[k];
        }
        sum_out[i] = sum;
    });
}

}  // namespace SEM
