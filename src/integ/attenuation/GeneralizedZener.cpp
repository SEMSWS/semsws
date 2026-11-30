// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file GeneralizedZener.cpp
 * @brief Implementation of Generalized Zener viscoelastic attenuation
 */

#include "integ/attenuation/GeneralizedZener.hpp"
#include "material/attenuation/ConstantQFit.hpp"
#include <iostream>
#include <cmath>
#include <limits>

namespace SEM {

namespace {

/// A mechanism's decay factor alpha = (1 - dt/2tau)/(1 + dt/2tau) depends on
/// its relaxation time alone, and the Q fit places the relaxation times on a
/// grid that Q does not move (FitConstantQ): one value per
/// mechanism, not per point. Stored once; every later point must give the
/// same bits, or the run stops rather than compute with the wrong one.
void PutAlpha(real_t* alpha, int j, real_t value) {
    if (std::isnan(alpha[j])) { alpha[j] = value; return; }
    MFEM_VERIFY(alpha[j] == value,
        "attenuation: the decay factor of mechanism " << j << " differs between "
        "points (" << alpha[j] << " and " << value << "); it is stored once per "
        "mechanism");
}

real_t* NanFilled(Vector& v) {
    real_t* d = v.HostWrite();
    for (int i = 0; i < v.Size(); ++i) d[i] = std::numeric_limits<real_t>::quiet_NaN();
    return d;
}

}  // namespace


void BuildRelaxation(RelaxationMemory& memory, std::initializer_list<RelaxingModulus> moduli,
                     real_t f0, real_t dt)
{
    const int nm = memory.NumModuli();
    const int n_sls = memory.NumUnits();
    const int points = memory.NumPoints();
    MFEM_VERIFY(static_cast<int>(moduli.size()) == nm, "BuildRelaxation: " << moduli.size()
                << " Q for a medium of " << nm << " relaxing moduli");

    // [modulus, points, mechanism]; the decay factors once per mechanism
    // (PutAlpha). There is no separate B and gamma because Crank-Nicolson
    // weights the old and the new strain equally.
    real_t* coeffs = memory.coeffs_packed.HostWrite();
    real_t* alpha = NanFilled(memory.alpha);
    int k = 0;
    for (const RelaxingModulus& modulus : moduli) {
        QFitMemo memo(n_sls, QFitBandMin(f0), QFitBandMax(f0), false);
        const real_t* Q = modulus.Q.HostRead();
        for (int p = 0; p < points; p++) {
            // The unrelaxed correction is the material's, applied before the
            // operator is built (ApplyAttenuationCorrection).
            const QFit& params = memo.At(Q[p]).p;
            for (int i = 0; i < n_sls; i++) {
                const real_t tauinv = 1.0 / params.tau_sigma[i];
                const real_t norm = modulus.factor * params.norm_factor[i];

                // Crank-Nicolson (unconditionally stable, 2nd order)
                const real_t half_eta = 0.5 * dt * tauinv;
                const real_t strain_coeff = (dt / 2.0) / (1.0 + half_eta);
                PutAlpha(alpha, nm * i + k, (1.0 - half_eta) / (1.0 + half_eta));
                coeffs[k + nm * (p + static_cast<size_t>(points) * i)] = strain_coeff * norm;
            }
        }
        k++;
    }
    memory.SyncToDevice();
}

}  // namespace SEM
