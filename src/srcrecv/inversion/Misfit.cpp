// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Misfit.cpp
 * @brief The misfit factory and the options every misfit reads.
 */

#include "CCPairMisfit.hpp"
#include "TraceMisfit.hpp"

#include <algorithm>
#include <cmath>

namespace SEM {

std::unique_ptr<Misfit> CreateMisfit(const std::string& type, const MisfitOptions& options,
                                     MPI_Comm comm, DomainType domain) {
    if (type == "l2_waveform") return MakeL2WaveformMisfit(options, comm);
    if (type == "normalized_correlation") {
        return MakeNormalizedCorrelationMisfit(options, comm);
    }
    if (type == "vanrossum") return MakeVanRossumMisfit(options, comm);
    if (type == "envelope") return MakeEnvelopeMisfit(options, comm);
    if (type == "cc_pair") return std::make_unique<CCPairMisfit>(options, comm, domain);
    MFEM_ABORT("Unknown misfit type: " << type);
    return nullptr;
}

// =============================================================================
// TaperWindow — the end taper, as a data weight
// =============================================================================
//
// max(1, ...) only when a taper was actually asked for, so `fraction: 0` and
// `enabled: false` both mean genuinely none, while a short record still gets
// the one sample the hard-coded version always gave it.

std::vector<real_t> MisfitOptions::TaperWindow(int nt) const {
    std::vector<real_t> w(static_cast<size_t>(std::max(nt, 0)), real_t(1));
    const int len = (taper_enabled && taper_fraction > real_t(0))
        ? std::max(1, std::min(nt / 2,
                               static_cast<int>(taper_fraction * nt)))
        : 0;
    for (int t = 0; t < len; ++t) {
        const real_t f = 0.5 * (1.0 - std::cos(M_PI * t / len));
        w[t] *= f;
        w[nt - 1 - t] *= f;
    }
    return w;
}

}  // namespace SEM
