// SPDX-License-Identifier: GPL-3.0-or-later
// envelope_probe -- what misfit_type envelope computes for given traces, for
// plots that check it against an independent envelope.
//
//   envelope_probe <in.txt> <out.txt> [normalize]
//
// in.txt: dt on the first line, then one line per sample: d s w (a single
// component). out.txt: one line per sample: E_d E_s H[s] density, with
// density = -dJ/ds / dt, the adjoint source before the type weight and
// misfit_scale, and J on a last line "J <value>". It calls the functions the
// solver's misfit calls (srcrecv/EnvelopeMisfit.hpp).

#include "srcrecv/EnvelopeMisfit.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace SEM;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: envelope_probe <in.txt> <out.txt> [normalize]\n";
        return 2;
    }
    const bool normalize = argc > 3 && std::strcmp(argv[3], "normalize") == 0;
    std::ifstream in(argv[1]);
    EnvelopeTraces tr;
    in >> tr.dt;
    double d, s, w;
    while (in >> d >> s >> w) {
        tr.d.push_back(d);
        tr.s.push_back(s);
        tr.w.push_back(w);
    }
    tr.n = static_cast<int>(tr.d.size());
    if (tr.n == 0 || !(tr.dt > 0.0)) {
        std::cerr << "envelope_probe: no samples, or no dt on the first line\n";
        return 2;
    }
    std::vector<double> density;
    const double J = EnvelopeMisfit(tr, normalize, &density);
    const auto ed0 = Envelope(tr.d.data(), tr.n, 0.0);
    const double eps = 1e-3 * *std::max_element(ed0.begin(), ed0.end());
    const auto ed = Envelope(tr.d.data(), tr.n, eps);
    const auto es = Envelope(tr.s.data(), tr.n, eps);
    std::vector<double> hs(tr.n);
    Hilbert(tr.s.data(), tr.n, hs.data());
    std::ofstream out(argv[2]);
    out << std::setprecision(17);
    for (int t = 0; t < tr.n; ++t) {
        out << ed[t] << " " << es[t] << " " << hs[t] << " " << density[t] << "\n";
    }
    out << "J " << J << "\n";
    return 0;
}
