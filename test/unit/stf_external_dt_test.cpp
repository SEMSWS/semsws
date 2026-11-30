// SPDX-License-Identifier: GPL-3.0-or-later
// An external STF file sampled at a dt other than the simulation's is
// resampled onto the simulation grid, not taken sample for sample.

#include "srcrecv/Source.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include <unistd.h>

#include "Require.hpp"

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + "/stf_external_dt_"
                           + std::to_string(::getpid()) + ".txt";
    const double dt_file = 2.0e-3, dt_sim = 1.0e-3;
    const int nt_sim = 1500;
    {
        std::ofstream f(path);
        f.precision(17);
        for (int i = 0; i <= 1000; ++i) {
            const double t = i * dt_file;
            f << t << " " << std::sin(2.0 * M_PI * t) << "\n";
        }
    }
    const auto stf = SEM::SourceTimeFunction::FromExternalFile(path, dt_sim, nt_sim);
    std::remove(path.c_str());
    double worst = 0.0;
    for (int i = 10; i < nt_sim - 10; ++i) {
        const double want = std::sin(2.0 * M_PI * i * dt_sim);
        worst = std::max(worst, std::abs(double(stf.GetValue(i, 0)) - want));
    }
    std::printf("stf_external_dt: worst |STF - sin(2 pi t)| = %.3e\n", worst);
    REQUIRE(worst < 1e-3);

    // The same grid is taken as it is.
    {
        std::ofstream f(path);
        f.precision(17);
        for (int i = 0; i < nt_sim; ++i) {
            f << i * dt_sim << " " << std::sin(2.0 * M_PI * i * dt_sim) << "\n";
        }
    }
    const auto same = SEM::SourceTimeFunction::FromExternalFile(path, dt_sim, nt_sim);
    std::remove(path.c_str());
    for (int i = 0; i < nt_sim; ++i) {
        REQUIRE(same.GetValue(i, 0) == SEM::real_t(std::sin(2.0 * M_PI * i * dt_sim)));
    }
    return 0;
}
