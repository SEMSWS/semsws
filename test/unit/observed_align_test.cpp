// SPDX-License-Identifier: GPL-3.0-or-later
// observed_align_test -- an observed trace is put on the simulation's time axis,
// its start included: the bundle's @t0 against simulation.t0.
//
// The trace is a function of time, so what the misfit reads at sample s must be
// that function at simulation.t0 + s * dt, and the weight with it. Starts apart
// by whole and by part samples, with and without another dt; the same start
// (zero or not), which must not touch a bit; and windows that do not cover the
// simulation's, refused with both named.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/ObservedData.hpp"
#include "simulation/LinearizedResidualIO.hpp"
#include "HDF5FixtureWriter.hpp"

#include <mfem.hpp>
#include <mpi.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

constexpr int kNt = 200;
constexpr double kDt = 1e-3;

double Trace(double t, int c) {
    const double a = M_PI * 12.0 * (t - 0.11 - 0.02 * c);
    return (1.0 - 2.0 * a * a) * std::exp(-a * a);
}
double Taper(double t) { return 0.5 + 0.4 * std::sin(9.0 * t); }

struct Case {
    double obs_t0, obs_dt;
    int obs_n;
    double sim_t0;
};

struct Read {
    DenseMatrix data, weight, filled;   // [kNt x 2]
};

std::string Write(const Case& k) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + "/semsws_observed_align_"
                             + std::to_string(::getpid()) + ".h5";
    sem_test::FixtureSpec s;
    s.n_samples = k.obs_n;
    s.space_dim = 2;
    s.dt = k.obs_dt;
    s.t0 = k.obs_t0;
    sem_test::ReceiverSpec rs;
    rs.name = "R0001";
    rs.id = 1;
    rs.position = {0.41, 0.37};
    for (int c = 0; c < 2; ++c) {
        for (int t = 0; t < k.obs_n; ++t) {
            rs.displacement.push_back(static_cast<float>(Trace(k.obs_t0 + t * k.obs_dt, c)));
            rs.displacement_weight.push_back(
                static_cast<float>(Taper(k.obs_t0 + t * k.obs_dt)));
        }
    }
    s.receivers.push_back(rs);
    sem_test::WriteFixture(path, s);
    return path;
}

/// Every sample the misfit reads, and what FillReceiversFromBundle leaves.
Read Run(const Case& k) {
    const std::string path = Write(k);
    Mesh serial = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL, false, 1.0, 1.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(2, 2, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 2);
    ObservedData obs;
    obs.Load(path, 0, 2, MPI_COMM_WORLD);
    AdjointSource adj(&fes, MPI_COMM_WORLD, DomainType::Solid, "l2_waveform");
    adj.SetObservedData(obs);
    auto rec = adj.CreateForwardReceivers(fes, MPI_COMM_WORLD, DomainType::Solid, kNt, kDt);
    obs.FetchOwnedData(*rec, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNt, kDt, k.sim_t0);
    FillReceiversFromBundle(*rec, path, 2, kNt, kDt, k.sim_t0, MPI_COMM_WORLD);
    ::unlink(path.c_str());
    const ObservedReceiver& o = obs.GetReceivers()[0];
    REQUIRE(o.num_samples == kNt && obs.NumSamples() == kNt);
    return {o.data, o.weight, rec->GetAllReceivers().begin()->second[0].Data()};
}

void Aligns(const char* what, const Case& k, double tol) {
    const Read r = Run(k);
    double err = 0.0, werr = 0.0;
    for (int c = 0; c < 2; ++c) {
        for (int s = 0; s < kNt; ++s) {
            const double t = k.sim_t0 + s * kDt;
            err = std::max(err, std::abs(r.data(s, c) - Trace(t, c)));
            werr = std::max(werr, std::abs(r.weight(s, c) - Taper(t)));
            REQUIRE(r.filled(s, c) == r.data(s, c));
        }
    }
    std::printf("%-34s trace off by %.1e, weight %.1e\n", what, err, werr);
    REQUIRE(err < tol && werr < 1e-4);
}

void SameAxisUntouched(double t0) {
    const Read r = Run({t0, kDt, kNt, t0});
    for (int c = 0; c < 2; ++c) {
        for (int s = 0; s < kNt; ++s) {
            const float stored = static_cast<float>(Trace(t0 + s * kDt, c));
            REQUIRE(r.data(s, c) == static_cast<real_t>(stored));
        }
    }
}

void Refused(const char* what, const Case& k, const std::string& a, const std::string& b) {
    ObservedData obs;
    const std::string path = Write(k);
    obs.Load(path, 0, 2, MPI_COMM_WORLD);
    ::unlink(path.c_str());
    const std::string err = obs.UncoveredWindow(kNt, kDt, k.sim_t0);
    std::printf("%s: %s\n", what, err.c_str());
    REQUIRE(err.find(a) != std::string::npos && err.find(b) != std::string::npos);
}

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    // A float file; the trace peaks at 1.
    Refused("data start after the simulation", {0.05, kDt, kNt + 100, 0.0}, "@t0 0.05",
            "simulation.t0 0)");
    Refused("data end before the simulation", {-0.05, kDt, kNt, 0.0}, "@t0 -0.05",
            "simulation.t0 0)");
    SameAxisUntouched(0.0);
    SameAxisUntouched(-0.03);
    Aligns("ten samples earlier", {-0.01, kDt, kNt + 10, 0.0}, 1e-5);
    Aligns("three samples and a half", {-0.0035, kDt, kNt + 8, 0.0}, 1e-3);
    Aligns("the simulation starts later", {0.0, kDt, kNt + 40, 0.03}, 1e-5);
    Aligns("both starts, half the dt", {-0.02, 0.5 * kDt, 2 * kNt + 60, -0.01}, 1e-3);
    std::printf("observed_align_test: OK\n");
    return 0;
}
