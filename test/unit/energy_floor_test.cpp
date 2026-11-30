// SPDX-License-Identifier: GPL-3.0-or-later
// energy_floor_test -- inversion.energy_floor_rel for the energy-normalised
// misfits (normalized_correlation, vanrossum).
//
// A third, weak receiver (1e-12 of the others' amplitude) is added to two
// ordinary ones. With the floor at 1e-8 it is left out: J and the two
// ordinary receivers' adjoint sources are exactly those of the run without
// it, and its own adjoint source is zero. With the floor at 0 (AdjointSource's
// own default; the config defaults it to 1e-4 for vanrossum) it
// counts as fully as the others -- these misfits normalise each trace -- so J
// changes.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include <mfem.hpp>
#include <mpi.h>

#include "Require.hpp"

using namespace SEM;

namespace {

const int kNs = 64;
const double kDt = 5e-4;
const double kWeak = 1e-12;

double Obs(int r, int c, int t) {
    return std::sin(0.31 * t + r + 0.7 * c) * std::exp(-0.02 * t);
}
double Syn(int r, int c, int t) {
    return std::sin(0.29 * t + r + 0.9 * c + 0.2) * std::exp(-0.018 * t);
}
double Amp(int r) { return r == 2 ? kWeak : 1.0; }

struct Result {
    double J = 0.0;
    std::map<std::string, std::vector<double>> stf;   // owned sources only
};

Result Run(const char* misfit, int n_rec, double floor) {
    char path[256];
    std::snprintf(path, sizeof(path), "%s/semsws_efloor_%d.h5",
                  std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp",
                  static_cast<int>(::getpid()));
    sem_test::FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    for (int r = 0; r < n_rec; ++r) {
        sem_test::ReceiverSpec rs;
        rs.name = "R000" + std::to_string(r + 1);
        rs.id = r + 1;
        rs.position = {0.2 + 0.3 * r, 0.4 + 0.1 * r};
        rs.displacement.resize(2 * kNs);
        rs.displacement_weight.resize(2 * kNs);
        for (int c = 0; c < 2; ++c) {
            for (int t = 0; t < kNs; ++t) {
                rs.displacement[c * kNs + t] = static_cast<float>(Amp(r) * Obs(r, c, t));
                rs.displacement_weight[c * kNs + t] =
                    static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.13 * t + c)));
            }
        }
        s.receivers.push_back(rs);
    }
    sem_test::WriteFixture(path, s);

    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(8, 8, mfem::Element::QUADRILATERAL,
                                                    false, 1.0, 1.0);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    mfem::H1_FECollection fec(2, 2, mfem::BasisType::GaussLobatto);
    mfem::ParFiniteElementSpace fes(&mesh, &fec);
    MPI_Comm comm = MPI_COMM_WORLD;
    ObservedData obs;
    obs.Load(path, 0, 2, MPI_COMM_WORLD);
    AdjointSource adj(&fes, MPI_COMM_WORLD, DomainType::Solid, misfit);
    adj.SetVanRossum(static_cast<real_t>(10 * kDt), true);
    adj.SetEnergyFloor(static_cast<real_t>(floor));
    adj.SetObservedData(obs);
    auto rec = adj.CreateForwardReceivers(fes, comm, DomainType::Solid, kNs, kDt);
    obs.FetchOwnedData(*rec, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNs, kDt, 0.0);
    for (auto& entry : rec->GetAllReceivers()) {
        for (auto& rd : entry.second) {
            if (!rd.IsLocal()) continue;
            const int r = rd.Name().back() - '1';
            for (int c = 0; c < rd.NumComponents(); ++c) {
                for (int t = 0; t < kNs; ++t) {
                    rd.Data()(t, c) = static_cast<real_t>(Amp(r) * Syn(r, c, t));
                }
            }
        }
    }
    Result out;
    out.J = adj.ComputeResidual(*rec);
    adj.BuildAdjointSources(kNs, kDt, *rec);
    auto* coll = adj.GetSourceCollection();
    for (int si = 0; si < coll->NumSources(); ++si) {
        if (!coll->GetSource(si)->IsLocal()) continue;
        const auto& stf = coll->GetSource(si)->GetSTF().Data();
        std::vector<double> v;
        for (int c = 0; c < stf.Width(); ++c) {
            for (int n = 0; n < stf.Height(); ++n) v.push_back(stf(n, c));
        }
        out.stf["R000" + std::to_string(si + 1)] = v;
    }
    ::unlink(path);
    return out;
}

void Check(const char* misfit) {
    const Result two = Run(misfit, 2, 1e-8);
    const Result three = Run(misfit, 3, 1e-8);
    const Result three0 = Run(misfit, 3, 0.0);
    REQUIRE(two.J > 0.0);
    REQUIRE_NEAR_REL(three.J, two.J, 1e-13);
    // floor 0: the weak receiver counts like the others.
    REQUIRE(three0.J > two.J * (1.0 + 1e-3));
    for (const auto& [name, v] : three.stf) {
        if (name == "R0003") {
            for (double x : v) REQUIRE(x == 0.0);
            continue;
        }
        const auto it = two.stf.find(name);
        REQUIRE(it != two.stf.end());
        for (size_t k = 0; k < v.size(); ++k) REQUIRE(v[k] == it->second[k]);
    }
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("%s: J two %.9g, three (floor 1e-8) %.9g, three (floor 0) %.9g\n",
                    misfit, two.J, three.J, three0.J);
    }
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    for (const char* m : {"normalized_correlation", "vanrossum"}) Check(m);
    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("energy_floor_test: OK (%d ranks)\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
