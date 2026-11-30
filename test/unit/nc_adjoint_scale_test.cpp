// SPDX-License-Identifier: GPL-3.0-or-later
// nc_adjoint_scale_test -- the normalized_correlation adjoint source of a trace
// whose synthetic energy is tiny.
//
// J_NC is invariant under d -> a d and s -> a s, so its gradient scales as 1/a:
// the adjoint source of a trace pair a times smaller is the same one a times
// larger, and finite. A trace far from the source carries 1e-16 of the peak
// amplitude in both; the old formula divided by |s|^2 |d|, about 1e-48 there,
// which underflows in single precision and turned 20 jpower shots' kernels into
// NaN. In double that product stays in range, so this check fails before the
// fix only in a single-precision build; in either it pins the scaling. The
// same pair under l2_waveform, whose J goes as a^2: each sample's term, 1e-44
// at a = 1e-20, was rounded to a float before it was summed, which holds it to
// a digit, or not at all with flush-to-zero.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <mfem.hpp>
#include <mpi.h>

#include "Require.hpp"

using namespace SEM;

namespace {

const int kNs = 64;
const double kDt = 5e-4;

double Obs(int r, int c, int t) {
    return std::sin(0.31 * t + r + 0.7 * c) * std::exp(-0.02 * t);
}
real_t Syn(int r, int c, int t) {
    return static_cast<real_t>(std::sin(0.29 * t + r + 0.9 * c + 0.2) * std::exp(-0.018 * t));
}

std::vector<double> Stf(AdjointSource& adj, ReceiverArray& rec, double scale) {
    for (auto& entry : rec.GetAllReceivers()) {
        for (auto& rd : entry.second) {
            if (!rd.IsLocal()) continue;
            const int r = rd.Name() == "R0001" ? 0 : 1;
            for (int c = 0; c < rd.NumComponents(); ++c) {
                for (int t = 0; t < kNs; ++t) {
                    rd.Data()(t, c) = static_cast<real_t>(scale * Syn(r, c, t));
                }
            }
        }
    }
    adj.ComputeResidual(rec);
    adj.BuildAdjointSources(kNs, kDt, rec);
    std::vector<double> out;
    auto* coll = adj.GetSourceCollection();
    for (int si = 0; si < coll->NumSources(); ++si) {
        if (!coll->GetSource(si)->IsLocal()) continue;
        const auto& stf = coll->GetSource(si)->GetSTF().Data();
        for (int c = 0; c < stf.Width(); ++c) {
            for (int n = 0; n < stf.Height(); ++n) out.push_back(stf(n, c));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    for (const char* misfit : {"normalized_correlation", "l2_waveform"}) {
        // normalized_correlation is scale-free and its adjoint source goes as
        // 1/a; l2_waveform's J goes as a^2 and its adjoint source as a.
        const bool l2 = std::string(misfit) == "l2_waveform";
        const double tiny = l2 ? 1e-20 : 1e-16;
        double j[2];
        std::vector<double> stf[2];
        for (int k = 0; k < 2; ++k) {
            const double a = k == 0 ? 1.0 : tiny;
            char path[256];
            std::snprintf(path, sizeof(path), "%s/semsws_ncscale_%d_%d.h5",
                          std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp",
                          static_cast<int>(::getpid()), k);
            sem_test::FixtureSpec s;
            s.n_samples = kNs;
            s.space_dim = 2;
            s.dt = kDt;
            for (int r = 0; r < 2; ++r) {
                sem_test::ReceiverSpec rs;
                rs.name = r == 0 ? "R0001" : "R0002";
                rs.id = r + 1;
                rs.position = {0.3 + 0.4 * r, 0.4 + 0.1 * r};
                rs.displacement.resize(2 * kNs);
                rs.displacement_weight.resize(2 * kNs);
                for (int c = 0; c < 2; ++c) {
                    for (int t = 0; t < kNs; ++t) {
                        rs.displacement[c * kNs + t] = static_cast<float>(a * Obs(r, c, t));
                        rs.displacement_weight[c * kNs + t] =
                            static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.13 * t + c)));
                    }
                }
                s.receivers.push_back(rs);
            }
            sem_test::WriteFixture(path, s);

            mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
                8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
            mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
            mfem::H1_FECollection fec(2, 2, mfem::BasisType::GaussLobatto);
            mfem::ParFiniteElementSpace fes(&mesh, &fec);
            MPI_Comm comm = MPI_COMM_WORLD;
            ObservedData obs;
            obs.Load(path, 0, 2, MPI_COMM_WORLD);
            AdjointSource adj(&fes, MPI_COMM_WORLD, DomainType::Solid,
                              misfit);
            adj.SetObservedData(obs);
            auto rec = adj.CreateForwardReceivers(fes, comm, DomainType::Solid, kNs, kDt);
            obs.FetchOwnedData(*rec, MPI_COMM_WORLD);
            obs.AlignToSimulation(kNs, kDt, 0.0);
            stf[k] = Stf(adj, *rec, a);
            j[k] = adj.MisfitValue();
            ::unlink(path);
        }
        // The observed traces are float in the file, so a 1e-16 copy is rounded
        // differently from the original: agreement to float precision.
        REQUIRE_NEAR_REL(l2 ? j[1] / (tiny * tiny) : j[1], j[0], 1e-5);
        REQUIRE(stf[0].size() == stf[1].size());
        double peak = 0.0, err = 0.0;
        for (size_t k = 0; k < stf[0].size(); ++k) {
            REQUIRE(std::isfinite(stf[1][k]));
            peak = std::max(peak, std::abs(stf[0][k]));
            const double scaled = l2 ? stf[1][k] / tiny : stf[1][k] * tiny;
            err = std::max(err, std::abs(scaled - stf[0][k]));
        }
        double peak_all = 0.0, err_all = 0.0;
        MPI_Allreduce(&peak, &peak_all, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(&err, &err_all, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        REQUIRE(peak_all > 0.0);
        REQUIRE(err_all < 1e-5 * peak_all);
        if (mfem::Mpi::WorldRank() == 0) {
            std::printf("%s: J %.6e and %.6e, adjoint source rel %.2e\n", misfit, j[0], j[1],
                        err_all / peak_all);
        }

    }
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("nc_adjoint_scale_test: OK (%d ranks)\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
