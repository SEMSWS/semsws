// SPDX-License-Identifier: GPL-3.0-or-later
// cc_misfit_test — the cc_pair branch of AdjointSource::ComputeResidual.
//
// The degenerate check is the point: when the observed CC is generated from the
// very traces the solver recorded, J must be exactly zero. Anything that
// silently mis-scales C — a dropped dt factor, a mirrored lag axis, the wrong
// component — leaves a residual, so this catches the whole class at once.
//
// Traces are injected directly into the ReceiverArray rather than propagated,
// which keeps the test independent of the physics and makes the expected CC
// computable in closed form.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/CCNoiseModel.hpp"
#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/CrossCorrelation.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <mfem.hpp>
#include <mpi.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace SEM;
using sem_test::CCEndpointSpec;
using sem_test::FixtureSpec;
using sem_test::ReceiverSpec;
using sem_test::WriteFixture;

static int g_rank = 0;

#include "Require.hpp"
namespace {

const int kNs = 24;
const int kFullLags = 2 * kNs - 1;
const double kDt = 1e-3;

std::string TempPath(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_ccmis_%s_%d.h5",
                  base.c_str(), tag.c_str(), static_cast<int>(::getpid()));
    return buf;
}
struct PathGuard { std::string p; ~PathGuard(){ ::unlink(p.c_str()); } };

// Deterministic and distinct per (station, component), so a swapped component
// or station shows up as a non-zero misfit rather than cancelling out.
real_t TraceValue(const char* station, int comp, int t) {
    const int sidx = (std::string(station) == "R0001") ? 1 : 2;
    const double x = 0.37 * t + 1.7 * sidx + 0.9 * comp;
    return static_cast<real_t>(std::sin(x) * std::exp(-0.02 * t)
                               + 0.1 * std::cos(2.3 * x));
}

struct Endpoint { const char* station; int comp; };
const Endpoint kEndpoints[] = {
    {"R0001", 0}, {"R0001", 1}, {"R0002", 0}, {"R0002", 1} };
const int kNEp = 4;
// Includes an autocorrelation (C12) and a cross-component pair, both of which
// the elastic path depends on.
const std::pair<int,int> kPairs[] = { {0, 2}, {1, 3}, {0, 3}, {2, 2} };
const int kNPair = 4;

// C_AB[k] = dt * sum_n u_A[n] u_B[n+k], the convention the solver must match.
std::vector<float> ExpectedCC() {
    std::vector<float> out(static_cast<size_t>(kNPair) * kFullLags, 0.0f);
    for (int m = 0; m < kNPair; ++m) {
        const Endpoint& A = kEndpoints[kPairs[m].first];
        const Endpoint& B = kEndpoints[kPairs[m].second];
        for (int j = 0; j < kFullLags; ++j) {
            const int k = j - (kNs - 1);
            double acc = 0.0;
            for (int n = 0; n < kNs; ++n) {
                const int nb = n + k;
                if (nb < 0 || nb >= kNs) continue;
                acc += static_cast<double>(TraceValue(A.station, A.comp, n)) *
                       static_cast<double>(TraceValue(B.station, B.comp, nb));
            }
            out[static_cast<size_t>(m) * kFullLags + j] =
                static_cast<float>(acc * kDt);
        }
    }
    return out;
}

FixtureSpec MakeSpec(const std::vector<float>& cc_data) {
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.t0 = 0.0;

    ReceiverSpec r1; r1.name = "R0001"; r1.id = 1; r1.position = {0.30, 0.40};
    ReceiverSpec r2; r2.name = "R0002"; r2.id = 2; r2.position = {0.70, 0.60};
    s.receivers = {r1, r2};

    s.cc.present = true;
    for (const auto& e : kEndpoints) {
        s.cc.endpoints.push_back(CCEndpointSpec{e.station, "VEL", e.comp});
    }
    for (const auto& p : kPairs) s.cc.pairs.push_back(p);
    s.cc.cc = cc_data;
    return s;
}

struct Harness {
    mfem::Mesh serial;
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<CCObservedData> cc;
    std::unique_ptr<AdjointSource> adj;
    std::unique_ptr<ReceiverArray> receivers;

    void Build(const std::string& path) {
        serial = mfem::Mesh::MakeCartesian2D(
            8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
        serial.Clear();
        fec = std::make_unique<mfem::H1_FECollection>(2, mesh->Dimension(), mfem::BasisType::GaussLobatto);
        fes = std::make_unique<mfem::ParFiniteElementSpace>(mesh.get(), fec.get());

        cc = std::make_unique<CCObservedData>();
        cc->Load(path, 0, 2, MPI_COMM_WORLD);

        static MPI_Comm comm = MPI_COMM_WORLD;
        adj = std::make_unique<AdjointSource>(fes.get(), MPI_COMM_WORLD,
                                              DomainType::Solid, "cc_pair");
        adj->SetCCObservedData(*cc);
        receivers = adj->CreateForwardReceivers(
            *fes, comm, DomainType::Solid, kNs, kDt);
        cc->FetchOwnedRows(*receivers, MPI_COMM_WORLD);

        // Inject the traces the observed CC was built from. Keyed by group
        // name, because ReceiverArray numbers its receivers itself and those
        // ids are unrelated to the HDF5 @id the endpoints carry.
        for (auto& entry : receivers->GetAllReceivers()) {
            for (auto& rec : entry.second) {
                if (!rec.IsLocal()) continue;
                const std::string station = rec.Name();
                for (int c = 0; c < rec.NumComponents(); ++c) {
                    for (int t = 0; t < kNs; ++t) {
                        rec.Data()(t, c) = TraceValue(station.c_str(), c, t);
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------

// The gate: observed CC generated from these very traces => J == 0.
void TestDegenerateMisfitIsZero() {
    const std::string p = TempPath("degenerate");
    PathGuard guard{p};
    WriteFixture(p, MakeSpec(ExpectedCC()));

    Harness h;
    h.Build(p);
    const real_t J = h.adj->ComputeResidual(*h.receivers);

    // float32 storage of C is the only error source, so the floor is the
    // magnitude of C times float epsilon, not double epsilon.
    real_t cmax = 0.0;
    for (float v : ExpectedCC()) cmax = std::max(cmax, std::abs(real_t(v)));
    const real_t tol = 1e-8 * cmax * cmax * kFullLags * kDt;
    if (!(J <= tol)) {
        std::fprintf(stderr, "[rank %d] FAIL degenerate misfit J=%.6g > %.6g\n",
                     g_rank, static_cast<double>(J), static_cast<double>(tol));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // And every residual really is ~0, not merely cancelling in the sum.
    for (int m = 0; m < h.cc->NumPairs(); ++m) {
        if (!h.cc->Pairs()[m].is_local) continue;
        const auto& dC = h.adj->CCResiduals()[m];
        REQUIRE(static_cast<int>(dC.size()) == kFullLags);
        for (int k = 0; k < kFullLags; ++k) {
            REQUIRE(std::abs(static_cast<double>(dC[k])) <= 1e-4 * cmax + 1e-12);
        }
    }
}

// A perturbed observation must produce exactly the residual it implies, and a
// misfit matching the closed-form sum. This is what proves the zero above is
// not simply "J is always zero".
void TestPerturbedMisfitMatchesClosedForm() {
    const std::string p = TempPath("perturbed");
    PathGuard guard{p};

    std::vector<float> obs = ExpectedCC();
    const std::vector<float> truth = obs;
    std::mt19937 rng(4242u);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    std::vector<double> delta(obs.size());
    for (size_t i = 0; i < obs.size(); ++i) {
        delta[i] = 0.05 * d(rng) * std::abs(static_cast<double>(truth[i]) + 1e-3);
        obs[i] = static_cast<float>(truth[i] - delta[i]);   // dC = syn - obs
    }
    WriteFixture(p, MakeSpec(obs));

    Harness h;
    h.Build(p);
    const real_t J = h.adj->ComputeResidual(*h.receivers);

    // Sum only what this rank owns for the misfit, then reduce, mirroring the
    // implementation's ownership rule so a double count would show up.
    double local = 0.0;
    for (int m = 0; m < h.cc->NumPairs(); ++m) {
        const auto& pr = h.cc->Pairs()[m];
        if (!pr.is_local) continue;
        const auto& dC = h.adj->CCResiduals()[m];
        for (int k = 0; k < kFullLags; ++k) {
            const double want =
                static_cast<double>(truth[static_cast<size_t>(m) * kFullLags + k])
                - static_cast<double>(obs[static_cast<size_t>(m) * kFullLags + k]);
            REQUIRE(std::abs(static_cast<double>(dC[k]) - want) <
                    1e-4 * (std::abs(want) + 1e-3));
        }
        if (!h.adj->CCCounted(m)) continue;
        for (int k = 0; k < kFullLags; ++k) {
            const double dc = static_cast<double>(dC[k]);
            local += 0.5 * static_cast<double>(pr.weight[k]) * dc * dc * kDt;
        }
    }
    double expect = 0.0;
    MPI_Allreduce(&local, &expect, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(expect > 0.0);
    // J is accumulated over every lag of every pair, so the two sums here
    // visit the same terms in a different order. 1e-9 of that is a double's
    // answer to the question; a float's is its own epsilon times the count.
    REQUIRE(std::abs(static_cast<double>(J) - expect)
            < SemTestTol(1e-9) * expect);
}

// weight_CC scales J; all-zeros must drive it to zero even with a residual.
void TestLagWeightApplies() {
    const std::string p = TempPath("weight");
    PathGuard guard{p};
    std::vector<float> obs = ExpectedCC();
    for (auto& v : obs) v *= 0.5f;              // guarantee a residual
    FixtureSpec s = MakeSpec(obs);
    s.cc.weight.assign(static_cast<size_t>(kNPair) * kFullLags, 0.0f);
    WriteFixture(p, s);

    Harness h;
    h.Build(p);
    const real_t J = h.adj->ComputeResidual(*h.receivers);
    REQUIRE(J == real_t{0});

    bool saw_residual = false;
    for (int m = 0; m < h.cc->NumPairs(); ++m) {
        if (!h.cc->Pairs()[m].is_local) continue;
        for (real_t v : h.adj->CCResiduals()[m]) {
            if (std::abs(static_cast<double>(v)) > 1e-9) saw_residual = true;
        }
    }
    int any = saw_residual ? 1 : 0, any_global = 0;
    MPI_Allreduce(&any, &any_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    // Otherwise a zero J would prove nothing about the weight.
    REQUIRE(any_global == 1);
}

// With noise_psd_CC the misfit is the noise model's, pair by pair, and the
// ownership rule still decides who adds it. The model itself is checked
// against a dense reference in cc_noise_model_test; what is checked here is
// the wiring: the right rows, the right residual, no dt_lag, no double count.
void TestWhitenedMisfitIsTheNoiseModels(bool jitter) {
    const std::string p = TempPath(jitter ? "whiten_jitter" : "whiten");
    PathGuard guard{p};
    std::vector<float> obs = ExpectedCC();
    for (size_t i = 0; i < obs.size(); ++i) {
        obs[i] *= static_cast<float>(1.0 + 0.2 * std::sin(0.9 * static_cast<double>(i)));
    }
    FixtureSpec s = MakeSpec(obs);
    const int nf = 60;                       // 0 .. 590 Hz at 10 Hz; Nyquist 500
    s.cc.noise_n_freq = nf;
    s.cc.noise_df = 10.0;
    s.cc.noise_psd.assign(static_cast<size_t>(kNPair) * nf, 0.0);
    for (int m = 0; m < kNPair; ++m) {
        for (int k = 3; k < 45; ++k) {
            s.cc.noise_psd[static_cast<size_t>(m) * nf + k] =
                1e-9 * (1.0 + 0.3 * std::cos(0.2 * k + m));
        }
    }
    CCJitter jit{0.04, 80.0, 40.0, 400.0};
    if (jitter) {
        s.cc.write_jitter_var = true;   s.cc.jitter_var = jit.var;
        s.cc.write_jitter_width = true; s.cc.jitter_width = jit.width;
        s.cc.jitter_band = {jit.band_lo, jit.band_hi};
    }
    WriteFixture(p, s);

    Harness h;
    h.Build(p);
    const double J = h.adj->ComputeResidual(*h.receivers);

    double local = 0.0;
    for (int m = 0; m < h.cc->NumPairs(); ++m) {
        const auto& pr = h.cc->Pairs()[m];
        if (!pr.is_local || !h.adj->CCCounted(m)) continue;
        const std::vector<double> psd(
            s.cc.noise_psd.begin() + static_cast<long>(m) * nf,
            s.cc.noise_psd.begin() + static_cast<long>(m + 1) * nf);
        std::vector<real_t> row(kFullLags);
        for (int k = 0; k < kFullLags; ++k) {
            row[k] = static_cast<real_t>(obs[static_cast<size_t>(m) * kFullLags + k]);
        }
        const std::vector<real_t> ones(kFullLags, real_t{1});
        CCNoiseModel model(kFullLags, static_cast<real_t>(kDt), psd, 10.0, ones,
                           row, jitter ? &jit : nullptr);
        local += model.Misfit(h.adj->CCResiduals()[m].data(), nullptr);
    }
    double expect = 0.0;
    MPI_Allreduce(&local, &expect, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(expect > 1.0);
    REQUIRE(std::abs(J - expect) < SemTestTol(1e-10) * expect);
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    TestDegenerateMisfitIsZero();
    TestPerturbedMisfitMatchesClosedForm();
    TestLagWeightApplies();
    TestWhitenedMisfitIsTheNoiseModels(false);
    TestWhitenedMisfitIsTheNoiseModels(true);

    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        std::printf("cc_misfit_test: OK (%d ranks)\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
