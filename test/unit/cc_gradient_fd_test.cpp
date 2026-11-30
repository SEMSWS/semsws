// SPDX-License-Identifier: GPL-3.0-or-later
// cc_gradient_fd_test — the cc_pair adjoint source really is dJ/du.
//
// This is the gate for the mathematics this milestone introduced. Everything
// downstream of it — back-propagating the adjoint field and accumulating the
// model kernel — is the pre-existing machinery the L2 path already uses,
// unchanged here. What is new is C, dC, J and the paired kernels g_A / g_B, and
// the statement that ties them together is
//
//     dJ / du[n] == dt * g[n]
//
// checked by central differences on the recorded traces. The dt is the measure,
// not a fudge factor: g is a density, since dJ = integral of g du dt, while the
// finite difference is a partial derivative with respect to one discrete
// sample. The L2 path shares the convention -- its w_adj is w*r with no dt,
// while J accumulates 0.5*w*r^2*dt -- so in both cases the adjoint source is
// the density and the injection supplies the measure. A sign error, a
// mirrored lag axis, a dropped weight, a pair counted once instead of twice —
// each of those breaks this identity, and none of them crashes. The same for
// the plain misfit, the noise model's likelihood and the normalised misfit
// (inversion.cc_pair_normalize).
//
// Endpoints use DISP so the pipeline's time operator is the identity, which
// makes g recoverable from the injected STF: the pipeline is taper, operator,
// reverse, negate, so away from the 5% edge taper g[n] == -stf[nt-1-n].
// Probing the untapered interior keeps the comparison exact rather than
// approximate.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <cmath>
#include <limits>

#include <mfem.hpp>
#include <mpi.h>

// What the adjoint and the finite difference are allowed to differ by,
// relative.
//
// 2e-4 in double. In single the step is sized for the arithmetic and the
// misfit difference is kept in double (ComputeResidual returns one); a part
// in a thousand is kept as the floor there, two orders inside what a wrong
// gradient costs.
inline double RelTol() {
    const double e = static_cast<double>(std::numeric_limits<mfem::real_t>::epsilon());
    return (e > 1.0e-10) ? 1.0e-3 : 2.0e-4;
}
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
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

const int kNs = 64;
const double kDt = 5e-4;

std::string TempPath(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_ccfd_%s_%d.h5",
                  base.c_str(), tag.c_str(), static_cast<int>(::getpid()));
    return buf;
}
struct PathGuard { std::string p; ~PathGuard(){ ::unlink(p.c_str()); } };

real_t BaseTrace(const std::string& station, int comp, int t) {
    const int s = (station == "R0001") ? 1 : 2;
    const double x = 0.33 * t + 1.7 * s + 0.8 * comp;
    return static_cast<real_t>(std::sin(x) * std::exp(-0.015 * t)
                               + 0.2 * std::cos(1.9 * x));
}

struct EP { const char* station; int comp; };
// Two stations, both components each: a cross-component pair and an
// autocorrelation are both in play, which is where an accumulation bug hides.
const EP kEp[] = { {"R0001", 0}, {"R0001", 1}, {"R0002", 0}, {"R0002", 1} };
const std::pair<int, int> kPairs[] = { {0, 2}, {1, 3}, {0, 3}, {2, 2} };
const int kNPair = 4;

enum class Noise { None, Whiten, Jitter };

FixtureSpec MakeSpec(int n_lag, int lag_start, Noise noise) {
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.t0 = 0.0;

    ReceiverSpec r1; r1.name = "R0001"; r1.id = 1; r1.position = {0.30, 0.40};
    ReceiverSpec r2; r2.name = "R0002"; r2.id = 2; r2.position = {0.70, 0.55};
    s.receivers = {r1, r2};

    s.cc.present = true;
    for (const auto& e : kEp) {
        s.cc.endpoints.push_back(CCEndpointSpec{e.station, "DISP", e.comp});
    }
    for (const auto& p : kPairs) s.cc.pairs.push_back(p);
    s.cc.n_lag = n_lag;
    s.cc.lag_start = lag_start;
    s.cc.lag_start_set = true;

    // A non-degenerate observation, or dC would be zero and dJ/du with it.
    s.cc.cc.resize(static_cast<size_t>(kNPair) * n_lag);
    for (int m = 0; m < kNPair; ++m) {
        for (int j = 0; j < n_lag; ++j) {
            s.cc.cc[static_cast<size_t>(m) * n_lag + j] =
                static_cast<float>(0.002 * std::sin(0.5 * j + 1.1 * m));
        }
    }
    // A weight that is neither absent nor constant: J carries it, so g must.
    s.cc.weight.resize(static_cast<size_t>(kNPair) * n_lag);
    for (int m = 0; m < kNPair; ++m) {
        for (int j = 0; j < n_lag; ++j) {
            s.cc.weight[static_cast<size_t>(m) * n_lag + j] =
                static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.21 * j)));
        }
    }
    // The noise model replaces w dC dt_lag by the whitened gradient, which
    // couples every lag to every other; the identity below has to hold
    // through that too. 0 .. 987.5 Hz at 12.5 Hz, used from 100 to 800 Hz.
    if (noise != Noise::None) {
        const int nf = 80;
        s.cc.noise_n_freq = nf;
        s.cc.noise_df = 12.5;
        s.cc.noise_psd.assign(static_cast<size_t>(kNPair) * nf, 0.0);
        for (int m = 0; m < kNPair; ++m) {
            for (int k = 8; k <= 64; ++k) {
                s.cc.noise_psd[static_cast<size_t>(m) * nf + k] =
                    5e-8 * (1.0 + 0.4 * std::sin(0.15 * k + 0.7 * m));
            }
        }
    }
    if (noise == Noise::Jitter) {
        s.cc.write_jitter_var = true;   s.cc.jitter_var = 0.05;
        s.cc.write_jitter_width = true; s.cc.jitter_width = 100.0;
        s.cc.jitter_band = {150.0, 650.0};
    }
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
    MPI_Comm comm = MPI_COMM_WORLD;

    void Build(const std::string& path, bool normalize) {
        serial = mfem::Mesh::MakeCartesian2D(
            8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
        serial.Clear();
        fec = std::make_unique<mfem::H1_FECollection>(2, mesh->Dimension(), mfem::BasisType::GaussLobatto);
        fes = std::make_unique<mfem::ParFiniteElementSpace>(mesh.get(), fec.get());

        cc = std::make_unique<CCObservedData>();
        cc->Load(path, 0, 2, MPI_COMM_WORLD);

        adj = std::make_unique<AdjointSource>(fes.get(), MPI_COMM_WORLD,
                                              DomainType::Solid, "cc_pair");
        adj->SetCCPairNormalize(normalize);
        adj->SetCCObservedData(*cc);
        receivers = adj->CreateForwardReceivers(
            *fes, comm, DomainType::Solid, kNs, kDt);
        cc->FetchOwnedRows(*receivers, MPI_COMM_WORLD);
        adj->CheckCCObserved();
        SetTraces(nullptr, 0, 0, 0.0);
    }

    /// Reset every local trace to the base signal, optionally adding `delta` to
    /// one sample of one (station, component).
    void SetTraces(const char* station, int comp, int step, real_t delta) {
        for (auto& entry : receivers->GetAllReceivers()) {
            for (auto& rec : entry.second) {
                if (!rec.IsLocal()) continue;
                for (int c = 0; c < rec.NumComponents(); ++c) {
                    for (int t = 0; t < kNs; ++t) {
                        real_t v = BaseTrace(rec.Name(), c, t);
                        if (station && rec.Name() == station && c == comp
                            && t == step) {
                            v += delta;
                        }
                        rec.Data()(t, c) = v;
                    }
                }
            }
        }
    }

    // double, because ComputeResidual is: the traces are real_t but the sum
    // over them is not, and narrowing it here throws that away right before
    // the one place it matters. The finite difference below is a difference of
    // two of these, and in float the two are close enough that most of what is
    // left is their rounding.
    double Misfit(const char* station, int comp, int step, real_t delta) {
        SetTraces(station, comp, step, delta);
        return adj->ComputeResidual(*receivers);
    }
};

// ---------------------------------------------------------------------------

void CheckGradient(int n_lag, int lag_start, const char* tag,
                   Noise noise = Noise::None, bool normalize = false) {
    const std::string p = TempPath(tag);
    PathGuard guard{p};
    WriteFixture(p, MakeSpec(n_lag, lag_start, noise));

    Harness h;
    h.Build(p, normalize);
    h.adj->ComputeResidual(*h.receivers);
    h.adj->BuildAdjointSources(kNs, kDt, *h.receivers);

    // Recover g from the injected STF. DISP means the time operator is the
    // identity, so away from the taper the pipeline is exactly a reverse and a
    // negate.
    auto* coll = h.adj->GetSourceCollection();
    REQUIRE(coll != nullptr);
    const std::vector<std::string> station_name = {"R0001", "R0002"};
    REQUIRE(coll->NumSources() == 2);

    // Probe well inside the 5% edge taper (taper_len = max(1, nt/20)).
    const int taper = std::max(1, kNs / 20);
    const std::vector<int> probe_steps = {taper + 6, kNs / 2, kNs - taper - 7};

    real_t umax = 0.0;
    for (int t = 0; t < kNs; ++t) {
        for (int c = 0; c < 2; ++c) {
            umax = std::max(umax, std::abs(BaseTrace("R0001", c, t)));
            umax = std::max(umax, std::abs(BaseTrace("R0002", c, t)));
        }
    }
    // A central difference costs cancellation as eps_mach/h and truncation as
    // h^2, so the usable step sits near eps_mach^(1/3): 6e-6 in double, where
    // 1e-4 was a comfortable choice, and 5e-3 in single, where 1e-4 is small
    // enough that the two misfits differ mostly by their own rounding.
    const double h_frac = std::max(
        1.0e-4, std::cbrt(static_cast<double>(
                    std::numeric_limits<mfem::real_t>::epsilon())));
    const real_t eps = static_cast<real_t>(h_frac) * umax;

    int checks = 0;
    // The probe loop is collective and identical on every rank: ComputeResidual
    // reduces J globally, so if each rank perturbed its own station at the same
    // time the difference would measure all of them at once. SetTraces applies
    // the delta only where the name matches, so only the owner perturbs while
    // everyone re-evaluates.
    for (int si = 0; si < coll->NumSources(); ++si) {
        for (int c = 0; c < 2; ++c) {
            for (int n : probe_steps) {
                const double jp = h.Misfit(station_name[si].c_str(), c, n, eps);
                const double jm = h.Misfit(station_name[si].c_str(), c, n, -eps);
                h.SetTraces(nullptr, 0, 0, 0.0);
                // dJ/du[n] = dt * g[n]; divide it out to compare densities.
                const double g_fd = (jp - jm)
                                  / (2.0 * static_cast<double>(eps)
                                     * static_cast<double>(kDt));

                if (!coll->GetSource(si)->IsLocal()) continue;
                const auto& stf = coll->GetSource(si)->GetSTF().Data();
                // One sample past the record: stf(0) is index kNs.
                REQUIRE(stf.Height() == kNs + 1);
                REQUIRE(stf.Width() == 2);
                // The STF is the time-reversed kernel. BuildCCAdjointSources
                // negates g on the way into the pipeline (the pipeline takes
                // the residual in the L2 convention, obs - syn, and negates at
                // the end), so the two negations cancel and the STF carries +g
                // reversed. Reading it as -stf here would pin the opposite
                // sign, which is exactly the defect the S6b kernel check found.
                const real_t g_adj = stf(kNs - n, c);

                const double scale =
                    std::max(std::abs(static_cast<double>(g_adj)),
                             std::abs(g_fd));
                const double err =
                    std::abs(static_cast<double>(g_adj) - g_fd);
                // What the central difference itself can resolve: J carries a
                // rounding error of about eps_mach |J| (it is built from
                // real_t traces), and the difference divides that by
                // 2 eps dt. Negligible in double; in single it is what the
                // whitened misfits run into, because their J is O(10) while
                // a probe moves it by 1e-3 of that. Measured on every variant
                // in single: err / fd_noise <= 0.54, with the adjoint equal to
                // the double build's to 1e-7.
                const double fd_noise =
                    2.0 * static_cast<double>(std::numeric_limits<mfem::real_t>::epsilon())
                    * std::max(std::abs(jp), std::abs(jm))
                    / (2.0 * static_cast<double>(eps) * kDt);
                if (err > RelTol() * scale + fd_noise + 1e-14) {
                    std::fprintf(stderr,
                        "[rank %d] FAIL %s station %s comp %d step %d: "
                        "adjoint %.9g vs FD %.9g (rel %.3g)\n",
                        g_rank, tag, station_name[si].c_str(), c, n,
                        static_cast<double>(g_adj), static_cast<double>(g_fd),
                        static_cast<double>(err / (scale + 1e-30)));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                // A match of two zeros proves nothing.
                REQUIRE(scale > 1e-12);
                ++checks;
            }
        }
    }

    int total = 0;
    MPI_Allreduce(&checks, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total == 2 * 2 * static_cast<int>(probe_steps.size()));
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    CheckGradient(2 * kNs - 1, -(kNs - 1), "full");
    // A stored lag sub-window exercises the support clamping in the kernels.
    CheckGradient(31, -15, "window");
    // An asymmetric window, where the causal and acausal branches contribute
    // unequally and a mirrored lag axis would not cancel out.
    CheckGradient(21, -4, "asymmetric");
    // The Gaussian likelihood: whitened, and whitened with the jitter term.
    CheckGradient(2 * kNs - 1, -(kNs - 1), "whiten", Noise::Whiten);
    CheckGradient(31, -15, "whiten_window", Noise::Whiten);
    CheckGradient(2 * kNs - 1, -(kNs - 1), "jitter", Noise::Jitter);
    CheckGradient(21, -4, "jitter_asymmetric", Noise::Jitter);
    // inversion.cc_pair_normalize: each pair's correlations divided by their
    // own norms, so every lag is coupled to every other through |C_syn|.
    CheckGradient(2 * kNs - 1, -(kNs - 1), "normalized", Noise::None, true);
    CheckGradient(31, -15, "normalized_window", Noise::None, true);
    CheckGradient(21, -4, "normalized_asymmetric", Noise::None, true);

    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        std::printf("cc_gradient_fd_test: OK (%d ranks)\n",
                    mfem::Mpi::WorldSize());
    }
    return 0;
}
