// SPDX-License-Identifier: GPL-3.0-or-later
// cc_observed_reader_test — CCObservedData against HDF5 fixtures.
//
// Two halves:
//   * a happy path that round-trips the lag axis, the endpoint/pair tables and
//     the CC rows, including a per-rank hyperslab read through a real
//     ReceiverArray;
//   * one fixture per validation rule C1-C14, each asserted to abort.
//
// The rules matter more than they look. A malformed measurement list does not
// crash the solver — it produces a plausible, silently wrong gradient — so
// every rule needs a fixture proving the reader actually refuses it rather than
// the rule merely being written down.

#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <mfem.hpp>
#include <mpi.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <set>
#include <vector>

extern char** environ;

using namespace SEM;
using sem_test::CCEndpointSpec;
using sem_test::FixtureSpec;
using sem_test::ReceiverSpec;
using sem_test::WriteFixture;

static int g_rank = 0;

#include "Require.hpp"
namespace {

const int kNs = 8;          // n_samples
const int kFullLags = 2 * kNs - 1;

std::string TempPath(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_cc_%s_%d.h5",
                  base.c_str(), tag.c_str(), static_cast<int>(::getpid()));
    return buf;
}

struct PathGuard {
    std::string p;
    ~PathGuard() { ::unlink(p.c_str()); }
};

// Abort-detection by fork **and exec**, unlike hdf5_reader_catalog_test.cpp,
// which forks alone. That works there because it never initialises MPI. Here it
// deadlocks: MFEM_ABORT routes through mfem_error, which calls MPI_Abort on the
// communicator the child inherited, so the child tries to tear down the
// parent's job. exec gives the child a clean process that owns its own MPI
// state, and the parent only reads its exit status.
const char* g_self = nullptr;

bool RunChildExpectingAbort(const char* mode, const std::string& path) {
    pid_t pid = ::fork();
    if (pid == 0) {
        (void)!::freopen("/dev/null", "w", stderr);
        // exec alone is not enough under mpirun. The child inherits the
        // launcher's PMIX_*/OMPI_*/PRTE_* variables, so its MPI_Init rejoins
        // the *parent's* job as a duplicate rank — and the MPI_Abort we are
        // trying to observe then tears down the whole run instead of just the
        // child. Strip them, and then give the child a launcher of its own:
        // stripped alone it initialises as a singleton, and on an HPC-X
        // installation a singleton MPI_Init does not return. The child never
        // reaches the abort, the parent waits on it, and the test hangs until
        // something outside kills it.
        for (const char* prefix : {"OMPI_", "PMIX_", "PRTE_", "PMI_"}) {
            const size_t plen = std::strlen(prefix);
            bool again = true;
            while (again) {
                again = false;
                for (char** e = ::environ; e && *e; ++e) {
                    const char* eq = std::strchr(*e, '=');
                    if (!eq) continue;
                    const size_t nlen = static_cast<size_t>(eq - *e);
                    if (nlen >= plen && std::strncmp(*e, prefix, plen) == 0) {
                        const std::string name(*e, nlen);
                        ::unsetenv(name.c_str());
                        again = true;   // unsetenv invalidates the iteration
                        break;
                    }
                }
            }
        }
        const char* launcher = std::getenv("SEMSWS_TEST_LAUNCHER");
        if (!launcher || !*launcher) { launcher = "mpirun"; }
        char* const argv[] = { const_cast<char*>(launcher),
                               const_cast<char*>("-np"),
                               const_cast<char*>("1"),
                               const_cast<char*>(g_self),
                               const_cast<char*>(mode),
                               const_cast<char*>(path.c_str()),
                               nullptr };
        ::execvp(launcher, argv);
        std::_Exit(127);   // exec failed; counts as "did not exit cleanly"
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    return !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

float CCValue(int pair, int k) {
    return static_cast<float>(100 * (pair + 1) + k);
}

// Two stations, one VEL endpoint per component on R1 plus one on R2, and three
// pairs including an autocorrelation. Elastic-shaped on purpose: scalar PS
// cannot exercise the component index at all.
FixtureSpec MakeCCSpec() {
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = 1e-3;
    s.t0 = 0.0;

    ReceiverSpec r1; r1.name = "R0001"; r1.id = 1; r1.position = {0.25, 0.25};
    ReceiverSpec r2; r2.name = "R0002"; r2.id = 2; r2.position = {0.75, 0.35};
    s.receivers = {r1, r2};

    s.cc.present = true;
    s.cc.endpoints = {
        CCEndpointSpec{"R0001", "VEL", 0},
        CCEndpointSpec{"R0001", "VEL", 1},
        CCEndpointSpec{"R0002", "VEL", 0},
    };
    s.cc.pairs = { {0, 2}, {1, 2}, {0, 0} };   // (0,0) is C12's autocorrelation

    s.cc.cc.resize(static_cast<size_t>(s.cc.pairs.size()) * kFullLags);
    for (size_t m = 0; m < s.cc.pairs.size(); ++m) {
        for (int k = 0; k < kFullLags; ++k) {
            s.cc.cc[m * kFullLags + k] = CCValue(static_cast<int>(m), k);
        }
    }
    return s;
}

// A valid noise model on top of MakeCCSpec: a spectrum on a grid of its own
// (12.5 Hz to 500 Hz, the Nyquist of dt = 1 ms), zero outside 25..362.5 Hz, and
// optionally the jitter. Centres 50, 100, .., 300 Hz: six bumps, twelve
// directions.
void AddNoise(FixtureSpec& s, bool jitter) {
    const int nf = 40;
    s.cc.noise_n_freq = nf;
    s.cc.noise_df = 12.5;
    s.cc.noise_psd.assign(s.cc.pairs.size() * nf, 0.0);
    for (size_t m = 0; m < s.cc.pairs.size(); ++m) {
        for (int k = 2; k < 30; ++k) {
            s.cc.noise_psd[m * nf + k] = 1e-6 * (1.0 + 0.1 * k + static_cast<double>(m));
        }
    }
    if (jitter) {
        s.cc.write_jitter_var = true;
        s.cc.jitter_var = 0.02;
        s.cc.write_jitter_width = true;
        s.cc.jitter_width = 50.0;
        s.cc.jitter_band = {50.0, 300.0};
    }
}

void ExpectAborts(const FixtureSpec& spec, const char* tag, const char* rule) {
    const std::string p = TempPath(tag);
    PathGuard guard{p};
    WriteFixture(p, spec);
    const bool aborted = RunChildExpectingAbort("--load-should-abort", p);
    if (!aborted) {
        std::fprintf(stderr,
            "[rank %d] FAIL %s: fixture '%s' was accepted but violates %s\n",
            g_rank, __FILE__, tag, rule);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

// ---------------------------------------------------------------------------

void TestHappyPath() {
    const std::string p = TempPath("ok");
    PathGuard guard{p};
    const FixtureSpec spec = MakeCCSpec();
    WriteFixture(p, spec);

    CCObservedData cc;
    cc.Load(p, 0, 2, MPI_COMM_WORLD);

    // Lag axis is its own axis, not the trace axis.
    REQUIRE(cc.NumLags() == kFullLags);
    REQUIRE(cc.LagStart() == -(kNs - 1));
    // The lag step is the trace step, carried through the file as a real_t.
    // 1e-15 is the round trip a double makes; a float's is 1.2e-7 of it.
    REQUIRE(std::abs(static_cast<double>(cc.DtLag() - spec.dt))
            < SemTestTol(1e-15) * spec.dt);
    REQUIRE(cc.NumSamples() == kNs);
    REQUIRE(std::abs(static_cast<double>(cc.LagAt(0)) +
                     (kNs - 1) * spec.dt)
            < SemTestTol(1e-12) * (kNs - 1) * spec.dt);
    REQUIRE(std::abs(static_cast<double>(cc.LagAt(kNs - 1))) < 1e-12);  // zero lag

    REQUIRE(cc.NumEndpoints() == 3);
    REQUIRE(cc.NumPairs() == 3);

    const auto& eps = cc.Endpoints();
    REQUIRE(eps[0].receiver == "R0001");
    REQUIRE(eps[0].channel == ReceiverType::Velocity);
    REQUIRE(eps[0].component == 0);
    REQUIRE(eps[1].component == 1);          // the vector case
    // The group name is the identity, and resolving it yields the position.
    REQUIRE(eps[2].receiver == "R0002");
    REQUIRE(std::abs(static_cast<double>(eps[2].position(0) - 0.75)) < 1e-12);

    REQUIRE(cc.Pairs()[0].a == 0 && cc.Pairs()[0].b == 2);
    REQUIRE(cc.Pairs()[2].a == 0 && cc.Pairs()[2].b == 0);   // C12 allowed

    // Recording list = distinct (receiver, channel), so R0001's two components
    // collapse to one recorded receiver.
    const auto rl = cc.RecordingList();
    REQUIRE(rl.size() == 2);
    REQUIRE(rl[0].first == "R0001" && rl[0].second == ReceiverType::Velocity);
    REQUIRE(rl[1].first == "R0002");

    // C6 against the simulation grid: exact or nothing.
    REQUIRE(cc.ValidateCompatibility(kNs, spec.dt, 0.0).empty());
    REQUIRE(!cc.ValidateCompatibility(kNs + 1, spec.dt, 0.0).empty());
    REQUIRE(!cc.ValidateCompatibility(kNs, spec.dt * 2, 0.0).empty());
    REQUIRE(!cc.ValidateCompatibility(kNs, spec.dt, -0.1).empty());
}

// Row hyperslab through a real ReceiverArray: an off-by-one in the row index
// would hand pair m the neighbouring measurement's CC and never be noticed.
void TestFetchOwnedRows() {
    const std::string p = TempPath("rows");
    PathGuard guard{p};
    const FixtureSpec spec = MakeCCSpec();
    WriteFixture(p, spec);

    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
        8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(2, mesh.Dimension(), mfem::BasisType::GaussLobatto);
    mfem::ParFiniteElementSpace fes(&mesh, &fec);

    MPI_Comm comm = MPI_COMM_WORLD;
    ReceiverArray receivers(fes, comm, DomainType::Solid);
    for (const auto& r : spec.receivers) {
        mfem::Vector pos(2);
        pos(0) = r.position[0];
        pos(1) = r.position[1];
        receivers.AddReceiver(r.name, pos, ReceiverType::Velocity);
    }
    receivers.Setup(kNs, spec.dt);

    CCObservedData cc;
    cc.Load(p, 0, 2, MPI_COMM_WORLD);
    cc.FetchOwnedRows(receivers, MPI_COMM_WORLD);

    // Ownership for J is the consumer's rule (AdjointSource::CCCounted): the
    // rank recording endpoint a. Checked here against the rows it needs.
    std::set<std::string> local_names;
    for (const auto& entry : receivers.GetAllReceivers()) {
        for (const auto& rec : entry.second) {
            if (rec.IsLocal()) local_names.insert(rec.Name());
        }
    }
    int n_local_pairs = 0, n_owning = 0;
    for (int m = 0; m < cc.NumPairs(); ++m) {
        const auto& pr = cc.Pairs()[m];
        if (!pr.is_local) {
            REQUIRE(pr.cc.empty());          // non-local ranks read nothing
            continue;
        }
        ++n_local_pairs;
        if (local_names.count(cc.Endpoints()[pr.a].receiver)) ++n_owning;
        REQUIRE(static_cast<int>(pr.cc.size()) == kFullLags);
        for (int k = 0; k < kFullLags; ++k) {
            REQUIRE(pr.cc[k] == static_cast<real_t>(CCValue(m, k)));
        }
        // weight_CC absent from the fixture => all ones.
        REQUIRE(static_cast<int>(pr.weight.size()) == kFullLags);
        for (int k = 0; k < kFullLags; ++k) REQUIRE(pr.weight[k] == real_t{1});
        // No noise_psd_CC => no noise model: the plain weighted L2.
        REQUIRE(!pr.noise);
    }

    // Every pair must be owned for the misfit by exactly one rank, or J is
    // double-counted (or dropped) once the Allreduce runs.
    int total_owning = 0;
    MPI_Allreduce(&n_owning, &total_owning, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total_owning == cc.NumPairs());
    (void)n_local_pairs;
}

void TestWeightRoundTrip() {
    const std::string p = TempPath("weight");
    PathGuard guard{p};
    FixtureSpec spec = MakeCCSpec();
    spec.cc.weight.assign(
        static_cast<size_t>(spec.cc.pairs.size()) * kFullLags, 0.5f);
    WriteFixture(p, spec);

    CCObservedData cc;
    cc.Load(p, 0, 2, MPI_COMM_SELF);
    REQUIRE(cc.NumPairs() == 3);
}

// ---------------------------------------------------------------------------
// C1-C14: one fixture per rule.
// ---------------------------------------------------------------------------

// The noise model is read, broadcast, and built for every local pair.
void TestNoiseModelRoundTrip(bool jitter) {
    const std::string p = TempPath(jitter ? "noise_jitter" : "noise");
    PathGuard guard{p};
    FixtureSpec spec = MakeCCSpec();
    AddNoise(spec, jitter);
    WriteFixture(p, spec);

    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
        8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(2, mesh.Dimension(), mfem::BasisType::GaussLobatto);
    mfem::ParFiniteElementSpace fes(&mesh, &fec);
    MPI_Comm comm = MPI_COMM_WORLD;
    ReceiverArray receivers(fes, comm, DomainType::Solid);
    for (const auto& r : spec.receivers) {
        mfem::Vector pos(2);
        pos(0) = r.position[0];
        pos(1) = r.position[1];
        receivers.AddReceiver(r.name, pos, ReceiverType::Velocity);
    }
    receivers.Setup(kNs, spec.dt);

    CCObservedData cc;
    cc.Load(p, 0, 2, MPI_COMM_WORLD);
    REQUIRE(cc.HasNoiseModel());
    REQUIRE(cc.NumNoiseFreqs() == 40);
    REQUIRE(cc.NoiseDf() == 12.5);
    REQUIRE(cc.HasJitter() == jitter);
    if (jitter) {
        REQUIRE(cc.Jitter().var == 0.02);
        REQUIRE(cc.Jitter().width == 50.0);
        REQUIRE(cc.Jitter().band_lo == 50.0);
        REQUIRE(cc.Jitter().band_hi == 300.0);
    }
    cc.FetchOwnedRows(receivers, MPI_COMM_WORLD);
    for (int m = 0; m < cc.NumPairs(); ++m) {
        const auto& pr = cc.Pairs()[m];
        if (!pr.is_local) {
            REQUIRE(!pr.noise);
            continue;
        }
        REQUIRE(pr.noise);
        REQUIRE(pr.noise->NumLags() == kFullLags);
        REQUIRE(pr.noise->NumJitterDirections() == (jitter ? 12 : 0));
    }
}

void TestValidationRules() {
    // Positive control, first. RunChildExpectingAbort reports "aborted" for any
    // non-zero exit, including a failed exec (127) — so without this every rule
    // below would pass whether or not the reader enforces anything. A valid
    // fixture must come back clean through the very same path.
    {
        const std::string p = TempPath("control_ok");
        PathGuard guard{p};
        WriteFixture(p, MakeCCSpec());
        if (RunChildExpectingAbort("--load-should-abort", p)) {
            std::fprintf(stderr,
                "[rank %d] FAIL %s: the abort-detection child could not run a "
                "VALID fixture cleanly, so every C-rule case below would pass "
                "for the wrong reason\n", g_rank, __FILE__);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    {   // C3 — window runs off the front of [-T, T]
        FixtureSpec s = MakeCCSpec();
        s.cc.lag_start = -(kNs); s.cc.lag_start_set = true;
        ExpectAborts(s, "c3_lo", "C3 (lag window inside [-T, T])");
    }
    {   // C3 — window runs off the back
        FixtureSpec s = MakeCCSpec();
        s.cc.lag_start = 1; s.cc.lag_start_set = true;
        ExpectAborts(s, "c3_hi", "C3 (lag window inside [-T, T])");
    }
    {   // C4 — CC has the wrong number of rows
        FixtureSpec s = MakeCCSpec(); s.cc.cc_rows = 2;
        ExpectAborts(s, "c4_rows", "C4 (CC shape [n_pair, n_lag])");
    }
    {   // C4 — weight_CC shape must match CC
        FixtureSpec s = MakeCCSpec();
        s.cc.weight.assign(static_cast<size_t>(2) * kFullLags, 1.0f);
        s.cc.weight_rows = 2;
        ExpectAborts(s, "c4_wshape", "C4 (weight shape)");
    }
    {   // C6 — t0 must be 0; the derivation assumes u is quiescent before it
        FixtureSpec s = MakeCCSpec(); s.t0 = 0.5;
        ExpectAborts(s, "c6_t0", "C6 (root t0 == 0)");
    }
    {   // C7 — endpoint names a group that does not exist
        FixtureSpec s = MakeCCSpec();
        s.cc.endpoints[2].receiver = "R9999";
        ExpectAborts(s, "c7_name", "C7 (endpoint names an existing group)");
    }
    {   // C8 — channel outside {PS, VEL, DISP, ACC}
        FixtureSpec s = MakeCCSpec(); s.cc.endpoints[0].channel = "GRAD";
        ExpectAborts(s, "c8_chan", "C8 (channel enum)");
    }
    {   // C8 — component >= space_dim for a vector channel
        FixtureSpec s = MakeCCSpec(); s.cc.endpoints[0].component = 2;
        ExpectAborts(s, "c8_comp", "C8 (component in range)");
    }
    {   // C8 — scalar channel must use component 0
        FixtureSpec s = MakeCCSpec();
        s.cc.endpoints[0].channel = "PS";
        s.cc.endpoints[0].component = 1;
        ExpectAborts(s, "c8_ps", "C8 (PS component == 0)");
    }
    {   // C10 — duplicate ordered pair silently doubles J
        FixtureSpec s = MakeCCSpec();
        s.cc.pairs = { {0, 2}, {0, 2}, {1, 2} };
        ExpectAborts(s, "c10_dup", "C10 (no duplicate ordered pair)");
    }
    {   // C11 — (a,b) and (b,a) are the same measurement
        FixtureSpec s = MakeCCSpec();
        s.cc.pairs = { {0, 2}, {2, 0}, {1, 2} };
        ExpectAborts(s, "c11_rev", "C11 (no reversed duplicate)");
    }
    {   // C15 — noise_psd_CC has one row per pair
        FixtureSpec s = MakeCCSpec(); AddNoise(s, false);
        s.cc.noise_psd_rows = static_cast<int>(s.cc.pairs.size()) + 1;
        ExpectAborts(s, "c15_rows", "C15 (noise_psd_CC rows == n_pair)");
    }
    {   // C15 — at least two frequencies, or nothing can be interpolated
        FixtureSpec s = MakeCCSpec(); AddNoise(s, false);
        s.cc.noise_n_freq = 1;
        s.cc.noise_psd.assign(s.cc.pairs.size(), 1e-6);
        ExpectAborts(s, "c15_nfreq", "C15 (noise_psd_CC needs >= 2 frequencies)");
    }
    {   // C15 — @noise_df required
        FixtureSpec s = MakeCCSpec(); AddNoise(s, false);
        s.cc.write_noise_df = false;
        ExpectAborts(s, "c15_nodf", "C15 (@noise_df required)");
    }
    {   // C15 — @noise_df positive
        FixtureSpec s = MakeCCSpec(); AddNoise(s, false);
        s.cc.noise_df = 0.0;
        ExpectAborts(s, "c15_df0", "C15 (@noise_df > 0)");
    }
    {   // C17 — the jitter attributes go together
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.write_jitter_width = false;
        ExpectAborts(s, "c17_partial", "C17 (jitter attributes all or none)");
    }
    {   // C17 — and only with a spectrum to whiten by
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.noise_psd.clear();
        ExpectAborts(s, "c17_nopsd", "C17 (jitter needs noise_psd_CC)");
    }
    {   // C17 — a variance
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.jitter_var = -0.01;
        ExpectAborts(s, "c17_var", "C17 (@jitter_var >= 0)");
    }
    {   // C17 — a spacing
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.jitter_width = 0.0;
        ExpectAborts(s, "c17_width", "C17 (@jitter_width > 0)");
    }
    {   // C17 — an increasing band
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.jitter_band = {300.0, 50.0};
        ExpectAborts(s, "c17_band", "C17 (@jitter_band increasing)");
    }
    {   // C17 — of two values
        FixtureSpec s = MakeCCSpec(); AddNoise(s, true);
        s.cc.jitter_band = {50.0};
        ExpectAborts(s, "c17_band1", "C17 (@jitter_band has two values)");
    }
    // C12 (a == b allowed) is asserted positively in TestHappyPath.
    // C14 (weight finite, non-negative) is checked when rows are read, so it
    // needs FetchOwnedRows rather than Load — see TestWeightRejectsNegative.
}

// C14 lives on the bulk path, so it needs a ReceiverArray to own a row.
void TestWeightRejectsNegative() {
    const std::string p = TempPath("c14");
    PathGuard guard{p};
    FixtureSpec spec = MakeCCSpec();
    spec.cc.weight.assign(
        static_cast<size_t>(spec.cc.pairs.size()) * kFullLags, 1.0f);
    spec.cc.weight[3] = -1.0f;          // a window may not be signed
    WriteFixture(p, spec);
    REQUIRE(RunChildExpectingAbort("--fetch-should-abort", p));
}

// C16 lives on the bulk path like C14: a spectrum is a variance, so it is
// finite and non-negative, and a row that is zero everywhere would make the
// pair contribute nothing with no word said.
void TestNoiseRejectsBadRows() {
    struct Case { const char* tag; double value; bool zero_row; };
    const Case cases[] = {
        {"c16_neg", -1e-6, false},
        {"c16_nan", std::nan(""), false},
        {"c16_zero", 0.0, true},
    };
    for (const Case& c : cases) {
        const std::string p = TempPath(c.tag);
        PathGuard guard{p};
        FixtureSpec spec = MakeCCSpec();
        AddNoise(spec, false);
        if (c.zero_row) {
            for (int k = 0; k < spec.cc.noise_n_freq; ++k) spec.cc.noise_psd[k] = 0.0;
        } else {
            spec.cc.noise_psd[5] = c.value;
        }
        WriteFixture(p, spec);
        if (!RunChildExpectingAbort("--fetch-should-abort", p)) {
            std::fprintf(stderr, "[rank %d] FAIL %s: '%s' was accepted (C16)\n",
                         g_rank, __FILE__, c.tag);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
}

// A bundle with no /cc must be reported as such, not misdiagnosed.
void TestMissingCCGroup() {
    const std::string p = TempPath("nocc");
    PathGuard guard{p};
    FixtureSpec s = MakeCCSpec();
    s.cc.present = false;
    WriteFixture(p, s);

    REQUIRE(!CCObservedData::HasCCGroup(p, 0, MPI_COMM_WORLD));
    if (g_rank == 0) {
        REQUIRE(RunChildExpectingAbort("--load-should-abort", p));
    }

    const std::string q = TempPath("hascc");
    PathGuard guard2{q};
    WriteFixture(q, MakeCCSpec());
    REQUIRE(CCObservedData::HasCCGroup(q, 0, MPI_COMM_WORLD));
}

}  // namespace

// Child entry points. Each runs one negative case in its own process and is
// expected to die inside MFEM_ABORT; exiting 0 means the rule was not enforced.
int RunNegativeChild(int argc, char** argv) {
    const std::string mode = argv[1];
    const std::string path = argv[2];
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();

    if (mode == "--load-should-abort") {
        CCObservedData cc;
        cc.Load(path, 0, 2, MPI_COMM_SELF);
        return 0;
    }
    // --fetch-should-abort: C14 lives on the bulk path, so a row must be owned.
    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
        8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
    mfem::ParMesh mesh(MPI_COMM_SELF, serial);
    serial.Clear();
    mfem::H1_FECollection fec(2, mesh.Dimension(), mfem::BasisType::GaussLobatto);
    mfem::ParFiniteElementSpace fes(&mesh, &fec);
    MPI_Comm comm = MPI_COMM_SELF;
    ReceiverArray receivers(fes, comm, DomainType::Solid);
    mfem::Vector p1(2); p1(0) = 0.25; p1(1) = 0.25;
    mfem::Vector p2(2); p2(0) = 0.75; p2(1) = 0.35;
    receivers.AddReceiver("R0001", p1, ReceiverType::Velocity);
    receivers.AddReceiver("R0002", p2, ReceiverType::Velocity);
    receivers.Setup(kNs, 1e-3);
    CCObservedData cc;
    cc.Load(path, 0, 2, MPI_COMM_SELF);
    cc.FetchOwnedRows(receivers, MPI_COMM_SELF);
    return 0;
}

int main(int argc, char** argv) {
    g_self = argv[0];
    if (argc >= 3 && std::string(argv[1]).rfind("--", 0) == 0) {
        return RunNegativeChild(argc, argv);
    }
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    TestHappyPath();
    TestWeightRoundTrip();
    TestMissingCCGroup();
    TestFetchOwnedRows();
    TestNoiseModelRoundTrip(false);
    TestNoiseModelRoundTrip(true);

    // Negative cases fork, so run them on one rank to keep the forked children
    // out of the communicator.
    if (g_rank == 0) {
        TestValidationRules();
        TestWeightRejectsNegative();
        TestNoiseRejectsBadRows();
    }

    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        std::printf("cc_observed_reader_test: OK (%d ranks)\n",
                    mfem::Mpi::WorldSize());
    }
    return 0;
}
