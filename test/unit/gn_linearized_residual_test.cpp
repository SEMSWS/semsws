// SPDX-License-Identifier: GPL-3.0-or-later
// gn_linearized_residual_test — the data side of a Gauss-Newton product.
//
// AdjointSource::ComputeLinearizedResidual(u, du) stores the residual whose
// adjoint source is J_d^T H_d du, with du the Born traces and H_d the misfit's
// Gauss-Newton Hessian in data space. Three statements pin it, for l2_waveform
// and for cc_pair (plain, whitened, with the jitter term and normalised):
//
//   * linearisation (cc_pair): the stored dC is the derivative of the
//     correlations along du, C(u + h du) - C(u - h du) over 2h. C is bilinear,
//     so the central difference is exact up to rounding;
//   * symmetry: with g(du) the adjoint density recovered from the injected
//     STF, <du1, g(du2)> = <du2, g(du1)>, which J^T H_d J is and a product
//     that correlated Born against Born, or used the wrong partner trace,
//     would not be;
//   * scale: <du, g(du)> dt = 2 x the returned value, so the kernel of v
//     contracted with v is twice the reported 1/2 v^T H v.
//
// Endpoints and channels use DISP, so the adjoint pipeline's time operator is
// the identity and g is the reversed STF. The end taper is off: it acts on
// the cc_pair adjoint source alone and would make the product unsymmetric.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/CCObservedData.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <mfem.hpp>
#include <mpi.h>

#include "Require.hpp"

using namespace SEM;
using sem_test::CCEndpointSpec;
using sem_test::FixtureSpec;
using sem_test::ReceiverSpec;
using sem_test::WriteFixture;

namespace {

const int kNs = 64;
const double kDt = 5e-4;

inline double Tol() {
    const double e = static_cast<double>(std::numeric_limits<mfem::real_t>::epsilon());
    return (e > 1.0e-10) ? 1.0e-4 : 1.0e-10;
}

std::string TempPath(const std::string& tag) {
    const char* tmp = std::getenv("TMPDIR");
    const std::string base = tmp ? tmp : "/tmp";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/semsws_gnlin_%s_%d.h5",
                  base.c_str(), tag.c_str(), static_cast<int>(::getpid()));
    return buf;
}
struct PathGuard { std::string p; ~PathGuard() { ::unlink(p.c_str()); } };

int StationIndex(const std::string& name) { return name == "R0001" ? 1 : 2; }

// R0002's amplitude, relative to R0001's: < 1 puts it under an energy floor.
double g_r2_scale = 1.0;

real_t Base(const std::string& st, int c, int t) {
    const double x = 0.33 * t + 1.7 * StationIndex(st) + 0.8 * c;
    const double amp = StationIndex(st) == 2 ? g_r2_scale : 1.0;
    return static_cast<real_t>(amp * (std::sin(x) * std::exp(-0.015 * t)
                                      + 0.2 * std::cos(1.9 * x)));
}

/// Two independent perturbations, k = 0 or 1.
real_t Pert(int k, const std::string& st, int c, int t) {
    const double x = (0.21 + 0.17 * k) * t + 0.9 * StationIndex(st) + 1.3 * c + 0.6 * k;
    return static_cast<real_t>(std::cos(x) * std::exp(-0.01 * (t - 20) * (t - 20) / (8.0 + k)));
}

/// u + alpha * du_k (k < 0: u alone).
void SetTraces(ReceiverArray& r, int k, real_t alpha) {
    for (auto& entry : r.GetAllReceivers()) {
        for (auto& rec : entry.second) {
            if (!rec.IsLocal()) continue;
            for (int c = 0; c < rec.NumComponents(); ++c) {
                for (int t = 0; t < kNs; ++t) {
                    real_t v = Base(rec.Name(), c, t);
                    if (k >= 0) v += alpha * Pert(k, rec.Name(), c, t);
                    rec.Data()(t, c) = v;
                }
            }
        }
    }
}

/// du_k alone.
void SetBorn(ReceiverArray& r, int k) {
    for (auto& entry : r.GetAllReceivers()) {
        for (auto& rec : entry.second) {
            if (!rec.IsLocal()) continue;
            for (int c = 0; c < rec.NumComponents(); ++c) {
                for (int t = 0; t < kNs; ++t) rec.Data()(t, c) = Pert(k, rec.Name(), c, t);
            }
        }
    }
}

/// sum over owned adjoint sources of <du_k, g> dt, g the reversed STF, reduced.
/// Sources are registered per station in first-seen order, named in `names`.
double Pairing(AdjointSource& adj, const std::vector<std::string>& names, int k) {
    auto* coll = adj.GetSourceCollection();
    REQUIRE(coll != nullptr);
    REQUIRE(coll->NumSources() == static_cast<int>(names.size()));
    double local = 0.0;
    for (int si = 0; si < coll->NumSources(); ++si) {
        if (!coll->GetSource(si)->IsLocal()) continue;
        const auto& stf = coll->GetSource(si)->GetSTF().Data();
        // One sample past the record: stf(0) is index kNs.
        REQUIRE(stf.Height() == kNs + 1);
        for (int c = 0; c < stf.Width(); ++c) {
            for (int n = 0; n < kNs; ++n) {
                local += static_cast<double>(Pert(k, names[si], c, n))
                       * static_cast<double>(stf(kNs - n, c)) * kDt;
            }
        }
    }
    double total = 0.0;
    MPI_Allreduce(&local, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return total;
}

void RequireClose(double a, double b, const char* what, const char* tag,
                  double ref = 0.0) {
    const double scale = std::max({std::abs(a), std::abs(b), ref});
    if (!(scale > 1e-14) || std::abs(a - b) > Tol() * scale) {
        if (mfem::Mpi::WorldRank() == 0) {
            std::fprintf(stderr, "FAIL %s %s: %.12g vs %.12g\n", tag, what, a, b);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

struct Mesh2D {
    mfem::Mesh serial;
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    Mesh2D() {
        serial = mfem::Mesh::MakeCartesian2D(8, 8, mfem::Element::QUADRILATERAL,
                                             false, 1.0, 1.0);
        mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
        serial.Clear();
        fec = std::make_unique<mfem::H1_FECollection>(2, 2, mfem::BasisType::GaussLobatto);
        fes = std::make_unique<mfem::ParFiniteElementSpace>(mesh.get(), fec.get());
    }
};

ReceiverSpec Station(const char* name, int id, std::vector<double> pos) {
    ReceiverSpec r;
    r.name = name;
    r.id = id;
    r.position = std::move(pos);
    return r;
}

// ---------------------------------------------------------------------------
// cc_pair
// ---------------------------------------------------------------------------

enum class Noise { None, Whiten, Jitter };

struct EP { const char* station; int comp; };
const EP kEp[] = { {"R0001", 0}, {"R0001", 1}, {"R0002", 0}, {"R0002", 1} };
const std::pair<int, int> kPairs[] = { {0, 2}, {1, 3}, {0, 3}, {2, 2} };
const int kNPair = 4;

FixtureSpec CCSpec(int n_lag, int lag_start, Noise noise) {
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.receivers = {Station("R0001", 1, {0.30, 0.40}), Station("R0002", 2, {0.70, 0.55})};
    s.cc.present = true;
    for (const auto& e : kEp) s.cc.endpoints.push_back(CCEndpointSpec{e.station, "DISP", e.comp});
    for (const auto& p : kPairs) s.cc.pairs.push_back(p);
    s.cc.n_lag = n_lag;
    s.cc.lag_start = lag_start;
    s.cc.lag_start_set = true;
    s.cc.cc.resize(static_cast<size_t>(kNPair) * n_lag);
    s.cc.weight.resize(static_cast<size_t>(kNPair) * n_lag);
    for (int m = 0; m < kNPair; ++m) {
        for (int j = 0; j < n_lag; ++j) {
            const size_t i = static_cast<size_t>(m) * n_lag + j;
            s.cc.cc[i] = static_cast<float>(0.002 * std::sin(0.5 * j + 1.1 * m));
            s.cc.weight[i] = static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.21 * j)));
        }
    }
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

void CheckCC(int n_lag, int lag_start, const char* tag, Noise noise = Noise::None,
             bool normalize = false) {
    const std::string path = TempPath(tag);
    PathGuard guard{path};
    WriteFixture(path, CCSpec(n_lag, lag_start, noise));

    Mesh2D m;
    MPI_Comm comm = MPI_COMM_WORLD;
    CCObservedData cc;
    cc.Load(path, 0, 2, MPI_COMM_WORLD);
    AdjointSource adj(m.fes.get(), MPI_COMM_WORLD, DomainType::Solid, "cc_pair");
    adj.SetAdjointTaper(false, 0.0);
    adj.SetCCObservedData(cc);
    auto u = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    auto du = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    cc.FetchOwnedRows(*u, MPI_COMM_WORLD);
    const std::vector<std::string> names = {"R0001", "R0002"};

    // Linearisation: dC against the central difference of C along du_0.
    const real_t h = real_t(0.05);
    SetTraces(*u, 0, h);
    adj.ComputeResidual(*u);
    const auto plus = adj.CCResiduals();
    SetTraces(*u, 0, -h);
    adj.ComputeResidual(*u);
    const auto minus = adj.CCResiduals();
    SetTraces(*u, -1, 0);
    SetBorn(*du, 0);
    adj.ComputeLinearizedResidual(*u, *du);
    const auto& lin = adj.CCResiduals();
    int checked = 0;
    for (size_t p = 0; p < lin.size(); ++p) {
        if (lin[p].empty()) continue;
        // In single precision a lag is a float sum over the record, rounded
        // in proportion to the whole correlation, not to its own value: a lag
        // near a zero of C reads 1.6e-4 off its difference while the peak
        // agrees to 1e-6. So the scale there is the row's largest lag; in
        // double the comparison stays lag by lag.
        double row = 0.0;
        if (std::numeric_limits<real_t>::epsilon() > 1e-10) {
            for (int k = 0; k < n_lag; ++k) {
                row = std::max(row, std::abs((static_cast<double>(plus[p][k]) - minus[p][k])
                                             / (2.0 * h)));
            }
        }
        for (int k = 0; k < n_lag; ++k) {
            const double fd = (static_cast<double>(plus[p][k]) - minus[p][k]) / (2.0 * h);
            RequireClose(lin[p][k], fd, "dC vs central difference", tag, row);
            ++checked;
        }
    }
    int total = 0;
    MPI_Allreduce(&checked, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    REQUIRE(total >= kNPair * n_lag);

    // Symmetry and scale of the product.
    SetBorn(*du, 0);
    const double j0 = adj.ComputeLinearizedResidual(*u, *du);
    adj.BuildAdjointSources(kNs, kDt, *u);
    const double p00 = Pairing(adj, names, 0);
    const double p10 = Pairing(adj, names, 1);
    SetBorn(*du, 1);
    adj.ComputeLinearizedResidual(*u, *du);
    adj.BuildAdjointSources(kNs, kDt, *u);
    const double p01 = Pairing(adj, names, 0);
    RequireClose(p10, p01, "<du1, H du0> vs <du0, H du1>", tag);
    RequireClose(p00, 2.0 * j0, "<du0, H du0> vs 2 J_lin", tag);
    REQUIRE(j0 > 0.0);
}

// ---------------------------------------------------------------------------
// l2_waveform
// ---------------------------------------------------------------------------

void CheckL2() {
    const std::string path = TempPath("l2");
    PathGuard guard{path};
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.receivers = {Station("R0001", 1, {0.30, 0.40}), Station("R0002", 2, {0.70, 0.55})};
    for (auto& r : s.receivers) {
        r.displacement.resize(2 * kNs);
        r.displacement_weight.resize(2 * kNs);
        for (int c = 0; c < 2; ++c) {
            for (int t = 0; t < kNs; ++t) {
                r.displacement[c * kNs + t] = static_cast<float>(0.3 * std::sin(0.4 * t + c));
                r.displacement_weight[c * kNs + t] =
                    static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.13 * t + c)));
            }
        }
    }
    WriteFixture(path, s);

    Mesh2D m;
    MPI_Comm comm = MPI_COMM_WORLD;
    ObservedData obs;
    obs.Load(path, 0, 2, MPI_COMM_WORLD);
    AdjointSource adj(m.fes.get(), MPI_COMM_WORLD, DomainType::Solid, "l2_waveform");
    adj.SetAdjointTaper(false, 0.0);
    adj.SetObservedData(obs);
    auto u = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    auto du = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    obs.FetchOwnedData(*u, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNs, kDt, 0.0);
    const std::vector<std::string> names = {"R0001", "R0002"};
    SetTraces(*u, -1, 0);

    // 1/2 du^T W du dt, from the weights as written.
    double expect = 0.0;
    for (const auto& r : s.receivers) {
        for (int c = 0; c < 2; ++c) {
            for (int t = 0; t < kNs; ++t) {
                const double d = Pert(0, r.name, c, t);
                expect += 0.5 * r.displacement_weight[c * kNs + t] * d * d * kDt;
            }
        }
    }
    SetBorn(*du, 0);
    const double j0 = adj.ComputeLinearizedResidual(*u, *du);
    RequireClose(j0, expect, "J_lin vs 1/2 du^T W du", "l2");
    RequireClose(adj.L2MisfitValue(), j0, "L2 diagnostic", "l2");
    adj.BuildAdjointSources(kNs, kDt, *u);
    const double p00 = Pairing(adj, names, 0);
    const double p10 = Pairing(adj, names, 1);
    SetBorn(*du, 1);
    adj.ComputeLinearizedResidual(*u, *du);
    adj.BuildAdjointSources(kNs, kDt, *u);
    const double p01 = Pairing(adj, names, 0);
    RequireClose(p10, p01, "<du1, H du0> vs <du0, H du1>", "l2");
    RequireClose(p00, 2.0 * j0, "<du0, H du0> vs 2 J_lin", "l2");
}

// ---------------------------------------------------------------------------
// Every trace misfit at zero residual: the Gauss-Newton term is the Hessian
// ---------------------------------------------------------------------------

/// The STF columns, reversed: the adjoint density g of the last build, per
/// owned source, flattened in (source, component, sample) order. Local only.
std::vector<double> Density(AdjointSource& adj) {
    std::vector<double> out;
    auto* coll = adj.GetSourceCollection();
    for (int si = 0; si < coll->NumSources(); ++si) {
        if (!coll->GetSource(si)->IsLocal()) continue;
        const auto& stf = coll->GetSource(si)->GetSTF().Data();
        for (int c = 0; c < stf.Width(); ++c) {
            for (int n = 0; n < kNs; ++n) out.push_back(stf(kNs - n, c));
        }
    }
    return out;
}

double MaxAbs(const std::vector<double>& v) {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    double g = 0.0;
    MPI_Allreduce(&m, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return g;
}

/// With the observed data equal to the background traces the residual is
/// zero, and there the Gauss-Newton term is the misfit's whole Hessian. So:
///   * (J(u + h du) + J(u - h du) - 2 J(u)) / 2h^2 -> J_lin = 1/2 du^T H du,
///     converging as h^2;
///   * (g(u + e du) - g(u - e du)) / 2e -> H du, g the ordinary adjoint
///     density of the misfit, against the linearised one;
///   * <du1, H du0> = <du0, H du1>, <du, H du> = 2 J_lin >= 0 for every du.
///
/// `configure` sets the misfit's options before the checks; `tag` names the
/// case in the output. `h_scale` shrinks the steps of the two difference
/// checks: vanrossum's polarity split has a kink where a trace crosses zero,
/// and the steps have to stay inside the smooth piece around the background
/// (the traces come within 1.3e-3 of zero). Those steps are below what single
/// precision can difference, so there the two checks are skipped.
void CheckAtZeroResidual(const char* misfit,
                         const std::function<void(AdjointSource&)>& configure = {},
                         const char* tag = nullptr, double h_scale = 1.0) {
    const std::string path = TempPath(std::string("zero_") + (tag ? tag : misfit));
    PathGuard guard{path};
    FixtureSpec s;
    s.n_samples = kNs;
    s.space_dim = 2;
    s.dt = kDt;
    s.receivers = {Station("R0001", 1, {0.30, 0.40}), Station("R0002", 2, {0.70, 0.55})};
    for (auto& r : s.receivers) {
        r.displacement.resize(2 * kNs);
        r.displacement_weight.resize(2 * kNs);
        for (int c = 0; c < 2; ++c) {
            for (int t = 0; t < kNs; ++t) {
                r.displacement[c * kNs + t] = static_cast<float>(Base(r.name, c, t));
                r.displacement_weight[c * kNs + t] =
                    static_cast<float>(0.4 + 0.6 * std::abs(std::sin(0.13 * t + c)));
            }
        }
    }
    WriteFixture(path, s);

    Mesh2D m;
    MPI_Comm comm = MPI_COMM_WORLD;
    ObservedData obs;
    obs.Load(path, 0, 2, MPI_COMM_WORLD);
    AdjointSource adj(m.fes.get(), MPI_COMM_WORLD, DomainType::Solid, misfit);
    adj.SetAdjointTaper(false, 0.0);
    if (configure) configure(adj);
    adj.SetObservedData(obs);
    auto u = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    auto du = adj.CreateForwardReceivers(*m.fes, comm, DomainType::Solid, kNs, kDt);
    obs.FetchOwnedData(*u, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNs, kDt, 0.0);
    const std::vector<std::string> names = {"R0001", "R0002"};
    misfit = tag ? tag : misfit;

    // The observed traces are float; take the background from them so the
    // residual is zero to the last bit.
    for (auto& entry : u->GetAllReceivers()) {
        for (auto& rec : entry.second) {
            if (!rec.IsLocal()) continue;
            for (int c = 0; c < rec.NumComponents(); ++c) {
                for (int t = 0; t < kNs; ++t) {
                    rec.Data()(t, c) = static_cast<real_t>(static_cast<float>(
                        Base(rec.Name(), c, t)));
                }
            }
        }
    }
    auto shifted = [&](int k, real_t h) {
        for (auto& entry : u->GetAllReceivers()) {
            for (auto& rec : entry.second) {
                if (!rec.IsLocal()) continue;
                for (int c = 0; c < rec.NumComponents(); ++c) {
                    for (int t = 0; t < kNs; ++t) {
                        rec.Data()(t, c) = static_cast<real_t>(static_cast<float>(
                            Base(rec.Name(), c, t))) + h * Pert(k, rec.Name(), c, t);
                    }
                }
            }
        }
    };

    SetBorn(*du, 0);
    shifted(0, 0);
    const double j_lin = adj.ComputeLinearizedResidual(*u, *du);
    adj.BuildAdjointSources(kNs, kDt, *u);
    const std::vector<double> h_du = Density(adj);
    const double p00 = Pairing(adj, names, 0);
    const double p10 = Pairing(adj, names, 1);
    REQUIRE(j_lin > 0.0);

    const bool differences = h_scale == 1.0
        || std::numeric_limits<real_t>::epsilon() < 1e-10;
    if (differences) {
    // Taylor: the second difference of J converges to J_lin as h^2.
    const double j0 = adj.ComputeResidual(*u);
    double prev = -1.0;
    for (real_t h : {real_t(4e-2 * h_scale), real_t(2e-2 * h_scale),
                     real_t(1e-2 * h_scale)}) {
        shifted(0, h);
        const double jp = adj.ComputeResidual(*u);
        shifted(0, -h);
        const double jm = adj.ComputeResidual(*u);
        const double est = (jp + jm - 2.0 * j0) / (2.0 * h * h);
        const double err = std::abs(est - j_lin) / j_lin;
        if (mfem::Mpi::WorldRank() == 0) {
            std::printf("%s: h %.0e  J'' / 2 %.9g  J_lin %.9g  rel %.2e\n",
                        misfit, static_cast<double>(h), est, j_lin, err);
        }
        // Halving is only measurable above the rounding floor: l2_waveform is
        // exactly quadratic, so its error starts there (1e-8 in single).
        const double floor = std::max(1e-9, 1e3 * static_cast<double>(
            std::numeric_limits<real_t>::epsilon()));
        if (prev >= 0.0 && prev > floor) REQUIRE(err < 0.5 * prev);
        prev = err;
    }
    REQUIRE(prev < 2e-3);

    // The difference of the misfit's own adjoint density along du.
    const real_t e = real_t(1e-3 * h_scale);
    shifted(0, e);
    adj.ComputeResidual(*u);
    adj.BuildAdjointSources(kNs, kDt, *u);
    std::vector<double> gp = Density(adj);
    shifted(0, -e);
    adj.ComputeResidual(*u);
    adj.BuildAdjointSources(kNs, kDt, *u);
    std::vector<double> gm = Density(adj);
    REQUIRE(gp.size() == h_du.size());
    std::vector<double> diff(gp.size());
    for (size_t n = 0; n < gp.size(); ++n) {
        diff[n] = (gp[n] - gm[n]) / (2.0 * e) - h_du[n];
    }
    const double rel = MaxAbs(diff) / MaxAbs(h_du);
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("%s: |(g(+e) - g(-e))/2e - H du| / |H du| = %.2e\n", misfit, rel);
    }
    REQUIRE(rel < 1e-4);
    }

    // Symmetry, scale and sign.
    shifted(0, 0);
    SetBorn(*du, 1);
    adj.ComputeLinearizedResidual(*u, *du);
    adj.BuildAdjointSources(kNs, kDt, *u);
    const double p01 = Pairing(adj, names, 0);
    RequireClose(p10, p01, "<du1, H du0> vs <du0, H du1>", misfit);
    RequireClose(p00, 2.0 * j_lin, "<du0, H du0> vs 2 J_lin", misfit);
    for (int k = 0; k < 2; ++k) {
        SetBorn(*du, k);
        REQUIRE(adj.ComputeLinearizedResidual(*u, *du) >= 0.0);
    }
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("%s: <du1,H du0> %.9g  <du0,H du1> %.9g  <du0,H du0> %.9g = 2 x %.9g\n",
                    misfit, p10, p01, p00, j_lin);
    }
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();

    CheckL2();
    CheckAtZeroResidual("l2_waveform");
    CheckAtZeroResidual("normalized_correlation");
    // vanrossum, with a kernel a few samples long, in each of its forms.
    const real_t tau = static_cast<real_t>(6 * kDt);
    CheckAtZeroResidual("vanrossum", [&](AdjointSource& a) {
        a.SetVanRossum(tau, false); }, "vanrossum_nosplit");
    CheckAtZeroResidual("vanrossum", [&](AdjointSource& a) {
        a.SetVanRossum(tau, true); }, "vanrossum_split", 1e-2);
    CheckAtZeroResidual("vanrossum", [&](AdjointSource& a) {
        a.SetVanRossum(tau, true, true, real_t(0.3)); }, "vanrossum_self", 1e-2);
    CheckAtZeroResidual("vanrossum", [&](AdjointSource& a) {
        a.SetVanRossum(tau, false, true, real_t(0.3), true); }, "vanrossum_window");
    // A station under the energy floor is out of J, and has to be out of its
    // Gauss-Newton term too, or the two disagree (the Taylor check).
    g_r2_scale = 1e-3;
    for (const char* m : {"normalized_correlation", "vanrossum"}) {
        CheckAtZeroResidual(m, [&](AdjointSource& a) {
            a.SetVanRossum(tau, false);
            a.SetEnergyFloor(real_t(1e-2)); }, (std::string(m) + "_floor").c_str());
    }
    g_r2_scale = 1.0;
    CheckCC(2 * kNs - 1, -(kNs - 1), "full");
    CheckCC(31, -15, "window");
    CheckCC(21, -4, "asymmetric");
    CheckCC(2 * kNs - 1, -(kNs - 1), "whiten", Noise::Whiten);
    CheckCC(21, -4, "jitter", Noise::Jitter);
    // cc_pair_normalize: dr = P dC / |C| about the background correlation,
    // the term 1/2 |dr|^2.
    CheckCC(2 * kNs - 1, -(kNs - 1), "normalized", Noise::None, true);
    CheckCC(21, -4, "normalized_asymmetric", Noise::None, true);

    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::WorldRank() == 0) {
        std::printf("gn_linearized_residual_test: OK (%d ranks)\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
