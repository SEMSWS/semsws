// SPDX-License-Identifier: GPL-3.0-or-later
// adjoint_transpose_mpi_test -- the adjoint sources are the transpose of the
// receivers.
//
// With R the recording (interpolation at the station, minus that for pressure)
// and q the samples of an adjoint source at one step, AdjointSource injects
// R^T q: <R u, q> = <u, R^T q> for any field u, station by station, to the
// rounding of the sums. Stations in element interiors, on faces, edges and
// corners -- the mesh's own surface and the seams between elements and ranks --
// on an affine and on a curved mesh, in 2D and 3D, and stations just outside
// the mesh, which the receivers pull back inside.
//
// The same for DAS channels read from a bundle a run wrote: straight oblique
// gauges and a bent fibre, recorded as DAS_STRAIN and DAS_RATE, many of them
// across ranks at np > 1. A channel is recorded in parts on every rank that
// holds some of its gauge, and its transpose has to force on all of them.

#include "srcrecv/AdjointSource.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/ObservedData.hpp"
#include "srcrecv/Receiver.hpp"
#include "HDF5FixtureWriter.hpp"

#include <mfem.hpp>
#include <mpi.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

constexpr int kNt = 32;
constexpr double kDt = 5e-4;
constexpr int kOrder = 4;
constexpr double kLx = 400.0, kLy = 300.0, kLz = 200.0;   // 4 x 3 (x 2) elements

struct Station {
    const char* where;
    double x[3];
};

const std::vector<Station> kStations = {
    {"interior", {133.0, 141.0, 63.0}},
    {"interior", {271.0, 36.0, 137.0}},
    {"face", {200.0, 141.0, 63.0}},
    {"face", {133.0, 200.0, 63.0}},
    {"free surface", {133.0, 300.0, 200.0}},
    {"free surface", {291.0, 300.0, 63.0}},
    {"edge", {200.0, 100.0, 63.0}},
    {"corner", {100.0, 200.0, 100.0}},
    {"mesh corner", {400.0, 300.0, 200.0}},
};
// Outside by less than the pull (1e-3 of the smallest element) and by more
// than the search's tolerance in either precision.
const std::vector<Station> kOutside = {
    {"outside", {133.0, 300.05, 63.0}},
    {"outside", {400.05, 141.0, 137.0}},
};

/// The mesh, its interior bent and its outline kept, so that a station on a
/// face of the box is on one of the curved mesh as well.
void Bend(const Vector& x, Vector& y) {
    y = x;
    const double len[3] = {kLx, kLy, kLz};
    double s = 0.06;   // quadratic in each variable: the curved mesh holds it exactly
    for (int d = 0; d < x.Size(); d++) { s *= 4.0 * x(d) * (len[d] - x(d)) / (len[d] * len[d]); }
    for (int d = 0; d < x.Size(); d++) { y(d) += s * len[d]; }
}

Vector Place(const Station& s, int dim, bool curved) {
    Vector x(dim), y(dim);
    for (int d = 0; d < dim; d++) { x(d) = s.x[d]; }
    y = x;
    if (curved) { Bend(x, y); }
    return y;
}

double Run(int dim, bool curved, bool fluid, const std::vector<Station>& stations,
           const char* tag) {
    Mesh serial = dim == 2
        ? Mesh::MakeCartesian2D(4, 3, Element::QUADRILATERAL, false, kLx, kLy)
        : Mesh::MakeCartesian3D(4, 3, 2, Element::HEXAHEDRON, kLx, kLy, kLz);
    if (curved) {
        serial.SetCurvature(2);
        serial.Transform(Bend);
    }
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, dim, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, fluid ? 1 : dim);

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int pid = static_cast<int>(::getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
    char path[256];
    std::snprintf(path, sizeof(path), "%s/semsws_adjoint_transpose_%d.h5",
                  std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp", pid);
    if (rank == 0) {
        sem_test::FixtureSpec s;
        s.n_samples = kNt;
        s.space_dim = dim;
        s.dt = kDt;
        for (size_t r = 0; r < stations.size(); ++r) {
            sem_test::ReceiverSpec rs;
            rs.name = "R" + std::to_string(1000 + r);
            rs.id = static_cast<int>(r) + 1;
            const Vector x = Place(stations[r], dim, curved);
            for (int d = 0; d < dim; d++) { rs.position.push_back(x(d)); }
            std::vector<float>& data = fluid ? rs.pressure : rs.displacement;
            data.resize((fluid ? 1 : dim) * kNt);
            for (size_t k = 0; k < data.size(); ++k) {
                data[k] = static_cast<float>(std::sin(0.37 * k + 1.1 * r));
            }
            s.receivers.push_back(rs);
        }
        sem_test::WriteFixture(path, s);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    const DomainType domain = fluid ? DomainType::Fluid : DomainType::Solid;
    ObservedData obs;
    obs.Load(path, 0, dim, MPI_COMM_WORLD);
    AdjointSource adj(&fes, MPI_COMM_WORLD, domain, "l2_waveform");
    adj.SetObservedData(obs);
    auto rec = adj.CreateForwardReceivers(fes, MPI_COMM_WORLD, domain, kNt, kDt);
    obs.FetchOwnedData(*rec, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNt, kDt, 0.0);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) { ::unlink(path); }
    REQUIRE(!rec->HasFilteredReceivers());
    adj.ComputeResidual(*rec);   // of zero synthetics: an adjoint source
    adj.BuildAdjointSources(kNt, kDt, *rec);

    ParGridFunction u(&fes), rhs(&fes);
    for (ParGridFunction* g : {&u, &rhs}) { g->UseDevice(true); }
    Vector t(fes.GetTrueVSize());
    t.UseDevice(true);
    t.Randomize(17 + rank);
    u.SetFromTrueDofs(t);
    rec->SetFields(&u, &u, &u);
    const int step = kNt / 2;
    rec->Record(step);
    rec->FlushDeviceBuffer();

    PointSourceCollection& src = *adj.GetSourceCollection();
    REQUIRE(src.NumSources() == static_cast<int>(stations.size()));
    double worst = 0.0;
    for (int i = 0; i < src.NumSources(); ++i) {
        double v[3] = {0.0, 0.0, 0.0};   // <R u, q>, <u, R^T q>, the terms' size
        for (const auto& entry : rec->GetAllReceivers()) {
            for (const ReceiverData& rd : entry.second) {
                if (!rd.IsLocal() || rd.Name() != "R" + std::to_string(1000 + i)) continue;
                REQUIRE(src.GetSource(i)->IsLocal());
                const DenseMatrix& q = src.GetSource(i)->GetSTF().Data();
                for (int c = 0; c < rd.NumComponents(); ++c) {
                    // The sign of R is the adjoint pipeline's (ApplyTimeOperator),
                    // not the injection's.
                    const double sign = fluid ? -1.0 : 1.0;
                    v[0] += sign * rd.Data()(step, c) * q(step, c);
                    v[2] += std::abs(q(step, c));
                }
            }
        }
        rhs = 0.0;
        src.SetActiveSource(i);
        src.Assemble(step, rhs);
        src.ClearActiveSource();
        const real_t* a = u.HostRead();
        const real_t* b = rhs.HostRead();
        for (int k = 0; k < u.Size(); ++k) { v[1] += double(a[k]) * b[k]; }
        double g[3];
        MPI_Allreduce(v, g, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(g[2] > 0.0);
        const double err = std::abs(g[0] - g[1]) / g[2];
        worst = std::max(worst, err);
        if (rank == 0) {
            std::printf("%dD %s %s %-12s <Ru,q> %+.6e  <u,R^Tq> - %+.2e\n", dim,
                        curved ? "curved" : "affine", tag, stations[i].where, g[0], err);
        }
    }
    return worst;
}

/// The DAS channels of the test: oblique straight gauges longer than an
/// element, start- and center-anchored, and a fibre bent twice.
std::vector<DasChannel> Gauges(int dim) {
    std::vector<DasChannel> out;
    const std::vector<double> e = dim == 2 ? std::vector<double>{0.8, 0.6}
                                           : std::vector<double>{2.0 / 3, 2.0 / 3, 1.0 / 3};
    for (int i = 0; i < 4; i++) {
        std::vector<double> c = {130.0 + 45.0 * i, 160.0 - 15.0 * i};
        if (dim == 3) { c.push_back(95.0 + 5.0 * i); }
        out.push_back(StraightChannel("S", i, c, e, 120.0 + 40.0 * i,
                                      i % 2 ? GaugeAnchor::Center : GaugeAnchor::Start));
    }
    const std::vector<double> path = dim == 2
        ? std::vector<double>{40, 60, 230, 250, 360, 70}
        : std::vector<double>{40, 60, 30, 230, 250, 120, 360, 70, 170};
    for (const DasChannel& ch : LayoutChannels(MakePolyline(path, dim), "B", 55.0, 90.0,
                                               GaugeAnchor::Center)) {
        out.push_back(ch);
    }
    return out;
}

/// <R u, q> = <u, R^T q> for DAS channels: the bundle is what a run records
/// and writes, read back as observed data, its channels' adjoint sources the
/// gauges' point forces.
double RunDas(int dim, bool curved) {
    Mesh serial = dim == 2
        ? Mesh::MakeCartesian2D(4, 3, Element::QUADRILATERAL, false, kLx, kLy)
        : Mesh::MakeCartesian3D(4, 3, 2, Element::HEXAHEDRON, kLx, kLy, kLz);
    if (curved) {
        serial.SetCurvature(2);
        serial.Transform(Bend);
    }
    ParMesh mesh(MPI_COMM_WORLD, serial);
    H1_FECollection fec(kOrder, dim, BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, dim);
    int rank = 0, nranks = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    // The observed data: a run's recording of a field that changes with time,
    // every other channel as a rate, written as a run writes it.
    const std::vector<DasChannel> gauges = Gauges(dim);
    std::string dir;
    if (rank == 0) {
        char tmpl[256];
        std::snprintf(tmpl, sizeof(tmpl), "%s/semsws_adjoint_transpose_das_XXXXXX",
                      std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp");
        dir = mkdtemp(tmpl);
    }
    int len = static_cast<int>(dir.size());
    MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    dir.resize(len);
    MPI_Bcast(&dir[0], len, MPI_CHAR, 0, MPI_COMM_WORLD);
    {
        ReceiverArray run(fes, MPI_COMM_WORLD, DomainType::Solid);
        for (size_t c = 0; c < gauges.size(); c++) {
            run.AddDasChannel(std::make_shared<const DasChannel>(gauges[c]),
                              c % 2 ? ReceiverType::DasStrainRate : ReceiverType::DasStrain);
        }
        run.Setup(kNt, kDt);
        ParGridFunction u(&fes), base(&fes);
        u.UseDevice(true);
        Vector t(fes.GetTrueVSize());
        t.Randomize(5);
        base.SetFromTrueDofs(t);
        run.SetFields(&u, &u, &u);
        for (int k = 0; k < kNt; k++) {
            u = base;
            u *= std::sin(0.37 * k + 0.4);
            run.Record(k);
        }
        run.SetOutputConfig("hdf5", dir, "obs");
        run.Save(0);
    }
    const std::string path = dir + "/obs0000.h5";
    MPI_Barrier(MPI_COMM_WORLD);

    ObservedData obs;
    obs.Load(path, 0, dim, MPI_COMM_WORLD);
    REQUIRE(obs.NumReceivers() == static_cast<int>(gauges.size()));
    AdjointSource adj(&fes, MPI_COMM_WORLD, DomainType::Solid, "l2_waveform");
    adj.SetObservedData(obs);
    auto rec = adj.CreateForwardReceivers(fes, MPI_COMM_WORLD, DomainType::Solid, kNt, kDt);
    obs.FetchOwnedData(*rec, MPI_COMM_WORLD);
    obs.AlignToSimulation(kNt, kDt, 0.0);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) {
        ::unlink(path.c_str());
        ::rmdir(dir.c_str());
    }
    REQUIRE(!rec->HasFilteredReceivers());
    adj.ComputeResidual(*rec);   // of zero synthetics: an adjoint source
    adj.BuildAdjointSources(kNt, kDt, *rec);

    ParGridFunction u(&fes), rhs(&fes);
    for (ParGridFunction* g : {&u, &rhs}) { g->UseDevice(true); }
    Vector t(fes.GetTrueVSize());
    t.UseDevice(true);
    t.Randomize(17 + rank);
    u.SetFromTrueDofs(t);
    rec->SetFields(&u, &u, &u);
    const int step = kNt / 2;
    rec->Record(step);
    rec->SumChannelParts();

    PointSourceCollection& src = *adj.GetSourceCollection();
    REQUIRE(src.NumSources() == static_cast<int>(gauges.size()));
    // The adjoint sources are the observed channels', in their order.
    const auto& points = obs.GetReceivers();
    double worst = 0.0;
    int split = 0;
    for (int i = 0; i < src.NumSources(); ++i) {
        // <R u, q> on the owner; the size of the terms of <u, R^T q> on every
        // rank that holds some of the gauge.
        double v[3] = {0.0, 0.0, 0.0};
        const ReceiverData* rd = nullptr;
        for (const ReceiverData& r : rec->GetAllReceivers().at(points[i].type)) {
            if (r.Name() == points[i].source_receiver) { rd = &r; }
        }
        REQUIRE(rd && rd->Das());
        split += !rd->PartRanks().empty();
        const real_t* a = u.HostRead();
        if (!rd->TermVDofs().empty()) {
            // Every rank that holds some of the gauge forces with its STF.
            REQUIRE(src.GetSource(i)->IsLocal());
            // One sample past the record (AdjointSource::ApplyAdjointPipeline).
            REQUIRE(src.GetSource(i)->GetSTF().NumTimeSteps() == kNt + 1);
            const double q = src.GetSource(i)->GetSTF().Data()(step, 0);
            for (size_t j = 0; j < rd->TermVDofs().size(); ++j) {
                v[2] += std::abs(rd->TermWeights()[j] * a[rd->TermVDofs()[j]] * q);
            }
            if (rd->IsLocal()) { v[0] = rd->Data()(step, 0) * q; }
        }
        rhs = 0.0;
        src.SetActiveSource(i);
        src.Assemble(step, rhs);
        src.ClearActiveSource();
        const real_t* b = rhs.HostRead();
        a = u.HostRead();
        for (int k = 0; k < u.Size(); ++k) { v[1] += double(a[k]) * b[k]; }
        double g[3];
        MPI_Allreduce(v, g, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(g[2] > 0.0);
        const double err = std::abs(g[0] - g[1]) / g[2];
        worst = std::max(worst, err);
        if (rank == 0) {
            std::printf("%dD %s %-10s %-10s parts %zu <Ru,q> %+.6e  <u,R^Tq> - %+.2e\n", dim,
                        curved ? "curved" : "affine", ReceiverTypeToString(points[i].type).c_str(),
                        points[i].source_receiver.c_str(), rd->PartRanks().size(), g[0], err);
        }
    }
    // At np > 1 some gauges cross a partition, or the parts are not tested.
    if (nranks > 1) { REQUIRE(split > 0); }
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    const char* dev = std::getenv("SEMSWS_TEST_DEVICE");
    Device device(dev ? dev : "cpu");
    const double tol = 64.0 * std::numeric_limits<real_t>::epsilon();
    double worst = 0.0;
    for (int dim : {2, 3}) {
        for (bool curved : {false, true}) {
            worst = std::max(worst, Run(dim, curved, false, kStations, "DISP"));
            worst = std::max(worst, Run(dim, curved, true, kStations, "PS"));
        }
        worst = std::max(worst, Run(dim, false, false, kOutside, "DISP"));
        worst = std::max(worst, Run(dim, true, false, kOutside, "DISP"));
        for (bool curved : {false, true}) { worst = std::max(worst, RunDas(dim, curved)); }
    }
    if (Mpi::Root()) { std::printf("worst %.2e, tolerance %.2e\n", worst, tol); }
    REQUIRE(worst <= tol);
    if (Mpi::Root()) { std::printf("adjoint_transpose_mpi_test: OK\n"); }
    return 0;
}
