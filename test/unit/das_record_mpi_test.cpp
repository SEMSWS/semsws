// SPDX-License-Identifier: GPL-3.0-or-later
// das_record_mpi_test — a DAS channel recorded by ReceiverArray is the
// channel's operator applied to the field, sum_m w_m . u(x_m), exactly within
// the discretisation, wherever its gauge goes:
//
//   - 3D, elements 300 m across and order 3, a cubic displacement the space
//     holds exactly: oblique straight gauges hundreds of metres long and a bent
//     fibre, through many elements and, at np > 1, across ranks (the parts
//     added by SumChannelParts). Each channel is held to the analytic end
//     difference, which for a straight gauge is the gauge average of
//     e^T eps e itself.
//   - 2D on curved elements (geometry order 2): a linear displacement, held
//     exactly, gives e^T A e on every gauge.
//   - A gauge straddling a contrast, where the strain jumps at an element face
//     (as it does at a change of rock) and the displacement does not: the
//     channel is the length-weighted mean of the two strains, with nothing
//     done at the face.
//   - DAS_RATE reads the velocity and DAS_STRAIN the displacement.
//   (A channel whose gauge leaves the mesh stops the run: that is
//   test_das_topography.py's, since a stopped run is a process that ends.)
//   - The HDF5 output carries the gauge, and reads back as the same channels.
//
// Run on the host and on mfem's debug device (the GPU path), np 1, 2 and 4.

#include "srcrecv/Receiver.hpp"
#include "srcrecv/DasFibre.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace SEM;
using mfem::ParFiniteElementSpace;
using mfem::ParGridFunction;
using mfem::ParMesh;
using mfem::Vector;

static int g_rank = 0;

#include "Require.hpp"

namespace {

using Field = std::function<void(const Vector& x, Vector& u)>;

double Apply(const DasChannel& ch, int dim, const Field& u) {
    double sum = 0.0;
    Vector x(dim), v(dim);
    for (int m = 0; m < ch.NumPoints(dim); m++) {
        for (int d = 0; d < dim; d++) { x(d) = ch.points[m * dim + d]; }
        u(x, v);
        for (int d = 0; d < dim; d++) { sum += double(ch.weights[m * dim + d]) * v(d); }
    }
    return sum;
}

/// The size of the sum's terms, which its rounding is measured against.
double Magnitude(const DasChannel& ch, int dim, const Field& u) {
    double sum = 0.0;
    Vector x(dim), v(dim);
    for (int m = 0; m < ch.NumPoints(dim); m++) {
        for (int d = 0; d < dim; d++) { x(d) = ch.points[m * dim + d]; }
        u(x, v);
        for (int d = 0; d < dim; d++) {
            sum += std::abs(double(ch.weights[m * dim + d]) * v(d));
        }
    }
    return sum;
}

struct Recorded {
    std::unique_ptr<ReceiverArray> array;
    std::vector<std::shared_ptr<const DasChannel>> channels;
};

/// Records every channel once, as `type`, from fields u (displacement) and v
/// (velocity), and checks the samples on rank 0 against `want(ch)`.
void RecordAndCheck(ParFiniteElementSpace& fes, ParGridFunction& u, ParGridFunction& v,
                    const std::vector<DasChannel>& channels, ReceiverType type,
                    const Field& expected_field, const std::string& label) {
    const int dim = fes.GetParMesh()->SpaceDimension();
    ReceiverArray array(fes, MPI_COMM_WORLD, DomainType::Solid);
    for (const DasChannel& ch : channels) {
        array.AddDasChannel(std::make_shared<const DasChannel>(ch), type);
    }
    array.Setup(2, 1e-3);
    array.SetFields(&u, &v, nullptr);
    if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) { array.DeviceInit(0); }
    array.Record(1);
    array.SumChannelParts();

    const int kept = static_cast<int>(channels.size());
    REQUIRE(array.NumReceivers() == kept);
    // On more than one rank some gauges have to cross a partition, or the
    // adding of parts is not tested.
    int split = 0, nranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    for (const ReceiverData& rec : array.GetAllReceivers().at(type)) {
        split += !rec.PartRanks().empty();
    }
    if (nranks > 1 && label == "3D strain") { REQUIRE(split > 0); }
    const std::vector<int> ids = array.Ids(type);
    REQUIRE(static_cast<int>(ids.size()) == kept);
    const TraceBundle all = array.ExchangeTraces(type, g_rank == 0 ? ids : std::vector<int>{});
    if (g_rank != 0) { return; }
    int checked = 0;
    for (const ReceiverData& rec : array.GetAllReceivers().at(type)) {
        const DasChannel& ch = *rec.Das();
        const double want = Apply(ch, dim, expected_field);
        const double got = all.Trace(rec.Id(), 0)[1];
        const double tol = SemTestTol(1e-12) * 10.0 * Magnitude(ch, dim, expected_field);
        if (std::abs(got - want) > tol) {
            std::fprintf(stderr, "%s: %s recorded %.17g, expected %.17g (tol %.3g)\n",
                         label.c_str(), rec.Name().c_str(), got, want, tol);
            REQUIRE(false);
        }
        REQUIRE(all.Trace(rec.Id(), 0)[0] == 0.0);   // step 0 was never recorded
        checked++;
    }
    REQUIRE(checked == kept);
}

std::vector<DasChannel> Laid(const std::string& fibre, const std::vector<double>& path,
                             int dim, double spacing, double gauge) {
    return LayoutChannels(MakePolyline(path, dim), fibre, spacing, gauge,
                          GaugeAnchor::Center);
}

void Test3DCubic() {
    const double L = 900.0;
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(3, 3, 3, mfem::Element::HEXAHEDRON,
                                                    L, L, L);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(3, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 3, mfem::Ordering::byNODES);

    // Cubic in each coordinate at most: Q3 holds it exactly.
    const Field disp = [L](const Vector& p, Vector& u) {
        const double x = p(0) / L, y = p(1) / L, z = p(2) / L;
        u(0) = 1e-3 * (x * x * y + 0.3 * z * z * z - y);
        u(1) = 1e-3 * (y * z * z + x - 0.5 * x * y * z);
        u(2) = 1e-3 * (x * y * z * z * x + 0.2 * y * y * y);
    };
    const Field vel = [L](const Vector& p, Vector& u) {
        const double x = p(0) / L, y = p(1) / L, z = p(2) / L;
        u(0) = 2e-2 * (y * y * z - x);
        u(1) = 2e-2 * (x * x * x + z);
        u(2) = 2e-2 * (x * y - y * z * z);
    };
    ParGridFunction u(&fes), v(&fes);
    mfem::VectorFunctionCoefficient cu(3, disp), cv(3, vel);
    u.ProjectCoefficient(cu);
    v.ProjectCoefficient(cv);

    std::vector<DasChannel> channels;
    const double e[3] = {1.0 / 3, 2.0 / 3, 2.0 / 3};
    for (int i = 0; i < 5; i++) {
        const double c[3] = {300.0 + 60.0 * i, 420.0 - 20.0 * i, 450.0};
        channels.push_back(StraightChannel("S", i, {c[0], c[1], c[2]},
                                           {e[0], e[1], e[2]}, 150.0 + 100.0 * i,
                                           i % 2 ? GaugeAnchor::Start : GaugeAnchor::Center));
    }
    for (const auto& ch : Laid("B", {50, 80, 100, 850, 300, 700, 400, 820, 120}, 3, 70.0, 120.0)) {
        channels.push_back(ch);
    }
    // A straight gauge's channel is its gauge average of e^T eps e: e . (u(b)
    // - u(a)) / l, the analytic end difference.
    for (int i = 0; i < 5; i++) {
        const DasChannel& ch = channels[i];
        REQUIRE(ch.NumPoints(3) == 2);
        Vector a(3), b(3), ua(3), ub(3);
        for (int d = 0; d < 3; d++) { a(d) = ch.points[d]; b(d) = ch.points[3 + d]; }
        disp(a, ua);
        disp(b, ub);
        double diff = 0.0;
        for (int d = 0; d < 3; d++) { diff += e[d] * (ub(d) - ua(d)); }
        REQUIRE(std::abs(Apply(ch, 3, disp) - diff / ch.gauge_length)
                <= SemTestTol(1e-14) * 1e3 * std::abs(diff / ch.gauge_length) + 1e-18);
    }
    RecordAndCheck(fes, u, v, channels, ReceiverType::DasStrain, disp, "3D strain");
    RecordAndCheck(fes, u, v, channels, ReceiverType::DasStrainRate, vel, "3D rate");
}

void Test2DCurved() {
    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(4, 3, mfem::Element::QUADRILATERAL,
                                                    false, 800.0, 600.0);
    serial.SetCurvature(2);
    // Bend every element: the gauges cross curved faces.
    serial.Transform([](const Vector& p, Vector& q) {
        q(0) = p(0) + 30.0 * std::sin(M_PI * p(1) / 600.0);
        q(1) = p(1) + 25.0 * std::sin(M_PI * p(0) / 800.0);
    });
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(3, 2, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 2, mfem::Ordering::byNODES);
    // Linear in x on a geometry of order 2 is of order 2 in the reference
    // coordinates, which the order-3 space holds exactly.
    const double A[4] = {1.5e-3, -4e-4, 7e-4, -9e-4};
    const Field lin = [A](const Vector& p, Vector& u) {
        u(0) = A[0] * p(0) + A[1] * p(1) + 0.01;
        u(1) = A[2] * p(0) + A[3] * p(1) - 0.02;
    };
    ParGridFunction u(&fes);
    mfem::VectorFunctionCoefficient cu(2, lin);
    u.ProjectCoefficient(cu);

    std::vector<DasChannel> channels = Laid("C", {100, 100, 700, 450, 200, 500}, 2, 60.0, 90.0);
    for (const auto& ch : channels) {
        // e^T A e on every straight piece, averaged by length: for a straight
        // gauge, e^T A e itself.
        if (ch.NumPoints(2) == 2) {
            const double dx = ch.points[2] - ch.points[0], dy = ch.points[3] - ch.points[1];
            const double len = std::hypot(dx, dy);
            const double e[2] = {dx / len, dy / len};
            const double want = e[0] * (A[0] * e[0] + A[1] * e[1])
                              + e[1] * (A[2] * e[0] + A[3] * e[1]);
            REQUIRE(std::abs(Apply(ch, 2, lin) - want) <= SemTestTol(1e-12) * 1e-2);
        }
    }
    RecordAndCheck(fes, u, u, channels, ReceiverType::DasStrain, lin, "2D curved");
}

void TestAContrast() {
    // Elements 100 m wide; the strain is eps1 left of x = 300 and eps2 right
    // of it, and the displacement continuous.
    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(6, 2, mfem::Element::QUADRILATERAL,
                                                    false, 600.0, 200.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(4, 2, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 2, mfem::Ordering::byNODES);
    const double eps1 = 2e-4, eps2 = 2e-5, x0 = 300.0;
    const Field kink = [&](const Vector& p, Vector& u) {
        u(0) = p(0) < x0 ? eps1 * p(0) : eps1 * x0 + eps2 * (p(0) - x0);
        u(1) = 0.0;
    };
    ParGridFunction u(&fes);
    mfem::VectorFunctionCoefficient cu(2, kink);
    u.ProjectCoefficient(cu);
    const DasChannel ch = StraightChannel("K", 0, {320.0, 100.0}, {1.0, 0.0}, 100.0,
                                          GaugeAnchor::Center);
    REQUIRE(std::abs(Apply(ch, 2, kink) - (30.0 * eps1 + 70.0 * eps2) / 100.0)
            <= SemTestTol(1e-14) * 1e3 * eps1);
    RecordAndCheck(fes, u, u, {ch}, ReceiverType::DasStrain, kink, "contrast");
}

void TestHdf5RoundTrip() {
    mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(4, 4, mfem::Element::QUADRILATERAL,
                                                    false, 400.0, 400.0);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(2, 2, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 2, mfem::Ordering::byNODES);
    ParGridFunction u(&fes);
    u = 0.0;
    const auto channels = Laid("W", {20, 30, 380, 210, 100, 370}, 2, 50.0, 60.0);

    char dir[] = "/tmp/das_record_mpi_test_XXXXXX";
    std::string outdir;
    if (g_rank == 0) { outdir = mkdtemp(dir); }
    int len = static_cast<int>(outdir.size());
    MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
    outdir.resize(len);
    MPI_Bcast(&outdir[0], len, MPI_CHAR, 0, MPI_COMM_WORLD);

    ReceiverArray array(fes, MPI_COMM_WORLD, DomainType::Solid);
    for (const auto& ch : channels) {
        array.AddDasChannel(std::make_shared<const DasChannel>(ch), ReceiverType::DasStrainRate);
    }
    array.Setup(2, 1e-3);
    array.SetFields(&u, &u, nullptr);
    array.Record(0);
    array.Record(1);
    array.SetOutputConfig("hdf5", outdir, "das");
    array.Save(0);
    MPI_Barrier(MPI_COMM_WORLD);
    if (g_rank == 0) {
        const std::string file = outdir + "/das0000.h5";
        const auto back = ReadDasChannels(file, 2, "W");
        REQUIRE(back.size() == channels.size());
        for (size_t c = 0; c < back.size(); c++) {
            REQUIRE(back[c].name == channels[c].name);
            REQUIRE(back[c].points == channels[c].points);
            REQUIRE(back[c].weights == channels[c].weights);
            REQUIRE(back[c].position == channels[c].position);
            REQUIRE(back[c].direction == channels[c].direction);
            REQUIRE(back[c].gauge_length == channels[c].gauge_length);
            REQUIRE(back[c].gauge_length_nominal == channels[c].gauge_length_nominal);
            REQUIRE(back[c].gauge_offset == channels[c].gauge_offset);
            REQUIRE(back[c].arc_length == channels[c].arc_length);
            REQUIRE(back[c].anchor == channels[c].anchor);
        }
        std::remove(file.c_str());
        rmdir(outdir.c_str());
    }
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();
    const char* device_str = std::getenv("SEMSWS_TEST_DEVICE");
    mfem::Device device(device_str ? device_str : "cpu");

    Test3DCubic();
    Test2DCurved();
    TestAContrast();
    TestHdf5RoundTrip();
    if (g_rank == 0) { std::printf("das_record_mpi_test: OK\n"); }
    return 0;
}
