// SPDX-License-Identifier: GPL-3.0-or-later
// material_node_shared_grid_test.cpp — a geographic model read once per node.
//
// ReadOncePerNode has the node's first rank read the file and every rank of
// the node build its table over one shared window. The model has to be the
// one a rank's own read gives, to the bit, at every rank count; and a file the
// reading rank refuses has to be refused on every rank with the same message,
// since a rank left waiting for values that never come hangs the run.

#include "material/GeographicModelCoefficient.hpp"

#include "geo/CartesianGrid.hpp"
#include "geo/GeoCoords.hpp"
#include "geo/GeographicGrid.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "Require.hpp"

using namespace SEM;

namespace {

/// The test's own files, one set per rank count: ctest runs the counts side by
/// side in one directory, and the first to finish removes its files.
std::string File(const std::string& what) {
    return "node_shared_grid_" + what + "_np"
           + std::to_string(mfem::Mpi::WorldSize()) + ".txt";
}

void WriteFiles() {
    std::ofstream out(File("model"));
    out << "columns lon lat depth vp vs rho qkappa qmu\n";
    for (int i = 0; i < 7; i++) {
        for (int j = 0; j < 5; j++) {
            for (int k = 0; k < 4; k++) {
                const double lon = 125.0 + 2.0 * i;
                const double lat = 25.0 + 3.0 * j;
                const double depth = 50000.0 * k;
                out << lon << " " << lat << " " << depth << " "
                    << 8000.0 + 0.001 * depth + 7.0 * i - 3.0 * j << " "
                    << 4500.0 + 0.0005 * depth + 2.0 * j << " "
                    << 3300.0 + 0.0001 * depth + i << " 1000 300\n";
            }
        }
    }
    std::ofstream box(File("box"));
    box << "columns x y z vp vs rho\n";
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 4; j++) {
            for (int k = 0; k < 3; k++) {
                box << 100.0 * i << " " << 150.0 * j << " " << -200.0 * k << " "
                    << 3000.0 + 11.0 * i - 5.0 * j + 3.0 * k << " "
                    << 1700.0 + 2.0 * j << " " << 2400.0 + k << "\n";
            }
        }
    }
    // A vs above vp: the load refuses it, on the reading rank only.
    std::ofstream broken(File("broken"));
    broken << "columns lon lat depth vp vs rho\n"
              "0 0 0 4000 4500 3000\n"
              "1 0 0 4000 2000 3000\n";
}

Geo::GeographicGridOptions Shared() {
    Geo::GeographicGridOptions options;
    options.source = ReadOncePerNode(MPI_COMM_WORLD);
    return options;
}

void TestTheSharedModelIsTheModel() {
    const Geo::GeographicGrid own(File("model"));
    const Geo::GeographicGrid shared(File("model"), Shared());

    REQUIRE(shared.Table().PointCount() == own.Table().PointCount());
    REQUIRE(shared.HasQmu() && shared.HasVs());
    REQUIRE(shared.WestEdge() == own.WestEdge());
    REQUIRE(shared.EastEdge() == own.EastEdge());
    REQUIRE(shared.DeepestDepth() == own.DeepestDepth());
    REQUIRE(shared.Warnings() == own.Warnings());

    // Different points on different ranks, as a partition asks them.
    const int rank = mfem::Mpi::WorldRank();
    for (int n = 0; n < 200; n++) {
        const double lon = 124.0 + 0.071 * (n + 13 * rank);
        const double lat = 24.0 + 0.087 * n;
        const double depth = -2000.0 + 1700.0 * n;
        const Geo::GeographicSample a =
            own.At(Geo::Latitude::Geographic(lat), lon, depth);
        const Geo::GeographicSample b =
            shared.At(Geo::Latitude::Geographic(lat), lon, depth);
        REQUIRE(a.vp == b.vp);
        REQUIRE(a.vs == b.vs);
        REQUIRE(a.rho == b.rho);
        REQUIRE(a.qkappa == b.qkappa);
        REQUIRE(a.qmu == b.qmu);
        REQUIRE(a.miss == b.miss);
    }
}

/// A box model shares the same way, through CartesianGrid's source.
void TestTheSharedBoxIsTheBox() {
    const Geo::CartesianGrid own(File("box"));
    const Geo::CartesianGrid shared(File("box"), ReadOncePerNode(MPI_COMM_WORLD));
    REQUIRE(shared.Dimension() == own.Dimension());
    REQUIRE(shared.Warnings() == own.Warnings());
    const int rank = mfem::Mpi::WorldRank();
    for (int n = 0; n < 200; n++) {
        const double x[3] = {-20.0 + 2.9 * n + rank, 3.1 * n, -1.7 * n};
        double a[Geo::kCartesianFields], b[Geo::kCartesianFields];
        const Geo::ColumnTableMiss ma = own.ValueAt(x, a);
        const Geo::ColumnTableMiss mb = shared.ValueAt(x, b);
        REQUIRE(ma.axis == mb.axis);
        for (int f = 0; f < own.Table().FieldCount(); f++) { REQUIRE(a[f] == b[f]); }
    }
}

void TestARefusalReachesEveryRank() {
    std::string own_message;
    try {
        const Geo::GeographicGrid own(File("broken"));
    } catch (const std::invalid_argument& err) {
        own_message = err.what();
    }
    REQUIRE(!own_message.empty());

    std::string shared_message;
    try {
        const Geo::GeographicGrid shared(File("broken"), Shared());
    } catch (const std::invalid_argument& err) {
        shared_message = err.what();
    }
    REQUIRE(shared_message == own_message);

    std::string missing;
    try {
        const Geo::GeographicGrid shared("node_shared_grid_absent.txt", Shared());
    } catch (const std::invalid_argument& err) {
        missing = err.what();
    }
    REQUIRE(missing.find("cannot be opened") != std::string::npos);
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    if (mfem::Mpi::Root()) { WriteFiles(); }
    MPI_Barrier(MPI_COMM_WORLD);

    TestTheSharedModelIsTheModel();
    TestTheSharedBoxIsTheBox();
    TestARefusalReachesEveryRank();

    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) {
        // Still there, so nothing beside this run wrote or removed them.
        for (const char* what : {"model", "broken", "box"}) {
            REQUIRE(std::remove(File(what).c_str()) == 0);
        }
        std::printf("node-shared geographic model: %d rank(s), same model, "
                    "same refusals\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
