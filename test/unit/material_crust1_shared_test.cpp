// SPDX-License-Identifier: GPL-3.0-or-later
// material_crust1_shared_test.cpp — CRUST1.0 read on one rank, once.
//
// GeographicModelCache::Crust1 has the comm's first rank read and thin the
// four tables, and every rank of a node looks up in one shared copy of the
// parsed cells. Every rank's model has
// to be the one its own read gives, to the bit, at every rank count; a second
// band asking for the same tables has to get the same model back rather than a
// second read; and a directory the reading rank cannot read has to be refused
// on every rank with the reader's message, since a rank left waiting for cells
// that never come hangs the run.
//
// The tables are made up here, in the published layout (64800 lines of nine
// numbers, north to south), so the test needs no fetched data.

#include "material/GeographicModelCoefficient.hpp"

#include "geo/Crust1Model.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

#include "Require.hpp"

using namespace SEM;

namespace {

/// One directory per rank count: ctest runs the counts side by side.
std::string Directory() {
    return "crust1_shared_np" + std::to_string(mfem::Mpi::WorldSize());
}

/// Four tables with a crust that varies from cell to cell, sediment that is
/// thinner than the threshold in some cells and thicker in others, and
/// absent layers written as equal boundaries.
void WriteTables() {
    std::filesystem::create_directories(Directory());
    const char* names[4] = {"bnds", "vp", "vs", "rho"};
    std::ofstream out[4];
    for (int t = 0; t < 4; t++) {
        out[t].open(Directory() + "/crust1." + names[t]);
        out[t].precision(6);
    }
    for (int j = 0; j < Geo::Crust1Model::kNumLat; j++) {
        for (int i = 0; i < Geo::Crust1Model::kNumLon; i++) {
            const double s = 0.001 * ((7 * i + 13 * j) % 97);
            const double surface = -4.0 + 0.02 * ((i + 3 * j) % 300);
            const double sediment = (i + j) % 3 == 0 ? 0.0 : 0.5 + 3.0 * s;
            const double top[9] = {0.0, surface, surface,
                                   surface - 0.4 * sediment,
                                   surface - 0.7 * sediment,
                                   surface - sediment,
                                   surface - sediment - 8.0 - 10.0 * s,
                                   surface - sediment - 18.0 - 15.0 * s,
                                   surface - sediment - 30.0 - 20.0 * s};
            for (int k = 0; k < 9; k++) {
                out[0] << top[k] << (k < 8 ? " " : "\n");
                out[1] << 1.5 + 0.8 * k + s << (k < 8 ? " " : "\n");
                out[2] << (k == 0 ? 0.0 : 0.3 + 0.5 * k + s)
                       << (k < 8 ? " " : "\n");
                out[3] << 1.02 + 0.25 * k + s << (k < 8 ? " " : "\n");
            }
        }
    }
}

constexpr std::size_t kCellBytes = sizeof(Geo::Crust1Cell) *
                                   Geo::Crust1Model::kNumLat * Geo::Crust1Model::kNumLon;

void RequireSameCells(const Geo::Crust1Model& a, const Geo::Crust1Model& b) {
    REQUIRE(std::memcmp(a.Cells(), b.Cells(), kCellBytes) == 0);
}

void TestTheSharedModelIsTheModel() {
    for (const double threshold : {0.0, 2000.0}) {
        Geo::Crust1ModelOptions options;
        options.min_sediment_thickness = threshold;
        const Geo::Crust1Model own(Directory(), options);

        GeographicModelCache cache(MPI_COMM_WORLD);
        const auto shared = cache.Crust1(Directory(), options);
        REQUIRE(shared != nullptr);
        REQUIRE(shared->Directory() == Directory());
        RequireSameCells(own, *shared);

        // Different points on different ranks, as a partition asks them.
        const int rank = mfem::Mpi::WorldRank();
        for (int n = 0; n < 300; n++) {
            const double lat = -89.9 + 0.61 * n;
            const double lon = -181.0 + 1.23 * n + 0.37 * rank;
            const double elevation = 2000.0 - 170.0 * n;
            const Geo::Crust1Sample a = own.At(lat, lon, elevation);
            const Geo::Crust1Sample b = shared->At(lat, lon, elevation);
            REQUIRE(a.found == b.found);
            REQUIRE(a.layer == b.layer);
            REQUIRE(a.vp == b.vp);
            REQUIRE(a.vs == b.vs);
            REQUIRE(a.rho == b.rho);
            REQUIRE(own.MohoElevation(lat, lon) == shared->MohoElevation(lat, lon));
        }
    }
}

/// A second band asking for the same tables gets the same model; another
/// threshold is another model, since the thinning is done on the cells.
void TestOneReadPerTables() {
    GeographicModelCache cache(MPI_COMM_WORLD);
    Geo::Crust1ModelOptions thin;
    thin.min_sediment_thickness = 2000.0;
    Geo::Crust1ModelOptions raw;
    raw.min_sediment_thickness = 0.0;
    const auto first = cache.Crust1(Directory(), thin);
    const auto again = cache.Crust1(Directory(), thin);
    const auto other = cache.Crust1(Directory(), raw);
    REQUIRE(first.get() == again.get());
    REQUIRE(other.get() != first.get());
    REQUIRE(std::memcmp(first->Cells(), other->Cells(), kCellBytes) != 0);
}

void TestARefusalReachesEveryRank() {
    const std::string absent = Directory() + "_absent";
    std::string own_message;
    try {
        const Geo::Crust1Model own(absent);
    } catch (const std::runtime_error& err) {
        own_message = err.what();
    }
    REQUIRE(!own_message.empty());

    std::string shared_message;
    try {
        GeographicModelCache cache(MPI_COMM_WORLD);
        cache.Crust1(absent, Geo::Crust1ModelOptions());
    } catch (const std::runtime_error& err) {
        shared_message = err.what();
    }
    REQUIRE(shared_message == own_message);
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    if (mfem::Mpi::Root()) { WriteTables(); }
    MPI_Barrier(MPI_COMM_WORLD);

    TestTheSharedModelIsTheModel();
    TestOneReadPerTables();
    TestARefusalReachesEveryRank();

    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) {
        REQUIRE(std::filesystem::remove_all(Directory()) == 5);
        std::printf("CRUST1.0 read once: %d rank(s), same cells, one read per "
                    "tables, same refusal\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
