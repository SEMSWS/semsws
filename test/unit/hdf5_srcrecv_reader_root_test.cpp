// SPDX-License-Identifier: GPL-3.0-or-later
// hdf5_srcrecv_reader_root_test.cpp — an observation file read on rank 0 only.
//
// ReadSourcesOnRoot and ReadReceiversOnRoot open the file on rank 0 and send
// the other ranks what every rank needs to locate the points: all of the
// geometry, none of the time functions. Every rank has to end up with the
// geometry rank 0 read, to the bit, and only rank 0 with the samples.

#include "config/HDF5SourceReceiverReader.hpp"

#include <hdf5.h>
#include <mfem.hpp>

#include <cstdio>
#include <string>
#include <vector>

#include "HDF5FixtureWriter.hpp"
#include "Require.hpp"

namespace {

/// The test's own file, one per rank count: ctest runs the counts side by side
/// in one directory, and the first to finish removes it.
std::string Path() {
    return "hdf5_srcrecv_reader_root_test_np"
           + std::to_string(mfem::Mpi::WorldSize()) + ".h5";
}
const int kSamples = 12;

/// Two forces with ramps for time functions and three stations, in 2D, shot 3.
void WriteBundle() {
    sem_test::FixtureSpec spec;
    spec.space_dim = 2;
    spec.n_samples = kSamples;
    spec.shot_id = 3;
    for (int k = 1; k <= 3; k++) {
        sem_test::ReceiverSpec r;
        r.name = "R000" + std::to_string(k);
        r.position = {10.0 * k, 1.0 / 3.0 + k};
        spec.receivers.push_back(r);
    }
    for (int k = 1; k <= 2; k++) {
        sem_test::SourceSpec src;
        src.position = {100.0 * k, 0.1 + k};
        src.f = {0.0, -1.0};
        for (int i = 0; i < kSamples; i++) { src.stf.push_back(0.5 * i * k); }
        spec.sources.push_back(src);
    }
    sem_test::WriteFixture(Path(), spec);
}

void TestSources() {
    const SEM::HDF5SourceCatalog own =
        SEM::HDF5SourceReceiverReader::ReadSources(Path(), 3, 2);
    const SEM::HDF5SourceCatalog cat =
        SEM::HDF5SourceReceiverReader::ReadSourcesOnRoot(Path(), 3, 2, MPI_COMM_WORLD);

    REQUIRE(cat.n_samples == own.n_samples);
    REQUIRE(cat.dt == own.dt);
    REQUIRE(cat.t0 == own.t0);
    REQUIRE(cat.space_dim == own.space_dim);
    REQUIRE(cat.sources.size() == own.sources.size());
    for (size_t i = 0; i < own.sources.size(); i++) {
        const SEM::HDF5SourceEntry& a = own.sources[i];
        const SEM::HDF5SourceEntry& b = cat.sources[i];
        REQUIRE(b.id == a.id);
        REQUIRE(b.label == a.label);
        REQUIRE(b.type == a.type);
        REQUIRE(b.position == a.position);
        REQUIRE(b.direction == a.direction);
        REQUIRE(b.moment_tensor == a.moment_tensor);
        REQUIRE(b.has_height_above_boundary == a.has_height_above_boundary);
        // Flagged on every rank, so that all of them agree what is still to
        // be sent; the samples themselves only where they were read.
        REQUIRE(b.stf_on_root);
        if (mfem::Mpi::Root()) {
            REQUIRE(b.stf == a.stf);
        } else {
            REQUIRE(b.stf.empty());
        }
    }
}

void TestReceivers() {
    const SEM::ReceiverConfig::Config own =
        SEM::HDF5SourceReceiverReader::ReadReceivers(Path(), 3, {"VEL", "DISP"}, 2);
    const SEM::ReceiverConfig::Config rc =
        SEM::HDF5SourceReceiverReader::ReadReceiversOnRoot(Path(), 3, {"VEL", "DISP"},
                                                           2, MPI_COMM_WORLD);
    REQUIRE(rc.output_format == own.output_format);
    REQUIRE(rc.receivers.size() == own.receivers.size());
    for (size_t i = 0; i < own.receivers.size(); i++) {
        REQUIRE(rc.receivers[i].name == own.receivers[i].name);
        REQUIRE(rc.receivers[i].location == own.receivers[i].location);
        REQUIRE(rc.receivers[i].types == own.receivers[i].types);
        REQUIRE(rc.receivers[i].weight == own.receivers[i].weight);
        REQUIRE(rc.receivers[i].has_height_above_boundary ==
                own.receivers[i].has_height_above_boundary);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    if (mfem::Mpi::Root()) { WriteBundle(); }
    MPI_Barrier(MPI_COMM_WORLD);

    TestSources();
    TestReceivers();

    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) {
        std::remove(Path().c_str());
        std::printf("bundle read on rank 0 of %d: same geometry everywhere, "
                    "samples on rank 0 only\n", mfem::Mpi::WorldSize());
    }
    return 0;
}
