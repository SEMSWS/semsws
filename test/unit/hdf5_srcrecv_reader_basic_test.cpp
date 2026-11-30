// SPDX-License-Identifier: GPL-3.0-or-later
// hdf5_srcrecv_reader_basic_test — the stations of an observation file.
//
// A shot records at the stations its records name, each the keys it has a
// record of; a shot with no records (a forward run's input) records at every
// station with the run's receivers.type. A cc-only shot (cc_pair) records at
// the stations its pairs name, each the keys its pairs correlate. A file that is not 4.x, or a
// description not yet placed, is refused.

#include "config/HDF5SourceReceiverReader.hpp"

#include <hdf5.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "HDF5FixtureWriter.hpp"
#include "Require.hpp"

namespace {

using namespace sem_test;
using SEM::HDF5SourceReceiverReader;

template <typename F>
bool Refuses(F&& fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

const SEM::ReceiverConfig::SingleReceiver& Named(const SEM::ReceiverConfig::Config& c,
                                                 const std::string& name) {
    for (const auto& r : c.receivers) { if (r.name == name) { return r; } }
    REQUIRE(!"no such station");
    return c.receivers.front();
}

void TestStationsRecordWhatTheirRecordsAre() {
    const std::string p = MakeTempH5Path("srb_records");
    PathGuard g{p};
    WriteFixture(p, MakeBasic2DSpec());
    const auto cfg = HDF5SourceReceiverReader::ReadReceivers(p, 0, {"DISP"}, 2);
    REQUIRE(cfg.receivers.size() == 3);
    const auto& r1 = Named(cfg, "R0001");
    REQUIRE(r1.location.size() == 2 && r1.location[0] == 10.0 && r1.location[1] == 20.0);
    REQUIRE((r1.types == std::vector<std::string>{"PS", "VEL"}));
    REQUIRE((Named(cfg, "R0002").types == std::vector<std::string>{"VEL"}));
    REQUIRE((Named(cfg, "R0003").types == std::vector<std::string>{"PS"}));
}

void TestAShotWithoutRecordsTakesTheRunsTypes() {
    FixtureSpec spec = MakeBasic2DSpec();
    for (auto& r : spec.receivers) { r.pressure.clear(); r.velocity.clear(); }
    const std::string p = MakeTempH5Path("srb_default");
    PathGuard g{p};
    WriteFixture(p, spec);
    const auto cfg = HDF5SourceReceiverReader::ReadReceivers(p, 0, {"VEL", "DISP"}, 2);
    REQUIRE(cfg.receivers.size() == 3);
    for (const auto& r : cfg.receivers) {
        REQUIRE((r.types == std::vector<std::string>{"VEL", "DISP"}));
    }
    // Without them nothing says what to record.
    REQUIRE(Refuses([&] { HDF5SourceReceiverReader::ReadReceivers(p, 0, {}, 2); }));
}

void TestACcOnlyShotRecordsWhatItsPairsCorrelate() {
    // cc_pair's observed data are the pairs alone: the shot has no records,
    // and the stations and keys come from the pairs' a/b sides.
    FixtureSpec spec = MakeBasic2DSpec();
    for (auto& r : spec.receivers) { r.pressure.clear(); r.velocity.clear(); }
    spec.cc.present = true;
    spec.cc.endpoints = {{"R0001", "PS", 0}, {"R0002", "VEL", 1}, {"R0001", "VEL", 0}};
    spec.cc.pairs = {{0, 1}, {2, 1}};
    spec.cc.cc.assign(spec.cc.pairs.size() * static_cast<size_t>(2 * spec.n_samples - 1), 0.5f);
    const std::string p = MakeTempH5Path("srb_cc_only");
    PathGuard g{p};
    WriteFixture(p, spec);
    const auto cfg = HDF5SourceReceiverReader::ReadReceivers(p, 0, {}, 2);
    REQUIRE(cfg.receivers.size() == 2);
    REQUIRE((Named(cfg, "R0001").types == std::vector<std::string>{"PS", "VEL"}));
    REQUIRE((Named(cfg, "R0002").types == std::vector<std::string>{"VEL"}));
}

void TestWhatIsNotAPlacedObservationFileIsRefused() {
    {
        FixtureSpec spec = MakeBasic2DSpec();
        spec.override_format_version = "3.0";
        const std::string p = MakeTempH5Path("srb_v3");
        PathGuard g{p};
        WriteFixture(p, spec);
        REQUIRE(!HDF5SourceReceiverReader::IsObservationFile(p));
        REQUIRE(Refuses([&] { HDF5SourceReceiverReader::ReadReceivers(p, 0, {"VEL"}, 2); }));
    }
    {
        const std::string p = MakeTempH5Path("srb_unplaced");
        PathGuard g{p};
        WriteFixture(p, MakeBasic2DSpec());
        hid_t f = H5Fopen(p.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        H5Ldelete(f, "receivers", H5P_DEFAULT);
        H5Fclose(f);
        REQUIRE(HDF5SourceReceiverReader::IsObservationFile(p));
        REQUIRE(Refuses([&] { HDF5SourceReceiverReader::ReadReceivers(p, 0, {"VEL"}, 2); }));
    }
}

}  // namespace

int main() {
    TestStationsRecordWhatTheirRecordsAre();
    TestAShotWithoutRecordsTakesTheRunsTypes();
    TestACcOnlyShotRecordsWhatItsPairsCorrelate();
    TestWhatIsNotAPlacedObservationFileIsRefused();
    std::printf("hdf5_srcrecv_reader_basic_test: OK\n");
    return 0;
}
