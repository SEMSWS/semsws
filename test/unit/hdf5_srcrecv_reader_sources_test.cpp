// SPDX-License-Identifier: GPL-3.0-or-later
// hdf5_srcrecv_reader_sources_test — the sources of an observation file.
//
// A force carries `f` (its direction and amplitude), a moment tensor `m` in
// the mesh's axes, a pressure source neither; every source its STF on its own
// grid and the position make_observation placed it at. What is missing or
// inconsistent is refused.

#include "config/HDF5SourceReceiverReader.hpp"

#include <hdf5.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "HDF5FixtureWriter.hpp"
#include "Require.hpp"

namespace {

using namespace sem_test;
using SEM::HDF5SourceReceiverReader;
using SEM::real_t;

template <typename F>
bool Refuses(F&& fn) {
    try { fn(); } catch (const std::exception&) { return true; }
    return false;
}

FixtureSpec Spec(int dim) {
    FixtureSpec s;
    s.space_dim = dim;
    s.n_samples = 8;
    ReceiverSpec r;
    r.name = "R0001";
    r.position.assign(dim, 1.0);
    s.receivers.push_back(r);
    SourceSpec force;
    force.type = "force";
    force.position.assign(dim, 5.0);
    force.f.assign(dim, 0.0);
    force.f[dim - 1] = -2.0;
    force.stf = {0, 1, 2, 3, 4, 5, 6, 7};
    SourceSpec pressure;
    pressure.type = "pressure";
    pressure.position.assign(dim, 7.0);
    pressure.stf = {1, 1, 1, 1};
    pressure.stf_dt = 2e-3;
    pressure.stf_t0 = -1e-3;
    SourceSpec mt;
    mt.type = "moment_tensor";
    mt.position.assign(dim, 9.0);
    mt.m = dim == 2 ? std::vector<double>{1, 2, 3} : std::vector<double>{1, 2, 3, 4, 5, 6};
    mt.stf = {0, 0, 1, 0, 0, 0, 0, 0};
    s.sources = {force, pressure, mt};
    return s;
}

SEM::HDF5SourceCatalog Read(const FixtureSpec& spec, const char* tag) {
    const std::string p = MakeTempH5Path(tag);
    PathGuard g{p};
    WriteFixture(p, spec);
    return HDF5SourceReceiverReader::ReadSources(p, 0, spec.space_dim);
}

bool RefusesToRead(const FixtureSpec& spec, const char* tag) {
    return Refuses([&] { Read(spec, tag); });
}

void TestEveryKind(int dim) {
    const SEM::HDF5SourceCatalog cat = Read(Spec(dim), "srs_ok");
    REQUIRE(cat.space_dim == dim && cat.n_samples == 8);
    REQUIRE(cat.sources.size() == 3);
    const auto& f = cat.sources[0];
    REQUIRE(f.id == 1 && f.type == "force");
    REQUIRE(f.position == std::vector<real_t>(dim, real_t(5.0)));
    REQUIRE(f.direction[dim - 1] == real_t(-2.0));       // amplitude and direction
    REQUIRE(f.stf.size() == 8 && f.stf[7] == real_t(7.0));
    REQUIRE(f.stf_dt == real_t(1e-3));
    const auto& p = cat.sources[1];
    REQUIRE(p.type == "pressure" && p.stf.size() == 4);
    REQUIRE(p.stf_dt == real_t(2e-3) && p.stf_t0 == real_t(-1e-3));   // its own grid
    const auto& m = cat.sources[2];
    REQUIRE(m.type == "moment_tensor");
    REQUIRE(m.moment_tensor.size() == (dim == 2 ? 3u : 6u) && m.moment_tensor[2] == real_t(3.0));
}

void TestWhatIsRefused() {
    {   // a source make_observation did not place
        FixtureSpec s = Spec(2); s.sources[0].placed = false;
        REQUIRE(RefusesToRead(s, "srs_unplaced"));
    }
    {   // a force whose f is not a vector of the run
        FixtureSpec s = Spec(2); s.sources[0].f = {1, 2, 3};
        REQUIRE(RefusesToRead(s, "srs_fsize"));
    }
    {   // a type the solver does not have
        FixtureSpec s = Spec(2); s.sources[1].type = "explosion";
        REQUIRE(RefusesToRead(s, "srs_type"));
    }
    {   // a file of another dimension
        const FixtureSpec s = Spec(3);
        const std::string p = MakeTempH5Path("srs_dim");
        PathGuard g{p};
        WriteFixture(p, s);
        REQUIRE(Refuses([&] { HDF5SourceReceiverReader::ReadSources(p, 0, 2); }));
    }
    {   // a shot with no source
        FixtureSpec s = Spec(2); s.sources.clear();
        REQUIRE(RefusesToRead(s, "srs_none"));
    }
}

}  // namespace

int main() {
    TestEveryKind(2);
    TestEveryKind(3);
    TestWhatIsRefused();
    std::printf("hdf5_srcrecv_reader_sources_test: OK\n");
    return 0;
}
