// SPDX-License-Identifier: GPL-3.0-or-later
// receiver_zne_hdf5_test — `receivers.output.frame: zne` reaches HDF5 output.
//
// HDF5 rotates into up/north/east as the ASCII writer does, and says which
// frame it wrote in `@frame` on each vector channel. Checked here:
//   1. the HDF5 traces are the recorded vectors projected on the station's
//      up/north/east, worked out independently from Geo::FrameAt;
//   2. they are the same numbers the ASCII writer puts out for the same run;
//   3. with the default frame nothing is rotated and `@frame` says cartesian.
//
// The mesh is a cube off the origin so that every station has a different
// up, and the receivers spread over it so that ownership splits across ranks
// and the HDF5 path exercises the gather.

#include "geo/GeoCoords.hpp"
#include "config/H5Read.hpp"
#include "config/ObservationSchema.hpp"
#include "srcrecv/Receiver.hpp"

#include <hdf5.h>
#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using mfem::ParFiniteElementSpace;
using mfem::ParMesh;
using mfem::Vector;

namespace fs = std::filesystem;

namespace {

const int kNt = 16;
const int kNumReceivers = 6;

void ShiftOffOrigin(const Vector& x, Vector& y) {
    y.SetSize(3);
    y(0) = x(0) + 0.4;
    y(1) = x(1) - 1.3;
    y(2) = x(2) + 0.6;
}

Vector StationPosition(int i) {
    Vector p(3);
    p(0) = 0.47 + 0.15 * i;
    p(1) = -1.21 + 0.13 * ((i * 4) % kNumReceivers);
    p(2) = 0.69 + 0.11 * ((i * 5) % kNumReceivers);
    return p;
}

std::string StationName(int i) {
    char name[16];
    std::snprintf(name, sizeof(name), "R%04d", i + 1);
    return name;
}

// The recorded vector: distinct per station, step and axis.
real_t Recorded(int station, int step, int comp) {
    return static_cast<real_t>((comp + 1) * std::sin(0.37 * step + station) +
                               0.25 * comp);
}

// What a zne writer has to produce, from the definition rather than the code.
double Rotated(int station, int step, int comp) {
    const Vector p = StationPosition(station);
    const Geo::LocalFrame f = Geo::FrameAt(Geo::Point3{p(0), p(1), p(2)});
    const Geo::Point3 v{Recorded(station, step, 0), Recorded(station, step, 1),
                        Recorded(station, step, 2)};
    const Geo::Point3& axis = comp == 0 ? f.up : (comp == 1 ? f.north : f.east);
    return Geo::Dot(v, axis);
}


fs::path OnlyFileWithExtension(const fs::path& dir, const std::string& ext) {
    fs::path found;
    int n = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        if (e.path().extension() == ext) { found = e.path(); n++; }
    }
    REQUIRE(n == 1);
    return found;
}

// One ASCII trace: the file whose name starts "<station>_<component>_".
std::vector<double> ReadAsciiTrace(const fs::path& dir, const std::string& station,
                                   const std::string& comp) {
    const std::string prefix = station + "_" + comp + "_";
    std::vector<double> values;
    int files = 0;
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string name = e.path().filename().string();
        if (name.rfind(prefix, 0) != 0 || e.path().extension() != ".d") {
            continue;
        }
        files++;
        std::ifstream in(e.path());
        double t = 0.0, v = 0.0;
        while (in >> t >> v) { values.push_back(v); }
    }
    REQUIRE(files == 1);
    return values;
}

void RunOnce(ParFiniteElementSpace& fes, bool zne, const fs::path& dir) {
    MPI_Comm comm = MPI_COMM_WORLD;
    if (mfem::Mpi::Root()) {
        fs::remove_all(dir);
        fs::create_directories(dir);
    }
    MPI_Barrier(comm);

    ReceiverArray receivers(fes, comm, DomainType::Solid);
    for (int i = 0; i < kNumReceivers; ++i) {
        receivers.AddReceiver(StationName(i), StationPosition(i),
                              ReceiverType::Displacement);
    }
    receivers.Setup(kNt, 1.0e-2);

    auto& all = receivers.GetAllReceivers();
    const auto entry = all.find(ReceiverType::Displacement);
    REQUIRE(entry != all.end());
    int n_local = 0;
    for (auto& rec : entry->second) {
        if (!rec.IsLocal()) { continue; }
        n_local++;
        REQUIRE(rec.NumComponents() == 3);
        // Named R0001.. in the order added; the name is the identity.
        const int station = std::stoi(rec.Name().substr(1)) - 1;
        for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < kNt; ++t) { rec.Data()(t, c) = Recorded(station, t, c); }
        }
    }
    int n_total = 0;
    MPI_Allreduce(&n_local, &n_total, 1, MPI_INT, MPI_SUM, comm);
    REQUIRE(n_total == kNumReceivers);

    receivers.SetOutputFrameZNE(zne);
    receivers.SetOutputConfig(std::vector<std::string>{"ascii", "hdf5"},
                              dir.string(), "seismograms");
    receivers.Save(0);
    MPI_Barrier(comm);
    if (!mfem::Mpi::Root()) { return; }

    const fs::path h5 = OnlyFileWithExtension(dir, ".h5");
    hid_t file = H5Fopen(h5.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    const char* names_zne[3] = {"z", "n", "e"};
    const char* names_xyz[3] = {"x", "y", "z"};
    double worst_h5 = 0.0, worst_ascii = 0.0;
    namespace OS = ObservationSchema;
    const std::string key = std::string(OS::kGroupShots) + "/0/" + OS::kGroupData + "/DISP";
    hid_t kg = H5Gopen2(file, key.c_str(), H5P_DEFAULT);
    REQUIRE(kg >= 0);
    const std::vector<std::string> names = H5Read::Texts(kg, OS::kDatasetName);
    // Each row says whether it is up/north/east.
    std::vector<long long> flags(names.size(), 0);
    if (H5Read::Has(kg, OS::kDatasetZne)) { flags = H5Read::Longs(kg, OS::kDatasetZne); }
    hid_t ds = H5Dopen2(kg, OS::kDatasetData, H5P_DEFAULT);
    REQUIRE(ds >= 0);
    std::vector<float> traces(names.size() * 3 * kNt);
    REQUIRE(H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, traces.data()) >= 0);
    H5Dclose(ds);
    H5Gclose(kg);
    for (int i = 0; i < kNumReceivers; ++i) {
        size_t row = names.size();
        for (size_t k = 0; k < names.size(); ++k) {
            if (names[k] == StationName(i)) { row = k; }
        }
        REQUIRE(row < names.size());
        REQUIRE((flags[row] != 0) == zne);
        const float* buf = traces.data() + row * 3 * kNt;

        for (int c = 0; c < 3; ++c) {
            const std::vector<double> ascii = ReadAsciiTrace(
                dir, StationName(i), zne ? names_zne[c] : names_xyz[c]);
            REQUIRE(static_cast<int>(ascii.size()) == kNt);
            for (int t = 0; t < kNt; ++t) {
                const double want = zne ? Rotated(i, t, c)
                                        : static_cast<double>(Recorded(i, t, c));
                const double got = buf[c * kNt + t];
                worst_h5 = std::max(worst_h5, std::fabs(got - want));
                // Both writers round the same rotation; HDF5 stores float.
                worst_ascii = std::max(worst_ascii, std::fabs(got - ascii[t]));
            }
        }
    }
    H5Fclose(file);
    std::printf("frame %s: |hdf5 - expected| %.3g, |hdf5 - ascii| %.3g\n",
                zne ? "zne" : "cartesian", worst_h5, worst_ascii);
    // Traces are O(1); float storage keeps about seven digits of them.
    REQUIRE(worst_h5 < 1.0e-5);
    REQUIRE(worst_ascii < 1.0e-5);
    // Rotation actually happened: an up/north/east trace of a station off
    // every axis is not its x/y/z trace.
    if (zne) {
        double moved = 0.0;
        for (int t = 0; t < kNt; ++t) {
            moved = std::max(moved, std::fabs(Rotated(0, t, 0) - Recorded(0, t, 0)));
        }
        REQUIRE(moved > 1.0e-2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();

    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
        4, 4, 4, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0);
    serial.Transform(ShiftOffOrigin);
    ParMesh mesh(MPI_COMM_WORLD, serial);
    serial.Clear();
    mfem::H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
    ParFiniteElementSpace fes(&mesh, &fec, 3);

    // Per rank count, so the np 1/2/4 registrations can run side by side.
    const fs::path base = "receiver_zne_hdf5_out_np" +
                          std::to_string(mfem::Mpi::WorldSize());
    RunOnce(fes, true, base / "zne");
    RunOnce(fes, false, base / "cartesian");

    MPI_Barrier(MPI_COMM_WORLD);
    if (mfem::Mpi::Root()) { fs::remove_all(base); }
    return 0;
}
