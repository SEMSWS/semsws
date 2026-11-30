// SPDX-License-Identifier: GPL-3.0-or-later
// receiver_record_mpi_test — ReceiverArray::Record stores, at every step it is
// given, the sample the per-receiver interpolation forms:
//   sum_k field[vdof_k] * shape_k, per component, minus that for pressure,
//   times the SI unit of the field's derivative order.
//
// To the sum's rounding (see Matches): the reference below is the loop the
// host path used before recording was packed into one forall, and a compiler
// contracts the two into FMAs differently, so in single precision they can be
// one unit in the last place apart. A sample stored at the wrong step, or not
// stored, is off by the sample itself and fails; a step never recorded must
// be exactly zero.
//
// The recordings that matter are the ones that do not run 0, 1, ..., nt-1 in
// one go:
//   - from a non-zero step after ResetData, as a recording resumed at a
//     checkpoint does: the samples belong at the steps given, and the
//     steps before stay zero;
//   - with a flush in the middle, as the adjoint does before reading the
//     traces, then more recording;
//   - in an order that is not increasing;
// each with a device buffer that holds every step and one that wraps (3 steps
// for 11), so a buffer flushed because it is full is in it too.
//
// The device path is the one a GPU takes. Run with SEMSWS_TEST_DEVICE=debug,
// mfem's debug device takes it on the host; ctest runs both.

#include "srcrecv/Receiver.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace SEM;
using mfem::ParFiniteElementSpace;
using mfem::ParGridFunction;
using mfem::ParMesh;
using mfem::Vector;

static int g_rank = 0;

#include "Require.hpp"

namespace {

constexpr int kNt = 11;
constexpr real_t kFieldUnit = 2.5;
constexpr real_t kTimeUnit = 0.5;

// A distinct value per (field, step, dof), cheap to reproduce: which of u,
// udot, udot2 it is, the step it is at, and the local dof.
real_t FieldValue(int which, int step, int dof) {
    return static_cast<real_t>(
        std::sin(0.37 * dof + 0.11 * step + 1.3 * which) + 0.25 * which);
}

struct Fields {
    std::unique_ptr<ParGridFunction> u, v, a;
    explicit Fields(ParFiniteElementSpace& fes)
        : u(new ParGridFunction(&fes)), v(new ParGridFunction(&fes)),
          a(new ParGridFunction(&fes)) {}
    ParGridFunction* Get(int which) const {
        return which == 0 ? u.get() : which == 1 ? v.get() : a.get();
    }
    // Written on the host each step, as a solver step leaves the device copy
    // the one that is current, so Record has to read the field it is given.
    void Set(int step) {
        for (int which = 0; which < 3; ++which) {
            ParGridFunction& g = *Get(which);
            real_t* h = g.HostWrite();
            for (int i = 0; i < g.Size(); ++i) { h[i] = FieldValue(which, step, i); }
        }
    }
};

int FieldOf(ReceiverType type) {
    switch (type) {
        case ReceiverType::Displacement: return 0;
        case ReceiverType::Velocity: return 1;
        default: return 2;
    }
}

// The per-receiver host loop recording used before it was packed: the
// reference every stored sample is held to. `magnitude`, when given, receives
// the sum of |terms|, the scale its rounding is measured against.
real_t Reference(const ReceiverData& rec, int step, int comp,
                 double* magnitude = nullptr) {
    const int which = FieldOf(rec.Type());
    const Vector& shape = rec.CachedShape();
    const mfem::Array<int>& vdofs = rec.CachedVDofs();
    const int ndof = shape.Size();
    real_t s = 0.0;
    double mag = 0.0;
    if (rec.Type() == ReceiverType::Pressure) {
        for (int k = 0; k < ndof; k++) {
            s -= FieldValue(which, step, vdofs[k]) * shape[k];
            mag += std::abs(double(FieldValue(which, step, vdofs[k]) * shape[k]));
        }
    } else {
        for (int k = 0; k < ndof; k++) {
            s += FieldValue(which, step, vdofs[ndof * comp + k]) * shape[k];
            mag += std::abs(double(FieldValue(which, step, vdofs[ndof * comp + k]) * shape[k]));
        }
    }
    const real_t unit = which == 0 ? kFieldUnit
                      : which == 1 ? kFieldUnit / kTimeUnit
                      : kFieldUnit / (kTimeUnit * kTimeUnit);
    if (unit != 1.0) { s *= unit; }
    if (magnitude) { *magnitude = mag * std::abs(double(unit)); }
    return s;
}

bool SameBits(real_t x, real_t y) {
    return std::memcmp(&x, &y, sizeof(real_t)) == 0;
}

// Every path is the same sum in the same order as the loop, but compiled as a
// forall body: by nvcc on a GPU, and on the host gcc 11 -O3 contracts it into
// FMAs differently from the loop -- in single precision, one unit in the last
// place apart on the cpu device as well as the debug one. So a sample is held
// to the sum's rounding, not to its bits; a misplaced or missing sample is
// off by the sample itself and still fails.
bool Matches(real_t got, real_t want, double magnitude) {
    return std::abs(double(got) - double(want)) <= SemTestTol(0.0) * magnitude;
}

struct Case {
    const char* name;
    std::vector<int> steps;   // recorded in this order
    int flush_after = -1;     // FlushDeviceBuffer after this many Records
};

// Records `c` on `receivers` and checks every local sample: the recorded steps
// against the reference, every other step zero. Returns the number of local
// samples checked, so the caller can refuse a vacuous pass.
long RunCase(ReceiverArray& receivers, Fields& fields, const Case& c,
             int buffer_steps, const std::string& label) {
    receivers.ResetData();
    std::vector<char> recorded(kNt, 0);
    for (size_t n = 0; n < c.steps.size(); ++n) {
        const int step = c.steps[n];
        fields.Set(step);
        receivers.Record(step, buffer_steps);
        recorded[step] = 1;
        if (static_cast<int>(n) + 1 == c.flush_after) { receivers.FlushDeviceBuffer(); }
    }
    receivers.FlushDeviceBuffer();

    long checked = 0;
    for (const auto& [type, list] : receivers.GetAllReceivers()) {
        for (const auto& rec : list) {
            if (!rec.IsLocal()) continue;
            for (int t = 0; t < kNt; ++t) {
                for (int comp = 0; comp < rec.NumComponents(); ++comp) {
                    const real_t got = rec.Data()(t, comp);
                    double magnitude = 0.0;
                    const real_t want = recorded[t] ? Reference(rec, t, comp, &magnitude) : 0.0;
                    if (!(recorded[t] ? Matches(got, want, magnitude) : SameBits(got, want))) {
                        std::fprintf(stderr,
                            "[rank %d] %s %s buffer=%d: %s %s step %d comp %d: "
                            "recorded %.17g, expected %.17g\n",
                            g_rank, label.c_str(), c.name, buffer_steps,
                            ReceiverTypeToString(type).c_str(), rec.Name().c_str(),
                            t, comp, double(got), double(want));
                        REQUIRE(false);
                    }
                    ++checked;
                }
            }
        }
    }
    return checked;
}

// Every case on a fresh array per buffer size: the buffers are sized once.
void RunAll(ParFiniteElementSpace& fes, DomainType domain,
            const std::vector<std::pair<ReceiverType, Vector>>& stations,
            const std::string& label) {
    std::vector<int> all(kNt);
    for (int t = 0; t < kNt; ++t) { all[t] = t; }
    std::vector<int> from5;
    for (int t = 5; t < kNt; ++t) { from5.push_back(t); }
    const std::vector<int> unordered = {8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7};

    const std::vector<Case> cases = {
        {"all steps", all, -1},
        {"from step 5", from5, -1},
        {"flushed after 5", all, 5},
        {"out of order", unordered, -1},
    };

    for (int buffer_steps : {0, 3}) {
        Fields fields(fes);
        ReceiverArray receivers(fes, MPI_COMM_WORLD, domain);
        for (size_t i = 0; i < stations.size(); ++i) {
            receivers.AddReceiver("R" + std::to_string(i + 1), stations[i].second,
                                  stations[i].first);
        }
        receivers.Setup(kNt, 1e-3);
        receivers.SetFields(fields.u.get(), fields.v.get(), fields.a.get());
        receivers.SetUnits(kFieldUnit, kTimeUnit);
        if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
            receivers.DeviceInit(buffer_steps);
        }

        long checked = 0;
        for (const Case& c : cases) {
            checked += RunCase(receivers, fields, c, buffer_steps, label);
        }
        long total = 0;
        MPI_Allreduce(&checked, &total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(total > 0);
    }
}

Vector Station(std::initializer_list<real_t> x) {
    Vector p(static_cast<int>(x.size()));
    int i = 0;
    for (real_t xi : x) { p(i++) = xi; }
    return p;
}

}  // namespace

int main(int argc, char** argv) {
    mfem::Mpi::Init(argc, argv);
    mfem::Hypre::Init();
    g_rank = mfem::Mpi::WorldRank();

    const char* device_str = std::getenv("SEMSWS_TEST_DEVICE");
    mfem::Device device(device_str ? device_str : "cpu");
    if (mfem::Mpi::Root()) { device.Print(); }

    // 2D: pressure on a scalar space, the three vector types on a vector one.
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian2D(
            8, 8, mfem::Element::QUADRILATERAL, false, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mfem::H1_FECollection fec(3, 2, mfem::BasisType::GaussLobatto);

        ParFiniteElementSpace scalar(&mesh, &fec);
        RunAll(scalar, DomainType::Fluid,
               {{ReceiverType::Pressure, Station({0.11, 0.17})},
                {ReceiverType::Pressure, Station({0.53, 0.29})},
                {ReceiverType::Pressure, Station({0.81, 0.77})},
                {ReceiverType::Pressure, Station({0.27, 0.93})}},
               "2D fluid");

        ParFiniteElementSpace vector(&mesh, &fec, 2, mfem::Ordering::byNODES);
        RunAll(vector, DomainType::Solid,
               {{ReceiverType::Displacement, Station({0.13, 0.21})},
                {ReceiverType::Displacement, Station({0.71, 0.83})},
                {ReceiverType::Velocity, Station({0.47, 0.11})},
                {ReceiverType::Velocity, Station({0.91, 0.59})},
                {ReceiverType::Acceleration, Station({0.33, 0.67})}},
               "2D solid");
    }

    // 3D: the vector types on a vector space ordered by vdim, the other
    // ordering the solver uses.
    {
        mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
            3, 3, 3, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0);
        ParMesh mesh(MPI_COMM_WORLD, serial);
        serial.Clear();
        mfem::H1_FECollection fec(2, 3, mfem::BasisType::GaussLobatto);
        ParFiniteElementSpace vector(&mesh, &fec, 3, mfem::Ordering::byVDIM);
        RunAll(vector, DomainType::Solid,
               {{ReceiverType::Displacement, Station({0.13, 0.21, 0.37})},
                {ReceiverType::Velocity, Station({0.71, 0.53, 0.19})},
                {ReceiverType::Velocity, Station({0.29, 0.87, 0.61})},
                {ReceiverType::Acceleration, Station({0.57, 0.43, 0.89})}},
               "3D solid");

        mfem::H1_FECollection fec1(2, 3, mfem::BasisType::GaussLobatto);
        ParFiniteElementSpace scalar(&mesh, &fec1);
        RunAll(scalar, DomainType::Fluid,
               {{ReceiverType::Pressure, Station({0.41, 0.23, 0.77})},
                {ReceiverType::Pressure, Station({0.83, 0.67, 0.31})}},
               "3D fluid");
    }

    if (mfem::Mpi::Root()) { std::fprintf(stderr, "receiver_record_mpi_test: OK\n"); }
    mfem::Mpi::Finalize();
    return 0;
}
