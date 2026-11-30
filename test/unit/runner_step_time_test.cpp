// SPDX-License-Identifier: GPL-3.0-or-later
// runner_step_time_test — the time a step's sources are evaluated at is
// t0 + (k + 1) dt, formed from the step index, never a running sum of dt.
//
// A sum drifts: ten additions of 0.1 are not 1.0 in double, and in single the
// error after thousands of steps is a visible fraction of dt. The checkpoint
// replay restores the runner at t0 + k dt, so a summed first pass and its
// replay evaluated the sources at different times. The coupled loop already
// formed t0 + (k + 1) dt; this holds the single-domain runner to the same.

#include "simulation/SimulationRunner.hpp"
#include "timeinteg/TimeIntegrator.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

/// A wave operator that does nothing but remember the times it is set to.
class TimeRecorder : public WaveOperator {
public:
    explicit TimeRecorder(ParFiniteElementSpace& fes) : WaveOperator(fes) {}
    WaveOperator& SetupMass() override { return *this; }
    WaveOperator& SetupStiffness() override { return *this; }
    WaveOperator& SetupSource(PointSourceCollection&) override { return *this; }
    void ResetState() override {}
    void ExplicitSolve(const ParGridFunction&, const ParGridFunction&,
                       ParGridFunction& a, real_t) override { a = 0.0; }
    void SetTime(const real_t t) override {
        WaveOperator::SetTime(t);
        times.push_back(t);
    }
    std::vector<real_t> times;
};

}  // namespace

/// The times a run of `nt` steps sets, restored at step `restore` the way
/// AdjointSimulation restores a checkpoint (SetState + RewindTo);
/// restore < 0 runs straight through.
std::vector<real_t> Run(ParFiniteElementSpace& fes, int nt, int restore) {
    ParGridFunction u(&fes), v(&fes), a(&fes);
    TimeRecorder op(fes);
    NewmarkCentralDifference scheme;
    SimulationRunner<2> runner(MPI_COMM_WORLD);
    const real_t t0 = real_t(0.3), dt = real_t(0.1);
    runner.SetOperator(&op);
    runner.SetIntegrator(&scheme);
    runner.SetT0(t0);
    runner.SetDt(dt);
    runner.SetNumSteps(nt);
    runner.Initialize(u, v, a);
    op.times.clear();   // Init's SetTime(t0)
    for (int k = 0; k < nt; k++) {
        if (k == restore) {
            runner.SetState(k, t0 + k * dt);
            scheme.RewindTo(k);
        }
        runner.Step(u, v, a);
    }
    return op.times;
}

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Mesh mesh = Mesh::MakeCartesian2D(2, 2, Element::QUADRILATERAL);
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    H1_FECollection fec(1, 2);
    ParFiniteElementSpace fes(&pmesh, &fec);

    const int nt = 400;
    const std::vector<real_t> straight = Run(fes, nt, -1);
    const std::vector<real_t> replayed = Run(fes, nt, 250);
    // The first step only zeroes the state; every later one sets the time
    // its sources are evaluated at.
    REQUIRE(static_cast<int>(straight.size()) == nt - 1);
    REQUIRE(straight.size() == replayed.size());
    // A replayed segment sees the source times the first pass saw, to the bit.
    for (std::size_t i = 0; i < straight.size(); i++) {
        if (straight[i] != replayed[i]) {
            std::fprintf(stderr, "step %zu: straight %.17g, replayed %.17g\n",
                         i + 1, double(straight[i]), double(replayed[i]));
        }
        REQUIRE(straight[i] == replayed[i]);
    }
    std::printf("runner_step_time_test: %d steps, replay matches\n", nt);
    return 0;
}
