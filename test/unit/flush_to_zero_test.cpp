// SPDX-License-Identifier: GPL-3.0-or-later
// flush_to_zero_test — every simulation facade turns on flush-to-zero.
//
// A subnormal operand costs an x86 core tens of times an ordinary one, and an
// explicit wave solver makes them in bulk: ahead of the physical front the
// field leaks one element per step with an amplitude that falls by orders of
// magnitude per element, so most of a large mesh sits in the subnormal band
// for most of a long run. FTZ/DAZ turn those values into zero, which no
// seismogram can tell from what they were.
//
// The coupled facade is not a SimulationFacade, so each facade is constructed
// with both bits cleared, and has to come back
// with both set.

#include "coupling/CoupledSimulationFacade.hpp"
#include "simulation/ForwardSimulation.hpp"

#include <mfem.hpp>

#include "Require.hpp"

#ifdef __x86_64__
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

using namespace SEM;

namespace {

#ifdef __x86_64__
void ClearFlushToZero() {
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);
    REQUIRE(_MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_OFF);
    REQUIRE(_MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_OFF);
}

void RequireFlushToZero() {
    REQUIRE(_MM_GET_FLUSH_ZERO_MODE() == _MM_FLUSH_ZERO_ON);
    REQUIRE(_MM_GET_DENORMALS_ZERO_MODE() == _MM_DENORMALS_ZERO_ON);
}

/// The bits are what the facades are asked for; this is what they buy. A
/// product below the smallest normal float has to come out as zero.
void TestASubnormalProductIsZero() {
    ClearFlushToZero();
    volatile float tiny = 1.0e-20f;
    volatile float product = tiny * tiny;
    REQUIRE(product != 0.0f);
    CoupledSimulationFacade<3> sim(MPI_COMM_WORLD);
    product = tiny * tiny;
    REQUIRE(product == 0.0f);
}

template<int Dim>
void TestForwardSetsIt() {
    ClearFlushToZero();
    ForwardSimulation<Dim> sim(MPI_COMM_WORLD);
    RequireFlushToZero();
}

template<int Dim>
void TestCoupledSetsIt() {
    ClearFlushToZero();
    CoupledSimulationFacade<Dim> sim(MPI_COMM_WORLD);
    RequireFlushToZero();
}
#endif

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
#ifdef __x86_64__
    TestForwardSetsIt<2>();
    TestForwardSetsIt<3>();
    TestCoupledSetsIt<2>();
    TestCoupledSetsIt<3>();
    TestASubnormalProductIsZero();
#endif
    return 0;
}
