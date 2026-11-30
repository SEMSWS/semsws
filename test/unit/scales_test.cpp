// SPDX-License-Identifier: GPL-3.0-or-later
// scales_test — the units of a scaled run come out where they should.
//
// They are powers of two so that multiplying by one is exact; a unit that is
// not one would make a scaled run differ from an unscaled one in the last bit
// everywhere, and the comparison that catches a missed conversion would have
// nothing exact to compare against.

#include "simulation/Scales.hpp"
#include "simulation/SimulationFacade.hpp"

#include <mfem.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include "Require.hpp"

using namespace SEM;

namespace {

bool IsPowerOfTwo(double x) {
    int e = 0;
    return std::frexp(x, &e) == 0.5;
}

void TestRoundingIsToTheNearestPowerInLog() {
    REQUIRE(RoundToPowerOfTwo(1.0) == 1.0);
    REQUIRE(RoundToPowerOfTwo(0.75) == 1.0);       // log2 = -0.415
    REQUIRE(RoundToPowerOfTwo(0.7) == 0.5);        // log2 = -0.515
    REQUIRE(RoundToPowerOfTwo(6371.0e3) == 8388608.0);
    REQUIRE(RoundToPowerOfTwo(1.0e-30) == std::ldexp(1.0, -100));
}

void TestUnitsComeFromTheRun() {
    // A 4 x 4 x 4 box of 250 m elements, vp up to 6000 m/s, rho up to 3300.
    ScaleSurvey survey;
    for (int i = 0; i < 64; i++) { survey.AddElementSize(250.0); }
    survey.AddVelocity(3000.0);
    survey.AddVelocity(6000.0);
    survey.AddDensity(2000.0);
    survey.AddDensity(3300.0);
    const Scales s = survey.Finish(MPI_COMM_WORLD);

    REQUIRE(s.enabled);
    REQUIRE(s.length == 256.0);                    // 250 -> 2^8
    REQUIRE(s.time == RoundToPowerOfTwo(256.0 / 6000.0));
    REQUIRE(s.density == 4096.0);                  // 3300 -> 2^12
    REQUIRE(s.amplitude == 1.0);                   // set later, from sources
    REQUIRE(IsPowerOfTwo(s.time));

    // Every derived unit is a product of powers of two.
    REQUIRE(IsPowerOfTwo(s.SolidMass()));
    REQUIRE(IsPowerOfTwo(s.SolidStiffness()));
    REQUIRE(IsPowerOfTwo(s.FluidMass()));
    REQUIRE(IsPowerOfTwo(s.FluidStiffness()));
    // And mass over stiffness is T^2 on both sides, which is what lets one
    // time step serve the two.
    REQUIRE(s.SolidMass() / s.SolidStiffness() == s.time * s.time);
    REQUIRE(s.FluidMass() / s.FluidStiffness() == s.time * s.time);
}

void TestTheSizeIsTheGeometricMean() {
    ScaleSurvey survey;
    survey.AddElementSize(100.0);
    survey.AddElementSize(10000.0);    // geometric mean 1000 -> 1024
    survey.AddVelocity(1.0);
    survey.AddDensity(1.0);
    REQUIRE(survey.Finish(MPI_COMM_WORLD).length == 1024.0);
}

void TestAmplitudeWithoutSourcesIsOne() {
    REQUIRE(AmplitudeScale(0.0, MPI_COMM_WORLD) == 1.0);
    REQUIRE(AmplitudeScale(3.0e-7, MPI_COMM_WORLD) == RoundToPowerOfTwo(3.0e-7));
}

void TestOffIsSI() {
    const Scales s;
    REQUIRE(!s.enabled);
    REQUIRE(s.SolidMass() == 1.0 && s.SolidStiffness() == 1.0);
    REQUIRE(s.FluidMass() == 1.0 && s.FluidStiffness() == 1.0);
    REQUIRE(s.FluidAmplitude() == 1.0);
}

/// SetupScalesFromConfig is public, so a facade can be set up stage by stage
/// from outside the library. Its explicit instantiation was missing and its
/// one call in the library inlined, so this did not link.
void TestScalesCanBeSetUpStageByStage() {
    const std::string path = "scales_test_stage.yaml";
    {
        std::ofstream f(path);
        f << "name: scales stage by stage\n"
             "simulation:\n"
             "  dimension: 2\n"
             "  order: 2\n"
             "  dt: 1.0e-4\n"
             "  steps: 1\n"
             "  cfl_factor: 0.3\n"
             "  directory: ./scales_test_out\n"
             "  scaling: auto\n"
             "mesh:\n"
             "  type: internal\n"
             "  origin: [0.0, 0.0]\n"
             "  size: [1000.0, 1000.0]\n"
             "  elements: [4, 4]\n"
             "  max_freq: 10.0\n"
             "  ppw: 3.0\n"
             "material:\n"
             "  type: isotropic_elastic\n"
             "  format: constant\n"
             "  vp: 3000.0\n"
             "  vs: 1732.0\n"
             "  rho: 2500.0\n"
             "boundary:\n"
             "  dirichlet: []\n"
             "sources:\n"
             "  list:\n"
             "  - type: force\n"
             "    location: [500.0, 500.0]\n"
             "    direction: [0.0, -1.0]\n"
             "    wavelet: {type: ricker, frequency: 10.0, delay: 0.1, amplitude: 1.0}\n"
             "device:\n"
             "  type: cpu\n";
    }
    SimulationFacade<2> sim(MPI_COMM_WORLD);
    sim.LoadConfig(path);
    sim.SetupMeshFromConfig().SetupMaterialFromConfig().SetupScalesFromConfig();
    REQUIRE(sim.GetScales().enabled);
    REQUIRE(IsPowerOfTwo(sim.GetScales().length));
    std::remove(path.c_str());
}

}  // namespace

int main(int argc, char* argv[]) {
    mfem::Mpi::Init(argc, argv);
    TestRoundingIsToTheNearestPowerInLog();
    TestUnitsComeFromTheRun();
    TestTheSizeIsTheGeometricMean();
    TestAmplitudeWithoutSourcesIsOne();
    TestOffIsSI();
    TestScalesCanBeSetUpStageByStage();
    return 0;
}
