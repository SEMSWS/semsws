// SPDX-License-Identifier: GPL-3.0-or-later
// geo_layered_model_test — a radial model written by the user.
//
// The point of reading one into a RadialModel1D rather than into a new type is
// that nothing downstream has to know: the layering cuts its bands at this
// model's discontinuities exactly as it does at PREM's, and the simplest user
// case -- constant layers at constant depths -- needs no fitting and no
// smoothing because every interface is still a level set of radius.

#include "geo/LayeredModel.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

const char* kPath = "layered_model_test.yaml";

void Write(const std::string& text) {
    std::ofstream out(kPath);
    out << text;
}

/// Three constant layers, written from the top down the way a section is read.
const char* kThreeLayers = R"(
surface_radius: 6371000.0
layers:
  - {name: sediment, bottom:   2000.0, vp: 2000.0, vs:  800.0, rho: 2000.0}
  - {name: crust,    bottom:  35000.0, vp: 6000.0, vs: 3460.0, rho: 2700.0}
  - {name: mantle,   bottom: 400000.0, vp: 8100.0, vs: 4490.0, rho: 3380.0}
)";

void TestItReadsWhatWasWritten() {
    Write(kThreeLayers);
    const std::unique_ptr<Geo::LayeredModel> model =
        Geo::ReadLayeredModel(kPath);

    REQUIRE(model->SurfaceRadius() == 6371000.0);
    REQUIRE(model->Layers().size() == 3);

    // Ordered from the centre outward, which is the file reversed.
    REQUIRE(model->Layers()[0].name == "mantle");
    REQUIRE(model->Layers()[2].name == "sediment");

    // Depths in the file, radii inside.
    REQUIRE(std::fabs(model->Layers()[2].r_top - 6371000.0) < 1.0e-9);
    REQUIRE(std::fabs(model->Layers()[2].r_bottom - 6369000.0) < 1.0e-9);
    REQUIRE(std::fabs(model->Layers()[0].r_bottom - 5971000.0) < 1.0e-9);

    // Evaluated where the mesher will evaluate it.
    std::printf("vp at 1 km deep %.1f, at 10 km %.1f, at 100 km %.1f\n",
                model->At(6370000.0).vp, model->At(6361000.0).vp,
                model->At(6271000.0).vp);
    REQUIRE(std::fabs(model->At(6370000.0).vp - 2000.0) < 1.0e-9);
    REQUIRE(std::fabs(model->At(6361000.0).vp - 6000.0) < 1.0e-9);
    REQUIRE(std::fabs(model->At(6271000.0).vp - 8100.0) < 1.0e-9);

    // The interfaces the mesher has to land element boundaries on.
    // Layer tops except the outermost, which is the free surface: the base of
    // the crust at 35 km and the base of the sediment at 2 km.
    const std::vector<double> jumps = model->Discontinuities();
    REQUIRE(jumps.size() == 2);
    REQUIRE(std::fabs(jumps[0] - 6336000.0) < 1.0e-9);
    REQUIRE(std::fabs(jumps[1] - 6369000.0) < 1.0e-9);
}

/**
 * @brief The layering treats it exactly as it treats PREM.
 *
 * This is the whole reason for reading into a RadialModel1D. If it holds, the
 * simplest user case is finished: constant depths are spheres, and the layering
 * already puts element boundaries on those exactly.
 */
void TestTheLayeringTakesIt() {
    Write(kThreeLayers);
    const std::unique_ptr<Geo::LayeredModel> model =
        Geo::ReadLayeredModel(kPath);

    ResolutionTarget target;
    target.max_freq = 0.05;
    target.ppw = 5.0;
    target.order = 4;
    const RadialLayering layering = RadialLayering::FromModel(
        *model, model->SurfaceRadius() - 400000.0, model->SurfaceRadius(),
        target);

    std::printf("%d bands, %d radial elements\n", layering.NumBands(),
                layering.TotalElements());
    REQUIRE(layering.NumBands() == 3);

    // Every band boundary is one of the model's interfaces, exactly.
    REQUIRE(std::fabs(layering.Bands()[0].r_top - 6336000.0) < 1.0e-9);
    REQUIRE(std::fabs(layering.Bands()[1].r_top - 6369000.0) < 1.0e-9);

    // The slow sediment is meshed finer than the fast mantle, per metre.
    const double sediment = layering.Bands()[2].Thickness() /
                            layering.Bands()[2].n_elements;
    const double mantle = layering.Bands()[0].Thickness() /
                          layering.Bands()[0].n_elements;
    std::printf("element height: sediment %.0f m, mantle %.0f m\n",
                sediment, mantle);
    REQUIRE(sediment < mantle);
}

/// A gradient is a degree-one polynomial, which is what PREM's layers are.
void TestAGradient() {
    Write(R"(
layers:
  - {name: ramp, bottom: 100000.0, vp_top: 5000.0, vp_bottom: 8000.0,
     vs: 3000.0, rho: 3000.0}
)");
    const std::unique_ptr<Geo::LayeredModel> model =
        Geo::ReadLayeredModel(kPath);

    const double top = model->SurfaceRadius();
    std::printf("gradient: %.1f at the top, %.1f half way, %.1f at the base\n",
                model->At(top - 1.0).vp, model->At(top - 50000.0).vp,
                model->At(top - 99999.0).vp);
    REQUIRE(std::fabs(model->At(top - 1.0).vp - 5000.0) < 1.0);
    REQUIRE(std::fabs(model->At(top - 99999.0).vp - 8000.0) < 1.0);
    REQUIRE(std::fabs(model->At(top - 50000.0).vp - 6500.0) < 1.0);
}

/// A layer with no shear velocity is a fluid, which the mesher acts on.
void TestAFluidLayer() {
    Write(R"(
layers:
  - {name: solid, bottom:  50000.0, vp: 6000.0, vs: 3400.0, rho: 2700.0}
  - {name: melt,  bottom: 100000.0, vp: 4000.0, rho: 2900.0}
)");
    const std::unique_ptr<Geo::LayeredModel> model =
        Geo::ReadLayeredModel(kPath);
    REQUIRE(!model->Layers()[1].IsFluid());
    REQUIRE(model->Layers()[0].IsFluid());
    std::printf("the layer with no vs reads as fluid\n");
}

/**
 * @brief Bad input is named, not absorbed.
 *
 * The same rule YamlConfig applies to a run: one pass, before anything is
 * built, saying which layer and what is wrong.
 */
void TestItRefusesWhatItCannotUse() {
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel("no_such_file.yaml"), std::invalid_argument);

    Write("layers: []\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // A typo in a key is a typo, not a default.
    Write("layers:\n  - {name: a, bottom: 1000.0, vp: 5000.0, rho: 2700.0,"
          " velocity_s: 3000.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // Not descending.
    Write("layers:\n  - {bottom: 5000.0, vp: 5000.0, rho: 2700.0}\n"
          "  - {bottom: 2000.0, vp: 6000.0, rho: 2800.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // No velocity at all.
    Write("layers:\n  - {bottom: 5000.0, rho: 2700.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // Constant and gradient for the same property.
    Write("layers:\n  - {bottom: 5000.0, vp: 5000.0, vp_top: 4000.0,"
          " vp_bottom: 6000.0, rho: 2700.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // Half a gradient.
    Write("layers:\n  - {bottom: 5000.0, vp_top: 4000.0, rho: 2700.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    // Below the centre.
    Write("layers:\n  - {bottom: 7000000.0, vp: 5000.0, rho: 2700.0}\n");
    REQUIRE_THROWS_AS(Geo::ReadLayeredModel(kPath), std::invalid_argument);

    std::printf("eight kinds of bad input, all named\n");
}

/// The built-in names still work, and a name that is neither says so.
void TestTheNameOrFileEntryPoint() {
    REQUIRE(Geo::MakeRadialModelOrFile("prem") != nullptr);
    Write(kThreeLayers);
    REQUIRE(Geo::MakeRadialModelOrFile(kPath) != nullptr);
    REQUIRE_THROWS_AS(Geo::MakeRadialModelOrFile("prem_typo"), std::invalid_argument);
}

}  // namespace

int main() {
    TestItReadsWhatWasWritten();
    TestTheLayeringTakesIt();
    TestAGradient();
    TestAFluidLayer();
    TestItRefusesWhatItCannotUse();
    TestTheNameOrFileEntryPoint();
    std::remove(kPath);
    return 0;
}
