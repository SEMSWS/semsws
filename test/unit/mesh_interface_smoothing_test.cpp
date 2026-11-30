// SPDX-License-Identifier: GPL-3.0-or-later
// mesh_interface_smoothing_test — the width an interface has to be smoothed to
// before a mesh can follow it, checked against a case with a closed form.
//
// A Gaussian-smoothed step is an error function, so a synthetic step of height H
// gives the answer exactly: the relief across a separation L, for L small
// against the width, is H * L / (sigma * sqrt(2 pi)), and honouring wants that
// below the radial room h. So the smallest width that works is
//
//     sigma = H * L / (h * sqrt(2 pi))
//
// which is what the solver has to find. Using a synthetic interface rather than
// CRUST1.0 keeps the test running whether or not the data is on the machine, and
// keeps it checking the solver rather than the data.

#include "mesher/sphere/GmtGrid.hpp"
#include "mesher/sphere/InterfaceSmoothing.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

constexpr double kRadius = 6371000.0;
constexpr double kStepHeight = 20000.0;   ///< 20 km, the scale of a real Moho step

/// A step across the equator, smoothed exactly. Zero width gives the step back.
double StepInterface(double lat_deg, double, double sigma) {
    const double distance = kRadius * lat_deg * M_PI / 180.0;
    if (sigma <= 0.0) {
        return distance >= 0.0 ? 0.5 * kStepHeight : -0.5 * kStepHeight;
    }
    return 0.5 * kStepHeight * std::erf(distance / (sigma * std::sqrt(2.0)));
}

InterfaceSmoothingOptions NarrowBox() {
    // Around the step, and only around it: the answer is set there, and walking
    // the whole sphere at a 50 km spacing is a million samples per bisection.
    InterfaceSmoothingOptions options;
    options.lat_min_deg = -20.0;
    options.lat_max_deg = 20.0;
    options.lon_min_deg = -2.0;
    options.lon_max_deg = 2.0;
    options.radius = kRadius;
    return options;
}

void TestItFindsTheClosedForm() {
    const double element_width = 50000.0;   // 50 km
    const double room_value = 2000.0;       // 2 km of radial room
    const auto room = [&](double, double) { return room_value; };

    const InterfaceSmoothingReport r = SolveInterfaceSmoothing(
        StepInterface, room, element_width, NarrowBox());

    const double expected = kStepHeight * element_width /
                            (room_value * std::sqrt(2.0 * M_PI));
    std::printf("sigma %.1f km, closed form %.1f km, ratio %.3f\n",
                r.sigma / 1000.0, expected / 1000.0, r.sigma / expected);
    REQUIRE(r.honoured);
    REQUIRE(r.sigma > 0.5 * expected);
    REQUIRE(r.sigma < 1.5 * expected);
    REQUIRE(r.unfollowable_fraction == 0.0);

    // At the width it chose, the relief really does fit inside the room.
    REQUIRE(r.worst_relief <= r.worst_room);
    REQUIRE(r.worst_room == room_value);
}

/// More room means less smoothing, and it scales the way the form says.
void TestMoreRoomNeedsLessSmoothing() {
    const double element_width = 50000.0;
    const auto tight = [](double, double) { return 2000.0; };
    const auto loose = [](double, double) { return 8000.0; };

    const InterfaceSmoothingReport a = SolveInterfaceSmoothing(
        StepInterface, tight, element_width, NarrowBox());
    const InterfaceSmoothingReport b = SolveInterfaceSmoothing(
        StepInterface, loose, element_width, NarrowBox());

    std::printf("room 2 km -> sigma %.1f km; room 8 km -> sigma %.1f km; "
                "ratio %.2f\n", a.sigma / 1000.0, b.sigma / 1000.0,
                a.sigma / b.sigma);
    REQUIRE(a.honoured && b.honoured);
    // Four times the room, a quarter of the width.
    REQUIRE(a.sigma / b.sigma > 3.0);
    REQUIRE(a.sigma / b.sigma < 5.0);
}

/**
 * @brief An interface that cannot be followed says so rather than pretending.
 *
 * With almost no radial room no width is enough, and the caller needs the
 * figure to choose between smoothing further, meshing differently and accepting
 * it -- not a width that quietly does not work.
 */
void TestItAdmitsWhenItCannot() {
    const auto none = [](double, double) { return 1.0; };   // one metre
    InterfaceSmoothingOptions options = NarrowBox();
    options.max_sigma = 20000.0;                            // and a tight cap

    const InterfaceSmoothingReport r =
        SolveInterfaceSmoothing(StepInterface, none, 50000.0, options);

    std::printf("unfollowable: sigma capped at %.1f km, %.1f%% beyond reach, "
                "worst relief %.1f km in %.3f km of room\n", r.sigma / 1000.0,
                100.0 * r.unfollowable_fraction, r.worst_relief / 1000.0,
                r.worst_room / 1000.0);
    REQUIRE(!r.honoured);
    REQUIRE(r.sigma == options.max_sigma);
    REQUIRE(r.unfollowable_fraction > 0.0);
    REQUIRE(r.worst_relief > r.worst_room);
}

/// What it took out, and the free surface's units for what it kept.
void TestItReportsWhatItRemoved() {
    const auto room = [](double, double) { return 2000.0; };
    const InterfaceSmoothingReport r = SolveInterfaceSmoothing(
        StepInterface, room, 50000.0, NarrowBox());

    // Smoothing a step of height H moves each side by half of it, right at the
    // step, and nothing far away.
    std::printf("removed: rms %.2f km, max %.2f km at %.1f N (half the step is "
                "%.1f km)\n", r.removed_rms / 1000.0, r.removed_max / 1000.0,
                r.removed_max_lat_deg, 0.5 * kStepHeight / 1000.0);
    REQUIRE(r.removed_max > 0.3 * kStepHeight);
    REQUIRE(r.removed_max <= 0.5 * kStepHeight + 1.0);
    REQUIRE(r.removed_rms > 0.0);
    REQUIRE(r.removed_rms < r.removed_max);

    // And the width in the units the free surface is quoted in, so the two
    // can be put side by side. With no node spacing given there is no floor
    // and the element width stands in for the spacing.
    std::printf("that width is %.1f nodes per wavelength\n",
                r.nodes_per_wavelength);
    REQUIRE(r.nodes_per_wavelength > 0.0);
    const double k = std::sqrt(std::log(100.0)) / (M_PI * std::sqrt(2.0));
    REQUIRE(std::fabs(r.nodes_per_wavelength * k * 50000.0 - r.sigma) < 1.0);
}

/**
 * With room to spare, the interface is smoothed exactly as much as the free
 * surface would be and no less.
 *
 * The room constraint can only ask for more smoothing. Underneath it the same
 * thing is true of an interface as of the surface: relief shorter than the
 * geometry's node spacing is not carried but aliased.
 */
/// A bump inside a degree of the north pole, smoothed exactly.
///
/// A Gaussian convolved with a Gaussian is a Gaussian, so the width adds in
/// quadrature and the height falls with it -- the same closed form the step
/// above uses. It is the only relief on this interface, so whatever the search
/// reports about it is
/// entirely what it saw of the cap.
double PolarBump(double lat_deg, double, double sigma) {
    const double height = kStepHeight;
    const double w0 = kRadius * 0.3 * M_PI / 180.0;    // 33 km across
    const double w = std::sqrt(w0 * w0 + sigma * sigma);
    const double d = kRadius * (90.0 - lat_deg) * M_PI / 180.0;
    return height * (w0 / w) * std::exp(-0.5 * d * d / (w * w));
}

/**
 * @brief The poles are inside the search.
 *
 * `WalkBox` clamped its latitudes to +-89 with no comment and nothing in the
 * report saying it had. That is where a grid-based interface is least
 * reliable -- CRUST1.0 is a one-degree grid, so its polar cells are 111 km by
 * a few hundred metres -- and it was the one place the followability search
 * could not see. The widening of the longitude step by 1/cos is what makes
 * the caps cheap to walk; the clamp was not needed for that and cost the
 * measurement instead.
 */
void TestThePolesAreSearched() {
    const double element_width = 50000.0;
    const auto room = [](double, double) { return 2000.0; };

    InterfaceSmoothingOptions all = NarrowBox();
    all.lat_min_deg = 85.0;
    all.lat_max_deg = 90.0;

    // The same run with the old clamp written out as an option, so the two
    // differ in nothing else.
    InterfaceSmoothingOptions clipped = all;
    clipped.lat_max_deg = 89.0;

    const InterfaceSmoothingReport r =
        SolveInterfaceSmoothing(PolarBump, room, element_width, all);
    const InterfaceSmoothingReport c =
        SolveInterfaceSmoothing(PolarBump, room, element_width, clipped);

    std::printf("polar bump: to 90 deg sigma %.1f km worst at %.2f N; "
                "to 89 deg sigma %.1f km worst at %.2f N\n",
                r.sigma / 1000.0, r.worst_lat_deg,
                c.sigma / 1000.0, c.worst_lat_deg);

    // The cap is walked, and the worst of the interface is found in it.
    REQUIRE(r.worst_lat_deg > 89.0);
    REQUIRE(c.worst_lat_deg < 89.0);

    // And it changes the answer, not only the report: the steepest part of the
    // bump is inside the cap, so a walk that stops short of it asks for less
    // smoothing than the mesh needs. 91.9 km against 86.4 km when this was
    // written -- six per cent, because a Gaussian wide enough to be followable
    // is also wide enough to be partly visible from 89 degrees. The clamp cost
    // the whole of the caps and six per cent of the answer with them.
    REQUIRE(r.honoured);
    REQUIRE(r.sigma > 1.03 * c.sigma);
}

void TestTheFloorIsTheFreeSurfacesRule() {
    const double element_width = 50000.0;
    const double spacing = WidestNodeGap(4) * element_width;   // order 4
    const double nodes = 5.0;

    InterfaceSmoothingOptions options = NarrowBox();
    options.node_spacing = spacing;
    options.points_per_wavelength = nodes;

    // Room enough that the step is followable however little it is smoothed.
    const auto room = [](double, double) { return 1.0e6; };
    const InterfaceSmoothingReport r =
        SolveInterfaceSmoothing(StepInterface, room, element_width, options);

    const double surface_sigma = FilterSigmaForNodeSpacing(spacing, nodes);
    std::printf("floor %.2f km, solved %.2f km, room decided %d\n",
                surface_sigma / 1000.0, r.sigma / 1000.0, r.room_decided ? 1 : 0);
    REQUIRE(r.honoured);
    REQUIRE(!r.room_decided);
    REQUIRE(std::fabs(r.sigma - surface_sigma) < 1.0);
    REQUIRE(std::fabs(r.nodes_per_wavelength - nodes) < 1.0e-6);

    // Take the room away and the same call asks for more, not less.
    const auto tight = [](double, double) { return 2000.0; };
    const InterfaceSmoothingReport t =
        SolveInterfaceSmoothing(StepInterface, tight, element_width, options);
    std::printf("with 2 km of room: %.2f km, room decided %d\n",
                t.sigma / 1000.0, t.room_decided ? 1 : 0);
    REQUIRE(t.room_decided);
    REQUIRE(t.sigma > r.sigma);
}

}  // namespace

int main() {
    TestItFindsTheClosedForm();
    TestMoreRoomNeedsLessSmoothing();
    TestItAdmitsWhenItCannot();
    TestItReportsWhatItRemoved();
    TestTheFloorIsTheFreeSurfacesRule();
    TestThePolesAreSearched();
    return 0;
}
