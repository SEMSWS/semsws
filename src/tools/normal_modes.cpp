// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file normal_modes.cpp
 * @brief Toroidal free oscillation periods of a 1D model
 *
 * The reference a whole-Earth mesh is checked against. Run a long global
 * simulation with a source that excites toroidal motion, take the spectrum of
 * the transverse component, and the peaks should land on these frequencies.
 *
 *   normal_modes -m prem -l 2 -L 10
 *
 * This is the check that works at global resolution. Travel times do not: with
 * a several-hundred-second source the differences worth measuring are tens of
 * seconds, and the answer moves with the measurement window rather than with
 * the physics. A mode frequency comes from the whole record and does not move.
 *
 * What it solves is the elastic, non-rotating problem with no gravity and no
 * dispersion from Q: the model's velocities at face value, at every
 * frequency. Gravity does not enter a toroidal mode, but Q does -- an
 * attenuating run's peaks sit below these by the physical dispersion, so a
 * comparison against one is made with attenuation off. The search starts at
 * l = 2: 0T1 is a rigid rotation, and Geo::ToroidalModes does not look for
 * the overtones of l = 1.
 */

#include "geo/GeoConstants.hpp"
#include "geo/NormalModes.hpp"
#include "geo/LayeredModel.hpp"
#include "geo/RadialModel1D.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <mfem.hpp>

#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

using namespace mfem;
using namespace SEM;

const char* const kUsage =
    "Usage: normal_modes [options]\n"
    "\n"
    "  -m, --model <name|file>      1D model: prem, prem_one_crust, or a YAML\n"
    "                               file of layers (geo/LayeredModel.hpp)\n"
    "  -l, --degree-min <l>         lowest angular order (default 2)\n"
    "  -L, --degree-max <l>         highest angular order (default 10)\n"
    "  -n, --overtones <n>          branches reported per angular order, from the\n"
    "                               fundamental (default 1)\n"
    "  -r, --bottom-radius <km>     radius the modes live above; toroidal motion\n"
    "                               does not exist in the fluid outer core, so this\n"
    "                               is the core-mantle boundary (default 3480)\n"
    "  -f, --max-frequency <mHz>    top of the band searched (default 2.5)\n"
    "  -h, --help                   this text\n";

static int Main(int argc, char* argv[]) {
    std::string model_name = Geo::kDefaultRadialModel;
    int degree_min = 2;
    int degree_max = 10;
    int overtones = 1;
    double r_bottom_km = Geo::kPremRCMB / 1000.0;
    double f_max_mhz = 2.5;

    ToolArgs args("normal_modes", argc, argv);
    args.Usage(kUsage);
    args.Add({"-m", "--model"}, model_name);
    args.Add({"-l", "--degree-min"}, degree_min);
    args.Add({"-L", "--degree-max"}, degree_max);
    args.Add({"-n", "--overtones"}, overtones);
    args.Add({"-r", "--bottom-radius"}, r_bottom_km);
    args.Add({"-f", "--max-frequency"}, f_max_mhz);
    if (!args.Parse()) { return args.ExitCode(); }

    // A built-in name or a file of layers, read as sphere_mesh and the run
    // read it; anything unrecognised is tried as a file, so a mistyped name
    // arrives as a missing file and the message says both.
    std::unique_ptr<Geo::RadialModel1D> model =
        Geo::MakeRadialModelOrFile(model_name);

    Geo::ToroidalModeOptions options;
    const double surface_km = model->SurfaceRadius() / 1000.0;
    if (degree_min < 2) {
        return args.Fail("-l starts at 2: 0T1 is a rigid rotation, and the "
                         "overtones of l = 1 are not searched for");
    }
    if (degree_max < degree_min) {
        return args.Fail("-L " + std::to_string(degree_max) +
                         " is below -l " + std::to_string(degree_min));
    }
    if (overtones < 1) { return args.Fail("-n takes a count of at least 1"); }
    if (!(r_bottom_km > 0.0 && r_bottom_km < surface_km)) {
        std::ostringstream oss;
        oss << "-r takes a radius between the centre and the surface, 0 .. "
            << surface_km << " km; got " << r_bottom_km;
        return args.Fail(oss.str());
    }
    if (!(f_max_mhz * 1.0e-3 > options.f_min)) {
        std::ostringstream oss;
        oss << "-f takes a frequency above the bottom of the search, "
            << options.f_min * 1000.0 << " mHz; got " << f_max_mhz;
        return args.Fail(oss.str());
    }

    options.r_bottom = r_bottom_km * 1000.0;
    options.f_max = f_max_mhz * 1.0e-3;

    std::printf("Toroidal modes of %s, above %.1f km\n", model->Name(),
                r_bottom_km);
    std::printf("%5s %9s %11s %11s\n", "l", "overtone", "period s", "f mHz");

    // A degree that found fewer modes than asked is said by name: a short
    // table otherwise reads as if those modes did not exist.
    std::string none, short_of;
    for (int l = degree_min; l <= degree_max; l++) {
        const std::vector<Geo::ToroidalMode> modes =
            Geo::ToroidalModes(*model, l, options);
        int shown = 0;
        for (std::size_t i = 0; i < modes.size() && shown < overtones; i++) {
            std::printf("%5d %9d %11.1f %11.4f\n", modes[i].degree,
                        modes[i].overtone, modes[i].period,
                        modes[i].frequency * 1000.0);
            shown++;
        }
        std::string& list = shown == 0 ? none : short_of;
        if (shown < overtones) {
            list += (list.empty() ? "" : " ") + std::to_string(l);
        }
    }
    if (!none.empty()) {
        std::printf("no mode below %g mHz at l = %s\n", f_max_mhz,
                    none.c_str());
    }
    if (!short_of.empty()) {
        std::printf("fewer than %d modes below %g mHz at l = %s\n", overtones,
                    f_max_mhz, short_of.c_str());
    }
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
