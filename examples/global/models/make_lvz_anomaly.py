#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write the model `5_geographic_model.yaml` reads.

PREM's low-velocity zone is the same everywhere, so a file holding PREM alone
would run and show nothing: it would be waveform-identical to the
`mode: radial_1d` line it replaces. What makes the example an example is the
anomaly put on top of it.

So this is two steps, and they are kept apart on purpose:

  1. `model_grid` samples PREM's `lvz_220_80` onto the lattice. That is the
     real model, from the same library the solver would have evaluated, and it
     is the step a user with a published model of their own would skip.
  2. This script adds a smooth slow blob to `vp` and `vs`. That part is
     invented, and the file says so in its own header.

Run it from this directory:

    ./make_lvz_anomaly.py ../../../build/src/model_grid > lvz_220_80_slow.txt

The output is checked in, so nothing has to be run to try the example. Re-run
this only to change the anomaly.
"""

import math
import subprocess
import sys

# The lattice. Fifteen degrees is coarse for an Earth and deliberate: a grid is
# the *model's* resolution, not the mesh's, and a 5 s mesh reading a 15 deg
# model is the ordinary case rather than a mistake. It also keeps the file at
# tens of kilobytes, which is what may be checked in here -- see the note at
# the bottom of ../README.md.
LON = "-180 165 24"          # 15 deg, wrapping; the reader closes the circle
LAT = "-90 90 13"            # 15 deg, pole to pole
LAYER = "lvz_220_80"         # PREM's low-velocity zone, the mesh's attribute 9
DEPTHS = "80 220 3"          # the layer's own two discontinuities, and 150 km
MARGIN_KM = 2.0              # how far past the band's bottom the file goes; see below

# The anomaly: a slow blob under the northwest Pacific, near enough the Tohoku
# source that the direct S to the western stations crosses it.
CENTRE_LON = 145.0
CENTRE_LAT = 35.0
RADIUS_DEG = 30.0            # 1/e half-width, measured along the great circle
PEAK = -0.05                 # -5% at the centre, in vp and vs alike


def baseline(tool):
    """PREM's lvz_220_80 on the lattice, as model_grid writes it."""
    argv = [tool, "-m", "prem", "-layer", LAYER,
            "-lon", LON, "-lat", LAT, "-z", DEPTHS,
            "-q",          # the band attenuates, so the file must carry Q
            "-p", "7"]     # 7 digits is an example; 17 is for the equivalence tests
    return subprocess.run(argv, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def with_deep_margin(rows, ncol):
    """Continue the two deepest levels MARGIN_KM further down.

    A band is cut at a radius, but the mesh does not lie on the sphere it was
    cut at: at geometry order 2 the element faces are quadratics through nodes
    on it, and they bow inwards between those nodes. This mesh reaches 149 m
    past 220 km, and a quadrature point 149 m below the deepest level in the
    file is refused at load -- correctly, since continuing the last level would
    invent a reflector exactly where the file happens to stop.

    `model_grid -layer` will not write that margin: a level outside the
    layer would be the layer stated over a range it does not occupy, and it
    refuses rather than doing it quietly. Both refusals are right and together
    they leave a gap, so it is closed here, in the converter, and not by
    loosening either end. The continuation is PREM's own gradient across the
    bottom of the layer, run two kilometres further; over that distance it
    moves vp by about one metre per second.
    """
    levels = sorted({r[2] for r in rows})
    if len(levels) < 2:
        raise SystemExit("need two levels to extrapolate from")
    z1, z0 = levels[-1], levels[-2]          # deepest, and the one above it
    zm = z1 + MARGIN_KM * 1000.0
    t = (zm - z0) / (z1 - z0)
    deepest = {(r[0], r[1]): r for r in rows if r[2] == z1}
    above = {(r[0], r[1]): r for r in rows if r[2] == z0}
    extra = []
    for key, hi in deepest.items():
        lo = above[key]
        row = [hi[0], hi[1], zm]
        row += [lo[c] + t * (hi[c] - lo[c]) for c in range(3, ncol)]
        extra.append(row)
    return rows + extra


def perturbation(lon, lat):
    """Relative velocity change at a point, in [PEAK, 0]."""
    phi1, phi2 = math.radians(lat), math.radians(CENTRE_LAT)
    dlon = math.radians(lon - CENTRE_LON)
    cos_d = (math.sin(phi1) * math.sin(phi2)
             + math.cos(phi1) * math.cos(phi2) * math.cos(dlon))
    delta = math.degrees(math.acos(max(-1.0, min(1.0, cos_d))))
    return PEAK * math.exp(-(delta / RADIUS_DEG) ** 2)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    lines = baseline(sys.argv[1])

    preamble, rows = [], []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") \
                or stripped.startswith("latitude") or stripped.startswith("columns"):
            preamble.append(line)
        else:
            rows.append([float(v) for v in stripped.split()])

    ncol = len(rows[0])                         # lon lat depth vp vs rho qkappa qmu
    rows = with_deep_margin(rows, ncol)

    out = list(preamble)
    for r in rows:
        scale = 1.0 + perturbation(r[0], r[1])
        r = list(r)
        r[3] *= scale                           # vp
        r[4] *= scale                           # vs
        out.append(" ".join("%.7g" % v for v in r))   # rho and Q untouched

    header = [
        "# PREM's low-velocity zone with a synthetic slow blob on it.",
        "#",
        "# Generated by make_lvz_anomaly.py beside this file. The velocities",
        "# below the header are PREM's own, sampled by model_grid, scaled by",
        "#",
        "#     1 %+.0f%% * exp(-(delta / %.0f deg)^2)   centred %.0f N, %.0f E"
        % (PEAK * 100, RADIUS_DEG, CENTRE_LAT, CENTRE_LON),
        "#",
        "# in vp and vs together. rho, qkappa and qmu are PREM's, unscaled. The",
        "# blob is invented -- it is here so the example has something to show,",
        "# not because anything measured it.",
        "#",
        "# One level past what model_grid wrote: the band's bottom continued",
        "# %.0f km further down, along the layer's own gradient, because a curved"
        % MARGIN_KM,
        "# element face reaches a little below the radius the band was cut at.",
        "#",
        "# What model_grid said about the part it wrote follows. Its level",
        "# list is that part's, not this file's.",
    ]
    print("\n".join(header))
    print("\n".join(out))


if __name__ == "__main__":
    main()
