# SPDX-License-Identifier: GPL-3.0-or-later
"""Energy crossing a fluid layer: in one interface and out of the other.

A fluid layer spanning the box has two boundaries, and a wave that starts below
it and is recorded above it has no other way through -- there is no path around
a layer that reaches both walls, and a fluid carries no shear. So an arrival at
the top proves that both interfaces transferred, which is a stronger statement
than either one alone can make.

The single-interface case is already measured against SPECFEM, in both
orientations: `specfem_2d_fluid_solid_oposite` exists precisely to put the fluid
on top and invert the interface normal. What no SPECFEM comparison covers is two
interfaces in the same mesh, because none of them has two. That is the shape an
Earth has -- inner core, outer core, mantle -- and the shape semsws-GR runs.

The assertion is the *arrival time*, not the amplitude. A wave crossing
solid-fluid-solid is slowed by the fluid leg, and the delay is arithmetic:

    t = d_below/vp_solid + d_fluid/vp_fluid + d_above/vp_solid

An all-solid path over the same distance arrives markedly earlier. Requiring the
measured arrival to match the first and not the second says the wave went
*through the fluid* rather than around it or along it -- which amplitude alone,
however large, would not say.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

SX = 1500.0
UPPER, FLUID, LOWER = 500.0, 300.0, 700.0       # thicknesses, top-down
SZ = UPPER + FLUID + LOWER                      # 1500

#: z of each interface, counting down from a free surface at 0.
TOP_OF_FLUID = -UPPER                           # -500, solid above
BASE_OF_FLUID = -(UPPER + FLUID)                # -800, solid below

VP_S, VS_S, RHO_S = 3000.0, 1732.0, 2500.0
VP_F, RHO_F = 1500.0, 1000.0

F0, DELAY = 12.0, 0.1
NX = 24
ORDER = 3
NT = 1800
DT = 4.0e-4

SRC = (750.0, -1100.0)      # in the lower solid, 300 m under the fluid
RECV_TOP = (750.0, -250.0)  # in the upper solid, 250 m above the fluid
#: In the lower solid beside the source, to show it fired. Not below it: the
#: 300 m sponge reaches up to z = -1200, and setup refuses a station inside it.
RECV_REF = (500.0, -1100.0)


def _predicted_arrival(with_fluid: bool) -> float:
    """Vertical travel time from source to the top receiver."""
    below = BASE_OF_FLUID - SRC[1]               # 300 m of lower solid
    above = RECV_TOP[1] - TOP_OF_FLUID           # 250 m of upper solid
    middle = FLUID / (VP_F if with_fluid else VP_S)
    return below / VP_S + middle + above / VP_S + DELAY


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout, solver_argv  # noqa: E402



def _box() -> dict:
    return {"box": {
        "dimension": 2,
        "origin": [0.0, -SZ],
        "size": [SX],
        "elements": [NX],
        "geometry_order": 2,
        # Solid, fluid, solid — the arrangement of an Earth, flattened. Two
        # interfaces, and `fluid: true` on the middle band is the only thing
        # that says so.
        "bands": [
            {"name": "upper", "thickness": UPPER, "elements": 8,
             "attribute": 1},
            {"name": "ocean", "thickness": FLUID, "elements": 5,
             "attribute": 2, "fluid": True},
            {"name": "lower", "thickness": LOWER, "elements": 11,
             "attribute": 3},
        ],
    }}


def _config(mesh_file: Path, out_dir: Path) -> dict:
    return {
        "name": "two interface transfer",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {
            "type": "coupled",
            "fluid": {"attribute": 2, "type": "isotropic_acoustic",
                      "format": "constant", "vp": VP_F, "rho": RHO_F},
            # Both solid bands, one domain in two pieces -- which the coupled
            # path has to extract in one cut.
            "solid": {"attributes": [1, 3], "type": "isotropic_elastic",
                      "format": "constant", "vp": VP_S, "vs": VS_S,
                      "rho": RHO_S},
        },
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom"],
                                   "thickness": 300.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": list(SRC),
            "moment_tensor": {"Mxx": 1.0e12, "Myy": 1.0e12, "Mxy": 0.0},
            "wavelet": {"type": "ricker", "frequency": F0, "delay": DELAY,
                        "amplitude": 1.0}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seis"},
            "type": ["VEL"],
            "list": [{"name": "RTOP", "location": list(RECV_TOP)},
                     {"name": "RREF", "location": list(RECV_REF)}]},
    }


def _trace(out_dir: Path, name: str) -> list[float]:
    hits = sorted(out_dir.rglob(f"{name}_y_*.v"))
    assert hits, (f"no trace for {name} under {out_dir}: "
                  f"{sorted(p.name for p in out_dir.rglob('*'))}")
    return [float(l.split()[-1]) for l in hits[-1].read_text().splitlines()
            if l.strip() and not l.startswith("#")]


@pytest.fixture(scope="module")
def sandwich(executable, tmp_path_factory, mpi_cmd):
    """One run: a shot below the fluid, recorded above it."""
    work = tmp_path_factory.mktemp("two_interface")
    box_yaml = work / "box.yaml"
    mesh_file = work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(_tool(executable, "box_mesh")),
                          "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")

    out_dir = work / "out"
    out_dir.mkdir(exist_ok=True)
    cfg = work / "run.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir), sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg),
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return mesh_file, out_dir


def test_the_mesh_has_two_fluid_solid_boundaries(sandwich):
    """One fluid layer, two boundaries, and the mesh names both.

    Named singly, the run would couple one of them and leave the other with no
    exchange across it -- and say nothing, because the name was still there.
    """
    mesh_file, _ = sandwich
    text = mesh_file.read_text()
    start = text.index('"fluid_solid"')
    count = int(text[start:].splitlines()[1])
    assert count == 2, (
        f"fluid_solid names {count} attributes; a fluid layer has a top and a "
        "bottom, and both have to be coupled")


def test_energy_crosses_the_fluid_layer(sandwich):
    """The shot below the fluid is recorded above it."""
    _, out_dir = sandwich
    top = _trace(out_dir, "RTOP")
    ref = _trace(out_dir, "RREF")

    assert max(abs(v) for v in ref) > 0.0, "the source never fired"

    peak = max(abs(v) for v in top)
    # Before anything can have arrived, whatever is there is numerical.
    quiet_until = int(0.5 * _predicted_arrival(with_fluid=True) / DT)
    noise = max(abs(v) for v in top[:quiet_until])
    assert peak > 20.0 * noise, (
        f"the top receiver's peak ({peak:.3e}) is not clear of what was there "
        f"before any arrival ({noise:.3e}); nothing crossed the fluid")


def test_it_arrived_by_way_of_the_fluid(sandwich):
    """And it took the time a fluid leg takes, not the time solid would.

    This is the assertion that distinguishes "both interfaces transferred" from
    "something reached the top". The fluid is half the speed of the solid, so
    the two predictions are far apart -- 0.383 s against 0.283 s -- and the
    sample the peak lands on cannot be consistent with both.
    """
    _, out_dir = sandwich
    top = _trace(out_dir, "RTOP")

    peak_i = max(range(len(top)), key=lambda i: abs(top[i]))
    measured = peak_i * DT

    through_fluid = _predicted_arrival(with_fluid=True)
    all_solid = _predicted_arrival(with_fluid=False)

    # A Ricker's peak trails its onset, so the measured maximum lands after the
    # first arrival rather than on it. Half a period is the allowance.
    tol = 0.5 / F0
    assert abs(measured - through_fluid) < tol, (
        f"peak at {measured:.4f} s; solid-fluid-solid predicts "
        f"{through_fluid:.4f} s (tolerance {tol:.4f} s)")
    assert abs(measured - all_solid) > tol, (
        f"peak at {measured:.4f} s is also consistent with an all-solid path "
        f"({all_solid:.4f} s), so the fluid leg is not being measured")
