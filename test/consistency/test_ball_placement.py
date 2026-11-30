# SPDX-License-Identifier: GPL-3.0-or-later
"""Placing stations on a whole Earth, across the cubed sphere's own seams.

A ball is six panels stitched together, and the stitches are where a search
over faces has to be right rather than nearly right. Every datum test before
this one used a chunk -- one panel, no seam -- so the case that matters on a
whole Earth had no coverage at all.

It broke there. `FootOnElement` solves for the point where the ray crosses a
face and reported success whenever its last reference point happened to sit
inside the element, whether or not the iteration had converged. On a sphere
every face is curved and most of them face away from the station, so a face a
quarter of the world away could exhaust its 32 steps, stop moving, and be
accepted. `Project` takes the first face that reports a foot, so a false one
also stopped the right face from ever being tried.

Measured on the normal-mode mesh, 17 stations along the equator: four of them
-- at longitudes 40, 50, 130 and 140, the elements either side of the seams at
45 and 135 -- were placed at a radius of 360.612 km, inside the inner core,
having been "found" on the free surface some 87 degrees away. The other
thirteen were correct. With the convergence check the same run places all
seventeen within 5 m of the surface.

The stations here straddle all four equatorial seams and the polar panel's
edge, because that is where the failure lived.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import yaml

h5py = pytest.importorskip("h5py")

PREM_SURFACE = 6371000.0

#: Either side of each seam, plus mid-panel controls. The equatorial seams sit
#: at 45, 135, -135 and -45; a station 5 degrees off one is in the element that
#: touches it, which is exactly where the wrong face was being accepted.
EQUATOR = [40.0, 45.0, 50.0, 90.0, 130.0, 135.0, 140.0, 180.0,
           -140.0, -135.0, -130.0, -90.0, -50.0, -45.0, -40.0, 0.0]

#: And the seam between an equatorial panel and the polar one, which a purely
#: equatorial array never crosses.
MERIDIONAL = [(40.0, 20.0), (45.0, 20.0), (50.0, 20.0), (85.0, 20.0),
              (-40.0, 20.0), (-45.0, 20.0), (-50.0, 20.0), (-85.0, 20.0)]

BOREHOLE = 50000.0


def _stations() -> list[tuple[str, float, float, float]]:
    out = [(f"E{i:02d}", 0.0, lon, 0.0) for i, lon in enumerate(EQUATOR)]
    out += [(f"M{i:02d}", lat, lon, 0.0)
            for i, (lat, lon) in enumerate(MERIDIONAL)]
    # One below the surface, to show the depth is still measured from the
    # surface the search found rather than from wherever it stopped.
    out.append(("DEEP", 0.0, 45.0, BOREHOLE))
    return out


from conftest import binary_in, solver_argv, sim_timeout, placed_positions  # noqa: E402



def _mesh(build_dir: Path, work: Path) -> Path:
    """A whole Earth, coarse but not so coarse that its own surface is the
    story.

    The seams are a property of the cubed sphere rather than of its
    resolution, so this is built as small as it can be and still have a
    surface worth measuring against. Measured: at four elements a panel and
    geometry order 2 the free surface sags 2006 m between its nodes, which is
    the interpolation and not a placement; at eight and order 4 it holds to
    8 m. The second is what a whole-Earth run uses and what makes the
    assertions below sharp.
    """
    work.mkdir(parents=True, exist_ok=True)
    mesh_file = work / "ball.mesh"
    spec = {
        "name": "a coarse whole Earth",
        "simulation": {"order": 4},
        "mesh": {"type": "cubed_sphere", "model": "prem", "ellipticity": False,
                 "file": str(mesh_file), "max_freq": 0.002, "ppw": 4.0,
                 "cubed_sphere": {"domain": "ball", "n_along": 8,
                                  "geometry_order": 4}},
    }
    p = work / "ball.mesh.yaml"
    p.write_text(yaml.safe_dump(spec, sort_keys=False))
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"),
                                     "--config", p),
                         capture_output=True, text=True,
                         timeout=sim_timeout(900), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"sphere_mesh failed:\n{res.stdout[-2500:]}\n{res.stderr[-2500:]}")
    return mesh_file


def _config(mesh_file: Path, out_dir: Path) -> dict:
    return {
        "name": "stations on a whole Earth",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.2, "steps": 5,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file), "model": "prem",
                 "ellipticity": False, "max_freq": 0.002, "ppw": 4.0},
        # The core is fluid, so a whole Earth is always a coupled run.
        "material": {
            "type": "coupled",
            "fluid": {"attributes": [2], "type": "isotropic_acoustic",
                      "format": "radial_1d", "model": "prem",
                      "ellipticity": False},
            "solid": {"attributes": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                      "type": "isotropic_elastic", "format": "radial_1d",
                      "model": "prem", "ellipticity": False},
        },
        "boundary": {}, "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "latitude": 0.0, "longitude": 0.0,
            "depth": 300000.0,
            "moment_tensor": {"Mrr": 1.0e20, "Mtt": 0.0, "Mpp": 0.0,
                              "Mrt": 0.0, "Mrp": 0.0, "Mtp": 0.0},
            "wavelet": {"type": "ricker", "frequency": 0.002, "delay": 600.0,
                        "amplitude": 1.0}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["DISP"],
                      "list": [{"name": n, "latitude": la, "longitude": lo,
                                "depth": d} for n, la, lo, d in _stations()]},
    }


@pytest.fixture(scope="module")
def placed(executable, build_dir, tmp_path_factory, mpi_cmd):
    work = tmp_path_factory.mktemp("gr_ball_placement")
    mesh_file = _mesh(build_dir, work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / "run.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir), sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    out = {}
    for name, g in placed_positions(hits[-1]).items():
        p = g
        out[name] = math.sqrt(sum(float(v) ** 2 for v in p))
    return out, (res.stdout + res.stderr)


def test_every_station_lands_on_the_surface(placed):
    """None of them on a face somewhere else on the globe.

    A hundred metres, against about 8 m of relief on this mesh.
    """
    radii, _ = placed
    for name, _, _, depth in _stations():
        want = PREM_SURFACE - depth
        assert abs(radii[name] - want) < 100.0, (
            f"{name} was placed at a radius of {radii[name] / 1e3:.3f} km "
            f"where {want / 1e3:.3f} km was asked for -- a face "
            f"{math.degrees(math.acos(max(-1.0, min(1.0, radii[name] / want)))):.1f} "
            "degrees away would look like this")


def test_the_seams_are_no_different_from_the_middle_of_a_panel(placed):
    """The failure was not a wrong answer everywhere; it was a wrong answer at
    the stitches. So the spread across the array is the assertion."""
    radii, _ = placed
    surface = {n: r for n, r in radii.items() if not n.startswith("DEEP")}
    spread = max(surface.values()) - min(surface.values())
    assert spread < 100.0, (
        f"the array spans {spread:.1f} m of radius; a seam station is being "
        "placed on a different surface from a mid-panel one")


def test_a_depth_still_hangs_below_the_surface_it_found(placed):
    """And the offset is measured from that surface, not from the table."""
    radii, _ = placed
    at_seam = radii["E01"]              # longitude 45, the seam itself
    assert radii["DEEP"] == pytest.approx(at_seam - BOREHOLE, abs=1.0), (
        f"the deep station sits {at_seam - radii['DEEP']:.1f} m under the one "
        f"above it where {BOREHOLE:.0f} m was asked for")


def test_nothing_had_to_be_nudged_back_into_the_mesh(placed):
    """A station placed on the surface the mesh has is inside the mesh.

    `NudgeMissedPointsInward` exists for stations written at a radius the mesh
    does not reach. Measuring the depth from the mesh's own surface should
    leave it nothing to do, and if it is still working the placement is not.
    """
    _, log = placed
    assert "Receivers filtered" not in log, log[-2000:]
