# SPDX-License-Identifier: GPL-3.0-or-later
"""The acquisitions `relative_to` exists for, on a mesh whose surface is not flat.

On a flat box a datum is a convenience: `surface` and the coordinate agree, and
writing either is a matter of taste. Under relief they stop agreeing, and the
difference is the whole feature -- a land array is deployed *on the ground*, a
streamer is towed at a fixed depth *below the sea*, a borehole string hangs from
*the wellhead*. None of those is a z coordinate, and on a mesh whose surface
undulates by hundreds of metres none of them can be written as one.

What the run itself reports is used as the measurement: the HDF5 receiver output
carries `@position` per station, and that is the *placed* position, written after
projection. So these tests read back where each station actually ended up rather
than inferring it from a waveform.

The assertions are internal, needing no analytic model of the surface. The mesh's
relief is low-passed to what its geometry order can carry, so the surface is not
the sine that was asked for and comparing against that sine would measure the
filter. Instead:

    the shape     `surface` at offset 0 lands on a surface that *varies with x*
    the offset    `surface` at offset -d lands exactly d below that, everywhere
    the coordinate  an absolute z lands at that z, and falls out of the mesh
                    wherever the ground has risen above it

The last is what a datum is worth in practice. Stations written at a nominal
z = 0 on a mesh whose surface reaches +300 m are inside the rock at the ridges
and outside the mesh in the troughs, where they are silently dropped and simply
produce no trace. Writing them against the surface keeps every one of them.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import yaml

h5py = pytest.importorskip("h5py")

SX = 6000.0
SZ = 3000.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0
F0 = 6.0
NX = 48
ORDER = 3
NT = 600
DT = 4.0e-4

#: Relief amplitude. Half the stations sit over ground that has risen above
#: z = 0 and half over ground that has fallen below it, which is what makes the
#: nominal-coordinate spelling lose some and keep others.
RELIEF = 300.0

#: Stations spread across one period of the ridge, away from the tapered edges.
STATION_X = [1200.0, 1800.0, 2400.0, 3000.0, 3600.0, 4200.0, 4800.0]
SRC = (900.0, -900.0)


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout, solver_argv, placed_positions  # noqa: E402



def _grid(path: Path, amplitude: float) -> None:
    """A ridge spanning the box, as elevations offset from the flat surface."""
    n, dx = 241, SX / 240
    rows = [amplitude * math.sin(2.0 * math.pi * (i * dx) / SX)
            for i in range(n)]
    path.write_text(f"{n}\n{dx}\n0.0\n" + "\n".join(f"{v:.9g}" for v in rows)
                    + "\n")


def _box(grid_file: Path | None) -> dict:
    box = {
        "dimension": 2,
        "origin": [0.0, -SZ],
        "size": [SX],
        "elements": [NX],
        "geometry_order": 2,
        "topography_nodes": 5.0,
        "bands": [{"name": "crust", "thickness": SZ, "elements": 24,
                   "attribute": 1}],
    }
    if grid_file is not None:
        box["surfaces"] = [{"name": "surface", "at": "top",
                            "file": str(grid_file), "taper_depth": 1200.0}]
    return {"box": box}


def _config(mesh_file: Path, out_dir: Path, z: float,
            datum: str | None) -> dict:
    receivers = {
        "output": {"formats": ["hdf5"], "filename": "seis"},
        "type": ["VEL"],
        "list": [{"name": f"R{i:02d}", "location": [x, z]}
                 for i, x in enumerate(STATION_X)],
    }
    if datum is not None:
        receivers["relative_to"] = datum
    return {
        "name": "relative_to acquisition",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom"],
                                   "thickness": 600.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": list(SRC),
            "moment_tensor": {"Mxx": 1.0e12, "Myy": 1.0e12, "Mxy": 0.0},
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.2,
                        "amplitude": 1.0}}]},
        "receivers": receivers,
    }


def _build(mesh_tool: Path, work: Path, tag: str, relief: float) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    grid = None
    if relief > 0.0:
        grid = work / f"{tag}.grid"
        _grid(grid, relief)
    box_yaml = work / f"{tag}_box.yaml"
    mesh_file = work / f"{tag}.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(grid), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file


def _placed(exe: Path, mesh_file: Path, work: Path, tag: str, z: float,
            datum: str | None, mpi_cmd: str) -> dict[str, float]:
    """Run, and return {station: placed vertical coordinate}.

    A station the run dropped is simply absent from the result -- which is what
    a filtered receiver looks like from outside: no trace, no group, no error.
    """
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, z, datum),
                                  sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", cfg),
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")

    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    out: dict[str, float] = {}
    for name, group in placed_positions(hits[-1]).items():
        out[name] = float(group[1])
    return out


@pytest.fixture(scope="module")
def ridge(executable, tmp_path_factory):
    """A mesh whose surface rises 300 m and falls 300 m across the stations."""
    work = tmp_path_factory.mktemp("relative_to_acquisition")
    return _build(_tool(executable, "box_mesh"), work, "ridge", RELIEF), work


@pytest.fixture(scope="module")
def on_the_ground(executable, ridge, mpi_cmd):
    """`surface` at offset 0 — a land array, deployed on the ground."""
    mesh_file, work = ridge
    return _placed(executable, mesh_file, work, "ground0", 0.0, "surface",
                   mpi_cmd)


# ---------------------------------------------------------------------------
# The surface is followed, not guessed at
# ---------------------------------------------------------------------------

def test_a_land_array_lands_on_the_relief(on_the_ground):
    """Every station is placed, and they are not all at the same height."""
    assert len(on_the_ground) == len(STATION_X), (
        f"only {len(on_the_ground)} of {len(STATION_X)} stations were placed: "
        f"{sorted(on_the_ground)}")

    spread = max(on_the_ground.values()) - min(on_the_ground.values())
    assert spread > 0.5 * RELIEF, (
        f"the placed stations span only {spread:.1f} m on a surface with "
        f"{2 * RELIEF:.0f} m of relief; the projector is returning a constant "
        "height rather than following the ground")


def test_a_streamer_hangs_a_fixed_depth_below_it(executable, ridge,
                                                 on_the_ground, mpi_cmd,
                                                 placement_abs):
    """Offset -200 is 200 m below the ground, station by station.

    Asserted against the run's own surface rather than the sine that was asked
    for: the relief is low-passed to what the geometry order can carry, so
    comparing with the sine would measure the filter instead of the datum.
    """
    mesh_file, work = ridge
    towed = _placed(executable, mesh_file, work, "towed", -200.0, "surface",
                    mpi_cmd)
    assert set(towed) == set(on_the_ground)
    for name, z in towed.items():
        assert z == pytest.approx(on_the_ground[name] - 200.0,
                                  abs=placement_abs), (
            f"{name} sits {on_the_ground[name] - z:.3f} m below the ground "
            "where 200 m was asked for")


def test_a_borehole_string_hangs_from_the_wellhead(executable, ridge,
                                                   on_the_ground, mpi_cmd,
                                                   placement_abs):
    """And the same holds far below it, not only near the surface."""
    mesh_file, work = ridge
    deep = _placed(executable, mesh_file, work, "deep", -1500.0, "surface",
                   mpi_cmd)
    assert set(deep) == set(on_the_ground)
    for name, z in deep.items():
        assert z == pytest.approx(on_the_ground[name] - 1500.0,
                                  abs=placement_abs)


# ---------------------------------------------------------------------------
# What it is worth: the coordinate spelling loses stations
# ---------------------------------------------------------------------------

def test_a_nominal_coordinate_loses_the_stations_in_the_troughs(
        executable, ridge, on_the_ground, mpi_cmd):
    """z = 0 is inside the rock at the ridges and outside the mesh in the
    troughs, and the ones outside are dropped without a word."""
    mesh_file, work = ridge
    flat = _placed(executable, mesh_file, work, "nominal", 0.0, None, mpi_cmd)

    assert len(flat) < len(on_the_ground), (
        "writing the stations at a nominal z = 0 kept all of them, so the "
        "relief is not reaching the mesh and this file proves nothing")
    for z in flat.values():
        assert z == pytest.approx(0.0, abs=1e-9), (
            "a station written as a coordinate was moved; only a datum moves "
            "anything")


# ---------------------------------------------------------------------------
# Multi-scale: the same acquisition on two meshes
# ---------------------------------------------------------------------------

def test_the_same_array_follows_each_mesh_it_is_run_on(executable, ridge,
                                                       on_the_ground, mpi_cmd):
    """A band loop runs one acquisition on several meshes, and their surfaces
    are not the same surface.

    Written as coordinates, a station keeps its z and therefore sits at a
    *different depth* in each mesh -- a bias that changes between bands, so it
    corrupts the progression rather than merely offsetting the result. Written
    against the surface, it keeps its depth and moves with the ground.
    """
    _, work = ridge
    flat_mesh = _build(_tool(executable, "box_mesh"), work, "flat", 0.0)

    on_flat = _placed(executable, flat_mesh, work, "flat_datum", 0.0,
                      "surface", mpi_cmd)
    assert set(on_flat) == set(on_the_ground)

    # The flat mesh's surface is one height everywhere; the ridge's is not.
    assert max(on_flat.values()) - min(on_flat.values()) == pytest.approx(
        0.0, abs=1e-9)
    moved = max(abs(on_flat[n] - on_the_ground[n]) for n in on_flat)
    assert moved > 0.5 * RELIEF, (
        f"the array sat within {moved:.1f} m of the same absolute height on "
        "both meshes, so it did not follow either surface")


# ---------------------------------------------------------------------------
# What must break
#
# A datum that cannot be resolved has to stop the run, not leave the station
# at the coordinate it was written with.
# ---------------------------------------------------------------------------

def _must_fail(res, *fragments: str) -> None:
    assert res.returncode != 0, (
        f"the run succeeded when it should have failed:\n{res.stdout[-2000:]}")
    blob = (res.stdout + res.stderr).lower()
    for f in fragments:
        assert f.lower() in blob, (
            f"the message does not mention {f!r}:\n{res.stdout[-2000:]}\n"
            f"{res.stderr[-2000:]}")


def _try(exe, mesh_file, work, tag, receivers_patch, mpi_cmd):
    """Run with `receivers:` patched, and hand back the result unjudged."""
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config(mesh_file, out_dir, 0.0, None)
    cfg["receivers"].update(receivers_patch)
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return subprocess.run(solver_argv(exe, "--config", path),
                          capture_output=True, text=True, timeout=sim_timeout(1800))


def test_a_misspelt_datum_is_refused(executable, ridge, mpi_cmd):
    """`groud` is not a datum, and must not be read as a boundary name that
    happens not to exist and therefore does nothing."""
    mesh_file, work = ridge
    res = _try(executable, mesh_file, work, "typo",
               {"relative_to": "groud"}, mpi_cmd)
    _must_fail(res, "groud")


def test_a_datum_naming_nothing_on_the_mesh_is_refused(executable, ridge,
                                                       mpi_cmd):
    """A mesh with sets does not make every name legal, and the message says
    what it does carry so the fix is visible from it."""
    mesh_file, work = ridge
    res = _try(executable, mesh_file, work, "unknown",
               {"relative_to": "basement"}, mpi_cmd)
    _must_fail(res, "basement", "free_surface")


def test_the_seafloor_of_a_dry_mesh_is_refused(executable, ridge, mpi_cmd):
    """`seafloor` is a word for the bottom of the sea, and this mesh has none:
    no fluid-solid interface and no `boundary.ocean_load` carrying the water
    on its free surface. Resolving it to the ground anyway would place a node
    meant for a seabed on a hilltop; the message says why and what to write."""
    mesh_file, work = ridge
    res = _try(executable, mesh_file, work, "dry_seafloor",
               {"relative_to": "seafloor"}, mpi_cmd)
    _must_fail(res, "seafloor", "ocean_load", "ground")


def test_a_depth_below_nothing_is_refused(executable, ridge, mpi_cmd):
    """`depth_below` on a box is a depth below a boundary, and with no
    `relative_to` the config has not said which: refused before the run,
    rather than read as a depth below z = 0."""
    mesh_file, work = ridge
    res = _try(executable, mesh_file, work, "depth_below_nothing",
               {"depth_below": 200.0}, mpi_cmd)
    _must_fail(res, "depth_below", "relative_to")


def test_a_datum_on_a_receiver_line_is_refused(executable, ridge, mpi_cmd):
    """`receivers.line` takes start, end and count and nothing else.

    The line inherits the section's datum; accepting a second one on the line
    itself would be a third place to say it, and silently ignoring the key is
    how a station ends up somewhere nobody wrote.
    """
    mesh_file, work = ridge
    res = _try(executable, mesh_file, work, "online",
               {"list": None,
                "line": {"start": [1200.0, 0.0], "end": [4800.0, 0.0],
                         "n_points": 4, "relative_to": "surface"}},
               mpi_cmd)
    _must_fail(res, "relative_to")


# ---------------------------------------------------------------------------
# The axes that do not interact — one case each
#
# A datum is resolved once per run, in one place per kind, so these cannot fail
# independently of the rows above. They are here because that claim is the
# reason the table is 24 rows and not 24 times twelve, and it stops being true
# the moment a fifth position route appears.
# ---------------------------------------------------------------------------

def test_a_line_of_stations_inherits_the_sections_datum(executable, ridge,
                                                        on_the_ground, mpi_cmd):
    """The `line` route reaches the same placement the `list` route does."""
    mesh_file, work = ridge
    out_dir = work / "line_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config(mesh_file, out_dir, 0.0, "surface")
    del cfg["receivers"]["list"]
    cfg["receivers"]["line"] = {"start": [STATION_X[0], 0.0],
                                "end": [STATION_X[-1], 0.0],
                                "n_points": len(STATION_X)}
    path = work / "line.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", path),
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    assert res.returncode == 0, f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"

    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits
    placed = sorted(float(p[1]) for p in placed_positions(hits[-1]).values())

    # The line is spaced evenly between the same endpoints as the list, so the
    # set of heights is the same set, whatever the stations are called.
    assert placed == pytest.approx(sorted(on_the_ground.values()), abs=1e-9), (
        "a line of stations was placed differently from the same stations "
        "written out one by one")


# ---------------------------------------------------------------------------
# receivers.depth_below: one depth for every station of the run
# ---------------------------------------------------------------------------

def _run_receivers(exe, mesh_file, work, tag, receivers):
    """Run with `receivers:` replaced; return (placed heights, stderr+stdout)."""
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config(mesh_file, out_dir, 0.0, None)
    cfg["receivers"] = dict(receivers, output=cfg["receivers"]["output"],
                            type=cfg["receivers"]["type"])
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", path),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800))
    assert res.returncode == 0, f"{res.stdout[-2000:]}\n{res.stderr[-2000:]}"
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    placed = {n: float(p[1]) for n, p in placed_positions(hits[-1]).items()}
    return placed, res.stdout + res.stderr


#: Offsets the stations state of their own, all of which `depth_below`
#: overrides. One of them already is the depth, so the warning has one fewer
#: to count than there are stations.
OWN_OFFSETS = [0.0, -50.0, -200.0, -999.0, 120.0, -10.0, -400.0]


def test_depth_below_hangs_every_station_that_far_below_the_datum(
        executable, ridge, on_the_ground, mpi_cmd, placement_abs):
    """Every station 200 m below the ground, whatever its own offset said."""
    mesh_file, work = ridge
    placed, said = _run_receivers(executable, mesh_file, work, "depth_below", {
        "relative_to": "surface", "depth_below": 200.0,
        "list": [{"name": f"R{i:02d}", "location": [x, OWN_OFFSETS[i]]}
                 for i, x in enumerate(STATION_X)]})
    assert set(placed) == set(on_the_ground)
    for name, z in placed.items():
        assert z == pytest.approx(on_the_ground[name] - 200.0,
                                  abs=placement_abs), (
            f"{name} sits {on_the_ground[name] - z:.3f} m below the ground "
            "where depth_below asked for 200 m")
    # Said once, with the count of the offsets it overrode: neither the one
    # equal to depth_below nor the one at zero, which states no offset.
    assert said.count("depth_below") >= 1
    assert "5 of 7" in said, said[-2000:]


def test_depth_below_reaches_a_line_of_stations(executable, ridge,
                                                on_the_ground, mpi_cmd,
                                                placement_abs):
    """The `line` route takes the depth as the `list` route does."""
    mesh_file, work = ridge
    placed, _ = _run_receivers(executable, mesh_file, work, "depth_below_line", {
        "relative_to": "surface", "depth_below": 200.0,
        "line": {"start": [STATION_X[0], 0.0], "end": [STATION_X[-1], 0.0],
                 "n_points": len(STATION_X)}})
    want = sorted(z - 200.0 for z in on_the_ground.values())
    assert sorted(placed.values()) == pytest.approx(
        want, abs=max(1e-9, placement_abs))
