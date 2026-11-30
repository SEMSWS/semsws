# SPDX-License-Identifier: GPL-3.0-or-later
"""Placing a station or a shot against a boundary instead of the origin.

`relative_to:` says which boundary a vertical coordinate is measured from, so
that "200 m into the rock" survives a mesh whose seabed is not where the
coordinate system's zero is. The claim is that it is only a way of *writing* a
position: a point spelled against a datum and the same point spelled as a
coordinate must give the same seismogram, exactly, not nearly.

Which makes the anti-vacuous half mandatory. Two spellings agreeing proves
nothing if `relative_to` were ignored altogether -- both would then be read as
plain coordinates and would of course agree. So every equality below is paired
with a third spelling that must *differ*, and the pair only means something
together.

The box is water over crust, because that is where the two words come apart:
`surface` is the top of the sea and `ground` the top of the rock, and a mesh
with no water cannot tell the difference. The mesher names both -- `free_surface`
on the top of the box, `fluid_solid` on the seam -- so all four spellings of one
point are available:

    plain     location [x, -800]                    the coordinate itself
    ground    relative_to ground,  location [x, -200]   200 m below the seabed
    surface   relative_to surface, location [x, -800]   800 m below the sea
    named     relative_to fluid_solid, location [x, -200]

Both of the source-side faults this pins were silent. `ground` on a source
resolved to the free surface, ignoring the water, so a shot meant for the seabed
was fired from the sea surface; and the projector was built on the fluid or
solid submesh, which carries none of the mesh's boundary names, so `fluid_solid`
was not found at all. Receivers were right, because they are handed the parent
mesh; sources were not, because they were handed neither.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

SX = 4000.0
WATER, CRUST = 600.0, 1800.0        # thicknesses, top-down
SEABED = -WATER                     # z of the fluid-solid interface
SEA = 0.0                           # z of the free surface

VP_F, RHO_F = 1500.0, 1000.0
VP_S, VS_S, RHO_S = 3000.0, 1732.0, 2500.0

F0 = 8.0
NX = 32
ORDER = 3
NT = 2400
DT = 4.0e-4
DELAY = 0.15

SRC_X = 1400.0
SRC_Z = -800.0                      # 200 m into the rock; every spelling means this
RECV = (2600.0, -1000.0)


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout, solver_argv  # noqa: E402



def _box() -> dict:
    return {"box": {
        "dimension": 2,
        "origin": [0.0, -(WATER + CRUST)],
        "size": [SX],
        "elements": [NX],
        "geometry_order": 2,
        # Top-down. `fluid: true` is what names the seam `fluid_solid`; nothing
        # in this file says the word.
        "bands": [
            {"name": "water", "thickness": WATER, "elements": 8,
             "attribute": 1, "fluid": True},
            {"name": "crust", "thickness": CRUST, "elements": 16,
             "attribute": 2},
        ],
    }}


def _config(mesh_file: Path, out_dir: Path, src: dict) -> dict:
    """A coupled run whose only variable is how the source states its position."""
    source = {"type": "moment_tensor",
              "moment_tensor": {"Mxx": 1.0e10, "Myy": 1.0e10, "Mxy": 0.0},
              "wavelet": {"type": "ricker", "frequency": F0, "delay": DELAY,
                          "amplitude": 1.0}}
    source.update(src)
    return {
        "name": "relative_to",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {
            "type": "coupled",
            "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                      "format": "constant", "vp": VP_F, "rho": RHO_F},
            "solid": {"attribute": 2, "type": "isotropic_elastic",
                      "format": "constant", "vp": VP_S, "vs": VS_S,
                      "rho": RHO_S},
        },
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [source]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            # Solid-side, so it records the shot in the rock. The station is
            # written as a plain coordinate throughout: only the source moves.
            "type": ["VEL"],
            "list": [{"name": "R01", "location": list(RECV)}]},
    }


def _trace(out_dir: Path) -> list[float]:
    hits = sorted(out_dir.rglob("R01_x_*.v"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}: "
                    f"{sorted(p.name for p in out_dir.rglob('*'))}")
    rows = [float(l.split()[-1]) for l in hits[-1].read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    assert rows
    return rows


def _build(mesh_tool: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    box_yaml = work / "box.yaml"
    mesh_file = work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file


def _run(exe: Path, mesh_file: Path, work: Path, tag: str, src: dict,
         mpi_cmd: str, np_: int, expect_failure: bool = False):
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, src),
                                  sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if expect_failure:
        return res
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


#: The four ways of writing one point, 200 m below the seabed. An offset is
#: added to the datum, so it is the target's height above that datum: negative
#: is below, whichever way the axis counts.
SPELLINGS = {
    "plain":   {"location": [SRC_X, SRC_Z]},
    "ground":  {"location": [SRC_X, SRC_Z - SEABED], "relative_to": "ground"},
    "surface": {"location": [SRC_X, SRC_Z - SEA], "relative_to": "surface"},
    "named":   {"location": [SRC_X, SRC_Z - SEABED],
                "relative_to": "fluid_solid"},
    "seafloor": {"location": [SRC_X, SRC_Z - SEABED],
                 "relative_to": "seafloor"},
}


@pytest.fixture(scope="module")
def mesh(executable, tmp_path_factory) -> tuple[Path, Path]:
    work = tmp_path_factory.mktemp("relative_to")
    return _build(_tool(executable, "box_mesh"), work), work


@pytest.fixture(scope="module")
def traces(executable, mesh, mpi_cmd):
    """One run per spelling, kept for the module: they are compared repeatedly."""
    mesh_file, work = mesh
    cache: dict[str, list[float]] = {}

    def get(tag: str, src: dict) -> list[float]:
        if tag not in cache:
            cache[tag] = _run(executable, mesh_file, work, tag, src, mpi_cmd, 1)
        return cache[tag]

    return get


def test_the_mesh_names_both_boundaries(mesh):
    """Neither spelling can be resolved unless the mesher wrote both names."""
    mesh_file, _ = mesh
    text = mesh_file.read_text()
    assert '"free_surface"' in text, "no free_surface for `surface` to mean"
    assert '"fluid_solid"' in text, (
        "no fluid_solid for `ground` to mean; the water band's fluid flag "
        "should have named the seam")
    assert '"base of water"' in text


@pytest.mark.parametrize("spelling", ["ground", "surface", "named", "seafloor"])
def test_a_datum_places_a_source_where_the_coordinate_does(traces, spelling):
    """Every spelling of the point is the same point, to the last bit.

    Before the fix, `ground` put the shot at the sea surface -- 200 m below it,
    in the water -- where a moment tensor belongs to the solid submesh and is
    not found, so the run stopped. `named` never resolved at all: the submesh
    the projector was built on carries none of the parent's boundary names.
    """
    plain = traces("plain", SPELLINGS["plain"])
    other = traces(spelling, SPELLINGS[spelling])

    assert len(plain) == len(other)
    worst = max(abs(a - b) for a, b in zip(plain, other))
    assert worst == 0.0, (
        f"'{spelling}' placed the source somewhere else than the coordinate "
        f"did (worst sample differs by {worst:.3e})")


def test_the_datum_is_not_being_ignored(traces):
    """The control: change the offset and the seismogram must change.

    Without this the agreement above is vacuous -- a `relative_to` that were
    dropped on the floor would leave every spelling a plain coordinate, and
    they would all agree for the wrong reason.
    """
    at_seabed = traces("ground", SPELLINGS["ground"])
    deeper = traces("ground_deep", {"location": [SRC_X, -1400.0],
                                    "relative_to": "ground"})

    peak = max(abs(v) for v in at_seabed)
    assert peak > 0.0, "the shallow shot recorded nothing; nothing is proved"
    moved = max(abs(a - b) for a, b in zip(at_seabed, deeper))
    assert moved > 1e-6 * peak, (
        "1400 m deeper changed nothing, so the offset is not reaching the "
        "placement and the spellings above agree vacuously")


def test_a_node_on_the_seabed_is_written_as_ground(executable, mesh, mpi_cmd):
    """An ocean-bottom node, the acquisition `ground` exists for.

    The station side of the same claim the source tests make: a receiver put on
    the seabed by name records what one put there by coordinate records. It is
    here rather than with the other acquisitions because only a coupled run has
    a seabed at all, and this file is where the water is.
    """
    mesh_file, work = mesh
    src = SPELLINGS["plain"]

    def trace_with(tag: str, station: dict) -> list[float]:
        out_dir = work / f"{tag}_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = work / f"{tag}.yaml"
        cfg = _config(mesh_file, out_dir, src)
        cfg["receivers"]["list"] = [station]
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        res = subprocess.run(solver_argv(executable, "--config", cfg_path),
                             capture_output=True, text=True, timeout=sim_timeout(1800))
        assert res.returncode == 0, (
            f"semsws failed for {tag}:\n{res.stdout[-2000:]}\n"
            f"{res.stderr[-2000:]}")
        return _trace(out_dir)

    by_name = trace_with("obn_named", {
        "name": "R01", "location": [RECV[0], 0.0], "relative_to": "ground"})
    by_coord = trace_with("obn_coord", {
        "name": "R01", "location": [RECV[0], SEABED]})

    assert len(by_name) == len(by_coord)
    worst = max(abs(a - b) for a, b in zip(by_name, by_coord))
    assert worst == 0.0, (
        f"a node placed on `ground` differs from one placed at the seabed "
        f"coordinate by {worst:.3e}")


def test_ground_and_surface_are_different_boundaries(traces):
    """And they are not the same word twice.

    `ground` and `surface` agree on a mesh with no water, and the resolver says
    so deliberately. Here there is water, so the same offset from each must land
    600 m apart -- if they agree, `ground` has fallen through to the free
    surface, which is the bug this file exists for.

    The offset is 800 m so that both land in the rock: a moment tensor is a
    solid-side source, and one placed in the water is not found at all, which
    would stop the run instead of answering the question.
    """
    from_ground = traces("ground_800", {"location": [SRC_X, -800.0],
                                        "relative_to": "ground"})
    # 800 m below the sea surface is the point every spelling above names.
    from_surface = traces("surface", SPELLINGS["surface"])

    peak = max(abs(v) for v in from_surface)
    apart = max(abs(a - b) for a, b in zip(from_ground, from_surface))
    assert apart > 1e-6 * peak, (
        "the same offset from `ground` and from `surface` gave the same "
        "seismogram, so `ground` ignored the water")


# ---------------------------------------------------------------------------
# receivers.depth_below, measured from the seafloor
# ---------------------------------------------------------------------------

def _station_trace(executable, mesh, tag: str, receivers: dict) -> list[float]:
    """The R01 trace of a run whose `receivers:` takes `receivers` on top."""
    mesh_file, work = mesh
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work / f"{tag}.yaml"
    cfg = _config(mesh_file, out_dir, SPELLINGS["plain"])
    cfg["receivers"].update(receivers)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg_path),
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    assert res.returncode == 0, (
        f"semsws failed for {tag}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return _trace(out_dir)


def _apart(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


def test_depth_below_the_seafloor_is_the_coordinate(executable, mesh, traces,
                                                    datum_equivalence_rtol):
    """A node 400 m into the rock under the water, written as a depth below
    the seafloor, records what the same point written as a coordinate does.

    RECV is 400 m below the seabed. The station's own vertical value is
    nonsense on purpose: `depth_below` overrides it.
    """
    plain = traces("plain", SPELLINGS["plain"])
    deep = _station_trace(executable, mesh, "depth_below_seafloor", {
        "relative_to": "seafloor", "depth_below": SEABED - RECV[1],
        "list": [{"name": "R01", "location": [RECV[0], 123.0]}]})
    peak = max(abs(v) for v in plain)
    assert peak > 0.0
    assert _apart(plain, deep) <= datum_equivalence_rtol * peak, (
        "depth_below from the seafloor did not land on the coordinate")

    # The control: another depth is another trace.
    shallow = _station_trace(executable, mesh, "depth_below_seafloor_100", {
        "relative_to": "seafloor", "depth_below": 100.0,
        "list": [{"name": "R01", "location": [RECV[0], 123.0]}]})
    assert _apart(plain, shallow) > 1e-6 * peak, (
        "100 m and 400 m below the seafloor gave the same trace; depth_below "
        "is not reaching the placement")


def test_depth_below_zero_is_on_the_seafloor(executable, mesh,
                                             datum_equivalence_rtol):
    """Zero is on the interface, where the station records as one written at
    the seabed's coordinate does."""
    on = _station_trace(executable, mesh, "depth_below_zero", {
        "relative_to": "seafloor", "depth_below": 0.0,
        "list": [{"name": "R01", "location": [RECV[0], -50.0]}]})
    coord = _station_trace(executable, mesh, "seabed_coordinate", {
        "list": [{"name": "R01", "location": [RECV[0], SEABED]}]})
    peak = max(abs(v) for v in coord)
    assert peak > 0.0
    assert _apart(on, coord) <= datum_equivalence_rtol * peak
