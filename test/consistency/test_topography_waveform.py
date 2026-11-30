# SPDX-License-Identifier: GPL-3.0-or-later
"""A mesh deformed by relief, run through the solver.

Everything until now checked the deformed mesh against itself: node positions,
Jacobians, the surface against the grid it was fitted to. None of it says the
solver can integrate on the result, and a curved mesh that has actually been
bent is not the same object as a curved mesh whose control points happen to sit
at element midpoints. The straight-sided-at-order-2 case was already measured
and is identical to order 1; this is the case where the geometry is genuinely
curved.

The control comes first, and it is the strongest one available here: relief that
is identically zero must produce the same mesh as no `surfaces:` block at all --
byte for byte, since the taper moves no node -- and therefore the same
seismogram. That separates "the topography path runs" from "the topography path
does nothing when it should do nothing", which a smoke test cannot.

Then relief that is not zero must change the waveform. A test that only checked
the control would pass just as well if `surfaces:` were ignored entirely.

And the deformed mesh must give one answer however it is partitioned. The
geometry travels through MeshPart as a nodal GridFunction; if it did not survive
that, the ranks would be integrating over different shapes.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SX = 6000.0
SZ = 3000.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0
F0 = 6.0
NX = 48
ORDER = 3
NT = 2800
DT = 4.0e-4

SRC = (2000.0, -300.0)
RECV = (3600.0, -300.0)

ABSORBING = ["left", "bottom"]


def _grid(path: Path, amplitude: float) -> None:
    """A ridge, as a 1D profile spanning the box."""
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


def _config(mesh_file: Path, out_dir: Path) -> dict:
    return {
        "name": "topography waveform",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {
            "absorbing": {"sides": ABSORBING, "thickness": 600.0,
                          "alpha": 0.007},
        },
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": list(SRC), "direction": [0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.25,
                        "amplitude": 1.0e10}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["DISP"],
            "list": [{"name": "R01", "location": list(RECV)}]},
    }


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout  # noqa: E402



def _build(mesh_tool: Path, work: Path, tag: str,
           amplitude: float | None) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    grid_file = None
    if amplitude is not None:
        grid_file = work / f"{tag}.grid"
        _grid(grid_file, amplitude)
    box_yaml = work / f"{tag}_box.yaml"
    mesh_file = work / f"{tag}.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(grid_file), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed for {tag}:\n{res.stdout}\n{res.stderr}")
    return mesh_file


def require_arrival(trace: list[float], dt: float, distance: float,
                    delay: float, speed: float, what: str) -> None:
    """The run has to last long enough for the wave to get there.

    Without this the comparison is made on whatever near-field motion is at the
    receiver before the arrival, which is small, arbitrary, and looks exactly
    like a real trace when printed as a fraction of its own peak. Asserted
    rather than worked out on paper, because working it out on paper is how the
    first version of these tests ended 0.18 s before the P wave landed.
    """
    travel = distance / speed
    t_peak = travel + delay
    n_quiet = int(travel / dt)
    assert int(t_peak / dt) < len(trace), (
        f"{what}: the arrival peaks at {t_peak:.3f} s but the run ends at "
        f"{len(trace) * dt:.3f} s")

    # The quiet window ends at the travel time, not at the travel time plus the
    # source delay: a Ricker rises well before its own delay, so the wave's
    # leading edge is already inside that later window and comparing against it
    # would measure the arrival against itself. Nothing can reach the receiver
    # before the travel time, whatever the source does.
    peak = max(abs(v) for v in trace)
    before = max(abs(v) for v in trace[:n_quiet]) if n_quiet else 0.0
    assert peak > 5.0 * max(before, 1e-300), (
        f"{what}: nothing arrived -- the largest sample is {peak:.3e} and the "
        f"largest before the {travel:.3f} s travel time is {before:.3e}, so "
        f"the trace is near-field motion rather than a wave")


def _trace(out_dir: Path) -> list[float]:
    hits = sorted(out_dir.rglob("*R01*"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}")
    rows = []
    for line in hits[-1].read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(float(line.split()[-1]))
    assert rows
    return rows


def _run(exe: Path, mesh_file: Path, work: Path, tag: str,
         mpi_cmd: str, np_: int) -> list[float]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir), sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


def test_flat_relief_is_the_same_run(executable, tmp_path, mpi_cmd, np_procs):
    """Relief of zero must change neither the mesh nor the seismogram."""
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    plain = _build(mesh_tool, tmp_path / "plain", "plain", None)
    flat = _build(mesh_tool, tmp_path / "flat", "flat", 0.0)

    # The mesher is deterministic, so a taper that moves nothing must leave the
    # file identical. Comparing the meshes rather than only the waveforms says
    # where a difference came from if one appears.
    assert plain.read_text() == flat.read_text(), (
        "a surfaces block with zero relief changed the mesh")

    a = _run(executable, plain, tmp_path / "plain", "plain", mpi_cmd, np_procs)
    b = _run(executable, flat, tmp_path / "flat", "flat", mpi_cmd, np_procs)
    assert a == b, "identical meshes gave different seismograms"
    require_arrival(a, DT, abs(RECV[0] - SRC[0]), 0.25, VP, "2D flat")
    print(f"\n  flat relief: mesh identical, {len(a)} samples identical")


def test_relief_changes_the_waveform(executable, tmp_path, mpi_cmd, np_procs):
    """And relief that is not zero must do something, or the block is ignored."""
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    flat_mesh = _build(mesh_tool, tmp_path / "flat", "flat", 0.0)
    hill_mesh = _build(mesh_tool, tmp_path / "hill", "hill", 220.0)
    assert flat_mesh.read_text() != hill_mesh.read_text()

    flat = _run(executable, flat_mesh, tmp_path / "flat", "flat",
                mpi_cmd, np_procs)
    hill = _run(executable, hill_mesh, tmp_path / "hill", "hill",
                mpi_cmd, np_procs)

    require_arrival(flat, DT, abs(RECV[0] - SRC[0]), 0.25, VP, "2D flat")
    peak = max(abs(v) for v in flat)
    worst = max(abs(h - f) for f, h in zip(flat, hill))
    print(f"\n  220 m of relief moved the seismogram by {worst:.4e} "
          f"({worst / peak:.2%} of peak)")
    # Loose on purpose. The point is that it is not zero: a bound on how much a
    # hill should scatter would be a claim about the physics, and this test is
    # not the instrument for that.
    assert worst > 1e-6 * peak, (
        "relief left the seismogram untouched; the surfaces block is not "
        "reaching the run")


def _grid3d(path: Path, amplitude: float, n: int = 65) -> None:
    """Bathymetry, as a 2D grid spanning the box."""
    dx = dy = SX3 / (n - 1)
    rows = []
    for j in range(n):
        for i in range(n):
            x, y = i * dx, j * dy
            rows.append(amplitude * math.sin(2.0 * math.pi * x / SX3)
                        * math.cos(2.0 * math.pi * y / SX3))
    path.write_text(f"{n} {n}\n{dx} {dy}\n0.0 0.0\n"
                    + "\n".join(f"{v:.9g}" for v in rows) + "\n")


SX3 = 4000.0
SZ3 = 2400.0
WATER3 = 600.0


def _box3d(grid_file: Path | None, doubled: bool) -> dict:
    """An ocean over crust. `at: water` puts the relief on the base of that band, the seafloor,
    which is an interface and so needs the falling limb as well."""
    box = {
        "dimension": 3,
        "origin": [0.0, 0.0, -SZ3],
        "size": [SX3, SX3],
        "elements": [16, 16],
        "geometry_order": 2,
        "topography_nodes": 5.0,
        "bands": [
            {"name": "water", "thickness": WATER3, "elements": 4,
             "attribute": 1, "fluid": True},
            {"name": "crust", "thickness": SZ3 - WATER3, "elements": 8,
             "attribute": 2, "double_below": doubled},
        ],
    }
    if grid_file is not None:
        box["surfaces"] = [{"name": "seafloor", "at": "water",
                            "file": str(grid_file), "taper_depth": 700.0,
                            "taper_above": WATER3}]
    return {"box": box}


def _build3d(mesh_tool: Path, work: Path, tag: str, amplitude: float | None,
             doubled: bool) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    grid_file = None
    if amplitude is not None:
        grid_file = work / f"{tag}.grid"
        _grid3d(grid_file, amplitude)
    box_yaml = work / f"{tag}_box.yaml"
    mesh_file = work / f"{tag}.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box3d(grid_file, doubled), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed for {tag}:\n{res.stdout}\n{res.stderr}")
    return mesh_file


@pytest.mark.parametrize("doubled", [False, True],
                         ids=["plain", "with-doubling"])
def test_bathymetry_in_3d(executable, tmp_path, doubled):
    """Relief on an internal surface in 3D, with and without a transition below.

    Three things meet here that have only been exercised apart: the bilinear
    grid path, a surface that is an interface rather than the free surface, and
    -- in the second case -- a doubling slab underneath the band being deformed.

    The control is the same one as in 2D: zero relief must leave the mesh
    identical to no surfaces block. That it holds with a doubling present is
    the part worth having, since the slab changes which elements sit where and
    a taper that found the wrong ones would still produce a plausible mesh.
    """
    mesh_tool = _tool(executable, "box_mesh")
    tag = "dbl" if doubled else "plain"

    plain = _build3d(mesh_tool, tmp_path / f"{tag}_none", "none", None, doubled)
    flat = _build3d(mesh_tool, tmp_path / f"{tag}_flat", "flat", 0.0, doubled)
    assert plain.read_text() == flat.read_text(), (
        "zero bathymetry changed the mesh")

    deep = _build3d(mesh_tool, tmp_path / f"{tag}_deep", "deep", 150.0, doubled)
    assert deep.read_text() != flat.read_text()

    # The free surface must not have moved: the seafloor is an interface, and
    # the falling limb is what keeps the water column where it is. Read the top
    # of the mesh back and check nothing sits above it.
    top = -SZ3 + SZ3
    for line in deep.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            try:
                z = float(parts[2])
            except ValueError:
                continue
            assert z <= top + 1e-6, (
                f"a node reached {z} m, above the sea surface at {top} m: the "
                f"seafloor taper is carrying the water column with it")
    print(f"\n  3D bathymetry ({tag}): mesh changes with relief, "
          f"sea surface still at {top:.0f} m")


def _config3d(mesh_file: Path, out_dir: Path, nt: int) -> dict:
    return {
        "name": "bathymetry 3D",
        "simulation": {"dimension": 3, "order": 3, "steps": nt, "dt": 6.0e-4,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 6.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {"absorbing": {"sides": ["left", "right", "front", "back",
                                             "bottom"],
                                   "thickness": 700.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [2000.0, 2000.0, -300.0],
            "direction": [0.0, 0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": 4.0, "delay": 0.3,
                        "amplitude": 1.0e10}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["DISP"],
            "list": [{"name": "R01", "location": [2900.0, 2000.0, -300.0]}]},
    }


def _run3d(exe: Path, mesh_file: Path, work: Path, tag: str,
           mpi_cmd: str, np_: int, nt: int = 1700) -> list[float]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}_run.yaml"
    cfg.write_text(yaml.safe_dump(_config3d(mesh_file, out_dir, nt),
                                  sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(2400))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


def test_3d_bathymetry_runs(executable, tmp_path, mpi_cmd, np_procs):
    """A 3D mesh with bathymetry and a doubling, actually solved.

    The 3D checks so far stopped at the mesh. Geometry being right is not the
    same as the solver being able to integrate on it, and 3D is where the
    hexahedral transition block and the bilinear grid meet -- neither of which
    the 2D runs touch.

    Same control as everywhere else: relief of zero must give the seismogram the
    plain mesh gives, sample for sample. Then relief that is not zero must move
    it.
    """
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    plain = _build3d(mesh_tool, tmp_path / "none", "none", None, True)
    flat = _build3d(mesh_tool, tmp_path / "flat", "flat", 0.0, True)
    deep = _build3d(mesh_tool, tmp_path / "deep", "deep", 150.0, True)

    a = _run3d(executable, plain, tmp_path / "none", "none", mpi_cmd, np_procs)
    b = _run3d(executable, flat, tmp_path / "flat", "flat", mpi_cmd, np_procs)
    assert a == b, "zero bathymetry changed the seismogram"
    require_arrival(a, 6.0e-4, 900.0, 0.3, VP, "3D")

    c = _run3d(executable, deep, tmp_path / "deep", "deep", mpi_cmd, np_procs)
    peak = max(abs(v) for v in a)
    assert peak > 0.0, "the plain 3D run recorded nothing"
    worst = max(abs(x - y) for x, y in zip(a, c))
    print(f"\n  3D with doubling: zero relief identical over {len(a)} samples; "
          f"150 m of bathymetry moved it by {worst:.4e} "
          f"({worst / peak:.2%} of peak)")
    assert worst > 1e-6 * peak, "bathymetry left the 3D seismogram untouched"


def test_the_deformed_mesh_survives_partitioning(executable, tmp_path,
                                                 mpi_cmd,
                                                 same_answer_rtol):
    """One answer however the deformed geometry is split across ranks."""
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")
    mesh = _build(mesh_tool, tmp_path / "hill", "hill", 220.0)

    serial = _run(executable, mesh, tmp_path / "np1", "hill", mpi_cmd, 1)
    require_arrival(serial, DT, abs(RECV[0] - SRC[0]), 0.25, VP, "2D hill")
    peak = max(abs(v) for v in serial)

    for np_ in (2, 4):
        parallel = _run(executable, mesh, tmp_path / f"np{np_}", "hill",
                        mpi_cmd, np_)
        worst = max(abs(p - s) for s, p in zip(serial, parallel))
        print(f"\n  np={np_}: worst difference from serial {worst:.4e} "
              f"({worst / peak:.4%} of peak)")
        # Not bit-identical: a partitioned run sums its reductions in a
        # different order. The bound is far below any real difference in what
        # was solved.
        assert worst < same_answer_rtol * peak, (
            f"partitioning over {np_} ranks changed the seismogram on a "
            f"deformed mesh by {worst / peak:.3%} of peak")
