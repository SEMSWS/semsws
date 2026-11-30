# SPDX-License-Identifier: GPL-3.0-or-later
"""A station written against a boundary that lies far from z = 0 is not a mistake.

A box config writes a station's offset from its `relative_to` boundary into the
vertical coordinate, so the written point is that offset above z = 0, not above
the boundary. The move onto the boundary is then as large as the boundary is
deep, and on a flat boundary that depth has nothing to do with the boundary's
relief. The far-move warning judged it against the relief anyway, and every
station of a flat seafloor 300 m down was reported as having landed 299 m
further than it asked for.

The mesh here has a flat top 500 m below z = 0. A station written 10 m below
`surface` must land at z = -510 and must not be warned about.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

pytest.importorskip("h5py")

from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout, solver_argv, placed_positions  # noqa: E402

TOP = -500.0       # the box's flat top [m]
OFFSET = -10.0     # the station's height above `surface` [m]
SX, SZ = 2000.0, 1000.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0


def _mesh(mesh_tool: Path, work: Path) -> Path:
    box = {"dimension": 2, "origin": [0.0, TOP - SZ], "size": [SX],
           "elements": [10], "geometry_order": 2,
           "bands": [{"name": "rock", "thickness": SZ, "elements": 5,
                      "attribute": 1}]}
    mesh_file = work / "deep_top.mesh"
    cfg = work / "deep_top_box.yaml"
    cfg.write_text(yaml.safe_dump(box_run({"box": box}, mesh_file),
                                  sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(cfg)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file


def _config(mesh_file: Path, out_dir: Path, z: float = OFFSET,
            depth_below: float | None = None) -> dict:
    receivers = {
        "relative_to": "surface",
        "output": {"formats": ["hdf5"], "filename": "seis"},
        "type": ["VEL"],
        "list": [{"name": f"R{i}", "location": [x, z]}
                 for i, x in enumerate([500.0, 1000.0, 1500.0])],
    }
    if depth_below is not None:
        receivers["depth_below"] = depth_below
    return {
        "name": "datum move warning",
        "simulation": {"dimension": 2, "order": 3, "steps": 10, "dt": 1.0e-3,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 5.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {"dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": [1000.0, TOP - 500.0],
            "moment_tensor": {"Mxx": 1.0e12, "Myy": 1.0e12, "Mxy": 0.0},
            "wavelet": {"type": "ricker", "frequency": 5.0, "delay": 0.2,
                        "amplitude": 1.0}}]},
        "receivers": receivers,
    }


def _run(executable, work: Path, tag: str, **config):
    mesh_file = work / "deep_top.mesh"
    if not mesh_file.exists():
        _mesh(_tool(executable, "box_mesh"), work)
    out_dir = work / tag
    out_dir.mkdir()
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, **config),
                                  sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg),
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res, out_dir


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("datum_move_warning")


@pytest.fixture(scope="module")
def deep_top_run(executable, work):
    return _run(executable, work, "out")


@pytest.fixture(scope="module")
def depth_below_run(executable, work):
    """Stations written at z = 0, the natural spelling with depth_below."""
    return _run(executable, work, "depth_below", z=0.0, depth_below=-OFFSET)


def test_stations_land_their_offset_below_a_deep_flat_top(deep_top_run):
    _, out_dir = deep_top_run
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    placed = placed_positions(hits[-1])
    assert len(placed) == 3, f"stations placed: {sorted(placed)}"
    for name, pos in placed.items():
        assert float(pos[1]) == pytest.approx(TOP + OFFSET, abs=1.0e-6), (
            f"{name} placed at z = {float(pos[1])}, expected {TOP + OFFSET}")


def test_a_deep_flat_top_is_not_warned_about(deep_top_run):
    res, _ = deep_top_run
    said = [line for line in (res.stdout + res.stderr).splitlines()
            if "WARNING" in line and "moved" in line]
    assert not said, ("a station written against a flat top 500 m down was "
                      "warned about:\n" + "\n".join(said))


def test_depth_below_places_stations_written_at_zero(depth_below_run):
    _, out_dir = depth_below_run
    placed = placed_positions(sorted(out_dir.rglob("seis*.h5"))[-1])
    assert len(placed) == 3, f"stations placed: {sorted(placed)}"
    for name, pos in placed.items():
        assert float(pos[1]) == pytest.approx(TOP + OFFSET, abs=1.0e-6), (
            f"{name} placed at z = {float(pos[1])}, expected {TOP + OFFSET}")


def test_depth_below_does_not_call_a_zero_an_offset(depth_below_run):
    """z = 0 states no offset, so depth_below overrides nothing."""
    res, _ = depth_below_run
    said = [line for line in (res.stdout + res.stderr).splitlines()
            if "WARNING" in line]
    assert not said, ("stations written at z = 0 with depth_below were "
                      "warned about:\n" + "\n".join(said))
