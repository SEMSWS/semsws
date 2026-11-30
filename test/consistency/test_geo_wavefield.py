# SPDX-License-Identifier: GPL-3.0-or-later
"""Whole-Earth wavefield snapshots: the `surface` and `great_circle` formats.

They exist to draw a globe, and a globe drawn from them is only worth showing
if it says what the seismograms say. So the assertions are about agreement
with things already trusted, not about the files existing:

  * a surface sample and a station at the same place record the same motion
    (the snapshot's `up` against the station's Z);
  * the great circle is covered, once: every sample is held by exactly one
    side, the fluid core by the fluid and the rest by the solid;
  * the shells are where PREM puts them -- the fluid holds radii between the
    inner-core and core-mantle boundaries and nothing else.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import binary_in, solver_argv, sim_timeout  # noqa: E402

R_EARTH = 6371000.0
R_CMB = 3480000.0
R_ICB = 1221500.0

SPACING = 10.0        # surface grid step, degrees
INTERVAL = 200        # snapshot every this many steps
STEPS = 3000
DT = 0.05             # the coarse mesh's crust wants 0.07

#: Stations on surface grid nodes, so a node and a station are the same place:
#: one over the source and four a thousand kilometres out, which the P wave
#: reaches inside the run.
STATIONS = [("S00", 10.0, 40.0), ("S01", 20.0, 40.0), ("S02", 0.0, 40.0),
            ("S03", 10.0, 50.0), ("S04", 10.0, 30.0)]
SRC = (12.0, 38.0, 100000.0)      # off every station and every grid node


def _mesh(build_dir: Path, work: Path) -> Path:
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


def _config(mesh_file: Path, out_dir: Path, vis_dir: Path) -> dict:
    return {
        "name": "whole-Earth snapshots",
        "simulation": {"dimension": 3, "order": 4, "dt": DT, "steps": STEPS,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file), "model": "prem",
                 "ellipticity": False, "max_freq": 0.002, "ppw": 4.0},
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
            "type": "moment_tensor", "latitude": SRC[0], "longitude": SRC[1],
            "depth": SRC[2],
            "moment_tensor": {"Mrr": 1.0e20, "Mtt": -0.5e20, "Mpp": -0.5e20,
                              "Mrt": 0.3e20, "Mrp": 0.0, "Mtp": 0.2e20},
            # Shorter than the mesh resolves: accuracy is not the question
            # here, agreement between two samplers of one field is.
            "wavelet": {"type": "ricker", "frequency": 0.03, "delay": 40.0,
                        "amplitude": 1.0}}]},
        "receivers": {"output": {"formats": ["ascii"], "frame": "zne",
                                 "filename": "seis"},
                      "type": ["VEL"],
                      "list": [{"name": n, "latitude": la, "longitude": lo,
                                "depth": 0.0} for n, la, lo in STATIONS]},
        "vis": {"directory": str(vis_dir), "wavefield": {
            "enabled": True, "interval": INTERVAL, "fields": ["VEL"],
            "formats": [
                {"type": "surface", "spacing": SPACING},
                {"type": "great_circle", "latitude": SRC[0],
                 "longitude": SRC[1], "azimuth": 30.0,
                 "n_angle": 72, "n_radius": 60},
            ]}},
    }


@pytest.fixture(scope="module")
def run(executable, build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("geo_wavefield")
    mesh_file = _mesh(build_dir, work)
    out_dir = work / "out"
    vis_dir = work / "vis"
    out_dir.mkdir()
    cfg = work / "run.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, vis_dir),
                                  sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return out_dir, vis_dir


def _info(d: Path) -> dict:
    return dict(l.strip().split("=", 1) for l in (d / "info.txt").read_text()
                .splitlines() if "=" in l)


def _steps(d: Path) -> list[int]:
    return [int(l.split()[0]) for l in (d / "times.txt").read_text().splitlines()
            if l and not l.startswith("#")]


def _station_z(out_dir: Path, name: str) -> np.ndarray:
    """The station's Z (up) column, one row per step."""
    hits = [p for p in out_dir.rglob(f"*{name}*") if p.is_file()]
    hits = [p for p in hits if "Z" in p.name.upper() or len(hits) == 1]
    assert hits, f"no output for {name} under {out_dir}: " \
                 f"{sorted(p.name for p in out_dir.rglob('*'))[:30]}"
    rows = [l.split() for l in hits[0].read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    return np.array([float(r[-1]) for r in rows])


def test_surface_matches_the_stations(run):
    out_dir, vis_dir = run
    d = vis_dir / "solid" / "wavefield" / "surface"
    info = _info(d)
    nlat, nlon = int(info["nlat"]), int(info["nlon"])
    assert (nlat, nlon) == (19, 36)
    steps = _steps(d)
    assert steps == list(range(0, STEPS + 1, INTERVAL)) or \
        steps == list(range(INTERVAL, STEPS + 1, INTERVAL)) or \
        steps == list(range(0, STEPS, INTERVAL)), steps

    snaps = np.stack([np.fromfile(d / f"VEL_up_0000_{s:06d}.f32", np.float32)
                      .reshape(nlat, nlon) for s in steps])
    assert np.isfinite(snaps).all(), "a surface sample was not found in the solid"
    peak = np.abs(snaps).max()
    assert peak > 0.0, "the snapshots recorded nothing"

    for name, la, lo in STATIONS:
        z = _station_z(out_dir, name)
        i, j = int(round((la + 90) / SPACING)), int(round((lo + 180) / SPACING))
        # the station's row k is step k; the last snapshot (step == STEPS)
        # has no row, so compare the ones that do
        keep = [k for k, s in enumerate(steps) if s < len(z)]
        node = snaps[keep, i, j]
        trace = z[[steps[k] for k in keep]]
        scale = max(np.abs(trace).max(), 1e-3 * peak)
        assert np.abs(trace).max() > 0.0, f"{name} recorded nothing"
        assert np.allclose(node, trace, atol=1e-3 * scale), (
            f"{name}: snapshot {node} vs station {trace}")


def test_great_circle_is_covered_once(run):
    _, vis_dir = run
    solid = vis_dir / "solid" / "wavefield" / "great_circle"
    fluid = vis_dir / "fluid" / "wavefield" / "great_circle"
    s = _steps(solid)[-1]
    a = np.fromfile(solid / f"VEL_radial_0000_{s:06d}.f32", np.float32)
    b = np.fromfile(fluid / f"VEL_0000_{s:06d}.f32", np.float32)
    assert a.size == b.size == 72 * 60
    both = np.isfinite(a) & np.isfinite(b)
    neither = ~np.isfinite(a) & ~np.isfinite(b)
    # a sample exactly on a boundary may be held by both; that is a handful
    assert both.mean() < 0.05, f"{both.sum()} samples held by both sides"
    assert neither.sum() == 0, f"{neither.sum()} samples held by neither side"


def test_the_fluid_is_the_outer_core(run):
    _, vis_dir = run
    fluid = vis_dir / "fluid" / "wavefield" / "great_circle"
    coords = np.fromfile(fluid / "coords.f32", np.float32).reshape(-1, 2)
    r = coords[:, 1]
    s = _steps(fluid)[-1]
    b = np.fromfile(fluid / f"VEL_0000_{s:06d}.f32", np.float32)
    held = np.isfinite(b)
    margin = 60000.0      # one radial sample is ~105 km here
    assert held[(r > R_ICB + margin) & (r < R_CMB - margin)].all()
    assert not held[(r < R_ICB - margin) | (r > R_CMB + margin)].any()
