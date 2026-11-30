# SPDX-License-Identifier: GPL-3.0-or-later
"""A DAS fibre in a coupled run: on and below the seafloor it records, in the
water it is refused.

A fibre records the strain of the solid it lies in. On the seafloor -- the
fluid-solid interface, `relative_to: seafloor` at offset 0 -- and below it the
gauge is in the solid and the channel is the solid's; that is the ocean-bottom
cable. In the water there is no displacement to difference (the fluid's
unknown is a potential) and no shear strain to pass to a fibre, so a gauge
that reaches the water stops the run with the reason, whether the fibre lies
in the water or crosses the seafloor into it.

The box is the water-over-crust of test_relative_to.py.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from sem_tools import tool_path as _tool  # noqa: E402
from conftest import box_run, sim_timeout  # noqa: E402

SX = 4000.0
WATER, CRUST = 600.0, 1800.0
SEABED = -WATER
F0, NX, ORDER = 8.0, 32, 3
NT, DT = 700, 4.0e-4
SRC = (2000.0, -900.0)


def _box() -> dict:
    return {"box": {
        "dimension": 2, "origin": [0.0, -(WATER + CRUST)], "size": [SX],
        "elements": [NX], "geometry_order": 2,
        "bands": [
            {"name": "water", "thickness": WATER, "elements": 8, "attribute": 1,
             "fluid": True},
            {"name": "crust", "thickness": CRUST, "elements": 16, "attribute": 2},
        ],
    }}


def _config(mesh_file: Path, out_dir: Path, receivers: dict) -> dict:
    return {
        "name": "das seafloor",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {
            "type": "coupled",
            "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                      "format": "constant", "vp": 1500.0, "rho": 1000.0},
            "solid": {"attribute": 2, "type": "isotropic_elastic",
                      "format": "constant", "vp": 3000.0, "vs": 1732.0, "rho": 2500.0},
        },
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": list(SRC),
            "moment_tensor": {"Mxx": 1.0e10, "Myy": 1.0e10, "Mxy": 0.0},
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.15,
                        "amplitude": 1.0}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"}, **receivers},
    }


@pytest.fixture(scope="module")
def mesh(executable, tmp_path_factory):
    work = tmp_path_factory.mktemp("das_seafloor")
    box_yaml, mesh_file = work / "box.yaml", work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(), mesh_file), sort_keys=False))
    res = subprocess.run([str(_tool(executable, "box_mesh")), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file, work


def _run(exe, mesh, mpi_cmd, np_procs, tag: str, receivers: dict):
    mesh_file, work = mesh
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, receivers), sort_keys=False))
    res = subprocess.run([mpi_cmd, "-np", str(np_procs), str(exe), "--config", str(cfg)],
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    return res, out_dir


def _fibre(name: str, z: float) -> dict:
    return {"name": name, "path": [[800.0, z], [3200.0, z]],
            "channel_spacing": 200.0, "gauge_length": 50.0}


def test_fibres_on_and_below_the_seafloor_record(executable, mesh, mpi_cmd, np_procs):
    res, out_dir = _run(executable, mesh, mpi_cmd, np_procs, "solid", {
        "relative_to": "seafloor",
        "das": [_fibre("ON", 0.0), _fibre("BELOW", -20.0)]})
    assert res.returncode == 0, f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}"
    (h5,) = sorted(out_dir.rglob("seis*_solid*.h5")) or sorted(out_dir.rglob("seis*.h5"))
    from semsws_driver.io.observation import read_records
    rec = read_records(h5)
    for fibre, z in (("ON", SEABED), ("BELOW", SEABED - 20.0)):
        rows = [i for i, n in enumerate(rec.names) if n == fibre]
        assert len(rows) == 13, f"{fibre}: {len(rows)} channels"
        for i in rows:
            pts = np.asarray(rec.gauges[i]["gauge_points"]).reshape(-1, 2)
            assert np.allclose(pts[:, 1], z, atol=1e-6), pts
            trace = np.asarray(rec.record(fibre, "DAS_RATE", rec.channels[i]), dtype=float)
            assert np.all(np.isfinite(trace)) and np.abs(trace).max() > 0.0


@pytest.mark.parametrize("tag,fibre", [
    # Laid in the water, 100 m below the sea surface.
    ("in_water", {"relative_to": "surface", "das": [_fibre("W", -100.0)]}),
    # Standing on the seafloor and rising into the water.
    ("crossing", {"relative_to": "seafloor", "das": [{
        "name": "X", "gauge_length": 40.0,
        "channels": [[2000.0, 0.0], [2000.0, 40.0]]}]}),
])
def test_a_gauge_in_the_water_is_refused(executable, mesh, mpi_cmd, np_procs, tag, fibre):
    res, _ = _run(executable, mesh, mpi_cmd, np_procs, tag, fibre)
    assert res.returncode != 0, "a fibre in the water was recorded"
    text = res.stdout + res.stderr
    assert "in the water" in text and "seafloor" in text, text[-3000:]
