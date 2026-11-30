# SPDX-License-Identifier: GPL-3.0-or-later
"""semsws_export_model lays a coupled model on the parent mesh.

Water under rock, each constant: every value of vp, vs and rho on the parent
mesh is the water's or the rock's, as many of each as the two sides have, vs
zero in the water, and nothing beside the fields is left in the output
directory. The tool builds the two materials and no more of the run, so a
receiver outside the mesh is none of its business.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import tool_path  # noqa: E402

ORDER, N, SIZE = 3, 3, 600.0
WATER = {"vp": 1500.0, "vs": 0.0, "rho": 1000.0}
ROCK = {"vp": 3000.0, "vs": 1700.0, "rho": 2500.0}


def _run(*argv):
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       timeout=sim_timeout(120))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]


def _raw(path: Path) -> np.ndarray:
    """The values of a field_raw dump: magic, four int64, one count a rank."""
    data = path.read_bytes()
    nprocs = int(np.frombuffer(data[8:16], "<i8")[0])
    return np.frombuffer(data[8 + 8 * (4 + nprocs):], "<f8")


@pytest.mark.parametrize("np_", (1, 3))
@pytest.mark.parametrize("dim", (2, 3))
def test_a_coupled_model_on_the_parent_mesh(executable, tmp_path, mpi_cmd, dim, np_):
    launch = [*(["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]), np_]
    spec = {"box": {"dimension": dim, "origin": [0.0] * dim, "size": [SIZE] * (dim - 1),
                    "elements": [N] * (dim - 1), "geometry_order": 1,
                    "bands": [
                        {"name": "solid", "thickness": SIZE, "elements": N + 1,
                         "attribute": 2},
                        {"name": "fluid", "thickness": SIZE, "elements": N,
                         "attribute": 1, "fluid": True}]}}
    (tmp_path / "box.yaml").write_text(
        yaml.safe_dump(box_run(spec, tmp_path / "box.mesh"), sort_keys=False))
    _run(tool_path(executable, "box_mesh"), "--config", tmp_path / "box.yaml")

    outside = [10.0 * SIZE] * dim
    cfg = {
        "simulation": {"dimension": dim, "order": ORDER, "steps": 2, "dt": 1.0e-4,
                       "cfl_factor": 0.3, "directory": str(tmp_path / "out"),
                       "log_interval": 1000},
        "mesh": {"type": "external", "file": str(tmp_path / "box.mesh"),
                 "max_freq": 5.0, "ppw": 2.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                               "format": "constant", "vp": WATER["vp"],
                               "rho": WATER["rho"]},
                     "solid": {"attribute": 2, "type": "isotropic_elastic",
                               "format": "constant", **ROCK}},
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": []},
        "sources": {"shot_id": 1, "list": [
            {"type": "pressure", "location": outside,
             "wavelet": {"type": "ricker", "frequency": 5.0, "amplitude": 1.0,
                         "delay": 0.1}}]},
        "receivers": {"type": ["PS"],
                      "output": {"formats": ["ascii"], "filename": "seismograms"},
                      "list": [{"name": "R1", "location": outside}]},
        "device": {"type": "cpu"},
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = tmp_path / "model"
    _run(*launch, tool_path(executable, "semsws_export_model"),
         "--config", tmp_path / "run.yaml", "--output-dir", model)
    assert sorted(p.name for p in model.iterdir()) == ["rho.bp", "vp.bp", "vs.bp"]

    side = N ** (dim - 1) * (ORDER + 1) ** dim
    for name in WATER:
        _run(*launch, tool_path(executable, "field_raw"), "--config",
             tmp_path / "run.yaml", "--dump", model / f"{name}.bp",
             "--output", tmp_path / f"{name}.raw")
        values = _raw(tmp_path / f"{name}.raw")
        water = np.isclose(values, WATER[name], rtol=1e-5, atol=0.0)
        rock = np.isclose(values, ROCK[name], rtol=1e-5, atol=0.0)
        assert water.sum() == N * side and rock.sum() == (N + 1) * side, name
        assert (water | rock).all(), name
