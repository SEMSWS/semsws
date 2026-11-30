# SPDX-License-Identifier: GPL-3.0-or-later
"""evaluate_mesh reads a coupled run's solid as the medium it is.

The tool built each side of a coupled run by a switch of its own, which took
anything but an isotropic solid for a fluid: an anisotropic solid went to the
acoustic loader. Both sides now come from the factory the solver uses, so the
solid side of a coupled run is reported as the same box of the same solid on
its own.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import tool_path  # noqa: E402

SIZE, N = 600.0, 3
WATER = {"type": "isotropic_acoustic", "format": "constant", "vp": 1500.0, "rho": 1000.0}
ROCKS = {
    "isotropic_elastic": {"vp": 3000.0, "vs": 1700.0, "rho": 2500.0},
    "anisotropic_elastic": {"parameterization": "thomsen", "vp0": 3000.0, "vs0": 1700.0,
                            "epsilon": 0.15, "delta": 0.05, "tilt": 30.0, "rho": 2500.0},
}


def _config(work: Path, dim: int, mesh: dict, material: dict) -> Path:
    # evaluate_mesh sets the run up as semsws does, so the source and the
    # station must be placeable: both in the solid, which spans SIZE..2 SIZE
    # vertically with or without the water below it.
    inside = [0.47 * SIZE] * (dim - 1) + [1.47 * SIZE]
    work.mkdir()
    cfg = {
        "simulation": {"dimension": dim, "order": 4, "steps": 2, "dt": 1.0e-4,
                       "cfl_factor": 0.3, "directory": str(work / "out"),
                       "log_interval": 1000},
        "mesh": {**mesh, "max_freq": 5.0, "ppw": 2.0},
        "material": material,
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": []},
        "sources": {"shot_id": 1, "list": [
            {"type": "force", "location": inside,
             "direction": [0.0] * (dim - 1) + [1.0],
             "wavelet": {"type": "ricker", "frequency": 5.0, "amplitude": 1.0,
                         "delay": 0.1}}]},
        "receivers": {"type": ["DISP"],
                      "output": {"formats": ["ascii"], "filename": "seismograms"},
                      "list": [{"name": "R1", "location": inside}]},
        "device": {"type": "cpu"},
    }
    path = work / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _box(executable, work: Path, dim: int, bands) -> dict:
    """The bands, top down, with the first one's base at SIZE."""
    origin = [0.0] * (dim - 1) + [SIZE * (2 - len(bands))]
    spec = {"box": {"dimension": dim, "origin": origin, "size": [SIZE] * (dim - 1),
                    "elements": [N] * (dim - 1), "geometry_order": 1, "bands": bands}}
    spec_path = work / f"box{len(bands)}.yaml"
    out = work / f"box{len(bands)}.mesh"
    spec_path.write_text(yaml.safe_dump(box_run(spec, out), sort_keys=False))
    p = subprocess.run([str(tool_path(executable, "box_mesh")), "--config", str(spec_path)],
                       capture_output=True, text=True, timeout=sim_timeout(120))
    assert p.returncode == 0, p.stderr
    return {"type": "external", "file": str(out)}


def _report(executable, cfg: Path, mpi_cmd) -> str:
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, "1", str(tool_path(executable, "evaluate_mesh")),
                        "--config", str(cfg)], capture_output=True, text=True,
                       cwd=cfg.parent, timeout=sim_timeout(120))
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    return p.stdout


def _numbers(report: str) -> dict[str, list[float]]:
    """min, max and mean of each quantity of the per-element statistics."""
    rows = re.findall(r"^  (h \[m\]|dt_CFL \[s\]|PPW)\s+(\d\S+)\s+(\d\S+)\s+(\d\S+)", report,
                      re.MULTILINE)
    assert len(rows) == 3, report
    return {name: [float(v) for v in values] for name, *values in rows}


@pytest.mark.parametrize("dim", (2, 3))
@pytest.mark.parametrize("rock", ROCKS)
def test_the_solid_side_is_the_solid(executable, tmp_path, mpi_cmd, rock, dim):
    solid = {"type": rock, "format": "constant", **ROCKS[rock]}
    if dim == 3 and rock == "anisotropic_elastic":
        solid = {"type": rock, "format": "constant", "c11": 22e9, "c12": 8e9, "c13": 8e9,
                 "c22": 22e9, "c23": 8e9, "c33": 20e9, "c44": 6e9, "c55": 6e9,
                 "c66": 7e9, "rho": 2500.0}
        solid.update({f"c{i}{j}": 0.0 for i in range(1, 7) for j in range(i, 7)
                      if f"c{i}{j}" not in solid})
    band = {"name": "solid", "thickness": SIZE, "elements": N, "attribute": 2}
    water = {"name": "fluid", "thickness": SIZE, "elements": N, "attribute": 1,
             "fluid": True}

    alone = _report(executable, _config(
        tmp_path / "alone", dim, _box(executable, tmp_path, dim, [band]), solid), mpi_cmd)
    coupled = _report(executable, _config(
        tmp_path / "coupled", dim, _box(executable, tmp_path, dim, [band, water]),
        {"type": "coupled", "fluid": {**WATER, "attribute": 1},
         "solid": {**solid, "attribute": 2}}), mpi_cmd)
    got = _numbers(coupled.split("Mesh report: solid")[1])
    for name, values in _numbers(alone).items():
        assert got[name] == pytest.approx(values, rel=1e-3), name
