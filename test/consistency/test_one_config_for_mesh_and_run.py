# SPDX-License-Identifier: GPL-3.0-or-later
"""One file is the mesher's and the solver's: mesh.type: box.

`box_mesh --config run.yaml` builds the mesh that `semsws --config run.yaml`
then reads, with nothing said twice -- the geometry is mesh.box, the file is
mesh.file, the dimension is simulation.dimension. The solver does not build it,
and stops naming the command when the file is absent. The mesh is byte for byte
the one the older `box:` file of its own gives, which is still read, with a
warning.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from conftest import launcher_argv, sim_timeout, solver_argv  # noqa: E402
from sem_tools import tool_path  # noqa: E402


def _config(dim: int) -> dict:
    lateral = dim - 1
    mid = [500.0] * lateral
    return {
        "simulation": {"dimension": dim, "order": 2, "dt": 1.0e-3, "steps": 20,
                       "directory": "./out"},
        "mesh": {"type": "box", "file": "box.mesh", "max_freq": 5.0, "ppw": 3.0,
                 "box": {"origin": [0.0] * dim, "size": [1000.0] * lateral,
                         "elements": [8] * lateral, "geometry_order": 2, "topography_nodes": 4,
                         "bands": [
                             {"name": "upper", "thickness": 400.0, "elements": 4,
                              "double_below": True},
                             {"name": "lower", "thickness": 600.0, "elements": 2}]}},
        "material": {"type": "isotropic_acoustic", "format": "constant", "vp": 1500.0,
                     "rho": 1000.0},
        "boundary": {},
        "sources": {"list": [{"type": "pressure", "location": [*mid, 510.0],
                              "wavelet": {"type": "ricker", "frequency": 5.0,
                                          "amplitude": 1.0}}]},
        "receivers": {"type": ["PS"], "output": {"formats": ["ascii"]},
                      "list": [{"name": "R", "location": [*mid, 700.0]}]},
        "device": {"type": "cpu"},
    }


def _mesher(executable, work: Path, *args):
    return subprocess.run(solver_argv(tool_path(executable, "box_mesh"), *args),
                          capture_output=True, text=True, timeout=sim_timeout(120), cwd=work)


@pytest.mark.parametrize("dim", [2, 3])
def test_one_file_builds_the_mesh_and_runs_on_it(executable, tmp_path, dim) -> None:
    cfg = _config(dim)
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def run():
        return subprocess.run([*launcher_argv(2), str(executable), "--config", "run.yaml"],
                              capture_output=True, text=True, timeout=sim_timeout(300),
                              cwd=tmp_path)

    res = run()
    said = res.stdout + res.stderr
    assert res.returncode != 0 and "box_mesh --config" in said, said[-2000:]

    made = _mesher(executable, tmp_path, "--config", "run.yaml")
    assert made.returncode == 0, made.stderr
    assert "WARNING" not in made.stderr
    res = run()
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]

    # The older file of its own gives the same mesh, and says where it belongs.
    box = dict(cfg["mesh"]["box"], dimension=dim)
    box["ppw"] = box.pop("topography_nodes")
    (tmp_path / "box.yaml").write_text(yaml.safe_dump({"box": box}, sort_keys=False))
    old = _mesher(executable, tmp_path, "--config", "box.yaml", "--output", "old.mesh")
    assert old.returncode == 0, old.stderr
    assert "WARNING" in old.stderr and "mesh.box" in old.stderr
    assert (tmp_path / "old.mesh").read_bytes() == (tmp_path / "box.mesh").read_bytes()


def test_the_mesher_takes_one_answer(executable, tmp_path) -> None:
    """Where the mesh goes is mesh.file's to say; a box of another type, or a
    misspelt key, is not built."""
    cfg = _config(2)
    run = tmp_path / "run.yaml"

    def refused(change, *args, why: str):
        c = yaml.safe_load(yaml.safe_dump(cfg))
        change(c["mesh"])
        run.write_text(yaml.safe_dump(c))
        res = _mesher(executable, tmp_path, "--config", "run.yaml", *args)
        assert res.returncode != 0 and why in res.stdout + res.stderr, res.stderr
        assert not (tmp_path / "box.mesh").exists()

    refused(lambda m: None, "--output", "box.mesh", why="mesh.file")
    refused(lambda m: m.update(type="external"), why="mesh.type")
    refused(lambda m: m["box"].update(elemnts=[8]), why="elemnts")
    refused(lambda m: m["box"]["bands"][0].update(double_bellow=True), why="double_bellow")
