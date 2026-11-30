# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh the shots are handed is partitioned as the template's `mesh:` says,
in the keys the solver reads, and the model they read is written on it."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from semsws_driver.core import preflight
from semsws_driver.core.layout import Layout
from semsws_driver.core.run import run
from semsws_driver.core.run_config import RunConfig

INTERNAL = {"type": "internal", "size": [100.0, 100.0], "elements": [4, 4],
            "max_freq": 30.0, "ppw": 5.0}
CARTESIAN = {"partition_method": "cartesian", "partition_grid": [2, 2]}
COUPLED = {"type": "coupled", "format": "adios2",
           "fluid": {"type": "isotropic_acoustic", "attributes": [1, 4]},
           "solid": {"type": "isotropic_elastic", "attribute": 2}}


def _rc(tmp_path: Path, ranks: int) -> RunConfig:
    for name in ("semsws", "partition_mesh", "semsws_export_model"):
        (tmp_path / name).touch()
    return RunConfig.from_dict({"binary": str(tmp_path / "semsws"), "scheduler": "local",
                                "ranks_per_shot": ranks})


@pytest.fixture
def launched(monkeypatch) -> list[list[str]]:
    cmds: list[list[str]] = []

    def fake(cmd, **kw):
        cmds.append([str(c) for c in cmd])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake)
    return cmds


def _after(cmd: list[str], flag: str) -> str | None:
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


@pytest.mark.parametrize("mesh, dim, method, grid", [
    ({}, 2, None, None),
    ({"partition_method": "metis"}, 2, "metis", None),
    # a grid beside another method is not used, as in the solver
    ({"partition_method": "metis", "partition_grid": [2, 2]}, 2, "metis", None),
    (CARTESIAN, 2, "cartesian", "2,2"),
    # the solver reads an entry for each dimension and no more
    ({"partition_method": "cartesian", "partition_grid": [2, 2, 7]}, 2, "cartesian", "2,2"),
    ({"partition_method": "cartesian", "partition_grid": [1, 2, 2],
      "size": [1.0] * 3, "elements": [4] * 3}, 3, "cartesian", "1,2,2"),
])
def test_the_partition_the_solver_would_make_is_asked_for(
        tmp_path, launched, mesh, dim, method, grid):
    template = {"simulation": {"dimension": dim}, "mesh": {**INTERNAL, **mesh}}
    out = preflight.prepare_mesh(template, _rc(tmp_path, 4), Layout.at(tmp_path / "w"))
    assert _after(launched[0], "-p") == method
    assert _after(launched[0], "-g") == grid
    assert "--fluid-attributes" not in launched[0]
    # What the shots read is the parts themselves, with no method of its own.
    assert out["type"] == "prepart_mfem" and out["prepart_mfem"]["n_parts"] == 4
    assert not {"partition_method", "partition_grid", "partition"} & set(out)


def test_a_grid_too_short_for_the_dimension_is_refused(tmp_path, launched):
    template = {"simulation": {"dimension": 3},
                "mesh": {**INTERNAL, **CARTESIAN}}
    with pytest.raises(ValueError, match="partition_grid entry for each of the 3"):
        preflight.prepare_mesh(template, _rc(tmp_path, 4), Layout.at(tmp_path / "w"))
    assert launched == []


def test_metis_coupled_takes_the_templates_fluid(tmp_path, launched):
    mesh = {"type": "external", "file": "m.mesh", "partition_method": "metis_coupled"}
    template = {"simulation": {"dimension": 3}, "mesh": mesh, "material": COUPLED}
    preflight.prepare_mesh(template, _rc(tmp_path, 4), Layout.at(tmp_path / "w"))
    assert _after(launched[0], "-p") == "metis_coupled"
    assert _after(launched[0], "--fluid-attributes") == "1,4"


def test_the_preflights_old_spelling_is_still_read(tmp_path, launched, caplog):
    template = {"mesh": {**INTERNAL, "partition": "cartesian", "partition_grid": [4, 1]}}
    rc, L = _rc(tmp_path, 4), Layout.at(tmp_path / "w")
    preflight.prepare_mesh(template, rc, L)
    assert (_after(launched[0], "-p"), _after(launched[0], "-g")) == ("cartesian", "4,1")
    assert "mesh.partition is now mesh.partition_method" in caplog.text
    template["mesh"]["partition_method"] = "metis"
    with pytest.raises(ValueError, match="both are given"):
        preflight.prepare_mesh(template, rc, L)


@pytest.mark.parametrize("key", ["n_parts", "nparts"])
def test_parts_of_another_count_are_refused_before_any_shot(tmp_path, key):
    mesh = {"type": "prepart_mfem", "prepart_mfem": {"directory": "p", key: 4}}
    L = Layout.at(tmp_path / "w")
    assert preflight.prepare_mesh({"mesh": mesh}, _rc(tmp_path, 4), L) is None
    with pytest.raises(ValueError, match=r"n_parts \(4\) != run.ranks_per_shot \(2\)"):
        preflight.prepare_mesh({"mesh": mesh}, _rc(tmp_path, 2), L)


def test_the_model_is_exported_on_the_partition_the_shots_read_it_on(tmp_path, launched):
    """A .bp model is each rank's elements in that rank's order. The export
    partitioned the template's own mesh, as `partition_method` says, and the
    shots' parts were METIS's whatever it said: the values went to other
    elements, and nothing noticed."""
    rc = _rc(tmp_path, 4)
    template = {
        "simulation": {"dimension": 2, "order": 4, "dt": 1e-3},
        "mesh": {**INTERNAL, **CARTESIAN},
        "material": {"type": "isotropic_acoustic", "format": "grid", "file": "m.txt"},
        "run": {"binary": str(rc.binary), "scheduler": "local", "ranks_per_shot": 4}}
    cfg, obs = tmp_path / "c.yaml", tmp_path / "obs.h5"
    cfg.write_text(yaml.safe_dump(template))
    from semsws_driver.io.observation import Observation, Source
    o = Observation(dt=1e-3, n_samples=10, space_dim=2)
    o.add_shot(0, [Source.pressure((0.0, 0.0), stf=np.zeros(10))])
    o.write(obs)
    L = run(config=cfg, inputs=obs, workdir=tmp_path / "w", dry_run=True).layout

    partition, export = launched
    assert (_after(partition, "-p"), _after(partition, "-g")) == ("cartesian", "2,2")
    exported = yaml.safe_load(Path(_after(export, "-config")).read_text())
    shot = yaml.safe_load(L.shot_config(0).read_text())
    assert exported["mesh"] == shot["mesh"]
    assert shot["mesh"]["prepart_mfem"] == {
        "directory": str(L.shared_mesh_partitions_dir), "n_parts": 4}
    # the material the export reads is still the template's
    assert exported["material"] == template["material"]
