# SPDX-License-Identifier: GPL-3.0-or-later
"""An attenuating run whose model carries no Q is refused, by name.

`attenuation.enabled` is the only switch, so a material that attenuates has to
be given a Q. A `format: grid` file without a `qkappa` column gave none, and
the run went ahead without attenuation and said nothing. It is refused now,
naming the file and the column, wherever a grid or a band can be given: the
flat material, a band of a mixed one, each side of a coupled one, in 2D and
3D, acoustic, elastic and anisotropic. A `by_attribute` row without Q, an
`adios2` model without its 1/Q files and a constant band without a Q are the
same question of the other formats. The same runs with the Q given are the
control.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import tool_path  # noqa: E402

SIZE = 600.0
N = 3
VALUES = {"vp": 2000.0, "vs": 1000.0, "rho": 2000.0, "qkappa": 80.0, "qmu": 60.0,
          "vp0": 2000.0, "vs0": 1000.0, "epsilon": 0.1, "delta": 0.05, "tilt": 0.0}
TYPES = {"isotropic_acoustic": (["vp", "rho"], ["qkappa"]),
         "isotropic_elastic": (["vp", "vs", "rho"], ["qkappa", "qmu"])}
MEDIA = [(t, d) for t, d in itertools.product(TYPES, (2, 3))]


def _grid(path: Path, columns, dim: int) -> str:
    axes = ("x", "y", "z")[:dim]
    rows = [" ".join(map(str, (*xyz, *(VALUES[c] for c in columns))))
            for xyz in itertools.product((-SIZE, 3 * SIZE), repeat=dim)]
    path.write_text("columns " + " ".join((*axes, *columns)) + "\n"
                    + "\n".join(rows) + "\n")
    return str(path)


def _config(tmp_path: Path, dim: int, mesh: dict, material: dict, source_type: str,
            at, device: str) -> Path:
    vector = {"direction": [0.0] * (dim - 1) + [1.0]} if source_type == "force" else {}
    cfg = {
        "simulation": {"dimension": dim, "order": 2, "steps": 2, "dt": 1.0e-4,
                       "cfl_factor": 0.3, "directory": str(tmp_path / "out"),
                       "log_interval": 1000},
        "mesh": mesh,
        "material": material,
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": []},
        "sources": {"shot_id": 1, "list": [
            {"type": source_type, "location": list(at), **vector,
             "wavelet": {"type": "ricker", "frequency": 5.0, "amplitude": 1.0,
                         "delay": 0.1}}]},
        "receivers": {"type": ["PS" if source_type == "pressure" else "DISP"],
                      "output": {"formats": ["ascii"], "filename": "seismograms"},
                      "list": [{"name": "R1", "location": list(at)}]},
        "device": {"type": device},
    }
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


@pytest.fixture
def run(executable, tmp_path, mpi_cmd, device_type):
    def go(dim, mesh, material, source_type="pressure", at=None):
        at = at or [0.47 * SIZE] * dim
        cfg = _config(tmp_path, dim, mesh, material, source_type, at, device_type)
        launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
        p = subprocess.run([*launch, "1", str(executable), "--config", str(cfg)],
                           capture_output=True, text=True, cwd=tmp_path,
                           timeout=sim_timeout(120))
        return p.returncode, p.stdout + p.stderr
    return go


def _box(dim):
    return {"type": "internal", "origin": [0.0] * dim, "size": [SIZE] * dim,
            "elements": [N] * dim, "max_freq": 5.0, "ppw": 2.0}


def _source(mat_type):
    return "pressure" if mat_type == "isotropic_acoustic" else "force"


def _attenuating(mat_type, **keys):
    return {"type": mat_type, **keys,
            "attenuation": {"enabled": True, "f0": 5.0, "n_units": 3}}


def _refused(result, *words):
    code, said = result
    assert code != 0, "the run went ahead without a Q:\n" + said[-2000:]
    for word in words:
        assert word in said, f"{word!r} is not in:\n" + said[-2000:]


def _ran(result):
    code, said = result
    assert code == 0, said[-3000:]


@pytest.mark.parametrize("mat_type,dim", MEDIA)
def test_a_flat_grid_without_q(run, tmp_path, mat_type, dim):
    columns, q = TYPES[mat_type]
    path = _grid(tmp_path / "model.txt", columns, dim)
    material = _attenuating(mat_type, format="grid", file=path)
    _refused(run(dim, _box(dim), material, _source(mat_type)),
             path, "no `qkappa` column")

    _grid(tmp_path / "model.txt", columns + q, dim)
    _ran(run(dim, _box(dim), material, _source(mat_type)))

    # And with attenuation off the file needs no Q.
    _grid(tmp_path / "model.txt", columns, dim)
    material["attenuation"]["enabled"] = False
    _ran(run(dim, _box(dim), material, _source(mat_type)))


@pytest.mark.parametrize("mat_type,dim", MEDIA)
def test_a_grid_band_without_q(run, tmp_path, mat_type, dim):
    columns, q = TYPES[mat_type]
    path = _grid(tmp_path / "band.txt", columns, dim)
    mixed = tmp_path / "mixed.yaml"
    mixed.write_text(yaml.safe_dump({"attributes": {1: {"mode": "grid", "file": path}}}))
    material = _attenuating(mat_type, format="by_attribute_mixed", file=str(mixed))
    _refused(run(dim, _box(dim), material, _source(mat_type)),
             path, "no `qkappa` column", "attribute 1")

    _grid(tmp_path / "band.txt", columns + q, dim)
    _ran(run(dim, _box(dim), material, _source(mat_type)))


@pytest.mark.parametrize("mat_type,dim", MEDIA)
def test_a_constant_band_without_q(run, tmp_path, mat_type, dim):
    columns, q = TYPES[mat_type]
    mixed = tmp_path / "mixed.yaml"
    band = {"mode": "constant", **{c: VALUES[c] for c in columns}}
    mixed.write_text(yaml.safe_dump({"attributes": {1: band}}))
    material = _attenuating(mat_type, format="by_attribute_mixed", file=str(mixed))
    _refused(run(dim, _box(dim), material, _source(mat_type)), "attribute 1", "`qkappa`")


@pytest.mark.parametrize("mat_type,dim", MEDIA)
def test_an_attribute_row_without_q(run, tmp_path, mat_type, dim):
    columns, q = TYPES[mat_type]
    table = tmp_path / "table.txt"
    table.write_text("1 " + " ".join(str(VALUES[c]) for c in columns) + "\n")
    material = _attenuating(mat_type, format="by_attribute", file=str(table))
    _refused(run(dim, _box(dim), material, _source(mat_type)), str(table), "qkappa")


@pytest.mark.parametrize("mat_type,dim", MEDIA)
def test_a_flat_adios2_model_without_q(run, mat_type, dim):
    columns, _ = TYPES[mat_type]
    files = {f"{c}_file": f"{c}.bp" for c in columns}
    material = _attenuating(mat_type, format="adios2", **files)
    _refused(run(dim, _box(dim), material, _source(mat_type)), "1/Q", "qinv_kappa")


def test_an_anisotropic_grid_without_q(run, tmp_path):
    columns = ["vp0", "vs0", "epsilon", "delta", "tilt", "rho"]
    path = _grid(tmp_path / "model.txt", columns, 2)
    material = _attenuating("anisotropic_elastic", format="grid", file=path,
                            parameterization="thomsen")
    _refused(run(2, _box(2), material, "force"), path, "qkappa")


@pytest.mark.parametrize("side,dim", [(s, d) for s in ("fluid", "solid") for d in (2, 3)])
def test_a_coupled_side_without_q(run, executable, tmp_path, side, dim):
    plane = [SIZE] * (dim - 1)
    spec = {"box": {"dimension": dim, "origin": [0.0] * dim, "size": plane,
                    "elements": [N] * (dim - 1), "geometry_order": 1,
                    "bands": [
                        {"name": "solid", "thickness": SIZE, "elements": N,
                         "attribute": 2},
                        {"name": "fluid", "thickness": SIZE, "elements": N,
                         "attribute": 1, "fluid": True}]}}
    (tmp_path / "box.yaml").write_text(
        yaml.safe_dump(box_run(spec, tmp_path / "box.mesh"), sort_keys=False))
    made = subprocess.run([str(tool_path(executable, "box_mesh")), "--config",
                           str(tmp_path / "box.yaml")], capture_output=True, text=True,
                          timeout=sim_timeout(120))
    assert made.returncode == 0, made.stderr
    mesh = {"type": "external", "file": str(tmp_path / "box.mesh"),
            "max_freq": 5.0, "ppw": 2.0}

    types = {"fluid": "isotropic_acoustic", "solid": "isotropic_elastic"}

    def material(with_q):
        blocks = {"type": "coupled"}
        for name, attribute in (("fluid", 1), ("solid", 2)):
            columns, q = TYPES[types[name]]
            if name == side:
                path = _grid(tmp_path / "side.txt", columns + (q if with_q else []), dim)
                blocks[name] = _attenuating(types[name], format="grid", file=path)
            else:
                blocks[name] = {"type": types[name], "format": "constant",
                                **{c: VALUES[c] for c in columns}}
            blocks[name]["attribute"] = attribute
        return blocks

    at = [0.47 * SIZE] * (dim - 1) + [0.5 * SIZE]       # in the water
    _refused(run(dim, mesh, material(False), at=at), str(tmp_path / "side.txt"),
             "no `qkappa` column")
    _ran(run(dim, mesh, material(True), at=at))
