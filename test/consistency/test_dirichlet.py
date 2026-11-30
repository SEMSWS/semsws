# SPDX-License-Identifier: GPL-3.0-or-later
"""`boundary.dirichlet` holds the field at zero on the sides it names.

On every rank: the DOFs of such a side are found face by face, and a rank whose
elements touch it in an edge or a vertex only has copies of its DOFs, no face
of it and, when it owns none of them, nothing in its own list; its copies
must still be held.

It is p = 0 in a fluid. A coupled run takes the fluid's part of the sides it
names, and refuses one with no fluid on it and the interface itself.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import station_traces  # noqa: E402


def _strip(path: Path, nx: int = 8, ny: int = 2, lx: float = 1600.0,
           ly: float = 400.0) -> Path:
    """Quadrilaterals; boundary 1 bottom, 2 right, 4 left, and the top in two
    halves, 5 on the left and 3 on the right."""
    def v(i: int, j: int) -> int:
        return i + (nx + 1) * j
    out = ["MFEM mesh v1.0", "", "dimension", "2", "", "elements", str(nx * ny)]
    out += [f"1 3 {v(i, j)} {v(i + 1, j)} {v(i + 1, j + 1)} {v(i, j + 1)}"
            for j in range(ny) for i in range(nx)]
    bdr = [(1, v(i, 0), v(i + 1, 0)) for i in range(nx)]
    bdr += [(2, v(nx, j), v(nx, j + 1)) for j in range(ny)]
    bdr += [(5 if i < nx // 2 else 3, v(i + 1, ny), v(i, ny)) for i in range(nx)]
    bdr += [(4, v(0, j + 1), v(0, j)) for j in range(ny)]
    out += ["", "boundary", str(len(bdr))] + [f"{a} 1 {p} {q}" for a, p, q in bdr]
    out += ["", "vertices", str((nx + 1) * (ny + 1)), "2"]
    out += [f"{lx * i / nx} {ly * j / ny}" for j in range(ny + 1) for i in range(nx + 1)]
    path.write_text("\n".join(out) + "\n")
    return path


def _traces(out: Path) -> np.ndarray:
    traces = []
    for f in sorted(out.glob("*.h5")):       # a coupled run: one for each phase
        traces += [v for _, v in sorted(station_traces(f).items())]
    return np.stack(traces)


def _launch(work: Path, name: str, cfg: dict, executable: Path, mpi_cmd: str,
            np_procs: int) -> subprocess.CompletedProcess:
    d = work / name
    (d / "out").mkdir(parents=True)
    cfg = dict(cfg, simulation=dict(cfg["simulation"], directory=str(d / "out")))
    (d / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    return subprocess.run([*launch, str(np_procs), str(executable), "--config",
                           str(d / "run.yaml")], capture_output=True, text=True,
                          timeout=sim_timeout(300), cwd=d)


def _run(work: Path, name: str, cfg: dict, executable: Path, mpi_cmd: str,
         np_procs: int) -> np.ndarray:
    p = _launch(work, name, cfg, executable, mpi_cmd, np_procs)
    assert p.returncode == 0, f"{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return _traces(work / name / "out")


def test_a_rank_touching_the_side_in_a_vertex_holds_its_copy(
        tmp_path, executable, mpi_cmd, device_type, solver_precision) -> None:
    mesh = _strip(tmp_path / "strip.mesh")
    cfg = {
        "name": "dirichlet on two ranks",
        "simulation": {"dimension": 2, "order": 4, "dt": 2e-4, "steps": 1500,
                       "cfl_factor": 0.3, "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 10.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 1500.0, "rho": 1000.0},
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": [3]},
        "sources": {"list": [{"type": "pressure", "location": [760.0, 250.0],
                              "wavelet": {"type": "ricker", "frequency": 10.0,
                                          "delay": 0.1, "amplitude": 1e9}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "r"}, "type": ["PS"],
                      "list": [{"name": "A", "location": [500.0, 150.0]},
                               {"name": "B", "location": [1100.0, 330.0]}]},
        "device": {"type": device_type},
    }
    one = _run(tmp_path, "np1", cfg, executable, mpi_cmd, 1)
    two = _run(tmp_path, "np2", cfg, executable, mpi_cmd, 2)
    rel = np.abs(two - one).max() / np.abs(one).max()
    assert rel < (1e-4 if solver_precision == "single" else 1e-6), rel


def test_a_coupled_run_holds_the_fluids_part_of_the_sides_it_names(
        tmp_path, build_dir, find_binary, executable, mpi_cmd, device_type) -> None:
    spec = {"box": {"dimension": 2, "origin": [0.0, 0.0], "size": [1200.0],
                    "elements": [6], "geometry_order": 1, "bands": [
                        {"name": "water", "thickness": 400.0, "elements": 2,
                         "attribute": 1, "fluid": True},
                        {"name": "rock", "thickness": 400.0, "elements": 2,
                         "attribute": 2}]}}
    mesh = tmp_path / "box.mesh"
    (tmp_path / "box.yaml").write_text(yaml.safe_dump(box_run(spec, mesh), sort_keys=False))
    subprocess.run([str(find_binary(build_dir, "box_mesh")), "--config",
                    str(tmp_path / "box.yaml")], check=True, capture_output=True,
                   cwd=tmp_path)
    cfg = {
        "name": "coupled dirichlet",
        "simulation": {"dimension": 2, "order": 4, "dt": 5e-4, "steps": 800,
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 8.0, "ppw": 3.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                               "format": "constant", "vp": 1500.0, "rho": 1000.0},
                     "solid": {"attribute": 2, "type": "isotropic_elastic",
                               "format": "constant", "vp": 3000.0, "vs": 1732.0,
                               "rho": 2500.0}},
        "sources": {"list": [{"type": "pressure", "location": [510.0, 610.0],
                              "wavelet": {"type": "ricker", "frequency": 8.0,
                                          "delay": 0.15, "amplitude": 1e9}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "r"}, "type": ["PS"],
                      "list": [{"name": "A", "location": [730.0, 690.0]}]},
        "device": {"type": device_type},
    }

    def on(sides: list, np_procs: int = 2) -> subprocess.CompletedProcess:
        name = "_".join(map(str, sides)) or "none"
        return _launch(tmp_path, name, dict(cfg, boundary={"dirichlet": sides}),
                       executable, mpi_cmd, np_procs)

    # All of the outside is the top and the fluid's part of the two flanks: the
    # rock's bottom and its part of them are traction-free, nothing is said.
    for sides in (["outer"], ["top", "left", "right"], []):
        p = on(sides)
        assert p.returncode == 0, f"{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        assert "dirichlet" not in p.stderr, p.stderr
    outer, sides = (_traces(tmp_path / d / "out") for d in ("outer", "top_left_right"))
    if device_type == "cpu":
        np.testing.assert_array_equal(outer, sides)
    else:
        # Two runs on a GPU are not bit for bit the same run: its reductions
        # need not add in one order.
        np.testing.assert_allclose(outer, sides, rtol=0, atol=1e-5 * np.abs(outer).max())
    free = _traces(tmp_path / "none" / "out")
    assert np.abs(outer - free).max() > 0.1 * np.abs(free).max()

    for sides, reason in ((["top", "bottom"], "'bottom' touches no boundary of the fluid"),
                          (["top", "fluid_solid"], "names the fluid-solid interface")):
        p = on(sides)
        assert p.returncode != 0, f"{sides} was taken"
        assert reason in p.stdout + p.stderr, p.stdout[-2000:] + p.stderr[-2000:]
