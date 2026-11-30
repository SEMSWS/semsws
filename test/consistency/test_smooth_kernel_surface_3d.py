# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothing that follows the ground, in 3D, with the ground from the mesh.

`smooth_kernel --surface-datum surface` samples the mesh's top on a horizontal
grid and follows it as `--surface GRID` follows a grid file. On a box whose
top is a tilted plane -- sloping along both horizontal axes, so either slope
read into the wrong slot shows -- the two give the same smooth, and both
differ from the smooth on the mesh's own axes. A datum this mesh has no
boundary for (`seafloor` on a dry mesh) is refused by name.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

NX, NY, NZ = 6, 6, 3
LX, LY, LZ = 1200.0, 1200.0, 600.0
ORDER = 3
SX, SY = math.tan(math.radians(9.0)), math.tan(math.radians(5.0))


def _ground(x, y):
    return SX * (np.asarray(x) - 0.5 * LX) + SY * (np.asarray(y) - 0.5 * LY)


def _write_mesh(path: Path) -> Path:
    """NX x NY x NZ hexes on [0, LX] x [0, LY] x [-LZ, 0], each column shifted
    up by the ground, so the top is the tilted plane. The solver's numbering of
    a 3D box: 1 bottom, 2 front, 3 right, 4 back, 5 left, 6 top."""
    sx, sy = NX + 1, NY + 1

    def v(i, j, k):
        return (k * sy + j) * sx + i

    elements = [
        f"1 5 {v(i, j, k)} {v(i + 1, j, k)} {v(i + 1, j + 1, k)} {v(i, j + 1, k)} "
        f"{v(i, j, k + 1)} {v(i + 1, j, k + 1)} {v(i + 1, j + 1, k + 1)} {v(i, j + 1, k + 1)}"
        for k in range(NZ) for j in range(NY) for i in range(NX)]
    bdr = []
    for j in range(NY):
        for i in range(NX):
            bdr.append(f"1 3 {v(i, j, 0)} {v(i, j + 1, 0)} {v(i + 1, j + 1, 0)} {v(i + 1, j, 0)}")
            bdr.append(f"6 3 {v(i, j, NZ)} {v(i + 1, j, NZ)} {v(i + 1, j + 1, NZ)} {v(i, j + 1, NZ)}")
    for k in range(NZ):
        for i in range(NX):
            bdr.append(f"2 3 {v(i, 0, k)} {v(i + 1, 0, k)} {v(i + 1, 0, k + 1)} {v(i, 0, k + 1)}")
            bdr.append(f"4 3 {v(i, NY, k)} {v(i, NY, k + 1)} {v(i + 1, NY, k + 1)} {v(i + 1, NY, k)}")
        for j in range(NY):
            bdr.append(f"5 3 {v(0, j, k)} {v(0, j, k + 1)} {v(0, j + 1, k + 1)} {v(0, j + 1, k)}")
            bdr.append(f"3 3 {v(NX, j, k)} {v(NX, j + 1, k)} {v(NX, j + 1, k + 1)} {v(NX, j, k + 1)}")
    hx, hy, hz = LX / NX, LY / NY, LZ / NZ
    vertices = [f"{i * hx:.12g} {j * hy:.12g} "
                f"{k * hz - LZ + float(_ground(i * hx, j * hy)):.12g}"
                for k in range(NZ + 1) for j in range(NY + 1) for i in range(NX + 1)]
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "3", "",
        "elements", str(len(elements)), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "3", *vertices, "",
    ]))
    return path


def _write_surface(path: Path) -> Path:
    """The box mesher's 2D elevation grid: nx ny, dx dy, x0 y0, values x fastest."""
    xs = np.linspace(-200.0, LX + 200.0, 33)
    ys = np.linspace(-200.0, LY + 200.0, 33)
    vals = [_ground(x, y) for y in ys for x in xs]
    path.write_text("\n".join([
        f"{xs.size} {ys.size}", f"{xs[1] - xs[0]:.12g} {ys[1] - ys[0]:.12g}",
        f"{xs[0]:.12g} {ys[0]:.12g}", " ".join(f"{h:.12g}" for h in vals)]) + "\n")
    return path


def _write_model(path: Path) -> Path:
    """Layers 200 m thick below the ground, on a grid covering the sheared box."""
    xs = np.linspace(0.0, LX, 2 * NX + 1)
    ys = np.linspace(0.0, LY, 2 * NY + 1)
    zs = np.linspace(-LZ - 200.0, 200.0, 4 * NZ + 5)
    rows = ["columns x y z vp vs rho"]
    for z in zs:
        for y in ys:
            for x in xs:
                vp = 3000.0 + 500.0 * math.cos(2.0 * math.pi * (float(_ground(x, y)) - z) / 400.0)
                rows.append(f"{x:.12g} {y:.12g} {z:.12g} {vp:.12g} {vp / 2.0:.12g} 2500")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path, device: str) -> Path:
    cfg = {
        "name": "smooth_kernel surface 3d",
        "simulation": {"dimension": 3, "order": ORDER, "steps": 1, "dt": 1.0e-4,
                       "mode": "forward", "directory": str(path.parent),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [600.0, 600.0, -300.0], "direction": [0.0, 0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0, "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _run(exe: Path, args: list, mpi_cmd: str, np_: int):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    return subprocess.run([mpi_cmd, "-np", str(np_), str(exe), *map(str, args)],
                          capture_output=True, text=True, timeout=sim_timeout(900))


def _launch(exe: Path, args: list, mpi_cmd: str, np_: int) -> None:
    res = _run(exe, args, mpi_cmd, np_)
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


def test_the_ground_from_a_3d_mesh_is_the_grid_it_was_built_on(
        tmp_path, executable, mpi_cmd, np_procs, device_type):
    cfg = _config(tmp_path / "c.yaml", _write_mesh(tmp_path / "box.mesh"),
                  _write_model(tmp_path / "m.txt"), device_type)
    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", cfg, "--output-dir", bp], mpi_cmd, np_procs)
    grid = _write_surface(tmp_path / "ground.grid")
    widths = ["--alpha-x", "300", "--alpha-y", "300", "--alpha-z", "15"]

    def smooth(extra, tag):
        out = tmp_path / f"{tag}.raw"
        _launch(_tool(executable, "field_raw"),
                ["--config", cfg, "--dump", bp / "vp.bp", "--out", tmp_path / "vp.raw"],
                mpi_cmd, np_procs)
        _launch(_tool(executable, "smooth_kernel"),
                ["--config", cfg, "--input", tmp_path / "vp.raw", "--output", out,
                 "--constant", *widths, *extra], mpi_cmd, np_procs)
        blob = out.read_bytes()
        nprocs = int.from_bytes(blob[8:16], "little")
        return np.frombuffer(blob[40 + 8 * nprocs:], "<f8").copy()

    from_grid = smooth(["--surface", grid], "grid")
    from_mesh = smooth(["--surface-datum", "surface"], "mesh")
    plain = smooth([], "plain")
    np.testing.assert_allclose(from_mesh, from_grid, rtol=0,
                               atol=1e-6 * np.abs(from_grid).max())
    assert np.abs(plain - from_grid).max() > 100 * np.abs(from_mesh - from_grid).max()

    res = _run(_tool(executable, "smooth_kernel"),
               ["--config", cfg, "--input", tmp_path / "vp.raw", "--output",
                tmp_path / "sf.raw", "--constant", *widths, "--surface-datum", "seafloor"],
               mpi_cmd, np_procs)
    assert res.returncode != 0
    assert "seafloor" in res.stdout + res.stderr and "no sea" in res.stdout + res.stderr
