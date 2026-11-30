# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothing that follows the ground, and a Helmholtz smooth matched to a Gaussian.

`smooth_kernel --surface GRID` takes the vertical width along depth below the
elevation grid and the others along the ground at fixed depth: the diffusion
tensor is J D J^T, J = d(x, eta)/d(x, z) with eta = s(x) - z. Three statements:

  * flat ground is the plain anisotropic smooth, to round-off -- the tensor
    reduces to D and nothing else in the path changes;
  * a field that depends on depth below a sloping ground alone, smoothed hard
    along the ground and lightly across it, is left nearly as it was, while the
    same widths on the mesh's own axes blur it across its layers. That is what
    the option is for: layers that follow a slope are not smeared by a
    horizontal width several times the vertical one;
  * `--surface-datum surface` takes the same ground from the mesh's own top:
    on a mesh built on the sloping ground it smooths as the grid does, and
    on a box it is the plain smooth;
  * `--niter N` passes of sigma_H / sqrt(N) with sigma_H = sigma_G / sqrt(2)
    smooth a step as a Gaussian of standard deviation sigma_G does, the
    conversion the FWI driver's `gradient.smoothing.kernel: gaussian` makes.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

NX, NZ = 24, 12
LX, LZ = 2400.0, 1200.0
ORDER = 4
SLOPE = math.tan(math.radians(9.0))


def _write_mesh(path: Path, slope: float = 0.0) -> Path:
    """NX x NZ squares on [0, LX] x [-LZ, 0], one attribute; with `slope` the
    columns are sheared so the top is the sloping ground."""
    side = NX + 1

    def v(i: int, k: int) -> int:
        return k * side + i

    hx, hz = LX / NX, LZ / NZ
    elements = [f"1 3 {v(i, k)} {v(i + 1, k)} {v(i + 1, k + 1)} {v(i, k + 1)}"
                for k in range(NZ) for i in range(NX)]
    # The solver's numbering of a 2D box: 1 bottom, 2 right, 3 top, 4 left.
    bdr = ([f"1 1 {v(i, 0)} {v(i + 1, 0)}" for i in range(NX)]
           + [f"3 1 {v(i, NZ)} {v(i + 1, NZ)}" for i in range(NX)]
           + [f"4 1 {v(0, k)} {v(0, k + 1)}" for k in range(NZ)]
           + [f"2 1 {v(NX, k)} {v(NX, k + 1)}" for k in range(NZ)])
    vertices = [f"{i * hx:.12g} {k * hz - LZ + float(_ground(i * hx, slope)):.12g}"
                for k in range(NZ + 1) for i in range(side)]
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", str(len(elements)), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "2", *vertices, "",
    ]))
    return path


def _ground(x: np.ndarray | float, slope: float) -> np.ndarray | float:
    return slope * (np.asarray(x) - 0.5 * LX)


def _write_surface(path: Path, slope: float) -> Path:
    """The box mesher's 1D elevation grid: nx, dx, x0, then the values."""
    xs = np.linspace(-200.0, LX + 200.0, 141)
    path.write_text("\n".join([
        str(xs.size), f"{xs[1] - xs[0]:.12g}", f"{xs[0]:.12g}",
        " ".join(f"{h:.12g}" for h in _ground(xs, slope))]) + "\n")
    return path


def _write_model(path: Path, field) -> Path:
    """`columns x y vp vs rho` on a grid four times finer than the mesh."""
    xs = np.linspace(0.0, LX, 4 * NX + 1)
    zs = np.linspace(-LZ, 0.0, 4 * NZ + 1)
    rows = ["columns x y vp vs rho"]
    for z in zs:
        for x in xs:
            vp = field(x, z)
            rows.append(f"{x:.12g} {z:.12g} {vp:.12g} {vp / 2.0:.12g} 2500")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path, device: str) -> Path:
    cfg = {
        "name": "smooth_kernel surface",
        "simulation": {"dimension": 2, "order": ORDER, "steps": 1, "dt": 1.0e-4,
                       "mode": "forward", "directory": str(path.parent),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [1200.0, -600.0], "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    res = subprocess.run([mpi_cmd, "-np", str(np_), str(exe), *map(str, args)],
                         capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


def _raw(executable, mpi_cmd, np_, cfg: Path, what: list, out: Path) -> np.ndarray:
    """field_raw's flat dump: (ncomp, ndof) at every GLL point, one order."""
    _launch(_tool(executable, "field_raw"),
            ["--config", cfg, *what, "--out", out], mpi_cmd, np_)
    blob = out.read_bytes()
    assert blob[:8] == b"SEMRAW1\0"
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", blob[8:40])
    return np.frombuffer(blob[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof).copy()


def _values(executable, mpi_cmd, np_, cfg: Path, bp: Path, work: Path) -> np.ndarray:
    return _raw(executable, mpi_cmd, np_, cfg, ["--dump", bp],
                work / (bp.stem + ".raw"))[0]


@pytest.fixture
def run(tmp_path, executable, mpi_cmd, np_procs, device_type):
    meshes = {}

    def make(field, tag, slope=0.0):
        if slope not in meshes:
            meshes[slope] = _write_mesh(tmp_path / f"box_{len(meshes)}.mesh", slope)
        mesh = meshes[slope]
        cfg = _config(tmp_path / f"{tag}.yaml", mesh,
                      _write_model(tmp_path / f"{tag}.txt", field), device_type)
        bp = tmp_path / f"{tag}_bp"
        _launch(_tool(executable, "semsws_export_model"),
                ["--config", cfg, "--output-dir", bp], mpi_cmd, np_procs)
        return cfg, bp / "vp.bp"

    def smooth(cfg, field_bp, extra, tag):
        out = tmp_path / f"{tag}.bp"
        _launch(_tool(executable, "smooth_kernel"),
                ["--config", cfg, "--input", field_bp, "--output", out,
                 "--constant", *extra], mpi_cmd, np_procs)
        return _values(executable, mpi_cmd, np_procs, cfg, out, tmp_path)

    def values(cfg, bp):
        return _values(executable, mpi_cmd, np_procs, cfg, bp, tmp_path)

    def coords(cfg):
        return _raw(executable, mpi_cmd, np_procs, cfg, ["--coords"],
                    tmp_path / "coords.raw")

    make.coords = coords
    return make, smooth, values


def _layers(slope: float):
    """A field of depth below the ground alone: layers 200 m thick."""
    return lambda x, z: 3000.0 + 500.0 * math.cos(2.0 * math.pi
                                                  * (float(_ground(x, slope)) - z) / 400.0)


def test_flat_ground_is_the_plain_smooth(tmp_path, run):
    make, smooth, _ = run
    cfg, field = make(_layers(SLOPE), "f")
    flat = _write_surface(tmp_path / "flat.grid", 0.0)
    widths = ["--alpha-x", "300", "--alpha-y", "40"]
    plain = smooth(cfg, field, widths, "plain")
    follow = smooth(cfg, field, [*widths, "--surface", flat], "follow")
    np.testing.assert_allclose(follow, plain, rtol=0, atol=1e-9 * np.abs(plain).max())


def test_layers_along_a_slope_survive_a_smooth_along_it(tmp_path, run):
    make, smooth, values = run
    cfg, field = make(_layers(SLOPE), "f")
    ground = _write_surface(tmp_path / "slope.grid", SLOPE)
    # Lightly across the layers: 15 m on a 400 m period takes 5% off them.
    widths = ["--alpha-x", "300", "--alpha-y", "15"]
    before = values(cfg, field) - 3000.0
    plain = smooth(cfg, field, widths, "plain") - 3000.0
    follow = smooth(cfg, field, [*widths, "--surface", ground], "follow") - 3000.0

    def lost(after):
        return float(np.linalg.norm(after - before) / np.linalg.norm(before))

    print(f"relative change: on the mesh axes {lost(plain):.3f}, "
          f"along the ground {lost(follow):.3f}")
    # 300 m along a 9-degree slope crosses 47 m of depth, a quarter of a
    # layer: on the mesh's axes the layering is largely smoothed away.
    assert lost(plain) > 0.3
    assert lost(follow) < 0.25 * lost(plain)


def test_the_ground_from_the_mesh_is_the_grid_it_was_built_on(tmp_path, run, solver_precision):
    make, smooth, _ = run
    cfg, field = make(_layers(SLOPE), "m", slope=SLOPE)
    ground = _write_surface(tmp_path / "slope.grid", SLOPE)
    widths = ["--alpha-x", "300", "--alpha-y", "15"]
    grid = smooth(cfg, field, [*widths, "--surface", ground], "grid")
    mesh = smooth(cfg, field, [*widths, "--surface-datum", "surface"], "mesh")
    plain = smooth(cfg, field, widths, "plain")
    # The mesh's top is the grid's line, so the two slopes are the same slope.
    # In single the two grounds differ in the last place, and the smoothing
    # with them: 1.1e-6 of the peak.
    tol = 1e-5 if solver_precision == "single" else 1e-6
    np.testing.assert_allclose(mesh, grid, rtol=0, atol=tol * np.abs(grid).max())
    assert np.abs(plain - grid).max() > 100 * np.abs(mesh - grid).max()


def test_the_top_of_a_box_is_flat_ground(tmp_path, run):
    make, smooth, _ = run
    cfg, field = make(_layers(SLOPE), "b")
    widths = ["--alpha-x", "300", "--alpha-y", "40"]
    plain = smooth(cfg, field, widths, "plain")
    follow = smooth(cfg, field, [*widths, "--surface-datum", "surface"], "follow")
    np.testing.assert_allclose(follow, plain, rtol=0, atol=1e-9 * np.abs(plain).max())


@pytest.mark.parametrize("niter", [4, 8])
def test_niter_helmholtz_passes_smooth_a_step_as_the_gaussian(tmp_path, run, niter):
    make, smooth, values = run
    cfg, field = make(lambda x, z: 3000.0 + (500.0 if x > 0.5 * LX else -500.0), "s")
    # Wide against the 100 m elements: a pass is sigma_H / sqrt(niter), and a
    # pass narrower than the GLL spacing is the discretisation's, not
    # Helmholtz's (120 m left 5% at both 4 and 8 passes).
    sigma_g = 300.0
    out = smooth(cfg, field, ["--alpha", f"{sigma_g / math.sqrt(2.0)}",
                              "--niter", str(niter)], "g") - 3000.0
    x = make.coords(cfg)[0]
    keep = np.abs(x - 0.5 * LX) < 3.0 * sigma_g
    ref = 500.0 * np.array([math.erf((xi - 0.5 * LX) / (math.sqrt(2.0) * sigma_g))
                            for xi in x[keep]])
    err = float(np.abs(out[keep] - ref).max() / 1000.0)
    print(f"niter {niter}: max |smoothed step - Gaussian| / jump = {err:.4f}")
    # Measured here: 3.2% at 4 passes, 2.4% at 8 (in 1D, without the mesh,
    # 1.7% and 0.9%; the discretisation of the step and of each pass adds).
    assert err < (0.04 if niter == 4 else 0.03)
