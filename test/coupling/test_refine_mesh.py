# SPDX-License-Identifier: GPL-3.0-or-later
"""refine_mesh: the geometry it writes and the materials it reads.

refine_mesh splits a coarse mesh across N ranks, refines each part uniformly
until every element meets mesh.max_freq / mesh.ppw, and writes the N parts for
`mesh.type: prepart_mfem`. Checked here:

* it keeps the mesh's own geometry order, as the solver does, rather than
  re-projecting onto the simulation order;
* for a coupled run it reads each side's velocity from any material format
  and type.

Water below, rock above (mesher_probe.fluid_over_solid), at geometry order 2.
"""

from __future__ import annotations

import re
import subprocess
import textwrap
from pathlib import Path

import pytest

from conftest import sim_timeout
from mesher_probe import fluid_over_solid

LX, LZ = 1200.0, 800.0


SOLID = ("{attribute: 2, type: isotropic_elastic, format: constant, vp: 3000.0, "
         "vs: 1732.0, rho: 2500.0}")
TILTED = ("{attribute: 2, type: anisotropic_elastic, parameterization: thomsen, "
          "format: constant, vp0: 3000.0, vs0: 1732.0, epsilon: 0.15, delta: 0.05, "
          "tilt: 30.0, rho: 2500.0}")


def _yaml(path: Path, mesh: str, fluid: str, mesh_type: str = "external",
          extra_mesh: str = "", solid: str = SOLID) -> None:
    path.write_text(textwrap.dedent(f"""\
        simulation:
          dimension: 2
          order: 4
          dt: 1.0e-4
          steps: 20
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
        mesh:
          type: {mesh_type}
          {mesh}
          max_freq: 10.0
          ppw: 5.0
        {extra_mesh}
        material:
          type: coupled
          fluid: {fluid}
          solid: {solid}
        boundary: {{}}
        sources:
          list:
          - {{type: force, location: [600.0, 610.0], direction: [0.0, 1.0],
              wavelet: {{type: ricker, frequency: 10.0, delay: 0.15, amplitude: 1.0}}}}
        device:
          type: cpu
        """))


CONSTANT = ("{attribute: 1, type: isotropic_acoustic, format: constant, vp: 1500.0, "
            "rho: 1000.0}")
GRID = "{attribute: 1, type: isotropic_acoustic, format: grid, file: water.txt}"


@pytest.fixture(scope="module")
def tools(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    work = tmp_path_factory.mktemp("refine_mesh")
    mesh = fluid_over_solid(build_dir, work, "probe", lx=LX, ly=None, lz=LZ,
                            nx=6, ny=None, nz_half=2, geometry_order=2)
    np_procs = max(2, int(request.config.getoption("--np")))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    refine = find_binary(build_dir, "refine_mesh")
    semsws = find_binary(build_dir, "semsws")

    def run(name: str, fluid: str, solid: str = SOLID):
        d = work / name
        d.mkdir()
        (d / "probe.msh").symlink_to(mesh)
        (d / "water.txt").write_text(
            "columns x y vp rho\n" + "".join(
                f"{x} {y} 1500.0 1000.0\n" for x in (0.0, LX) for y in (0.0, LZ)))
        _yaml(d / "run.yaml", "file: probe.msh", fluid, solid=solid)
        proc = subprocess.run([*launch, str(np_procs), str(refine), "--config", "run.yaml",
                               "--output-dir", "parts"], cwd=d, capture_output=True,
                              text=True, timeout=sim_timeout(300))
        return d, proc

    return run, launch, np_procs, semsws


def _levels(out: str) -> int:
    m = re.search(r"Refinement levels needed: (\d+)", out)
    assert m, out[-2000:]
    return int(m.group(1))


def test_the_parts_keep_the_meshs_geometry_order(tools):
    run, *_ = tools
    d, proc = run("order", CONSTANT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _levels(proc.stdout) == 1
    text = (d / "parts" / "mesh.mesh.000000").read_text()
    collections = re.findall(r"FiniteElementCollection: (\S+)", text)
    assert collections == ["H1_2D_P2"], collections


def test_a_coupled_side_of_any_format_is_read(tools):
    run, *_ = tools
    _, constant = run("constant", CONSTANT)
    _, grid = run("grid", GRID)
    assert grid.returncode == 0, grid.stdout + grid.stderr
    assert _levels(grid.stdout) == _levels(constant.stdout)


def test_an_anisotropic_solid_is_read(tools):
    """Any solid the coupled run accepts, not only an isotropic one: the
    tool asked every side for `vp` and stopped on std::out_of_range."""
    run, *_ = tools
    _, constant = run("isotropic", CONSTANT)
    _, tilted = run("tilted", CONSTANT, TILTED)
    assert tilted.returncode == 0, tilted.stdout + tilted.stderr
    assert _levels(tilted.stdout) == _levels(constant.stdout)


def test_the_parts_run(tools):
    run, launch, np_procs, semsws = tools
    d, proc = run("runs", CONSTANT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    _yaml(d / "parts.yaml", f"prepart_mfem: {{directory: parts, n_parts: {np_procs}}}",
          CONSTANT, mesh_type="prepart_mfem")
    res = subprocess.run([*launch, str(np_procs), str(semsws), "--config", "parts.yaml"],
                         cwd=d, capture_output=True, text=True, timeout=sim_timeout(300))
    assert res.returncode == 0, res.stdout + res.stderr
