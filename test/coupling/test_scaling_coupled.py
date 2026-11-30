# SPDX-License-Identifier: GPL-3.0-or-later
"""The coupled inversion and its gn_hvp give the same answer scaled and
unscaled.

The coupled adjoint refused `simulation.scaling` until its stations, its
adjoint sources (one amplitude for both sides, which the interface needs) and
its kernels' units were carried through. Power-of-two units make a scaled run
reproduce an unscaled one to rounding, so this compares the two on the 2D
fluid-over-solid harness of test_gn_hvp_2d: misfit and the vp / vs kernels on
the parent mesh, both sides, for an inversion and a Gauss-Newton product.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import LX, LZ, PERT, _bundle, _Runner, _yaml


def _with_scaling(path: Path, mode: str) -> None:
    text = path.read_text()
    path.write_text(re.sub(r"(\n  mode: [a-z_]+\n)", rf"\1  scaling: {mode}\n", text, count=1))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request, solver_precision):
    if solver_precision != "double":
        pytest.skip("the comparison is to rounding, set in double")
    work = tmp_path_factory.mktemp("scaling_coupled")
    run = _Runner(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")), work)
    mesh = fluid_over_solid(build_dir, work, "scaling", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)

    def case(name: str, scaling: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", None)
        _yaml(d / "run.yaml", kernel_dir=d / "k", **kw)
        _with_scaling(d / "run.yaml", scaling)
        return d

    pert = case("pert", "off", mode="forward", scale=PERT)
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)
    born = (pert / "bp" / "vp.bp", pert / "bp" / "vs.bp")
    dirs = {}
    for scaling in ("off", "auto"):
        for mode in ("inversion", "gn_hvp"):
            d = case(f"{mode}_{scaling}", scaling, mode=mode, scale=1.0,
                     born=born if mode == "gn_hvp" else None)
            run("semsws", "--config", d / "run.yaml", cwd=d)
            dirs[(mode, scaling)] = d
    yield {"run": run, "pert": pert, "dirs": dirs}
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _dot(runs, a: Path, b: Path) -> float:
    pert = runs["pert"]
    o = runs["run"]("field_dot", "--config", pert / "run.yaml", "--a", a, "--b", b,
                    "--output", pert / "dot.txt", cwd=pert)
    return float(re.search(r"DOT=([-+0-9.eE]+)", o).group(1))


@pytest.mark.parametrize("mode", ["inversion", "gn_hvp"])
def test_scaled_and_unscaled_agree(runs, mode):
    off, auto = runs["dirs"][(mode, "off")], runs["dirs"][(mode, "auto")]
    j = [float((d / "k" / "misfit_shot0000.txt").read_text().split()[0]) for d in (off, auto)]
    print(f"\n{mode}: J off {j[0]:.15e} auto {j[1]:.15e}")
    assert j[0] > 0.0 and j[1] == pytest.approx(j[0], rel=1e-9)
    for f in ("vp", "vs"):
        a, b = off / "k" / f"kernel_{f}_src000.bp", auto / "k" / f"kernel_{f}_src000.bp"
        aa, bb, ab = _dot(runs, a, a), _dot(runs, b, b), _dot(runs, a, b)
        rel = max(aa + bb - 2.0 * ab, 0.0) ** 0.5 / aa ** 0.5
        print(f"{mode} kernel_{f}: |off - auto| / |off| = {rel:.2e}")
        assert aa > 0.0 and rel < 1e-6
