# SPDX-License-Identifier: GPL-3.0-or-later
"""gn_hvp and the inversion give the same answer scaled and unscaled.

`simulation.scaling: auto` solves in power-of-two units and reads back into
SI, so where nothing leaves the range a scaled run reproduces an unscaled one
to rounding. gn_hvp refused scaling until its Born source, its hand-stepped
update and its stations were given the units; this holds it to that, on the
2D elastic harness of test_gn_hvp_elastic_2d: the misfit and the vp / vs
kernels of an inversion and of a Gauss-Newton product, off against auto.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import sim_timeout  # noqa: E402
from test_gn_hvp_elastic_2d import PERT, _bundle, _yaml

RTOL = 1e-9


def _with_scaling(path: Path, mode: str) -> None:
    text = path.read_text()
    path.write_text(re.sub(r"(\n  mode: [a-z_]+\n)", rf"\1  scaling: {mode}\n", text, count=1))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request, solver_precision):
    if solver_precision != "double":
        pytest.skip("the comparison is to rounding, set in double")
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp("scaling_gn_hvp")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(300), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout

    def case(name: str, scaling: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", None, "l2_waveform")
        _yaml(d / "run.yaml", kernel_dir=d / "k", misfit="l2_waveform", **kw)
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
    assert "Scaling: auto" in (auto / "out" / "summary.txt").read_text()
    j = [float((d / "k" / "misfit_shot0000.txt").read_text().split()[0]) for d in (off, auto)]
    print(f"\n{mode}: J off {j[0]:.15e} auto {j[1]:.15e}")
    assert j[0] > 0.0 and j[1] == pytest.approx(j[0], rel=RTOL)
    for f in ("vp", "vs"):
        a, b = off / "k" / f"kernel_{f}_src000.bp", auto / "k" / f"kernel_{f}_src000.bp"
        aa, bb, ab = _dot(runs, a, a), _dot(runs, b, b), _dot(runs, a, b)
        rel = max(aa + bb - 2.0 * ab, 0.0) ** 0.5 / aa ** 0.5
        print(f"{mode} kernel_{f}: |off - auto| / |off| = {rel:.2e}")
        assert aa > 0.0 and rel < 1e-6
