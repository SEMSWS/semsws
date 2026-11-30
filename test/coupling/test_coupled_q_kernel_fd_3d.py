# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D coupled inversion's 1/Q kernels in an attenuating solid, against
finite differences.

The 3D counterpart of test_coupled_q_kernel_fd, whose docstring gives the
construction; the 3D solid kernel is IsotropicElasticSensitivity3D's, checked
on its own in test_visco_kernel_fd_3d, and this is that kernel inside the
coupled adjoint sweep. The FWI driver refused 3D coupled Q targets until it
was measured here.

What follows is the 2D module's account, unchanged.

A coupled inversion refused attenuation outright: the solid's memory
variables were neither checkpointed nor carried through the adjoint sweep.
They are now, as AdjointSimulation carries them (the forward state saved with
each checkpoint; the adjoint's swapped into the one operator around each
adjoint step; the Q kernel taken against the adjoint pair one step behind),
and the solid writes kernel_qinv_kappa and kernel_qinv_mu, zero under the
lossless water.

Water over an attenuating solid (Q_kappa 60, Q_mu 30), the observed data zero
so the residual is the whole synthetic. For each of qinv_kappa, qinv_mu and,
as a control that the attenuating path left the moduli alone, vs: the
central difference of J along a uniform relative change of the field in the
solid against the kernel contracted with that change.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import (DT, FREQ, LX, LZ, RHO_FLUID, RHO_SOLID, VP_FLUID,
                            VP_SOLID, VS_SOLID, _Runner)
from test_gn_hvp_3d_coupled import LY, NT, _bundle

QK, QM = 60.0, 30.0
EPS = 0.01


def _yaml(path: Path, *, mode: str, scale: dict, kernel_dir: Path) -> None:
    s = {"vs": 1.0, "qinv_kappa": 1.0, "qinv_mu": 1.0, **scale}
    path.write_text(textwrap.dedent(f"""\
        name: "coupled q kernel 3d"
        simulation:
          dimension: 3
          order: 4
          dt: {DT}
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
          mode: {mode}
        mesh:
          type: external
          file: probe.msh
          max_freq: {FREQ * 2.0}
          ppw: 5.0
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: constant
            vp: {VP_FLUID}
            rho: {RHO_FLUID}
          solid:
            attribute: 2
            type: isotropic_elastic
            format: constant
            vp: {VP_SOLID}
            vs: {VS_SOLID * s["vs"]}
            rho: {RHO_SOLID}
            attenuation:
              enabled: true
              f0: {FREQ}
              n_units: 3
              qkappa: {QK / s["qinv_kappa"]}
              qmu: {QM / s["qinv_mu"]}
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: [outer]
        sources:
          file: bundle.h5
          shot_id: 0
        inversion:
          misfit_type: l2_waveform
          kernel_directory: {kernel_dir}
          checkpoints:
            n_checkpoints: 7
        device:
          type: cpu
        """))


@pytest.fixture(scope="module")
def runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp("coupled_q_kernel_3d")
    run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, work)
    mesh = fluid_over_solid(build_dir, work, "coupled_q_3d", lx=LX, ly=LY, lz=LZ,
                            nx=8, ny=6, nz_half=3)

    def case(name: str, mode: str, scale: dict) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", None)
        _yaml(d / "run.yaml", mode=mode, scale=scale, kernel_dir=d / "k")
        return d

    base = case("base", "inversion", {})
    run("semsws", "--config", base / "run.yaml", cwd=base)
    run("semsws_export_model", "-config", base / "run.yaml", "-out", base / "m", cwd=base)
    out = {"run": run, "base": base, "J": {}}
    for f in ("vs", "qinv_kappa", "qinv_mu"):
        for sign in (+1, -1):
            d = case(f"{f}_{sign:+d}", "misfit_only", {f: 1.0 + sign * EPS})
            run("semsws", "--config", d / "run.yaml", cwd=d)
            out["J"][(f, sign)] = float((d / "k" / "misfit_shot0000.txt")
                                        .read_text().split()[0])
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("field", ["vs", "qinv_kappa", "qinv_mu"])
def test_the_kernel_is_the_derivative_of_the_misfit(runs, field) -> None:
    base = runs["base"]
    # The model file of the field holds the field itself (1/Q for qinv_*),
    # so the change along `field * (1 + e)` is e times it -- in the solid,
    # where the kernel is; the fluid's placeholder meets a zero kernel.
    o = runs["run"]("field_dot", "--config", base / "run.yaml",
                    "--a", base / "k" / f"kernel_{field}_src000.bp",
                    "--b", base / "m" / f"{field}.bp",
                    "--output", base / "dot.txt", cwd=base)
    dot = float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))
    fd = (runs["J"][(field, +1)] - runs["J"][(field, -1)]) / (2.0 * EPS)
    print(f"\n{field}: FD {fd:+.6e}  kernel {dot:+.6e}  ratio {fd / dot:.5f}")
    assert dot != 0.0
    # Measured: qinv_kappa 1.0018, qinv_mu 1.0016, vs 1.0320. vs reads 1.0340
    # with Q at 1e6 as well, so its 3% is this harness's (a uniform change
    # reaching the source and the stations in a small closed box, as the 2D
    # module's 0.7%), not attenuation's; test_gn_hvp_3d_coupled checks the 3D
    # moduli kernels by other means.
    assert fd / dot == pytest.approx(1.0, abs=5e-2 if field == "vs" else 1e-2)
