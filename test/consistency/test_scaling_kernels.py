# SPDX-License-Identifier: GPL-3.0-or-later
"""An inversion solved in scaled units writes the unscaled kernels.

With `simulation.scaling: auto` the forward and the adjoint field each get an
amplitude unit of their own, the kernels and pseudo-Hessians are summed in the
units of the time loop, and Save multiplies every sum by the product of the
units in it -- the two fields, a power of T for each time derivative, and the
stiffness unit where the sum takes the operator's own stiffness action. A sum
given the wrong product comes out a power of two off, so every kernel and
Hessian a class writes is compared here against an unscaled run.

That covers every class the scaling touches: acoustic and elastic, 2D and 3D,
with and without attenuation. The cases are the finite-difference tests' own setups,
written with `simulation.scaling` set each way; the 3D acoustic one, which no
FD test has, is built here.

The visco-acoustic Q kernel is the one to watch: its memory drive is K phi,
not a strain, so it carries the stiffness unit.
"""

from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_acoustic_kernel_fd as a2
import test_visco_acoustic_kernel_fd as va2
import test_visco_kernel_fd as e2
import test_visco_kernel_fd_3d as e3
from test_checkpoint_count_invariance import _dot, _launch  # noqa: E402

h5py = pytest.importorskip("h5py")

# Measured through dot products, |a-b|^2 = <a,a> - 2<a,b> + <b,b>, which
# cancels: in double the floor is about sqrt(eps) of |a|, not eps. In single
# the two runs differ by single-precision rounding of their own.
RTOL = {"double": 1.0e-6, "single": 5.0e-3}


@contextlib.contextmanager
def _scaling(mode: str):
    """The FD modules' configs read simulation.scaling from the environment."""
    old = os.environ.get("SEMSWS_TEST_SCALING")
    os.environ["SEMSWS_TEST_SCALING"] = mode
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SEMSWS_TEST_SCALING", None)
        else:
            os.environ["SEMSWS_TEST_SCALING"] = old


# -- the cases: each writes its inputs into `work` and returns the config ------

def _acoustic_2d(work: Path, out: Path, kdir: Path) -> Path:
    bundle, model = work / "bundle.h5", work / "model.txt"
    if not bundle.exists():
        a2._write_bundle(bundle)
        a2._write_grid_model(model)
    return a2._config(work / f"cfg_{out.name}.yaml", bundle, model, out, kdir,
                      "inversion", "cpu")


def _visco_acoustic_2d(work: Path, out: Path, kdir: Path) -> Path:
    bundle, model = work / "bundle.h5", work / "model.txt"
    if not bundle.exists():
        va2._write_bundle(bundle)
        va2._write_grid_model(model, q=20.0)
    return va2._config(work / f"cfg_{out.name}.yaml", bundle, model, out, kdir,
                       "inversion", "cpu", q=20.0)


def _elastic_2d(attenuation: bool):
    def build(work: Path, out: Path, kdir: Path) -> Path:
        bundle, model = work / "bundle.h5", work / "model.txt"
        if not bundle.exists():
            e2._write_bundle(bundle)
            e2._write_grid_model(model, q=20.0 if attenuation else None)
        return e2._config(work / f"cfg_{out.name}.yaml", bundle, model, out,
                          kdir, "inversion", attenuation, "cpu")
    return build


def _elastic_3d(attenuation: bool):
    def build(work: Path, out: Path, kdir: Path) -> Path:
        bundle, model = work / "bundle.h5", work / "model.txt"
        if not bundle.exists():
            e3._write_bundle(bundle)
            e3._write_grid_model(model, q=20.0 if attenuation else None)
        return e3._config(work / f"cfg_{out.name}.yaml", bundle, model, out,
                          kdir, "inversion", attenuation, "cpu")
    return build


A3_NT, A3_DT, A3_SHOT = 400, 4.0e-4, 0


from conftest import write_observation  # noqa: E402


def _acoustic_3d(work: Path, out: Path, kdir: Path) -> Path:
    """A 3D acoustic box: no FD test has one. A pressure source that fires at
    the start, two stations, zero observed data."""
    bundle = work / "bundle.h5"
    if not bundle.exists():
        t = np.arange(A3_NT) * A3_DT
        a = (np.pi * 20.0 * t) ** 2
        stf = 1.0e9 * (1.0 - 2.0 * a) * np.exp(-a)
        write_observation(bundle, dt=A3_DT, nt=A3_NT, dim=3, shot_id=A3_SHOT,
                          sources=[{"type": "pressure", "position": (500.0, 500.0, 500.0),
                                    "stf": stf}],
                          stations={"R0001": (750.0, 520.0, 480.0),
                                    "R0002": (300.0, 610.0, 560.0)},
                          data={"R0001": {"PS": np.zeros(A3_NT)},
                                "R0002": {"PS": np.zeros(A3_NT)}})
    from sem_tools import scaling_mode
    cfg = {
        "name": "acoustic 3d scaling",
        "simulation": {"scaling": scaling_mode(), "dimension": 3,
                       "order": 3, "dt": A3_DT,
                       "mode": "inversion", "directory": str(out),
                       "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0, 0.0],
                 "size": [1000.0, 1000.0, 1000.0],
                 "elements": [8, 8, 8], "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 3000.0, "rho": 2500.0,
                     "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 200.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"file": str(bundle), "shot_id": A3_SHOT},
        "inversion": {"misfit_type": "l2_waveform",
                      "kernel_directory": str(kdir),
                      "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
                      "adjoint_taper": {"enabled": True, "fraction": 0.05}},
    }
    p = work / f"cfg_{out.name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


CASES = [
    pytest.param(_acoustic_2d, id="acoustic2d"),
    pytest.param(_visco_acoustic_2d, id="acoustic2d_visco"),
    pytest.param(_acoustic_3d, id="acoustic3d"),
    pytest.param(_elastic_2d(False), id="elastic2d"),
    pytest.param(_elastic_2d(True), id="elastic2d_visco"),
    pytest.param(_elastic_3d(False), id="elastic3d"),
    pytest.param(_elastic_3d(True), id="elastic3d_visco"),
]


def _run(build, work: Path, executable, mpi_cmd, np_procs, scaling: str):
    out, kdir = work / f"out_{scaling}", work / f"k_{scaling}"
    out.mkdir()
    kdir.mkdir()
    with _scaling(scaling):
        cfg = build(work, out, kdir)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
    kernels = {p.name: p for p in kdir.iterdir() if p.name.endswith(".bp")}
    assert kernels, f"no kernel in {[p.name for p in kdir.iterdir()]}"
    return cfg, kernels


@pytest.mark.parametrize("build", CASES)
def test_scaled_inversion_writes_the_unscaled_kernels(
    build, tmp_path, executable, mpi_cmd, np_procs, solver_precision
):
    cfg, k_off = _run(build, tmp_path, executable, mpi_cmd, np_procs, "off")
    _, k_auto = _run(build, tmp_path, executable, mpi_cmd, np_procs, "auto")
    assert set(k_off) == set(k_auto), "the two runs wrote different kernels"
    assert any(n.startswith("hessian") for n in k_off), "no Hessian written"

    rtol = RTOL[solver_precision]
    for name, a in sorted(k_off.items()):
        b = k_auto[name]
        aa = _dot(executable, mpi_cmd, np_procs, cfg, a, a, tmp_path / f"aa_{name}")
        ab = _dot(executable, mpi_cmd, np_procs, cfg, a, b, tmp_path / f"ab_{name}")
        bb = _dot(executable, mpi_cmd, np_procs, cfg, b, b, tmp_path / f"bb_{name}")
        if aa == 0.0 and bb == 0.0:
            continue        # a kernel this case has no sensitivity in
        if aa == 0.0:
            # An unscaled single-precision pseudo-Hessian can underflow to
            # zero where the scaled one does not.
            assert solver_precision == "single" and name.startswith("hessian"), (
                f"{name}: only the scaled run's field is nonzero")
            continue
        rel = math.sqrt(max(aa - 2.0 * ab + bb, 0.0) / aa)
        assert rel <= rtol, (
            f"{name}: scaled differs by {rel:.3e} (|a|^2={aa:.3e}, |b|^2={bb:.3e})")
