# SPDX-License-Identifier: GPL-3.0-or-later
"""`inversion.sensitivity_q_kernel` decides the anisotropic Q kernels and nothing else.

The attenuating anisotropic solid's moduli kernels carry a memory term
(AnisotropicAttenuationKernel.hpp), formed at Save together with the Q
kernels. The flag never reached these kernels, so `sensitivity_q_kernel:
false` still accumulated and wrote kernel_qinv_kappa and kernel_qinv_mu. Now
it decides only those two; the moduli kernels, with their memory term, and the
misfit are the same run's -- exactly on the CPU, within two runs' own spread
on a device (assert_same_run). The acoustic counterpart is
test_acoustic_q_kernel_flag.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_checkpoint_count_invariance as C  # noqa: E402

h5py = pytest.importorskip("h5py")


from conftest import write_observation  # noqa: E402


def _write_bundle(path: Path) -> None:
    """A vertical force, the two stations of C with zero observed displacement."""
    stf = 1.0e9 * C._ricker(C.NT, C.DT, 20.0, 0.05)
    write_observation(path, dt=C.DT, nt=C.NT, dim=2, shot_id=C.SHOT_ID,
                      sources=[{"type": "force", "position": (700.0, 1000.0), "f": (0.0, -1.0),
                                "stf": stf}],
                      stations=C.STATIONS,
                      data={n: {"DISP": np.zeros((2, C.NT))} for n in C.STATIONS})


def _run(tmp_path, executable, mpi_cmd, np_procs, bundle, device, tag, q_kernel):
    out = tmp_path / f"out_{tag}"
    kd = tmp_path / f"k_{tag}"
    out.mkdir()
    kd.mkdir()
    cfg = C._config(tmp_path / f"cfg_{tag}.yaml", bundle, out, kd,
                    {"n_checkpoints": 3, "storage": "memory"}, device)
    c = yaml.safe_load(cfg.read_text())
    c["mesh"]["elements"] = [12, 12]
    c["material"] = {"type": "anisotropic_elastic", "parameterization": "thomsen",
                     "format": "constant", "vp0": 3000.0, "vs0": 1732.0,
                     "epsilon": 0.15, "delta": 0.05, "tilt": 30.0, "rho": 2500.0,
                     "attenuation": {"enabled": True, "f0": 20.0, "n_units": 3,
                                     "qkappa": 40.0, "qmu": 25.0}}
    c["inversion"]["sensitivity_q_kernel"] = q_kernel
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    C._launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
    misfit = float((kd / f"misfit_shot{C.SHOT_ID:04d}.txt").read_text())
    kernels = sorted(p for p in kd.glob(f"kernel_*_src{C.SHOT_ID:03d}.bp")
                     if not p.name.startswith("kernel_qinv_"))
    return cfg, misfit, kernels, kd


def test_the_q_kernel_flag_leaves_the_anisotropic_moduli_kernels_alone(
        tmp_path, executable, mpi_cmd, np_procs, device_type, same_answer_rtol):
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    def run(tag, q_kernel=True):
        return _run(tmp_path, executable, mpi_cmd, np_procs, bundle, device_type,
                    tag, q_kernel)

    on = run("on")
    off = run("off", q_kernel=False)
    assert len(on[2]) == 6, [p.name for p in on[2]]   # five Thomsen parameters, rho
    for q in ("kappa", "mu"):
        assert (on[3] / f"kernel_qinv_{q}_src{C.SHOT_ID:03d}.bp").exists()
    assert not list(off[3].glob("kernel_qinv_*")), "the Q kernels were written anyway"
    C.assert_same_run(tmp_path, executable, mpi_cmd, np_procs, device_type,
                      lambda tag: run(tag)[:3], on[:3], off[:3], same_answer_rtol,
                      "sensitivity_q_kernel: false")
