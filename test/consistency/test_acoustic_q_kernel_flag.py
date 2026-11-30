# SPDX-License-Identifier: GPL-3.0-or-later
"""`inversion.sensitivity_q_kernel` decides the Q kernel and nothing else.

Under attenuation the acoustic K_rho has a second path, through the memory
variables (IsotropicAcousticSensitivity2D::Accumulate), whose relaxation
tables come from Q, so Q has to reach the kernel either way. The flag only
decides whether kernel_qinv_kappa is accumulated and written; kernel_vp,
kernel_rho and the misfit are the same run's -- exactly on the CPU, within
two runs' own spread on a device (assert_same_run).
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_checkpoint_count_invariance as C  # noqa: E402


def _run(tmp_path, executable, mpi_cmd, np_procs, bundle, device, tag, q_kernel):
    out = tmp_path / f"out_{tag}"
    kd = tmp_path / f"k_{tag}"
    out.mkdir()
    kd.mkdir()
    cfg = C._config(tmp_path / f"cfg_{tag}.yaml", bundle, out, kd,
                    {"n_checkpoints": 3, "storage": "memory"}, device)
    c = yaml.safe_load(cfg.read_text())
    c["material"]["attenuation"] = {"enabled": True, "f0": 20.0, "n_units": 3,
                                    "qkappa": 30.0}
    c["inversion"]["sensitivity_q_kernel"] = q_kernel
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    C._launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
    misfit = float((kd / f"misfit_shot{C.SHOT_ID:04d}.txt").read_text())
    kernels = [kd / f"kernel_{p}_src{C.SHOT_ID:03d}.bp" for p in ("vp", "rho")]
    return cfg, misfit, kernels, kd


def test_the_q_kernel_flag_leaves_the_moduli_kernels_alone(
        tmp_path, executable, mpi_cmd, np_procs, device_type, same_answer_rtol):
    bundle = tmp_path / "bundle.h5"
    C._write_bundle(bundle)

    def run(tag, q_kernel=True):
        return _run(tmp_path, executable, mpi_cmd, np_procs, bundle, device_type,
                    tag, q_kernel)

    on = run("on")
    off = run("off", q_kernel=False)
    assert (on[3] / f"kernel_qinv_kappa_src{C.SHOT_ID:03d}.bp").exists()
    assert not list(off[3].glob("kernel_qinv_*")), "the Q kernel was written anyway"
    C.assert_same_run(tmp_path, executable, mpi_cmd, np_procs, device_type,
                      lambda tag: run(tag)[:3], on[:3], off[:3], same_answer_rtol,
                      "sensitivity_q_kernel: false")
