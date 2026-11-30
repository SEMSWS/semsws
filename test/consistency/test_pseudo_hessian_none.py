# SPDX-License-Identifier: GPL-3.0-or-later
"""`inversion.pseudo_hessian: none` drops the pseudo-Hessian and nothing else.

A run whose gradient is not preconditioned by the pseudo-Hessian (the FWI
driver's default) does not need it. With `none` the arrays are freed and the
accumulation skipped; the misfit and every kernel must be
the ones the default gives and no hessian file is written. Exactly on the CPU;
on a device within two runs' own spread (assert_same_run in
test_checkpoint_count_invariance.py, whose harness this uses).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_checkpoint_count_invariance as C  # noqa: E402
from conftest import sim_timeout  # noqa: E402


def _with(cfg: Path, **inversion) -> Path:
    c = yaml.safe_load(cfg.read_text())
    c["inversion"].update(inversion)
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    return cfg


def _run(tmp_path, executable, mpi_cmd, np_procs, bundle, tag, device, **inversion):
    out = tmp_path / f"out_{tag}"
    kd = tmp_path / f"k_{tag}"
    out.mkdir()
    kd.mkdir()
    cfg = _with(C._config(tmp_path / f"cfg_{tag}.yaml", bundle, out, kd,
                          {"n_checkpoints": 3, "storage": "memory"}, device), **inversion)
    C._launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
    misfit = float((kd / f"misfit_shot{C.SHOT_ID:04d}.txt").read_text())
    return cfg, misfit, sorted(kd.glob("kernel_*.bp")), kd


def test_none_keeps_every_kernel_and_writes_no_hessian(
        tmp_path, executable, mpi_cmd, np_procs, device_type, same_answer_rtol):
    """Exactly the default's kernels and misfit on the CPU; within two runs'
    own spread on a device, where the scatter's atomics make every run
    differ in the last bits (C.assert_same_run)."""
    bundle = tmp_path / "bundle.h5"
    C._write_bundle(bundle)

    def run(tag, **inversion):
        return _run(tmp_path, executable, mpi_cmd, np_procs, bundle, tag, device_type,
                    **inversion)

    ref = run("source")
    none = run("none", pseudo_hessian="none")
    hessians = sorted(p.name for p in none[3].glob("hessian_*"))
    assert not hessians, f"pseudo_hessian: none still wrote {hessians}"
    assert sorted(ref[3].glob("hessian_*")), "the default run wrote no pseudo-Hessian"
    assert ref[2], "the default run wrote no kernel"
    C.assert_same_run(tmp_path, executable, mpi_cmd, np_procs, device_type,
                      lambda tag: run(tag)[:3], ref[:3], none[:3], same_answer_rtol,
                      "pseudo_hessian: none")


def test_an_unknown_value_is_refused(tmp_path, executable, mpi_cmd, device_type):
    bundle = tmp_path / "bundle.h5"
    C._write_bundle(bundle)
    cfg = _with(C._config(tmp_path / "c.yaml", bundle, tmp_path, tmp_path,
                          {"n_checkpoints": 3, "storage": "memory"}, device_type),
                pseudo_hessian="off")
    r = subprocess.run([mpi_cmd, "-np", "1", str(executable), "--config", str(cfg)],
                       capture_output=True, text=True, timeout=sim_timeout(300))
    assert r.returncode != 0
    assert "pseudo_hessian" in r.stdout + r.stderr
