# SPDX-License-Identifier: GPL-3.0-or-later
"""inversion.misfit_scale multiplies J and the kernel, and nothing else.

The constant is there so a misfit with physical units gives kernels a float
can hold: a cc_pair Gauss-Newton product is ~1e-50 in SI, below the smallest
float, and a single build wrote it as zeros. The driver sets the constant
from the observed data. Here, on the acoustic harness of
test_acoustic_kernel_fd.py: J and the vp kernel come out multiplied by the
constant, and the L2 sidecar, which reports the data's own units, does not.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_acoustic_kernel_fd as A  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402

SCALE = 1.0e6


def _run(work: Path, exe, mpi_cmd, device, bundle, model, scale):
    kd = work / f"k{scale:g}"
    kd.mkdir()
    od = work / f"o{scale:g}"
    od.mkdir()
    cfg = A._config(work / f"c{scale:g}.yaml", bundle, model, od, kd, "inversion", device)
    c = yaml.safe_load(cfg.read_text())
    c["inversion"]["misfit_scale"] = scale
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    A._launch(exe, ["--config", str(cfg)], mpi_cmd, 1)
    return cfg, kd


def test_misfit_scale_multiplies_j_and_the_kernel(tmp_path, executable, mpi_cmd,
                                                  device_type, precision_rtol):
    bundle = tmp_path / "bundle.h5"
    A._write_bundle(bundle)
    model = tmp_path / "m0.txt"
    A._write_grid_model(model)
    cfg1, k1 = _run(tmp_path, executable, mpi_cmd, device_type, bundle, model, 1.0)
    _, ks = _run(tmp_path, executable, mpi_cmd, device_type, bundle, model, SCALE)

    j1, js = A._misfit(k1), A._misfit(ks)
    assert js == pytest.approx(SCALE * j1, rel=precision_rtol(1e-12))
    l2 = lambda k: float((k / f"misfit_l2_shot{A.SHOT_ID:04d}.txt").read_text())  # noqa: E731
    assert l2(ks) == pytest.approx(l2(k1), rel=precision_rtol(1e-12))

    kernel = lambda k: k / f"kernel_vp_src{A.SHOT_ID:03d}.bp"  # noqa: E731
    dot = tmp_path / "dot.txt"

    def field_dot(a, b):
        A._launch(_tool(executable, "field_dot"),
                  ["--config", str(cfg1), "--a", str(a), "--b", str(b),
                   "--output", str(dot)], mpi_cmd, 1)
        return A._dots(dot)["DOT"]

    aa = field_dot(kernel(k1), kernel(k1))
    ab = field_dot(kernel(k1), kernel(ks))
    bb = field_dot(kernel(ks), kernel(ks))
    assert aa > 0.0
    # K_s = SCALE K_1: collinear, and SCALE times as long
    assert ab / (aa * bb) ** 0.5 == pytest.approx(1.0, abs=precision_rtol(1e-10))
    assert (bb / aa) ** 0.5 == pytest.approx(SCALE, rel=precision_rtol(1e-10))


def test_misfit_scale_must_be_positive(tmp_path, executable, mpi_cmd, device_type):
    bundle = tmp_path / "bundle.h5"
    A._write_bundle(bundle)
    model = tmp_path / "m0.txt"
    A._write_grid_model(model)
    cfg = A._config(tmp_path / "c.yaml", bundle, model, tmp_path, tmp_path, "inversion",
                    device_type)
    c = yaml.safe_load(cfg.read_text())
    c["inversion"]["misfit_scale"] = -1.0
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    r = subprocess.run([mpi_cmd, "-np", "1", str(executable), "--config", str(cfg)],
                       capture_output=True, text=True, timeout=sim_timeout(300))
    assert r.returncode != 0
    assert "misfit_scale" in r.stdout + r.stderr
