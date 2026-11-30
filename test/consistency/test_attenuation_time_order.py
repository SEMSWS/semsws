# SPDX-License-Identifier: GPL-3.0-or-later
"""An attenuating run converges in dt at second order, like a lossless one.

Newmark's central difference is second order in dt, and the memory variables
are advanced by Crank-Nicolson, which is too. The stress has to read the
memory at the step it is built for: one built from the previous step's memory
lags the relaxation by dt, which adds dt * omega times a factor of order one
to 1/Q and makes the whole scheme first order. At Q = 30 and 5 Hz that lag
was a 2.4 % amplitude error at dt = 5e-4 s.

Measured here by self-convergence, so no analytic solution is needed: the
same homogeneous viscoacoustic run at dt, dt/2 and dt/4 against dt/16. The
error ratio between successive halvings is 4 for a second-order scheme and 2
for a first-order one; 3 is the line.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout, solver_argv  # noqa: E402

T_END = 0.8        # [s]
DT0 = 1.0e-3       # [s], the coarsest step
F0 = 5.0           # [Hz]
QKAPPA = 30.0


def _config(out_dir: Path, dt: float) -> dict:
    return {
        "name": "attenuation time order",
        "simulation": {"dimension": 2, "order": 4, "dt": dt,
                       "steps": int(round(T_END / dt)),
                       "directory": str(out_dir), "log_interval": 1000000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0],
                 "size": [3000.0, 3000.0], "elements": [30, 30],
                 "max_freq": 3.0 * F0, "ppw": 4.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 1500.0, "rho": 1000.0,
                     "attenuation": {"enabled": True, "f0": F0, "n_units": 3,
                                     "qkappa": QKAPPA}},
        "boundary": {"dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "pressure", "location": [1500.0, 1500.0],
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.25,
                        "amplitude": 1.0e6}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["PS"],
                      "list": [{"name": "R", "location": [2400.0, 1500.0]}]},
    }


def _trace(executable, work: Path, dt: float) -> np.ndarray:
    tag = f"dt{dt:.3e}"
    out_dir = work / tag
    out_dir.mkdir()
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(out_dir, dt), sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", cfg),
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed at dt {dt}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    path = sorted(out_dir.rglob("seis*.h5"))[-1]
    with h5py.File(path, "r") as f:
        shots = f["shots"]
        data = shots[next(iter(shots))]["data"]["PS"]["data"][:]
    return np.asarray(data, dtype=float).reshape(-1)


def test_attenuating_run_is_second_order_in_dt(executable, tmp_path):
    steps = [DT0, DT0 / 2, DT0 / 4]
    fine = DT0 / 16
    ref = _trace(executable, tmp_path, fine)
    t_ref = np.arange(ref.size) * fine
    errors = []
    for dt in steps:
        tr = _trace(executable, tmp_path, dt)
        t = np.arange(tr.size) * dt
        on = np.interp(t, t_ref, ref)
        errors.append(np.linalg.norm(tr - on) / np.linalg.norm(on))
    ratios = [errors[i] / errors[i + 1] for i in range(len(errors) - 1)]
    assert min(ratios) > 3.0, (
        f"relative errors {['%.3e' % e for e in errors]} at dt "
        f"{steps} fall by {['%.2f' % r for r in ratios]} per halving; "
        "second order falls by 4, first order by 2")
