# SPDX-License-Identifier: GPL-3.0-or-later
"""A receiver type that nothing records must not be accepted.

`GRAD` parsed to a `ReceiverType` enumerator, passed validation, located its
stations and wrote one ASCII file per component. The files held zeros from end
to end: `ReceiverRecord` has no gradient branch at all, and its component count
is "one for pressure, space_dim otherwise", so a 2D gradient was two components
rather than four. Two defects, one on top of the other:

    the writer     left the component out of the filename, so the components
                   that did exist all opened the same path and overwrote
    the recorder   never wrote a gradient in the first place

The first is fixed -- components are named for their axis pair now, `xy` being
d(u_x)/dy -- and this file pins the second, which is that a channel with no
implementation behind it is refused rather than answered with zeros. The
cross-correlation reader has always refused the same token; now both sides
agree.

If the strain channel is implemented later, this test is the one to delete.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import solver_argv, sim_timeout  # noqa: E402

NT = 40
DT = 3.0e-4


def _config(out_dir: Path, rec_type: str, device: str) -> dict:
    return {
        "name": "gradient traces",
        "simulation": {"dimension": 2, "order": 3, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0],
                 "size": [2000.0, 2000.0], "elements": [16, 16],
                 "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": 3000.0, "vs": 1732.0, "rho": 2500.0,
                     "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 200.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [700.0, 1000.0],
            "direction": [0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": 20.0, "delay": 0.06,
                        "amplitude": 1.0e9}}]},
        "receivers": {"output": {"formats": ["ascii"], "filename": "seis"},
                      "type": [rec_type],
                      "list": [{"name": "G01", "location": [1200.0, 1000.0]}]},
    }


def _run(executable, tmp_path, rec_type, device):
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump(_config(out, rec_type, device),
                                  sort_keys=False))
    return subprocess.run(solver_argv(executable.resolve(), "--config", cfg),
                          capture_output=True, text=True, timeout=sim_timeout(900),
                          cwd=tmp_path), out


def test_asking_for_a_gradient_is_refused(executable, tmp_path, device_type):
    """Measured before: exit 0 and four files of zeros."""
    res, _ = _run(executable, tmp_path, "GRAD", device_type)
    assert res.returncode != 0, (
        "a GRAD receiver was accepted; the run recorded zeros and said nothing")
    blob = (res.stdout + res.stderr).lower()
    assert "grad" in blob and "not recorded" in blob, blob[-1500:]


def test_the_channels_that_are_recorded_still_work(executable, tmp_path,
                                                   device_type):
    """The control: the refusal is about GRAD and nothing else."""
    res, out = _run(executable, tmp_path, "VEL", device_type)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    traces = sorted(out.rglob("G01*.v"))
    assert len(traces) == 2, (
        f"a 2D velocity has two components; got {[p.name for p in traces]}")
