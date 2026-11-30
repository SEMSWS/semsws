# SPDX-License-Identifier: GPL-3.0-or-later
"""`semsws --check`: a run set up and measured, with no step taken.

The check is only worth having if it is the run's own setup -- a separate
pipeline answers for itself, not for the run. So:

1. it takes no step and writes no seismogram, and says so;
2. it refuses what the run refuses (here a source in the sponge);
3. evaluate_mesh, which sets up the same way, reports the same numbers;
4. the report is whole at any rank count, and a uniform column prints a
   standard deviation of zero.
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path
from conftest import sim_timeout  # noqa: E402

SX, SZ = 4000.0, 2000.0


def _config(out: Path, source_x: float = 2010.0) -> dict:
    return {
        "simulation": {"dimension": 2, "order": 4, "dt": 2.0e-4, "steps": 200,
                       "directory": str(out)},
        "mesh": {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
                 "elements": [20, 10], "max_freq": 3.0, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": 3000.0, "vs": 1700.0, "rho": 2400.0},
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom"],
                                   "thickness": 400.0, "alpha": 9.0}},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [source_x, -1010.0], "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 2.0, "delay": 0.8,
                        "amplitude": 1.0e9}}]},
        "receivers": {"type": ["VEL"], "output": {"formats": ["hdf5"]},
                      "line": {"start": [1000.0, 0.0], "end": [3000.0, 0.0],
                               "n_points": 3}},
    }


def _write(path: Path, cfg: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(mpi_cmd: str, np_: int) -> list[str]:
    return ["srun", "-n", str(np_)] if mpi_cmd == "srun" else [mpi_cmd, "-np", str(np_)]


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd,
                          timeout=sim_timeout(300))


def _numbers(report: str) -> dict[str, list[float]]:
    """min, max, mean, std of each row of the per-element statistics."""
    rows = re.findall(r"^  (h \[m\]|dt_CFL \[s\]|PPW|Aspect ratio|det\(J\))"
                      r"\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$", report, re.MULTILINE)
    assert len(rows) == 5, report
    return {name: [float(v) for v in values] for name, *values in rows}


@pytest.mark.parametrize("nranks", [1, 2])
def test_check_takes_no_step_and_reports(executable, tmp_path, mpi_cmd, nranks):
    out = tmp_path / "out"
    cfg = _write(tmp_path / "run.yaml", _config(out))
    p = _run([*_launch(mpi_cmd, nranks), str(executable), "--check", "--config",
              str(cfg)], tmp_path)
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    assert "no step was taken" in p.stdout
    assert not (out.exists() and list(out.rglob("*.h5"))), "--check wrote a seismogram"

    # Whole and in order: every number finite, the worst element's line inside
    # the report, before the closing line.
    numbers = _numbers(p.stdout)
    assert all(math.isfinite(v) for row in numbers.values() for v in row), p.stdout
    worst = p.stdout.find("PPW: worst")
    assert 0 <= worst < p.stdout.find("no step was taken"), p.stdout
    # A uniform mesh in a uniform medium: one size, std exactly zero.
    assert numbers["h [m]"][3] == 0.0


def test_check_refuses_what_the_run_refuses(executable, tmp_path, mpi_cmd):
    cfg = _write(tmp_path / "run.yaml", _config(tmp_path / "out", source_x=100.0))
    p = _run([*_launch(mpi_cmd, 1), str(executable), "--check", "--config", str(cfg)],
             tmp_path)
    assert p.returncode != 0, p.stdout[-2000:]
    assert "sponge" in (p.stdout + p.stderr)


def test_evaluate_mesh_reports_what_check_reports(executable, tmp_path, mpi_cmd):
    cfg = _write(tmp_path / "run.yaml", _config(tmp_path / "out"))
    check = _run([*_launch(mpi_cmd, 2), str(executable), "--check", "--config",
                  str(cfg)], tmp_path)
    tool = _run([*_launch(mpi_cmd, 2), str(tool_path(executable, "evaluate_mesh")),
                 "--config", str(cfg), "--histogram", str(tmp_path / "h")], tmp_path)
    assert check.returncode == 0 and tool.returncode == 0, \
        (check.stderr + tool.stderr)[-3000:]
    assert _numbers(tool.stdout) == _numbers(check.stdout)
    assert (tmp_path / "h_ppw.csv").exists()
