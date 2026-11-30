# SPDX-License-Identifier: GPL-3.0-or-later
"""A solid built from a field model says where it has no bulk modulus.

A constant, a table and a band are refused when vp and vs make no solid; a .bp
model is not, because an inversion that has moved through such a point must go
on. Built from one, the material warns once, on rank 0: how many points, the
smallest vp/vs and where.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402
from sem_tools import tool_path  # noqa: E402
from test_freeze_matrix import _read_raw, _write_raw  # noqa: E402

pytest.importorskip("h5py")


def _config(path: Path, material: dict) -> Path:
    path.write_text(yaml.safe_dump({
        "simulation": {"dimension": 2, "order": 2, "steps": 1, "dt": 1.0e-4,
                       "directory": str(path.parent / "out"), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0], "size": [400.0, 400.0],
                 "elements": [4, 4], "max_freq": 5.0, "ppw": 3.0},
        "material": material,
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{"type": "force", "location": [200.0, 200.0],
                              "direction": [0.0, 1.0],
                              "wavelet": {"type": "ricker", "frequency": 5.0,
                                          "amplitude": 1.0}}]},
        "receivers": {"type": ["DISP"], "output": {"formats": ["ascii"]}, "list": []},
    }, sort_keys=False))
    return path


def _run(exe: Path, mpi_cmd: str, *args) -> subprocess.CompletedProcess:
    p = subprocess.run([mpi_cmd, "-np", "2", str(exe), *map(str, args)],
                       capture_output=True, text=True, timeout=sim_timeout(300))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def test_a_point_with_no_bulk_modulus_is_named(executable, tmp_path, mpi_cmd):
    constant = _config(tmp_path / "constant.yaml",
                       {"type": "isotropic_elastic", "format": "constant",
                        "vp": 3000.0, "vs": 1800.0, "rho": 2500.0})
    model = tmp_path / "model"
    _run(tool_path(executable, "semsws_export_model"), mpi_cmd,
         "--config", constant, "--output-dir", model)
    files = {f"{k}_file": str(model / f"{k}.bp") for k in ("vp", "vs", "rho")}
    fields = {"type": "isotropic_elastic", "format": "adios2", **files}
    clean = _config(tmp_path / "clean.yaml", fields)
    said = _run(executable, mpi_cmd, "--config", clean).stderr
    assert "bulk modulus" not in said, said[-2000:]

    # One point's vs to its vp: in 2D a bulk modulus of zero.
    raw = tmp_path / "vs.raw"
    _run(tool_path(executable, "field_raw"), mpi_cmd, "--config", clean,
         "--dump", model / "vs.bp", "--out", raw)
    vs, counts = _read_raw(raw)
    vs = vs[0].copy()
    vs[7] = 3000.0
    _write_raw(raw, vs, counts)
    bad = tmp_path / "bad_vs.bp"
    _run(tool_path(executable, "field_raw"), mpi_cmd, "--config", clean,
         "--load", raw, "--like", model / "vs.bp", "--out", bad)
    fields["vs_file"] = str(bad)
    p = _run(executable, mpi_cmd, "--config", _config(tmp_path / "bad.yaml", fields))
    lines = [line for line in p.stderr.splitlines() if "bulk modulus" in line]
    assert len(lines) == 1, p.stderr[-2000:]          # once, on rank 0
    assert re.search(r"WARNING: material: [1-4] of 144 points", lines[0]), lines[0]
    assert "smallest vp/vs is 1," in lines[0], lines[0]
