# SPDX-License-Identifier: GPL-3.0-or-later
"""A coupled run is reciprocal across the fluid-solid interface, sponge and all.

Water over rock, a downward force in the rock and a pressure source in the
water. The coupled system is symmetric once its fluid rows are multiplied by
w^2 (the fluid reads u at the interface, the solid phi_tt), so the two runs'
Green's functions are related exactly:

    kappa_w * VEL_y(rock station | pressure run) * s_f
        = -d/dt PS(water station | force run) * s_p

with each side convolved with the other run's STF and d/dt the central
difference the run's velocity is (Newmark's v is i sin(w dt)/dt times u),
so the identity holds sample by sample. The left and right sponges cross
the interface. The taper scales u, v and a apart, which breaks "a is the
second difference of u" on the interface nodes, where both couplings act;
the operators leave Gamma_fs undamped (WaveOperator::UntaperBoundary).
Measured: 2.2% before, 5e-9 after.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import write_observation, box_run, sim_timeout  # noqa: E402

NT, DT = 5000, 1.0e-3
KAPPA = 1000.0 * 1500.0 ** 2
ROCK = (520.0, 1010.0)       # inside elements: a point on a face is placed
WATER = (530.0, 1700.0)      # differently as a source and as a receiver


def _ricker(f0, t0):
    t = np.arange(NT) * DT - t0
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, kind: str, stf: np.ndarray) -> None:
    src = ({"type": "force", "position": ROCK, "f": (0.0, -1.0), "stf": stf} if kind == "force"
           else {"type": "pressure", "position": WATER, "stf": stf})
    write_observation(path, dt=DT, nt=NT, dim=2, sources=[src],
                      stations={"R0001": ROCK, "R0002": WATER})


def _trace(out: Path, name: str, ch: str) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    for p in out.glob("seismograms*.h5"):
        rec = read_records(p)
        if (name, 0, ch) in rec.data:
            return np.atleast_2d(np.asarray(rec.record(name, ch), dtype=np.float64))
    raise KeyError(f"{out}: no {ch} at {name}")


def test_coupled_run_is_reciprocal_with_the_sponge_across_the_interface(
        tmp_path, build_dir, find_binary, mpi_cmd, precision_rtol):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")

    def run(*args, cwd):
        p = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                           timeout=sim_timeout(900), cwd=cwd)
        assert p.returncode == 0, f"{args[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"

    spec = {"box": {"dimension": 2, "origin": [0.0, 0.0], "size": [2000.0],
                    "elements": [16], "geometry_order": 1, "bands": [
                        {"name": "water", "thickness": 600.0, "elements": 5,
                         "attribute": 1, "fluid": True},
                        {"name": "rock", "thickness": 1400.0, "elements": 12,
                         "attribute": 2}]}}
    (tmp_path / "box.yaml").write_text(
        yaml.safe_dump(box_run(spec, tmp_path / "box.mesh"), sort_keys=False))
    run(find_binary(build_dir, "box_mesh"), "--config", tmp_path / "box.yaml", cwd=tmp_path)

    s_f = _ricker(4.0, 0.3)
    s_p = s_f - s_f.mean()
    outs = {}
    for kind, stf in (("force", s_f), ("pressure", s_p)):
        d = tmp_path / kind
        d.mkdir()
        _bundle(d / "bundle.h5", kind, stf)
        cfg = {
            "name": "coupled reciprocity",
            "simulation": {"dimension": 2, "order": 4, "dt": DT,
                           "directory": str(d), "log_interval": 100000,
                           "scaling": "off"},
            "mesh": {"type": "external", "file": str(tmp_path / "box.mesh"),
                     "max_freq": 8.0, "ppw": 3.0},
            "material": {"type": "coupled",
                         "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                                   "format": "constant", "vp": 1500.0, "rho": 1000.0},
                         "solid": {"attribute": 2, "type": "isotropic_elastic",
                                   "format": "constant", "vp": 3000.0, "vs": 1732.0,
                                   "rho": 2500.0}},
            "boundary": {"absorbing": {"sides": ["bottom", "left", "right"],
                                       "thickness": 300.0, "alpha": 9.0},
                         "dirichlet": ["top"]},
            "device": {"type": "cpu"},
            "sources": {"file": str(d / "bundle.h5"), "shot_id": 0},
            "receivers": {"type": ["VEL", "PS"],
                          "output": {"formats": ["hdf5"], "filename": "seismograms"}},
        }
        (d / "c.yaml").write_text(yaml.safe_dump(cfg))
        run(mpi_cmd, "-np", "1", find_binary(build_dir, "semsws"), "--config",
            d / "c.yaml", cwd=d)
        outs[kind] = d

    vel = _trace(outs["pressure"], "R0001", "VEL")[1]
    ps = _trace(outs["force"], "R0002", "PS")[0]
    dps = np.zeros_like(ps)
    dps[1:-1] = (ps[2:] - ps[:-2]) / (2.0 * DT)
    lhs = KAPPA * np.convolve(vel, s_f)[:NT]
    rhs = -np.convolve(dps, s_p)[:NT]
    err = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs))
    print(f"\nfluid-solid reciprocity with the sponge across the interface: {err:.2e}")
    assert np.linalg.norm(lhs) > 0.0
    # 5e-9 measured in double; 2.2e-2 with the interface damped.
    assert err < precision_rtol(1e-6)
