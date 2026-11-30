# SPDX-License-Identifier: GPL-3.0-or-later
"""An attenuating fluid over rock matches the analytic complex-bulk-modulus solution.

Water (Q_kappa 30, 3 mechanisms, f0 5 Hz) over lossless rock, half spaces with
the sponge on every side, a pressure source 500 m above the interface and a
5 Hz Ricker. The traces are transformed at 5 Hz and compared with a
wavenumber integral of the plane-wave interface conditions (u_z continuous,
sigma_zz = -P, sigma_xz = 0) plus the exact direct wave, in two forms:

  bulk modulus  kappa(w) = kappa_U r(w), rho real, the source's free field
                unrelaxed: what the solver means by an attenuating fluid;
  density       kappa_U with a complex density rho / r(w): what relaxing the
                stiffness output alone gave before.

The two have the same phase velocity and differ by 2-4 % here, at the
interface. Measured: 3.6e-3 from the bulk-modulus form, 1.8e-2 to 3.8e-2
from the density form (the sponge's share included).

`visco_acoustic_interface/analytic_5hz.json` holds both forms' values at the
four stations, from coupled_green.fields of the semsws-freq repository with
the relaxation of the solver's own constant-Q fit (qfit_probe).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import box_run, sim_timeout  # noqa: E402

DATA = Path(__file__).parent / "visco_acoustic_interface"
NT, DT, F = 8001, 5.0e-4, 5.0
STATIONS = {"W1": (4600.0, 3700.0), "W2": (5200.0, 3300.0),
            "R1": (4500.0, 2600.0), "R2": (5100.0, 2200.0)}
TOL = 6e-3       # the bulk-modulus form
APART = 5.0      # the density form has to be this many times further off


def _dft(path: Path) -> complex:
    x = np.loadtxt(path)
    w = 2.0 * np.pi * F
    return complex(np.sum(x[:, 1] * np.exp(-1j * w * x[:, 0])) * (x[1, 0] - x[0, 0]))


def test_attenuating_fluid_is_a_complex_bulk_modulus_at_the_interface(
        tmp_path, build_dir, find_binary, mpi_cmd, np_procs):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")

    def run(*args, cwd):
        p = subprocess.run([str(a) for a in args], capture_output=True, text=True,
                           timeout=sim_timeout(1800), cwd=cwd)
        assert p.returncode == 0, f"{args[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"

    spec = {"box": {"dimension": 2, "origin": [0.0, 0.0], "size": [8000.0],
                    "elements": [160], "geometry_order": 1, "bands": [
                        {"name": "water", "thickness": 3000.0, "elements": 60,
                         "attribute": 1, "fluid": True},
                        {"name": "rock", "thickness": 3000.0, "elements": 60,
                         "attribute": 2}]}}
    (tmp_path / "box.yaml").write_text(
        yaml.safe_dump(box_run(spec, tmp_path / "box.mesh"), sort_keys=False))
    run(find_binary(build_dir, "box_mesh"), "--config", tmp_path / "box.yaml", cwd=tmp_path)

    att = {"enabled": True, "f0": F, "n_units": 3, "qkappa": 30.0}
    cfg = {
        "name": "visco-acoustic interface",
        "simulation": {"dimension": 2, "order": 4, "steps": NT, "dt": DT,
                       "directory": str(tmp_path / "out"), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(tmp_path / "box.mesh"),
                 "max_freq": 10.0, "ppw": 5.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                               "format": "constant", "vp": 1500.0, "rho": 1000.0,
                               "attenuation": att},
                     "solid": {"attribute": 2, "type": "isotropic_elastic",
                               "format": "constant", "vp": 3000.0, "vs": 1732.0,
                               "rho": 2500.0}},
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom", "free_surface"],
                                   "thickness": 1500.0, "alpha": 9.0}},
        "sources": {"list": [{"type": "pressure", "location": [4000.0, 3500.0],
                              "wavelet": {"type": "ricker", "frequency": F,
                                          "amplitude": 1.0, "delay": 0.3}}]},
        "receivers": {"output": {"formats": ["ascii"]}, "type": ["PS", "DISP"],
                      "list": [{"name": n, "location": list(xy)}
                               for n, xy in STATIONS.items()]},
        "device": {"type": "cpu"},
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    run(mpi_cmd, "-np", str(np_procs), find_binary(build_dir, "semsws"),
        "--config", tmp_path / "run.yaml", cwd=tmp_path)

    out = tmp_path / "out"
    ref = json.loads((DATA / "analytic_5hz.json").read_text())
    errs = {}
    for form in ("kappa", "density"):
        errs[form] = {}
        for n in STATIONS:
            files = ([f"{n}_0000.p"] if n.startswith("W")
                     else [f"{n}_{c}_0000.d" for c in "xy"])
            got = np.array([_dft(out / f) for f in files])
            want = np.array([complex(*z) for z in ref[form][n]])
            errs[form][n] = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    print({f: {n: f"{e:.2e}" for n, e in v.items()} for f, v in errs.items()})
    assert max(errs["kappa"].values()) < TOL, errs
    assert max(errs["density"].values()) > APART * max(errs["kappa"].values()), errs
