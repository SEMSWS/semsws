# SPDX-License-Identifier: GPL-3.0-or-later
"""The anisotropic kernels on a globe are the derivatives of the misfit.

On a globe the parameters are local (east, north, up) and the moduli are
turned into xyz point by point, so the chain from the moduli kernels to the
parameters carries every point's own rotation. This runs it end to end on
the zne-observed test's chunk: a mantle with Montagner-Nataf 2psi and 4psi
terms, observed data from the same mantle with other anisotropy, and
<K_p, p> against the central difference of the misfit for the 2psi shear
terms (gc, gs), the 2psi P term (bc) and the shear modulus (l).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytest.importorskip("h5py")

from conftest import binary_in, solver_argv, sim_timeout  # noqa: E402
from test_zne_observed import STATIONS, _config, _mesh, _misfit, _run  # noqa: E402

_RHO = 3300.0
_A, _L = _RHO * 8000.0 ** 2, _RHO * 4500.0 ** 2
MEDIUM = dict(a=_A, c=0.97 * _A, f=_A - 2.1 * _L, l=_L, n=1.03 * _L, bc=0.02 * _A,
              gc=0.04 * _L, gs=0.03 * _L, ec=0.005 * _A, rho=_RHO)
OBSERVED = dict(MEDIUM, gc=0.01 * _L, gs=-0.02 * _L, bc=0.0)
FD_PARAMS = ("gc", "gs", "bc", "l")
#: Relative steps: one in double, two in single for Richardson's
#: extrapolation, as test_anisotropic_elastic takes them.
FD_EPS = {"double": (0.01,), "single": (0.2, 0.1)}
#: J is 1e-11 in SI here, and a modulus kernel is a density per pascal over a
#: chunk 2000 km across: at most 3e-36, most of it below the smallest float
#: (1.2e-38), so a single build wrote it as zeros -- l came 3.9% off double's
#: and gc 1%, and before the kernels were accumulated in the local frame 8.7%
#: and 3%, which is what that change had seemed to fix. Scaled to order one,
#: as the driver scales J from the observed data, every kernel is within 2e-4
#: of double's, with or without that change.
MISFIT_SCALE = 1.0e11


def _material(values: dict) -> dict:
    return {"type": "anisotropic_elastic", "parameterization": "azimuthal",
            "format": "constant", **values}


def _forward(exe: Path, mesh_file: Path, work: Path) -> Path:
    out_dir = work / "observed_out"
    out_dir.mkdir()
    cfg = _config(mesh_file, out_dir)
    cfg["material"] = _material(OBSERVED)
    cfg["receivers"] = {
        "output": {"formats": ["hdf5"], "filename": "seis"}, "type": ["VEL"],
        "list": [{"name": n, "latitude": la, "longitude": lo, "depth": 0.0,
                  "geocentric_latitude": True} for n, la, lo in STATIONS]}
    res = _run(exe, cfg, work, "observed")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    return sorted(out_dir.rglob("seis*.h5"))[-1]


def _inversion(exe, mesh_file, bundle, work, tag, mode, values):
    out_dir, kdir = work / f"{tag}_out", work / f"{tag}_kernels"
    out_dir.mkdir()
    kdir.mkdir()
    cfg = _config(mesh_file, out_dir)
    cfg["simulation"]["mode"] = mode
    cfg["material"] = _material(values)
    cfg["sources"] = {"file": str(bundle), "shot_id": 0}
    # The observed file sets the window the run computes.
    cfg["simulation"].pop("steps", None)
    cfg["inversion"] = {"misfit_type": "l2_waveform", "kernel_directory": str(kdir),
                        "checkpoints": {"n_checkpoints": 4, "storage": "memory"},
                        "misfit_scale": MISFIT_SCALE}
    cfg["receivers"] = {"type": ["VEL"]}
    res = _run(exe, cfg, work, tag)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    return kdir, work / f"{tag}.yaml"


def _dot(build_dir: Path, cfg: Path, a: Path, b: Path, work: Path) -> float:
    """<a, b> over the volume: the quadrature-weighted sum, which a kernel
    against a model difference is."""
    out = work / "dot.txt"
    res = subprocess.run(solver_argv(binary_in(build_dir, "field_dot"), "--config", cfg,
                                     "--a", a, "--b", b, "--output", out),
                         capture_output=True, text=True, timeout=sim_timeout(600), cwd=work)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    vals = {k.strip(): float(v) for k, v in
            (l.split("=", 1) for l in out.read_text().splitlines() if "=" in l)}
    return vals["DOT_WEIGHTED"]


@pytest.fixture(scope="module")
def globe(executable, build_dir, tmp_path_factory, solver_precision, request):
    work = tmp_path_factory.mktemp("aniso_globe_kernel_fd")
    mesh_file = _mesh(build_dir, work)
    bundle = _forward(executable, mesh_file, work)
    kdir, cfg = _inversion(executable, mesh_file, bundle, work, "base", "inversion", MEDIUM)
    model = work / "model"
    res = subprocess.run(solver_argv(binary_in(build_dir, "semsws_export_model"),
                                     "-config", cfg, "-out", model),
                         capture_output=True, text=True, timeout=sim_timeout(600), cwd=work)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    eps = FD_EPS[solver_precision]
    misfit = {}
    for p in FD_PARAMS:
        for e in eps:
            for sign in (+1, -1):
                tag = f"{p}_{sign:+d}_{e}"
                k, _ = _inversion(executable, mesh_file, bundle, work, tag, "misfit_only",
                                  dict(MEDIUM, **{p: MEDIUM[p] * (1.0 + sign * e)}))
                misfit[(p, sign, e)] = _misfit(k)
    yield {"work": work, "kdir": kdir, "cfg": cfg, "model": model, "eps": eps,
           "misfit": misfit, "build_dir": build_dir}
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("p", FD_PARAMS)
def test_globe_kernel_is_the_derivative_of_the_misfit(globe, p, fd_rtol_floor) -> None:
    eps, m = globe["eps"], globe["misfit"]
    d = {e: (m[(p, +1, e)] - m[(p, -1, e)]) / (2.0 * e) for e in eps}
    fd = d[eps[0]] if len(eps) == 1 else (4.0 * d[eps[1]] - d[eps[0]]) / 3.0
    adj = _dot(globe["build_dir"], globe["cfg"], globe["kdir"] / f"kernel_{p}_src000.bp",
               globe["model"] / f"{p}.bp", globe["work"])
    print(f"\nglobe {p}: <K,{p}> {adj:+.6e}  FD {fd:+.6e}  ratio {fd / adj:.6f}")
    assert abs(fd / adj - 1.0) < 1e-2 + fd_rtol_floor
