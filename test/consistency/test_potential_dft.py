# SPDX-License-Identifier: GPL-3.0-or-later
"""The acoustic potential's running DFT (`dft:` in an isotropic_acoustic run).

PotentialDFT2D transforms phi, its gradient, the gradient of v = phi_t and the
acceleration of the internal force alone, a - M^-1 F, at every GLL point, for
the reciprocity Jacobian. Checked here:

- At a node away from the source a pressure receiver reads -phi_tt there
  exactly, and M^-1 F is zero, so the acceleration's transform is minus the
  DFT of that receiver's trace (with the strains' t_n = n dt, n = 1..NT, and
  the last term the trace does not hold taken as its last sample).
- grad v is i omega grad phi away from the source and the sponge, to the
  time stepping's accuracy (this source is not phi-integrated, so phi has
  died away by the end of the record).
- The transform is the same in SI whether the run solves in scaled units or
  not.
- An attenuating medium is refused, and so is `sources.phi_integrate` that
  is not a boolean.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout  # noqa: E402

NT, DT = 4000, 1.0e-3
FREQS = [2.0, 3.5, 5.0, 6.5, 8.0]
SRC = (900.0, 1100.0)
# An element-interior GLL node (order 3) of [1250, 1375] x [1125, 1250], as in
# test_strain_dft.py.
_G = 62.5 / np.sqrt(5.0)
NODE = (float(1312.5 + _G), float(1187.5 + _G))


def _config(out: Path, scaling: str, attenuation: bool = False, **sources) -> dict:
    att = ({"enabled": True, "f0": 5.0, "n_units": 3, "qkappa": 20.0}
           if attenuation else {"enabled": False})
    return {
        "name": "potential dft",
        "simulation": {"dimension": 2, "order": 3, "steps": NT, "dt": DT,
                       "directory": str(out), "log_interval": 100000,
                       "scaling": scaling},
        "mesh": {"type": "internal", "origin": [0.0, 0.0], "size": [2000.0, 2000.0],
                 "elements": [16, 16], "max_freq": 10.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 1500.0, "rho": 1000.0, "attenuation": att},
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom", "top"],
                                   "thickness": 400.0, "alpha": 9.0},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{"type": "pressure", "location": list(SRC),
                              "wavelet": {"type": "ricker", "frequency": 5.0,
                                          "delay": 0.25, "amplitude": 1.0}}],
                    **sources},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["PS"], "list": [{"name": "R1", "location": list(NODE)}]},
        "dft": {"frequencies": FREQS, "file": "dft.h5"},
    }


def _run(exe: Path, mpi_cmd: str, work: Path, cfg: dict, expect_ok: bool = True):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    work.mkdir()
    path = work / "c.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run([mpi_cmd, "-np", "1", str(exe), "--config", str(path)],
                         capture_output=True, text=True, timeout=sim_timeout(900))
    if expect_ok and res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def _load(out: Path) -> dict:
    with h5py.File(out / "dft.h5", "r") as f:
        d = {k: f[k][...] for k in ("x", "y", "weight")}
        d["z"] = f["re"][...] + 1j * f["im"][...]
        d["names"] = [s.decode() if isinstance(s, bytes) else s
                      for s in f.attrs["quantities"]]
        d["material"] = {k: f["material"][k][...] for k in f["material"]}
    return d


def _dft(s: np.ndarray) -> np.ndarray:
    t = np.arange(1, s.size + 1) * DT
    return np.array([np.sum(s * np.exp(-2j * np.pi * f * t)) * DT for f in FREQS])


def test_acceleration_transform_is_the_pressure_trace_transformed(
        tmp_path, executable, mpi_cmd, solver_precision):
    out = tmp_path / "off"
    _run(executable, mpi_cmd, out, _config(out, "off"))
    d = _load(out)
    assert d["names"] == ["phi", "dphi_dx", "dphi_dy", "dv_dx", "dv_dy", "a_int"]
    np.testing.assert_allclose(d["material"]["kappa_u"], 1000.0 * 1500.0 ** 2)
    np.testing.assert_allclose(d["material"]["rho"], 1000.0)

    from semsws_driver.io.observation import read_records
    seis = next(out.glob("seis*.h5"))
    with h5py.File(seis, "r") as f:
        (shot,) = list(f["shots"])
    trace = np.asarray(read_records(seis, int(shot)).record("R1", "PS"),
                       dtype=np.float64).reshape(-1)
    at = np.flatnonzero((np.abs(d["x"] - NODE[0]) < 1e-3)
                        & (np.abs(d["y"] - NODE[1]) < 1e-3))
    assert at.size == 1
    # The receiver records before each step (n = 0..NT-1), the transform the
    # state after it (n = 1..NT): shift by one and take the last term as the
    # trace's last sample, as test_strain_dft.py does for the displacement.
    pressure = np.append(trace[1:], trace[-1])
    want = -_dft(pressure)
    got = d["z"][5, :, at[0]]
    err = float(np.abs(got - want).max() / np.abs(want).max())
    print(f"a_int against -DFT(PS): {err:.2e}")
    assert err < (1e-5 if solver_precision == "double" else 3e-4)

    iw = 2j * np.pi * np.asarray(FREQS)[:, None]
    m = ((np.hypot(d["x"] - SRC[0], d["y"] - SRC[1]) > 200.0)
         & (np.abs(d["x"] - 1000.0) < 600.0) & (np.abs(d["y"] - 1000.0) < 600.0))
    for c in (0, 1):
        gv, gp = d["z"][3 + c][:, m], d["z"][1 + c][:, m]
        e = float(np.abs(gv - iw * gp).max() / np.abs(gv).max())
        print(f"grad v against i w grad phi, component {c}: {e:.2e}")
        assert e < 1e-2

    # Scaled units give the same transform in SI.
    out_s = tmp_path / "auto"
    _run(executable, mpi_cmd, out_s, _config(out_s, "auto"))
    s = _load(out_s)
    for q in range(4):
        peak = float(np.abs(d["z"][q]).max())
        diff = float(np.abs(s["z"][q] - d["z"][q]).max()) / peak
        print(f"{d['names'][q]}: scaled against SI {diff:.2e} of the peak")
        assert diff < (1e-8 if solver_precision == "double" else 1e-4)


@pytest.mark.parametrize("what", ["attenuation", "phi_integrate"])
def test_what_the_acoustic_dft_cannot_do_is_refused(tmp_path, executable, mpi_cmd, what):
    out = tmp_path / what
    if what == "attenuation":
        cfg, needle = _config(out, "off", attenuation=True), "lossless acoustic only"
    else:
        cfg, needle = _config(out, "off", phi_integrate="yes please"), "phi_integrate"
    res = _run(executable, mpi_cmd, out, cfg, expect_ok=False)
    assert res.returncode != 0
    assert needle in res.stdout + res.stderr
