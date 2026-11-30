# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D viscoacoustic kernels against finite differences.

`IsotropicAcousticSensitivity3D` had no `AccumulateAttenuation`, so an
attenuating 3D acoustic inversion lost the memory variables' path into K_rho
and wrote no `kernel_qinv_kappa` at all; the FWI driver refused 3D acoustic Q
targets for that reason. It now carries the 2D kernel's terms unchanged by the
extra axis (`test_visco_acoustic_kernel_fd.py` gives the derivation and the
reasons for the harness: zero observed data, the source and station elements
held out of every perturbation because a pressure source is divided by
kappa_u, and delta-m taken from two exports).

Probes, ratio FD / <K, dm>:

              no attenuation   Q = 20
    vp        0.9994           0.9975     (observed data of a 2% faster medium)
    rho       0.9982           0.9950     (zero observed data)
    qinv_kappa                 0.9989     (zero data)

The control owes nothing to the new code. Under attenuation rho read 1.0141
and qinv_kappa 0.9364 (0.9651 at half the dt) while AccumulateAttenuation
took xi one step late; see Q_RTOL.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
import yaml  # noqa: E402

from conftest import write_observation, sim_timeout  # noqa: E402
from sem_tools import scaling_mode, tool_path as _tool  # noqa: E402

NT = 1400
DT = 5.0e-4
SHOT_ID = 0
NPROCS = 4
VP0, RHO0 = 3000.0, 2500.0
N_UNITS = 3
SRC_F0, SRC_T0 = 12.0, 0.10
MESH_SIZE = (1500.0, 1500.0, 1500.0)
MESH_ELEMENTS = (12, 12, 12)            # h = 125 m
ORDER = 4
# Mid-element positions; see test_visco_kernel_fd_3d.py on face nudging.
SRC_POS = (562.5, 687.5, 687.5)
STATIONS = {"R0001": (812.5, 687.5, 687.5), "R0002": (1062.5, 687.5, 687.5)}
GRID_N, GRID_D = 25, 62.5
# Off the source-receiver axis, so the holes below leave it whole.
BUMP_SIGMA, BUMP_CENTRE, BUMP_AMP = 150.0, (937.5, 1062.5, 687.5), 3.0
# Radius of the hole around the source and each station. 150 m clears the
# source element's nodes (108 m at most), which is enough for a bump that has
# all but vanished there. A flat 1/Q change has not, and a GLL node 108 m out
# interpolates lattice points (62.5 m) up to 216 m away, so that probe needs
# the wider hole: at 150 m it leaked into the source element, where 1/Q moves
# kappa_u and with it the source amplitude.
PROBE_HOLE = 150.0
FLAT_HOLE = 225.0
QINV_REL_STEP = 2.0e-2
TRUE_VP_FACTOR = 1.02
# The observed data each probe is well conditioned on; see the base fixture.
WELL_POSED = {"vp": "phase", "rho": "zero", "qinv_kappa": "zero"}
# The 1/Q kernel reads 0.9989 at Q = 20. The bar keeps room for single
# precision.
Q_RTOL = 3e-2
# rho at Q = 20 reads 0.9950 (control 0.9982); 1.0141 with the late xi.
RTOL_RHO_Q = 2e-2
RTOL = 1e-2


def _ricker(nt, dt, f0, t0):
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _write_bundle(path: Path, observed=None) -> None:
    write_observation(path, dt=DT, nt=NT, dim=3, shot_id=SHOT_ID,
                      sources=[{"type": "pressure", "position": SRC_POS,
                                "stf": 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS,
                      data={n: {"PS": np.zeros(NT) if observed is None else observed[n]}
                            for n in STATIONS})


def _axes():
    ax = np.arange(GRID_N) * GRID_D
    gz, gy, gx = np.meshgrid(ax, ax, ax, indexing="ij")
    return gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)


def _holes(d, radius=PROBE_HOLE):
    """Zero over the source and station elements, back to 1 by 2*radius."""
    gx, gy, gz = _axes()
    for cx, cy, cz in [SRC_POS] + list(STATIONS.values()):
        r = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2)
        t = np.clip((r - radius) / radius, 0.0, 1.0)
        d = d * (t * t * (3.0 - 2.0 * t))
    return d


def _bump(scale=1.0):
    gx, gy, gz = _axes()
    r2 = sum((g - c) ** 2 for g, c in zip((gx, gy, gz), BUMP_CENTRE))
    return _holes(scale * BUMP_AMP * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2)))


def _write_grid_model(path: Path, q=None, delta=None, param="vp",
                      vp0=VP0) -> None:
    gx, gy, gz = _axes()
    n = gx.size
    vp, rho = np.full(n, vp0), np.full(n, RHO0)
    qinv = np.full(n, 1.0 / q) if q is not None else None
    if delta is not None:
        if param == "vp":
            vp = vp + delta
        elif param == "rho":
            rho = rho + delta
        elif param == "qinv_kappa":
            qinv = qinv + delta
        else:
            raise ValueError(param)
    cols, header = [gx, gy, gz, vp, rho], "columns x y z vp rho"
    if q is not None:
        cols.append(1.0 / qinv)
        header += " qkappa"
    with path.open("w") as fh:
        fh.write(header + "\n")
        np.savetxt(fh, np.column_stack(cols), fmt="%.12g")


def _config(path, bundle, model, outdir, kdir, mode, device, q) -> Path:
    cfg = {
        "name": "visco acoustic kernel fd 3d",
        "simulation": {"scaling": scaling_mode(), "dimension": 3, "order": ORDER,
                       "dt": DT, "mode": mode,
                       "directory": str(outdir), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0, 0.0],
                 "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
                 "max_freq": 15.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "grid",
                     "file": str(model),
                     "attenuation": ({"enabled": True, "f0": SRC_F0,
                                      "n_units": N_UNITS}
                                     if q is not None else {"enabled": False})},
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "inversion": {"misfit_type": "l2_waveform", "kernel_directory": str(kdir),
                      "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
                      "adjoint_taper": {"enabled": True, "fraction": 0.05}},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe, args):
    mpi = _launch.mpi_cmd
    if shutil.which(mpi) is None:
        pytest.skip(f"{mpi!r} not on PATH")
    r = subprocess.run([mpi, "-np", str(NPROCS), str(exe)] + [str(a) for a in args],
                       capture_output=True, text=True, timeout=sim_timeout(1800))
    if r.returncode != 0:
        pytest.fail(f"{Path(exe).name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def _misfit(kdir: Path) -> float:
    return float((kdir / f"misfit_shot{SHOT_ID:04d}.txt").read_text().split()[0])


def _dot(executable, cfg, a, b, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", cfg, "--a", a, "--b", b, "--output", out])
    for line in out.read_text().splitlines():
        if line.startswith("DOT_WEIGHTED="):
            return float(line.split("=", 1)[1])
    raise AssertionError(out.read_text())


def _observed(root, executable, device_type, q):
    true = root / "true"
    true.mkdir()
    _write_bundle(true / "zero.h5")
    _write_grid_model(true / "m.txt", q=q, vp0=VP0 * TRUE_VP_FACTOR)
    _launch(executable, ["--config", _config(true / "c.yaml", true / "zero.h5",
                                             true / "m.txt", true, true,
                                             "misfit_only", device_type, q)])
    from semsws_driver.io.observation import read_records
    rec = read_records(true / f"synthetic{SHOT_ID:04d}.h5", SHOT_ID)
    return {n: np.asarray(rec.record(n, "PS"), dtype=np.float64).reshape(-1) for n in STATIONS}


@pytest.fixture(scope="module",
                params=[(None, "zero"), (None, "phase"), (20.0, "zero"), (20.0, "phase")],
                ids=["no-attenuation-zero", "no-attenuation-phase", "Q20-zero", "Q20-phase"])
def base(request, tmp_path_factory, executable, mpi_cmd, device_type):
    _launch.mpi_cmd = mpi_cmd
    q, data = request.param
    root = tmp_path_factory.mktemp("visco_acoustic_fd_3d")
    # Two kinds of observed data, because each probe is well conditioned on
    # one only. Zero: J is the recorded energy, which a velocity change barely
    # moves -- the vp probe at Q = 20 read FD 70x below the control's, a
    # near-cancelling sum. "phase", the synthetics of a 2% faster medium: the
    # residual carries a travel-time error, which vp moves at first order and
    # rho, an impedance, hardly at all (there FD fell to 1e-12).
    bundle = root / "bundle.h5"
    if data == "zero":
        _write_bundle(bundle)
    else:
        _write_bundle(bundle, _observed(root, executable, device_type, q))
    model = root / "m0.txt"
    _write_grid_model(model, q=q)
    kdir, odir = root / "k", root / "o"
    kdir.mkdir()
    odir.mkdir()
    cfg = _config(root / "c0.yaml", bundle, model, odir, kdir, "inversion",
                  device_type, q)
    _launch(executable, ["--config", cfg])
    e0 = root / "e0"
    e0.mkdir()
    _launch(_tool(executable, "semsws_export_model"), ["--config", cfg, "--output-dir", e0])
    yield {"root": root, "bundle": bundle, "cfg": cfg, "kdir": kdir, "e0": e0,
           "q": q, "data": data, "device": device_type}
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(root, ignore_errors=True)


def _probe(base, executable, param, delta) -> float:
    root, q = base["root"], base["q"]
    work = root / param
    work.mkdir()
    misfits, plus_cfg = {}, None
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        m = work / f"m_{tag}.txt"
        _write_grid_model(m, q=q, delta=sign * delta, param=param)
        kd, od = work / f"k_{tag}", work / f"o_{tag}"
        kd.mkdir()
        od.mkdir()
        c = _config(work / f"c_{tag}.yaml", base["bundle"], m, od, kd,
                    "misfit_only", base["device"], q)
        _launch(executable, ["--config", c])
        misfits[tag] = _misfit(kd)
        plus_cfg = plus_cfg or c
    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    # The perturbation the solver saw: plus export minus base export.
    ep = work / "ep"
    ep.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", plus_cfg, "--output-dir", ep])
    neg = work / "neg.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", base["e0"] / f"{param}.bp", "--output", neg, "--scale", "-1"])
    dm = work / "dm.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", base["cfg"], "--inputs", f"{ep / f'{param}.bp'},{neg}",
             "--output", dm])
    kernel = base["kdir"] / f"kernel_{param}_src{SHOT_ID:03d}.bp"
    assert kernel.exists(), sorted(p.name for p in base["kdir"].iterdir())
    dot = _dot(executable, base["cfg"], kernel, dm, work / "dot.txt")
    ratio = fd / dot
    print(f"\n3D visco-acoustic {param} Q={q}: FD={fd:+.6e} "
          f"weighted={dot:+.6e} ratio={ratio:.6f}")
    return ratio


@pytest.mark.parametrize("param", ["vp", "rho", "qinv_kappa"])
def test_kernel_matches_finite_difference(base, executable, param,
                                          fd_bump_scale, fd_rtol_floor):
    if base["q"] is None and param == "qinv_kappa":
        pytest.skip("no Q without attenuation")
    if param in WELL_POSED and base["data"] != WELL_POSED[param]:
        pytest.skip(f"{param} is probed on its {WELL_POSED[param]} data; see base")
    if param == "qinv_kappa":
        delta = _holes(np.full(GRID_N ** 3, QINV_REL_STEP / base["q"]), FLAT_HOLE)
    else:
        delta = _bump(fd_bump_scale)
    ratio = _probe(base, executable, param, delta)
    tol = (Q_RTOL if param == "qinv_kappa"
           else RTOL_RHO_Q if param == "rho" and base["q"] is not None else RTOL)
    assert abs(ratio - 1.0) < tol + fd_rtol_floor
