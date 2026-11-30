# SPDX-License-Identifier: GPL-3.0-or-later
"""Is the `dft:` output the transform of the strain the solver computed?

`dft:` accumulates, during an ordinary forward run, the DFT of the strain at
every GLL point (fwi/StrainDFT2D.hpp) -- the raw material for a Jacobian built
by reciprocity. Two properties are checked here; whether the transforms make
the right kernel is a separate question, answered against the adjoint gradient
by the driver.

1. Linearity in the source. The discrete system is linear and time-invariant,
   so the transforms of the responses to two wavelets a and b stand in the
   ratio A(f)/B(f) of the wavelets' own DFTs, taken with the same phase
   convention. This is what lets one run per point stand for every source
   wavelet, and it pins the time origin: an off-by-one between the step index
   and t_n is a phase exp(-i w dt) on one side only if the two wavelets are
   not shifted copies, which these are not. Run with and without attenuation,
   since the effective strains carry the memory variables.

   The only error is the record cut-off: each response is cut at NT while
   the field has not quite left the box. It falls with NT -- measured worst
   case over all quantities and frequencies, elastic / Q = 20:

       NT = 3000   1.3e-2 / 5.7e-3
       NT = 6000   3.8e-3 / 9.2e-4

   Both wavelets are zero-mean Rickers on purpose. A one-sample impulse in
   place of the second gave 2.0e-2 / 3.6e-3 at NT = 6000 and still 1.5e-2 in
   the elastic case at 12000: the response to a force impulse in 2D keeps a
   slowly decaying low-frequency tail, which only attenuation removes.

   The sponge has to be one that absorbs. With alpha = 0.01 the displacement
   was as large at 5.5 s as at 0.5 s, and the cut-off error sat at 20-30%
   whatever NT was -- energy trapped in the box, not a transform defect.

2. Rank invariance. Output is rank-concatenated, so the order of points
   depends on the partition, but the values at a point must not. Points are
   matched by coordinate, using element-interior GLL points only -- a node on
   an element edge appears once per element, with a different strain in each
   because the derivative is element-local.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import make_observation, sim_timeout  # noqa: E402

NT = 6000
DT = 1.0e-3
SHOT_ID = 0
VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0
SRC_F0, SRC_T0 = 5.0, 0.25
SRC_POS = (900.0, 1100.0)
MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (16, 16)
ORDER = 3
FREQS = [2.0, 3.5, 5.0, 6.5, 8.0]
N_UNITS = 3
SRC2_F0, SRC2_T0 = 3.5, 0.4
ABSORBING_SIDES = ("left", "right", "bottom", "top")
ABSORBING_THICKNESS = 400.0
ABSORBING_ALPHA = 9.0

# Measured 3.8e-3 (elastic) and 9.2e-4 (Q = 20), set by the cut-off above.
RTOL_LINEAR = 6e-3
# Same arithmetic in a different order; only summation order differs.
RTOL_RANKS = 1e-9


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _dft(s: np.ndarray, dt: float, freqs: list[float]) -> np.ndarray:
    t = np.arange(s.size) * dt
    return np.array([np.sum(s * np.exp(-2j * np.pi * f * t)) * dt
                     for f in freqs])


_EXE: list = []


@pytest.fixture(autouse=True)
def _remember_executable(executable):
    _EXE[:] = [executable]


def _write_bundle(path: Path, stf: np.ndarray, extra: tuple | None = None) -> None:
    """An observation file: the force, and R0001 (and `extra`, R0002) with a
    zero displacement record."""
    from semsws_driver.io.observation import Observation, Source, Station
    obs = Observation(dt=DT, n_samples=NT, space_dim=2)
    stations = {"R0001": (1300.0, 1100.0), **({"R0002": tuple(extra)} if extra else {})}
    for name, pos in stations.items():
        obs.add_station(Station(name, pos))
    shot = obs.add_shot(SHOT_ID, [Source.force(tuple(SRC_POS), f=(0.0, -1.0),
                                               stf=np.asarray(stf, float))])
    for name in stations:
        shot.add_data(name, "DISP", np.zeros((2, NT)))
    mesh = _config(path.with_name(path.stem + ".mesh.yaml"), path, path.parent, False, "cpu",
                   {"frequencies": FREQS, "file": "unused.h5"})
    make_observation(_EXE[0], mesh, obs, path)


def _config(path: Path, bundle: Path, outdir: Path, attenuation: bool,
            device: str, dft: dict) -> Path:
    if attenuation:
        att = {"enabled": True, "f0": SRC_F0, "n_units": N_UNITS,
               "qkappa": 20.0, "qmu": 20.0}
    else:
        att = {"enabled": False}
    cfg = {
        "name": "strain dft",
        "simulation": {
            "dimension": 2, "order": ORDER, "dt": DT,
            "directory": str(outdir), "log_interval": 100000,
        },
        "mesh": {
            "type": "internal", "origin": [0.0, 0.0],
            "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
            "max_freq": 10.0, "ppw": 3.0,
        },
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP0, "vs": VS0,
                     "rho": RHO0, "attenuation": att},
        "boundary": {"absorbing": {"sides": list(ABSORBING_SIDES),
                                   "thickness": ABSORBING_THICKNESS,
                                   "alpha": ABSORBING_ALPHA},
                     "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "dft": dft,
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _run(exe: Path, cfg: Path, mpi_cmd: str, np_: int,
         expect_ok: bool = True) -> subprocess.CompletedProcess:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_), str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=sim_timeout(900))
    if expect_ok and res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def _forward(tmp: Path, name: str, exe: Path, mpi_cmd: str, device: str,
             stf: np.ndarray, attenuation: bool, np_: int = 1) -> Path:
    d = tmp / name
    d.mkdir()
    bundle = d / "bundle.h5"
    _write_bundle(bundle, stf)
    out = d / "out"
    out.mkdir()
    cfg = _config(d / "c.yaml", bundle, out, attenuation, device,
                  {"frequencies": FREQS, "file": "strain_dft.h5"})
    _run(exe, cfg, mpi_cmd, np_)
    path = out / "strain_dft.h5"
    assert path.exists(), f"no dft output; out has {[p.name for p in out.iterdir()]}"
    return path


def _load(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {"z": f["re"][...] + 1j * f["im"][...],
                "freq": f["frequency"][...],
                "x": f["x"][...], "y": f["y"][...],
                "weight": f["weight"][...],
                "ngll": int(f.attrs["ngll"]),
                "n_acc": int(f.attrs["n_accumulated"]),
                "names": [s.decode() if isinstance(s, bytes) else s
                          for s in f.attrs["quantities"]]}


@pytest.mark.parametrize("attenuation", [False, True],
                         ids=["elastic", "Q20"])
def test_transform_is_linear_in_the_source(tmp_path, executable, mpi_cmd,
                                           device_type, attenuation):
    wa = _ricker(NT, DT, SRC_F0, SRC_T0)
    wb = _ricker(NT, DT, SRC2_F0, SRC2_T0)
    a = _load(_forward(tmp_path, "a", executable, mpi_cmd, device_type,
                       wa, attenuation))
    b = _load(_forward(tmp_path, "b", executable, mpi_cmd, device_type,
                       wb, attenuation))

    assert a["n_acc"] == NT
    np.testing.assert_allclose(a["freq"], FREQS)
    ratio = _dft(wa, DT, FREQS) / _dft(wb, DT, FREQS)
    pred = b["z"] * ratio[None, :, None]

    # Per quantity and frequency, the error against that slice's peak.
    worst = 0.0
    for iq in range(a["z"].shape[0]):
        for f in range(len(FREQS)):
            peak = np.abs(a["z"][iq, f]).max()
            assert peak > 0.0, f"{a['names'][iq]} at {FREQS[f]} Hz is zero"
            err = np.abs(a["z"][iq, f] - pred[iq, f]).max() / peak
            worst = max(worst, err)
            print(f"{a['names'][iq]:>9s} {FREQS[f]:4.1f} Hz  rel err {err:.2e}")
    assert worst < RTOL_LINEAR, f"worst relative error {worst:.3e}"

    # Without attenuation the effective strains are the plain ones -- to
    # rounding, not bitwise: the effective sum subtracts a zero memory term,
    # and with a fused multiply-add the product is rounded once instead of
    # twice.
    if not attenuation:
        z = a["z"]
        for eff, plain, k in ((0, 3, 1.0), (1, 4, 2.0), (2, 5, 2.0)):
            tol = 1e-13 * np.abs(z[plain]).max()
            np.testing.assert_allclose(z[eff], k * z[plain], rtol=0, atol=tol)


def _interior(d: dict) -> np.ndarray:
    n = d["ngll"]
    loc = np.arange(d["x"].size)
    ix, iy = loc % n, (loc // n) % n
    return (ix > 0) & (ix < n - 1) & (iy > 0) & (iy < n - 1)


def test_output_does_not_depend_on_the_partition(tmp_path, executable,
                                                 mpi_cmd, device_type,
                                                 precision_rtol):
    ricker = _ricker(NT, DT, SRC_F0, SRC_T0)
    one = _load(_forward(tmp_path, "np1", executable, mpi_cmd, device_type,
                         ricker, True, np_=1))
    two = _load(_forward(tmp_path, "np2", executable, mpi_cmd, device_type,
                         ricker, True, np_=2))
    assert one["x"].size == two["x"].size

    def keyed(d):
        m = _interior(d)
        key = np.round(d["x"][m], 6) + 1j * np.round(d["y"][m], 6)
        order = np.argsort(key, kind="stable")
        return key[order], d["z"][:, :, m][:, :, order], d["weight"][m][order]

    k1, z1, w1 = keyed(one)
    k2, z2, w2 = keyed(two)
    assert np.unique(k1).size == k1.size, "interior points are not unique"
    np.testing.assert_array_equal(k1, k2)
    np.testing.assert_allclose(w1, w2, rtol=1e-12)
    scale = np.abs(z1).max(axis=2, keepdims=True)
    err = (np.abs(z1 - z2) / scale).max()
    # Reordered float sums in single (3e-7 measured); exact to 1e-9 in double.
    assert err < precision_rtol(RTOL_RANKS), f"np=1 and np=2 differ by {err:.3e} of the peak"


@pytest.mark.parametrize("dft,needle", [
    ({"frequencies": [5.0], "window": 1}, "window"),
    ({"interval": 2}, "dft.frequencies"),
    ({"frequencies": {"min": 5.0, "max": 1.0, "step": 1.0}}, "min <= max"),
    ({"frequencies": [5.0], "interval": 0}, "interval"),
], ids=["unknown-key", "no-frequencies", "empty-range", "zero-interval"])
def test_bad_dft_block_is_refused(tmp_path, executable, mpi_cmd, device_type,
                                  dft, needle):
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle, _ricker(NT, DT, SRC_F0, SRC_T0))
    out = tmp_path / "out"
    out.mkdir()
    cfg = _config(tmp_path / "c.yaml", bundle, out, False, device_type, dft)
    res = _run(executable, cfg, mpi_cmd, 1, expect_ok=False)
    assert res.returncode != 0, "a malformed dft block was accepted"
    assert needle in res.stdout + res.stderr


# An element-interior GLL node (order 3: reference +-1/sqrt(5)) of the element
# [1250, 1375] x [1125, 1250]. Not a corner: a receiver on an element boundary
# is nudged inward, and then reads u a fraction of a metre away (2.7e-5).
_G = 62.5 / np.sqrt(5.0)
NODE_RECEIVER = (1312.5 + _G, 1187.5 + _G)


def test_displacement_transform_is_the_receivers_trace_transformed(
        tmp_path, executable, mpi_cmd, device_type, solver_precision, same_answer_rtol):
    """`dft.displacement: true` adds the transform of u at every GLL point
    (the density kernel's factor). At a node a receiver reads u exactly, so
    the transform there is the DFT of that receiver's trace, with the
    strains' t_n = n dt and weight dt. The strain output is unchanged."""
    ricker = _ricker(NT, DT, SRC_F0, SRC_T0)
    plain = _load(_forward(tmp_path, "plain", executable, mpi_cmd, device_type,
                           ricker, False))
    d = tmp_path / "disp"
    d.mkdir()
    bundle = d / "bundle.h5"
    _write_bundle(bundle, ricker, extra=NODE_RECEIVER)
    out = d / "out"
    out.mkdir()
    cfg = _config(d / "c.yaml", bundle, out, False, device_type,
                  {"frequencies": FREQS, "file": "strain_dft.h5", "displacement": True})
    c = yaml.safe_load(cfg.read_text())
    c["receivers"] = {"type": ["DISP"], "output": {"formats": ["hdf5"],
                                                   "filename": "seismograms"}}
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    _run(executable, cfg, mpi_cmd, 1)
    with h5py.File(out / "strain_dft.h5", "r") as f:
        z = f["re"][...] + 1j * f["im"][...]
        u = f["disp_re"][...] + 1j * f["disp_im"][...]
        x, y = f["x"][...], f["y"][...]
    # The strains are those of the run without it: bit for bit on the CPU. A
    # GPU's atomic additions land in an order of their own each run, so there
    # the two runs agree to the rounding of a reordered sum, relative to the
    # transform's peak.
    if device_type == "cpu":
        np.testing.assert_array_equal(z, plain["z"])
    else:
        peak = float(np.abs(plain["z"]).max())
        assert float(np.abs(z - plain["z"]).max()) <= same_answer_rtol * peak
    assert u.shape == (2, len(FREQS), x.size)

    seis = next(p for p in out.glob("seismograms*.h5"))
    from semsws_driver.io.observation import read_records
    trace = np.asarray(read_records(seis, SHOT_ID).record("R0002", "DISP"), dtype=np.float64)
    at = np.flatnonzero((np.abs(x - NODE_RECEIVER[0]) < 1e-3)
                        & (np.abs(y - NODE_RECEIVER[1]) < 1e-3))
    assert at.size == 1                          # interior: one element holds it
    # The step callback the transform is accumulated from reports the state
    # after each step, t_n = n dt for n = 1..NT; the receiver records before
    # each step, n = 0..NT-1. The two sums differ by u(t_0) = 0 and the term
    # at t_NT, which the trace does not hold and is taken as its last sample
    # (the field has nearly left the box by then). Without that term the
    # vertical component read 1.9e-4 off; with it, 1.9e-7.
    t_end = NT * DT
    for c in range(2):
        want = _dft(trace[c], DT, FREQS) + np.array(
            [trace[c, -1] * np.exp(-2j * np.pi * f * t_end) * DT for f in FREQS])
        for p in at:
            err = np.abs(u[c, :, p] - want).max() / np.abs(want).max()
            print(f"component {c} point {p}: rel err {err:.2e}")
            # Measured 1.4e-6 and 1.9e-7: the float32 trace and the
            # approximate last term. A single build's own sums add to that
            # (8.9e-5 measured).
            assert err < (1e-5 if solver_precision == "double" else 3e-4)


def test_q_memory_transform_is_the_weighted_memory(tmp_path, executable, mpi_cmd,
                                                   device_type, precision_rtol):
    """`dft.q_memory: true` adds the transform of sum_l r_l m_l, the memory a
    1/Q perturbation moves, at the memory's own time offset. With one unit,
    r is one number per Q and the memory sums are what separates each
    effective strain from its plain one (ekk_eff = ekk - m1, 2d11_eff =
    2 d11 - m2, 2d12_eff = 2 d12 - m3), so in a uniform Q the weighted
    transforms are those differences times one constant, the same for kappa
    and mu when Q_kappa = Q_mu. The strain output is unchanged, and a run
    without attenuation is refused."""
    ricker = _ricker(NT, DT, SRC_F0, SRC_T0)

    def run(name, dft, attenuation=True, expect_ok=True):
        d = tmp_path / name
        d.mkdir()
        bundle = d / "bundle.h5"
        _write_bundle(bundle, ricker)
        out = d / "out"
        out.mkdir()
        cfg = _config(d / "c.yaml", bundle, out, attenuation, device_type, dft)
        c = yaml.safe_load(cfg.read_text())
        if attenuation:
            c["material"]["attenuation"]["n_units"] = 1
        cfg.write_text(yaml.safe_dump(c, sort_keys=False))
        return _run(executable, cfg, mpi_cmd, 1, expect_ok=expect_ok), out

    base = {"frequencies": FREQS, "file": "strain_dft.h5"}
    _, out0 = run("plain", base)
    _, out1 = run("qmem", dict(base, q_memory=True))
    with h5py.File(out0 / "strain_dft.h5", "r") as f:
        z0 = f["re"][...] + 1j * f["im"][...]
    with h5py.File(out1 / "strain_dft.h5", "r") as f:
        z = f["re"][...] + 1j * f["im"][...]
        r = f["qmem_re"][...] + 1j * f["qmem_im"][...]
        dck = f["material/dc_kappa_dq"][...]
        dcm = f["material/dc_mu_dq"][...]
    if device_type == "cpu":
        np.testing.assert_array_equal(z, z0)
    assert r.shape == (3, len(FREQS), z.shape[2])
    # uniform Q: one dc/dq everywhere, nonzero (c grows as Q falls)
    assert np.all(dck == dck[0]) and np.all(dcm == dcm[0]) and dck[0] != 0.0

    memory = np.stack([z[3] - z[0], 2.0 * z[4] - z[1], 2.0 * z[5] - z[2]])
    num = np.sum(np.conj(memory) * r)
    ratio = num / np.sum(np.abs(memory) ** 2)
    assert abs(ratio.imag) < 1e-6 * abs(ratio.real) and ratio.real != 0.0
    err = float(np.abs(r - ratio.real * memory).max() / np.abs(r).max())
    print(f"r = {ratio.real:.6e}, largest departure {err:.2e} of the peak")
    # The plain-minus-effective difference cancels the strain to leave the
    # memory, so it carries the strain's rounding: exact to ~1e-12 in double.
    assert err < precision_rtol(1e-9)

    res, _ = run("lossless", dict(base, q_memory=True), attenuation=False,
                 expect_ok=False)
    assert res.returncode != 0, "q_memory without attenuation was accepted"
    assert "q_memory" in res.stdout + res.stderr
