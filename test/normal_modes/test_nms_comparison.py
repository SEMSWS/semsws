# SPDX-License-Identifier: GPL-3.0-or-later
"""semsws against normal-mode summation (modeslib minosy + nms), whole Earth.

The slow test needs two things this repository does not carry and skips
without them:

  MODESLIB_DIR    a modeslib build (bin/generate_prem, bin/minosy, bin/nms);
                  AGPLv3, so it is built outside the tree
  SEMSWS_NMS_RUN  a finished run of examples/global/1_prem_spherical.yaml (the
                  directory it was started from, or its simulation.directory)

SEMSWS_NMS_CONFIG names another run YAML than that example. The solver run is
two hours of wave (~2.6 h on four cores) and is not started here.

The fast tests check the pieces on their own: compare.py on a synthetic mode
sum whose two sides are known to be equal, scaled, shifted and flipped; and
make_nms_inputs.py on the example.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import sim_timeout  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
EXAMPLE = REPO / "examples" / "global" / "1_prem_spherical.yaml"


def _run(argv, timeout, **kw):
    return subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                          timeout=timeout, **kw)


# ---------------------------------------------------------------------------
# The real comparison
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_semsws_matches_mode_summation(tmp_path):
    modeslib = os.environ.get("MODESLIB_DIR")
    run = os.environ.get("SEMSWS_NMS_RUN")
    if not modeslib or not run:
        pytest.skip("set MODESLIB_DIR (modeslib build) and SEMSWS_NMS_RUN "
                    "(finished run of examples/global/1_prem_spherical.yaml)")
    config = Path(os.environ.get("SEMSWS_NMS_CONFIG", EXAMPLE))

    ref = tmp_path / "nms"
    env = dict(os.environ, MODESLIB_DIR=modeslib, PYTHON=sys.executable)
    r = _run(["bash", HERE / "run_reference.sh", ref, config],
             timeout=sim_timeout(1800), env=env)
    assert r.returncode == 0, f"run_reference.sh failed:\n{r.stdout}\n{r.stderr}"

    out = tmp_path / "compare.json"
    r = _run([sys.executable, HERE / "compare.py", "--sem", run, "--nms", ref,
              "--min-corr", "0.995", "--max-amp-dev", "0.02", "--json", out],
             timeout=sim_timeout(600))
    print(r.stdout)
    assert out.exists(), f"compare.py wrote nothing:\n{r.stdout}\n{r.stderr}"
    res = json.loads(out.read_text())
    assert res["mean_corr"] >= 0.995, r.stdout
    assert abs(res["mean_amp_ratio"] - 1.0) <= 0.02, r.stdout
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------------------------------------------------------------------
# compare.py on a synthetic mode sum
# ---------------------------------------------------------------------------

def _heavis(nstep, dt, band, t0):
    """nms's 'heavis' wavelet (time_function.f90), as source.gnu holds it."""
    f1, f2, f3, f4 = band
    n2 = int(2 ** (int(math.log(nstep) / math.log(2)) + 1))
    j = np.arange(n2)
    freq = np.where(j < n2 // 2, j / (dt * n2),
                    np.where(j == n2 // 2, 1 / (2 * dt), -(n2 - j) / (dt * n2)))
    f = np.abs(freq)
    w = np.zeros_like(f)
    w[(f >= f2) & (f <= f3)] = 1.0
    m = (f > f3) & (f <= f4)
    w[m] = 0.5 * (1 + np.cos(np.pi * (f[m] - f3) / (f4 - f3)))
    m = (f >= f1) & (f < f2)
    w[m] = 0.5 * (1 + np.cos(np.pi * (f[m] - f2) / (f2 - f1)))
    sp = w * np.exp(-2j * np.pi * freq * t0)
    sp[0] = 0.0
    g = np.real(np.fft.ifft(sp))[:nstep] / dt
    t = np.arange(nstep) * dt
    ramp = np.where(t < t0 / 5, 0.5 * (1 + np.cos(np.pi * (t - t0 / 5) / (t0 / 5))), 1.0)
    return g * ramp


def _causal_conv(x, h, dt):
    n = len(x)
    m = 1 << int(math.ceil(math.log2(2 * n)))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(h[:n], m), m)[:n] * dt


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Both sides of the comparison for one known u_d, written as the tools would.

    u_d is a sum of undamped modes switched on at t = 0, as nms sums them.
    The 'reference' is u_d * g on nms's grid; the 'solver' is u_d * s on a grid
    eight times finer, as semsws writes it. They are equal after compare.py's
    cross-convolution up to the two grids' quadrature.
    """
    root = tmp_path_factory.mktemp("nms_synth")
    dt_sem, steps, k = 0.12, 30001, 8
    dt = dt_sem * k
    nbt = (steps - 1) // k + 1
    t0, band = 1000.0, (1e-4, 5e-4, 4e-3, 5e-3)
    wav = {"type": "ricker", "frequency": 0.002, "delay": 600.0, "amplitude": 1.0}
    stations = [{"sem": "S001", "nms": "S001"}, {"sem": "S002", "nms": "S002"}]
    meta = {"config": None, "sem_dt": dt_sem, "sem_steps": steps, "sem_t0": 0.0,
            "decimation": k, "nms_dt": dt, "nms_nbt": nbt, "nms_t0": t0,
            "band_hz": list(band), "channel": 2, "receiver_type": "DISP",
            "wavelet": wav, "stations": stations}

    rng = np.random.default_rng(7)
    freqs = np.array([0.31, 0.83, 1.27, 1.66, 2.05, 2.48, 2.93, 3.41, 3.88, 4.6, 6.2]) * 1e-3

    def u_d(t, amps):
        w = 2 * np.pi * freqs
        return (np.sin(np.outer(t, w)) / w) @ amps

    tf = np.arange(steps) * dt_sem
    tc = np.arange(nbt) * dt
    a = (math.pi * wav["frequency"] * (tf - wav["delay"])) ** 2
    s_f = (1 - 2 * a) * np.exp(-a)
    s_f[np.abs(s_f) < 1e-6] = 0.0
    g = _heavis(nbt, dt, band, t0)

    ref = root / "nms"
    sem = root / "sem"
    ref.mkdir()
    sem.mkdir()
    np.savetxt(ref / "source.gnu", np.c_[(np.arange(nbt) + 1) * dt, g])
    for st in stations:
        for comp, pref in (("z", "UZ"), ("n", "UN"), ("e", "UE")):
            amps = rng.normal(size=len(freqs)) * 1e-6
            np.savetxt(ref / f"{pref}_{st['nms']}",
                       np.c_[tc, _causal_conv(u_d(tc, amps), g, dt)], fmt="%.1f %.7e")
            np.savetxt(sem / f"{st['sem']}_{comp}_0001.d",
                       np.c_[tf, _causal_conv(u_d(tf, amps), s_f, dt_sem)], fmt="%.17g")
    (ref / "nms_inputs.json").write_text(json.dumps(meta))
    return root


def _compare(root, sem="sem", *extra):
    out = root / f"compare_{sem}.json"
    r = _run([sys.executable, HERE / "compare.py", "--sem", root / sem,
              "--nms", root / "nms", "--json", out, *extra], timeout=sim_timeout(300))
    return r, (json.loads(out.read_text()) if out.exists() else None)


def test_compare_recovers_identical_sides(synthetic):
    r, res = _compare(synthetic)
    assert r.returncode == 0, r.stdout + r.stderr
    assert res["n_traces"] == 6
    assert res["min_corr"] > 0.99999, r.stdout
    assert abs(res["mean_amp_ratio"] - 1.0) < 1e-4, r.stdout
    assert res["max_abs_lag_s"] < 0.05, r.stdout
    assert res["convergence_checked"] is False


def _derived(root, name, fn):
    d = root / name
    d.mkdir(exist_ok=True)
    for p in (root / "sem").iterdir():
        t, v = np.loadtxt(p, unpack=True)
        np.savetxt(d / p.name, np.c_[t, fn(t, v)], fmt="%.17g")
    return name


def test_compare_measures_scale_and_shift(synthetic):
    name = _derived(synthetic, "sem_scaled", lambda t, v: 1.03 * v)
    r, res = _compare(synthetic, name)
    assert abs(res["mean_amp_ratio"] - 1.03) < 1e-4, r.stdout
    assert res["min_corr"] > 0.99999

    # 9.6 s late: ten samples of the reference grid
    name = _derived(synthetic, "sem_late", lambda t, v: np.interp(t - 9.6, t, v, left=0.0))
    r, res = _compare(synthetic, name, "--min-corr", "0")
    assert abs(res["mean_lag_s"] - 9.6) < 0.2, r.stdout


def test_compare_fails_on_flipped_sign(synthetic):
    name = _derived(synthetic, "sem_flipped", lambda t, v: -v)
    r, res = _compare(synthetic, name)
    assert res["mean_corr"] < -0.999
    assert r.returncode == 1


# ---------------------------------------------------------------------------
# make_nms_inputs.py on the example
# ---------------------------------------------------------------------------

def test_inputs_for_the_example(tmp_path):
    r = _run([sys.executable, HERE / "make_nms_inputs.py", EXAMPLE, "-o", tmp_path],
             timeout=sim_timeout(120))
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tmp_path / "nms_inputs.json").read_text())

    nms = [ln.strip() for ln in (tmp_path / "nms.dat").read_text().splitlines()]
    data = [ln for ln in nms if not ln.startswith("#")]
    dt, nbt = float(data[0]), int(data[1])
    assert abs(dt / 0.06 - round(dt / 0.06)) < 1e-9          # a solver sample
    assert (nbt - 1) * dt <= 120000 * 0.06
    assert float(data[3]) == 1.0                              # amplitude
    assert data[8] == "-1 -1"                                 # every overtone
    assert data[9:11] == ["F", "F"]                           # geocentric, rotation
    assert data[11:13] == ["fctS", "fctT"]
    assert data[14] == "2"                                    # displacement, Dirac moment

    src = (tmp_path / "sources.dat").read_text().splitlines()[-1].split()
    mrr, mtt, mpp, mrt, mrp, mtp = map(float, src[2:8])
    assert (mrr, mtt, mpp, mrt, mrp, mtp) == (1e20, 0.0, 0.0, 0.0, 1e20, 1e20)
    assert [float(x) for x in src[8:11]] == [300.0, 0.0, 0.0]

    rec = (tmp_path / "receivers.dat").read_text().splitlines()
    assert int(rec[1]) == len(meta["stations"]) == len(rec) - 3
    assert rec[3].split()[0] == "D010"
