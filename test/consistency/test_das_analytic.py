# SPDX-License-Identifier: GPL-3.0-or-later
"""DAS channels against the analytic field of a moment tensor in a whole space.

The displacement is Aki & Richards' (eq. 4.29, the generator of
waveform/3D/elastic_analytic). A channel's analytic value needs nothing else:
along a straight gauge the average of e^T eps e is exactly e . (u(b) - u(a)) /
l, so the analytic channel is that end difference of the analytic displacement,
and its rate the time derivative of it (centred differences of the samples,
as the generator forms s'). The run records both, on straight gauges at several
orientations and on a bent fibre, and each is held to the analytic one by the
relative L2 misfit the waveform cases use -- as is a station's displacement in
the same run, so the channels are seen to be as good as the field they sample.

The second test makes no run. Noe et al. (2026) write the channel as the mean
of e^T eps e at N_g points along the gauge; with the strain of the analytic
field (centred differences in space) that mean converges, at second order in
the point spacing, to the end difference recorded here.

The run is a reduced cousin of the waveform case: a 10 km cube of 500 m
elements, order 4, until just before the first reflection reaches the
stations. Heavier variants (the full waveform mesh, single precision, a GPU)
are listed with the DAS work for a cluster.
"""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "generate_analytical", HERE.parent / "waveform/3D/elastic_analytic/generate_analytical.py")
AR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AR)

VP, VS, RHO = 3500.0, 2000.0, 2300.0
F0, DELAY, AMP = 1.0, 1.2, 1.0
L, NEL, ORDER = 10000.0, 20, 4
DT, NT = 0.005, 560           # 2.8 s: the first reflection reaches the stations later
SRC = np.array([5000.0, 5000.0, 5000.0])
MOMENT = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0e16], [0.0, -1.0e16, 0.0]])
THRESHOLD = 0.05

#: Straight channels: centre offsets from the source, directions, gauge lengths.
#: Each is the middle one of a fibre of three channels a gauge length apart
#: along its direction (`_straight`), whose gauge is then whole and straight.
CHANNELS = [
    ((1200.0, 300.0, -500.0), (1.0, 0.0, 0.0), 100.0),
    ((-400.0, 1100.0, 600.0), (0.0, 1.0, 0.0), 150.0),
    ((300.0, -500.0, 1300.0), (0.0, 0.0, 1.0), 200.0),
    ((900.0, 900.0, -300.0), (1.0, 2.0, 2.0), 250.0),
    ((-800.0, -700.0, 900.0), (2.0, -1.0, 1.0), 120.0),
]
#: A bent fibre through the field.
PATH = [[6300.0, 4000.0, 4500.0], [6300.0, 5800.0, 4600.0], [5400.0, 6400.0, 5200.0]]


def wavelet(t):
    return AMP * AR.ricker(t - DELAY, F0)


def displacement(x: np.ndarray) -> np.ndarray:
    """(3, NT) analytic displacement at x."""
    return AR.displacement(x - SRC, MOMENT, VP, VS, RHO, wavelet, DT, NT)


def analytic_channel(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """sum_m w_m . u(x_m): the recorded channel's operator on the analytic u."""
    out = np.zeros(NT)
    for x, w in zip(points, weights):
        out += w @ displacement(x)
    return out


def rate(trace: np.ndarray) -> np.ndarray:
    return np.gradient(trace, DT)


def misfit(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def _straight(prefix: str, quantity: str) -> list[dict]:
    out = []
    for i, (c, e, l) in enumerate(CHANNELS):
        e = np.asarray(e) / np.linalg.norm(e)
        out.append({"name": f"{prefix}{i + 1}", "quantity": quantity, "gauge_length": l,
                    "channels": [(SRC + np.array(c) + k * l * e).tolist() for k in (-1, 0, 1)]})
    return out


def _names(recorded: dict, fibre: str) -> list[str]:
    """The channels a test holds: each straight fibre's middle one, every one of P."""
    if fibre == "P":
        return sorted(n for n in recorded if n.startswith("P_"))
    return [f"{fibre}{i + 1}_0002" for i in range(len(CHANNELS))]


def _config(out_dir: Path) -> dict:
    return {
        "name": "das analytic",
        "simulation": {"dimension": 3, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0, 0.0], "size": [L, L, L],
                 "elements": [NEL, NEL, NEL], "max_freq": 2.5, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": SRC.tolist(),
            "moment_tensor": {"Mxx": 0.0, "Myy": 0.0, "Mzz": 0.0, "Mxy": 0.0,
                              "Mxz": 0.0, "Myz": -1.0e16},
            "wavelet": {"type": "ricker", "frequency": F0, "delay": DELAY,
                        "amplitude": AMP}}]},
        "receivers": {
            "output": {"formats": ["hdf5"], "filename": "seis"},
            "type": ["DISP"],
            "list": [{"name": "R1", "location": (SRC + [1200.0, 300.0, -500.0]).tolist()}],
            "das": [
                *_straight("E", "strain"), *_straight("ER", "strain_rate"),
                {"name": "P", "quantity": "strain", "path": PATH,
                 "channel_spacing": 300.0, "gauge_length": 300.0},
            ],
        },
    }


@pytest.fixture(scope="module")
def recorded(executable, tmp_path_factory, mpi_cmd, np_procs):
    work = tmp_path_factory.mktemp("das_analytic")
    out_dir = work / "out"
    out_dir.mkdir()
    cfg = work / "config.yaml"
    cfg.write_text(yaml.safe_dump(_config(out_dir), sort_keys=False))
    res = subprocess.run([mpi_cmd, "-np", str(np_procs), str(executable), "--config", str(cfg)],
                         capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    (h5,) = sorted(out_dir.rglob("seis*.h5"))
    from semsws_driver.io.observation import read_records
    rec = read_records(h5)
    out = {}
    for (name, c, key), v in rec.data.items():
        i = next(i for i, (n, k) in enumerate(zip(rec.names, rec.channels)) if n == name and k == c)
        attrs = {"position": rec.positions[i]}
        if i in rec.gauges:
            attrs.update({k: np.asarray(x).ravel() if k.startswith("gauge_p") or k.startswith("gauge_w")
                          else np.asarray(x) for k, x in rec.gauges[i].items()})
        out[f"{name}_{c:04d}" if c else name] = {
            "trace": np.asarray(v, dtype=float), "channel": key, "attrs": attrs}
    return out


def test_the_station_matches(recorded):
    """The field itself, at the first channel's centre: the reference level."""
    got = recorded["R1"]["trace"]
    want = displacement(SRC + np.array([1200.0, 300.0, -500.0]))
    for c in range(3):
        if np.abs(want[c]).max() > 0.1 * np.abs(want).max():
            assert misfit(got[c], want[c]) < THRESHOLD, f"component {c}"


@pytest.mark.parametrize("fibre,quantity", [("E", "DAS_STRAIN"), ("ER", "DAS_RATE"),
                                            ("P", "DAS_STRAIN")])
def test_channels_match_the_analytic_field(recorded, fibre, quantity):
    """Each channel's error, relative to the largest channel of its fibre: a
    channel near a node of the radiation pattern is small, and its error is
    the field's there, not a larger one."""
    names = _names(recorded, fibre)
    assert names and all(n in recorded for n in names), f"fibre {fibre}: {sorted(recorded)}"
    wants = {}
    for name in names:
        rec = recorded[name]
        assert rec["channel"] == quantity
        pts = rec["attrs"]["gauge_points"].reshape(-1, 3)
        w = rec["attrs"]["gauge_weights"].reshape(-1, 3)
        want = analytic_channel(pts, w)
        wants[name] = rate(want) if quantity == "DAS_RATE" else want
    scale = max(np.linalg.norm(w) for w in wants.values())
    assert scale > 0.0
    for name in names:
        e = float(np.linalg.norm(recorded[name]["trace"] - wants[name]) / scale)
        assert e < THRESHOLD, f"{name}: L2 misfit {e:.4f} of the fibre's largest channel"
    if fibre == "P":
        # The bent fibre has a channel whose gauge turns the corner.
        assert any(recorded[n]["attrs"]["gauge_points"].size > 6 for n in names)


def test_straight_channels_are_the_end_difference(recorded):
    """Each straight gauge's operator is its two ends, +-e/l."""
    for (c, e, l), name in zip(CHANNELS, _names(recorded, "E")):
        a = recorded[name]["attrs"]
        e = np.asarray(e) / np.linalg.norm(e)
        pts, w = a["gauge_points"].reshape(-1, 3), a["gauge_weights"].reshape(-1, 3)
        assert len(pts) == 2
        assert np.allclose(w[0], -e / l) and np.allclose(w[1], e / l)
        assert np.allclose(pts[1] - pts[0], e * l)
        assert np.allclose(0.5 * (pts[0] + pts[1]), SRC + np.array(c))


def smooth_displacement(x: np.ndarray) -> np.ndarray:
    """The same field with its near-field integral done by quadrature rather
    than as a sum over the time samples: the sample sum jumps when r / vp
    crosses a sample, and a spatial difference of 1 m sees the jump."""
    offset = x - SRC
    r = np.linalg.norm(offset)
    g = offset / r
    vectors = np.array([g * (g @ MOMENT @ g), g * np.trace(MOMENT), MOMENT @ g])
    t = DT * np.arange(NT)
    tp, ts = r / VP, r / VS
    tau = np.linspace(tp, ts, 801)
    near = np.trapezoid(tau[None, :] * wavelet(t[:, None] - tau[None, :]), tau, axis=1)

    def rate_(y):
        return (wavelet(y + DT) - wavelet(y - DT)) / (2.0 * DT)

    terms = np.array([near / r**4, wavelet(t - tp) / (VP * r) ** 2,
                      -wavelet(t - ts) / (VS * r) ** 2, rate_(t - tp) / (VP**3 * r),
                      -rate_(t - ts) / (VS**3 * r)])
    return (AR.PATTERNS @ vectors).T @ terms / (4.0 * np.pi * RHO)


def test_noe_points_converge_to_the_end_difference():
    """Noe et al.'s N_g-point mean of e^T eps e tends to e . (u(b) - u(a)) / l,
    at second order in the point spacing."""
    c, e, l = CHANNELS[3]
    e = np.asarray(e) / np.linalg.norm(e)
    centre = SRC + np.asarray(c)
    a, b = centre - 0.5 * l * e, centre + 0.5 * l * e
    end_difference = e @ (smooth_displacement(b) - smooth_displacement(a)) / l
    h = 0.5   # metres: the analytic strain by centred differences

    def axial_strain(x):
        # e^T grad(u) e is the derivative of e . u along e.
        return e @ (smooth_displacement(x + h * e) - smooth_displacement(x - h * e)) / (2.0 * h)

    errors = []
    for n in (2, 4, 8, 16):
        mean = sum(axial_strain(a + (g + 0.5) * l / n * e) for g in range(n)) / n
        errors.append(np.linalg.norm(mean - end_difference) / np.linalg.norm(end_difference))
    print("Noe N_g = 2, 4, 8, 16: relative difference to the end difference",
          ", ".join(f"{x:.2e}" for x in errors))
    for coarse, fine in zip(errors, errors[1:]):
        assert fine < coarse / 3.0, f"errors {errors}: not second order"
    assert errors[-1] < 1e-3
