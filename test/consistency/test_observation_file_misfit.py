# SPDX-License-Identifier: GPL-3.0-or-later
"""An inversion reads an observation file: its own records give J = 0.

On the ridge of test_das_topography.py, a run with stations on the ground, a
fibre along it and a buried source records velocity and DAS strain rate. The
same acquisition is described with semsws_driver.io.observation -- the
records as the data -- and placed by make_observation. A misfit run in the
same medium then reads sources, stations, channels and data from that file
alone (its YAML has only the receivers output the drivers write, and no
steps: the file sets the window):
J is 0 to rounding -- also for a record that starts before the origin, where
the run starts with it -- and against zero data
it is 1/2 sum d^2 dt of those records, so every record is matched to its
receiver. With cc_pair, pairs of the same records against their own
correlations give 0 as well.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout, solver_argv  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402
from test_das_topography import DT, FIBRE_X, GAUGE, SPACING, SRC, _config  # noqa: E402
from test_make_observation import STATIONS_X, ridge  # noqa: E402,F401

# Long enough for the P wave to cross the record, and a wavelet that is zero
# to 1e-10 at the first samples: a record that starts before the origin then
# differs from one that starts at it only by those samples (a run applies the
# forcing from its second step).
AMP, F0, DELAY, NT = 1.0, 6.0, 0.25, 1800


def _stf() -> np.ndarray:
    a = (np.pi * F0 * (np.arange(NT) * DT - DELAY)) ** 2
    return AMP * (1.0 - 2.0 * a) * np.exp(-a)


def _run(executable, cfg):
    res = subprocess.run(solver_argv(executable, "--config", cfg), capture_output=True,
                         text=True, timeout=sim_timeout(1800))
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]


def test_an_observation_file_is_read_by_an_inversion(executable, ridge, tmp_path):  # noqa: F811
    from semsws_driver.io.observation import (
        Fibre, Observation, Source, Station, pairs_against)
    work, mesh = ridge
    # The records, from a run that places everything itself.
    das = [{"name": "F", "path": [[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]],
            "channel_spacing": SPACING, "gauge_length": GAUGE}]
    fwd = _config(mesh, tmp_path / "fwd", das)
    fwd["simulation"]["steps"] = NT
    fwd["sources"] = {"list": [{"type": "moment_tensor", "location": list(SRC),
                                "moment_tensor": {"Mxx": 1e12, "Myy": 1e12, "Mxy": 0.0},
                                "wavelet": {"type": "external", "file": str(tmp_path / "stf.txt")}}]}
    np.savetxt(tmp_path / "stf.txt", np.column_stack([np.arange(NT) * DT, _stf()]))
    fwd["receivers"]["type"] = ["VEL"]
    fwd["receivers"]["list"] = [{"name": f"S{i}", "location": [x, 0.0]}
                                for i, x in enumerate(STATIONS_X)]
    (tmp_path / "fwd").mkdir()
    (tmp_path / "fwd.yaml").write_text(yaml.safe_dump(fwd, sort_keys=False))
    _run(executable, tmp_path / "fwd.yaml")
    (seis,) = sorted((tmp_path / "fwd").rglob("seis*.h5"))
    from semsws_driver.io.observation import read_records
    run = read_records(seis)
    vel = {f"S{i}": run.record(f"S{i}", "VEL").astype(float) for i in range(len(STATIONS_X))}
    rate = run.fibre("F", "DAS_RATE").astype(float)
    chans = range(rate.shape[0])

    def describe(scale: float, lead: int = 0, records: bool = True) -> Observation:
        # `lead` samples before the origin: a record that starts early.
        pad = (lambda a: np.concatenate([np.zeros(a.shape[:-1] + (lead,)), a], axis=-1))
        obs = Observation(dt=DT, n_samples=NT + lead, space_dim=2, t0=-lead * DT)
        for i, x in enumerate(STATIONS_X):
            obs.add_station(Station(f"S{i}", (x, 0.0), datum="surface"))
        obs.add_fibre(Fibre("F", path=[[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]], datum="surface",
                            channel_spacing=SPACING, n_channels=len(chans), gauge_length=GAUGE))
        shot = obs.add_shot(0, [Source.moment_tensor(SRC, m=(1e12, 1e12, 0.0), stf=_stf(),
                                                     stf_t0=0.0)])
        if records:
            for name, v in vel.items():
                shot.add_data(name, "VEL", scale * pad(v))
            shot.add_data("F", "DAS_RATE", scale * pad(rate))
        return obs

    def misfit(obs: Observation, tag: str, kind: str = "l2_waveform", dt=DT) -> float:
        cfg = _config(mesh, tmp_path / tag, [])
        cfg["simulation"]["dt"] = dt
        cfg["simulation"]["mode"] = "misfit_only"
        # The observation file sets the window: its t0 and record length.
        cfg["simulation"].pop("steps")
        cfg["simulation"].pop("t0", None)
        # As the drivers write it: output only, the stations and what they
        # record are the file's (for cc_pair, its pairs').
        cfg["receivers"] = {"output": {"formats": ["hdf5"], "filename": "seismograms"}}
        out = tmp_path / f"{tag}.h5"
        obs.build(out, config=tmp_path / "fwd.yaml",
                  tool=str(_tool(executable, "make_observation")))
        cfg["sources"] = {"file": str(out), "shot_id": 0}
        cfg["inversion"] = {"misfit_type": kind, "kernel_directory": str(tmp_path / tag / "k"),
                            "checkpoints": {"n_checkpoints": 10},
                            "adjoint_taper": {"enabled": False}}
        (tmp_path / tag / "k").mkdir(parents=True)
        (tmp_path / f"{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        _run(executable, tmp_path / f"{tag}.yaml")
        return float((tmp_path / tag / "k" / "misfit_shot0000.txt").read_text().split()[0])

    same, zero = misfit(describe(1.0), "same"), misfit(describe(0.0), "zero")
    # A record that starts 50 samples before the origin: the run starts there.
    early = misfit(describe(1.0, lead=50), "early")
    d = np.concatenate([v.ravel() for v in vel.values()] + [rate.ravel()])
    assert zero == pytest.approx(0.5 * float(np.sum(d.astype(np.float32).astype(float) ** 2)) * DT,
                                 rel=1e-3)
    assert same <= 1e-6 * zero
    assert early <= 1e-6 * zero

    # cc_pair: the records' own correlations -- with the records beside them
    # and, as a cc file usually is, without.
    pairs = pairs_against(("F", "DAS_RATE", 1), [("F", "DAS_RATE", k) for k in (2, 5)])
    pairs.append((("S0", "VEL", "y"), ("F", "DAS_RATE", 3)))
    series = {("F", "DAS_RATE", k): rate[k - 1] for k in (1, 2, 3, 5)}
    series[("S0", "VEL", "y")] = vel["S0"][1]
    cc = np.stack([np.correlate(series[b], series[a], "full") * DT for a, b in pairs])
    obs = describe(1.0, records=False)
    obs.shots[0].add_cc(pairs, cc, first_lag=-(NT - 1) * DT)
    assert misfit(obs, "cc_only", kind="cc_pair") < 1e-10
    obs = describe(1.0)
    obs.shots[0].add_cc(pairs, cc, first_lag=-(NT - 1) * DT)
    assert misfit(obs, "cc", kind="cc_pair") < 1e-10
    # Its synthetic file holds the synthetic correlations as the observation
    # file holds the observed ones: same pairs, same lags.
    with h5py.File(tmp_path / "cc" / "k" / "synthetic0000.h5", "r") as f:
        syn = f["shots/0/cc/CC"][...]
        assert [x.decode() for x in f["shots/0/cc/b_sub"][...]] == ["2", "5", "3"]
        # Its rows name, in its own /receivers, the receivers the pairs name.
        rec_name = [x.decode() for x in f["receivers/name"][...]]
        rec_chan = f["receivers/channel"][...]
        for k, side in enumerate(("a", "b")):
            got = [(rec_name[r], int(rec_chan[r])) for r in f[f"shots/0/cc/{side}_row"][...]]
            want = [(p[k][0], int(p[k][2]) if p[k][1] == "DAS_RATE" else 0) for p in pairs]
            assert got == want, side
    np.testing.assert_allclose(syn, cc, rtol=0, atol=1e-5 * np.abs(cc).max())

    # A run on a finer step than the data writes its synthetics on the data's
    # grid: the file's t0, dt and samples, the records themselves.
    assert misfit(describe(1.0), "fine", dt=DT / 2) <= 1e-3 * zero
    fine = read_records(tmp_path / "fine" / "k" / "synthetic0000.h5")
    # dt is real_t in the run: in single it reads back 0.00039999998.
    assert fine.dt == pytest.approx(DT, rel=1e-6)
    assert (fine.t0, fine.n_samples) == (0.0, NT)
    np.testing.assert_allclose(fine.record("S1", "VEL"), vel["S1"], rtol=0,
                               atol=2e-2 * np.abs(vel["S1"]).max())


@pytest.mark.parametrize("f0, warned", [(12.0, True), (4.0, False)])
def test_a_source_band_past_the_data_grid_is_warned_about(executable, ridge, tmp_path,  # noqa: F811
                                                          f0, warned):
    """Data on a 25 ms grid (Nyquist 20 Hz): a 12 Hz Ricker reaches past 16 Hz
    and its synthetics would be cut there; a 4 Hz one does not. The mesh's
    max_freq plays no part -- the synthetics hold the source's band."""
    from semsws_driver.io.observation import Observation, Source, Station
    work, mesh = ridge
    dt_obs, n = 0.025, 200
    t = np.arange(4 * n) * (dt_obs / 4)
    a = (np.pi * f0 * (t - 1.5 / f0)) ** 2
    stf = (1.0 - 2.0 * a) * np.exp(-a)
    obs = Observation(dt=dt_obs, n_samples=n, space_dim=2)
    obs.add_station(Station("S0", (STATIONS_X[0], 0.0), datum="surface"))
    # A shot id other than 0: its synthetics are written under it.
    shot = obs.add_shot(2, [Source.moment_tensor(SRC, stf, m=(1e12, 1e12, 0.0),
                                                 stf_dt=dt_obs / 4, stf_t0=0.0)])
    shot.add_data("S0", "VEL", np.zeros((2, n)))
    cfg = _config(mesh, tmp_path / "run", [])
    for k in ("steps", "t0"):
        cfg["simulation"].pop(k, None)
    cfg["simulation"]["mode"] = "misfit_only"
    cfg.pop("receivers")
    (tmp_path / "run").mkdir()
    (tmp_path / "fwd.yaml").write_text(yaml.safe_dump(_config(mesh, tmp_path / "run", []),
                                                      sort_keys=False))
    out = obs.build(tmp_path / "obs.h5", config=tmp_path / "fwd.yaml",
                    tool=str(_tool(executable, "make_observation")))
    cfg["sources"] = {"file": str(out), "shot_id": 2}
    cfg["inversion"] = {"misfit_type": "l2_waveform", "kernel_directory": str(tmp_path / "k"),
                        "checkpoints": {"n_checkpoints": 4}}
    (tmp_path / "k").mkdir()
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", tmp_path / "run.yaml"),
                         capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert ("past 0.8 of the observation grid's Nyquist" in res.stderr) == warned, res.stderr[-2000:]
    with h5py.File(tmp_path / "k" / "synthetic0002.h5", "r") as f:
        assert list(f["shots"]) == ["2"]
