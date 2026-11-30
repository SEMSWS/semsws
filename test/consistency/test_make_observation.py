# SPDX-License-Identifier: GPL-3.0-or-later
"""make_observation places an acquisition exactly as a run would.

On the ridge of test_das_topography.py: stations on the ground, a fibre laid
along it and a buried source, described with semsws_driver.io.observation and
placed by make_observation, against a run that places the same with
`relative_to: surface` and `receivers.das`. Same function, so the same
numbers: positions and every gauge point and weight to rounding.

Also: a well hung from an origin on the ground starts where the ground is; a
counted path that does not fit is refused with the number that does; a point
given absolutely above the ground is refused with where it is.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import box_run, sim_timeout, solver_argv  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402
from test_das_topography import FIBRE_X, GAUGE, SPACING, SRC, _box, _config, _grid  # noqa: E402

STATIONS_X = [1000.0, 2500.0, 4000.0]


@pytest.fixture(scope="module")
def ridge(executable, tmp_path_factory):
    work = tmp_path_factory.mktemp("make_observation")
    grid, mesh = work / "ridge.grid", work / "ridge.mesh"
    _grid(grid)
    (work / "box.yaml").write_text(yaml.safe_dump(box_run(_box(grid), mesh), sort_keys=False))
    res = subprocess.run([str(_tool(executable, "box_mesh")), "--config", str(work / "box.yaml")],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    assert res.returncode == 0, res.stdout + res.stderr
    return work, mesh


def _run_config(work: Path, mesh: Path, response: dict | None = None) -> Path:
    das = [{"name": "F", "path": [[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]],
            "channel_spacing": SPACING, "gauge_length": GAUGE, **(response or {})}]
    cfg = _config(mesh, work / "run_out", das)
    cfg["simulation"]["steps"] = 2
    cfg["receivers"]["list"] = [{"name": f"S{i}", "location": [x, 0.0]}
                                for i, x in enumerate(STATIONS_X)]
    (work / "run_out").mkdir(exist_ok=True)
    path = work / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _make(executable, cfg: Path, obs, out: Path):
    raw = obs.write_input(out.with_suffix(".in.h5"))
    return subprocess.run(solver_argv(_tool(executable, "make_observation"), "--config", cfg,
                                      "--in", raw, "--out", out),
                          capture_output=True, text=True, timeout=sim_timeout(600))


def _description(n_channels: int, response: dict | None = None):
    from semsws_driver.io.observation import Fibre, Observation, Source, Station
    obs = Observation(dt=1e-3, n_samples=10, space_dim=2)
    for i, x in enumerate(STATIONS_X):
        obs.add_station(Station(f"S{i}", (x, 0.0), datum="surface"))
    obs.add_fibre(Fibre("F", path=[[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]], datum="surface",
                        channel_spacing=SPACING, gauge_length=GAUGE,
                        **{"n_channels": n_channels, **(response or {})}))
    obs.add_fibre(Fibre("W", path=[[0.0, 0.0], [0.0, -600.0]], origin=(STATIONS_X[1], 0.0),
                        origin_datum="surface", channel_spacing=100.0, n_channels=7,
                        gauge_length=20.0))
    obs.add_shot(0, [Source.moment_tensor(SRC, np.ones(10), m=(1e12, 1e12, 0.0))])
    return obs


# Plain gauges; gauges under an interrogator's pulse and moving average; and
# channels counted from a first one along the fibre, written alike in both.
@pytest.mark.parametrize("response", [None, {"pulse_length": GAUGE, "spatial_average": 5},
                                      {"first_channel_at": 0.5 * SPACING, "n_channels": 7}],
                         ids=["gauge", "pulse_and_average", "first_and_count"])
def test_make_observation_places_as_a_run_does(executable, ridge, response):
    work, mesh = ridge
    cfg = _run_config(work, mesh, response)
    res = subprocess.run(solver_argv(executable, "--config", cfg), capture_output=True,
                         text=True, timeout=sim_timeout(1800))
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    (seis,) = sorted((work / "run_out").rglob("seis*.h5"))
    from semsws_driver.io.observation import read_records
    recs = read_records(seis).receivers()
    run_st = {k: np.asarray(v["position"]) for k, v in recs.items() if k.startswith("S")}
    chans = sorted((int(k.split(":")[1]), v) for k, v in recs.items() if k.startswith("F:"))
    run_das = [(np.asarray(v["gauge_points"]).ravel(), np.asarray(v["gauge_weights"]).ravel())
               for _, v in chans]

    # Under the response a channel is many shifted gauges, not two ends.
    assert (len(run_das[len(run_das) // 2][0]) > 8) == bool(response and "pulse_length" in response)
    if response and "n_channels" in response:
        # Counted from the first, as asked: the run's channels are those.
        assert len(run_das) == response["n_channels"]
    out = work / "observation.h5"
    res = _make(executable, cfg, _description(len(run_das), response), out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with h5py.File(out, "r") as f:
        r = f["receivers"]
        names = [n.decode() for n in r["name"][...]]
        pos = r["position"][...]
        for i in range(len(STATIONS_X)):
            np.testing.assert_allclose(pos[names.index(f"S{i}")], run_st[f"S{i}"][:2],
                                       rtol=0, atol=1e-9)
        das = r["das"]
        ptr, pts, w = das["gauge_ptr"][...], das["gauge_points"][...], das["gauge_weights"][...]
        rows = das["row"][...]
        f_rows = [m for m, row in enumerate(rows) if names[row] == "F"]
        assert len(f_rows) == len(run_das)
        for m, (rp, rw) in zip(f_rows, run_das):
            np.testing.assert_allclose(pts[ptr[m]:ptr[m + 1]].ravel(), rp, rtol=0, atol=1e-9)
            np.testing.assert_allclose(w[ptr[m]:ptr[m + 1]].ravel(), rw, rtol=0, atol=1e-12)
        # The well hangs from the ground at its origin: its first channel is
        # where the station there is, the others straight below it.
        w_rows = [rows[m] for m in range(len(rows)) if names[rows[m]] == "W"]
        assert len(w_rows) == 7
        top = run_st["S1"][:2]
        np.testing.assert_allclose(pos[w_rows[0]], top, atol=1e-9)
        np.testing.assert_allclose(pos[w_rows[-1]], top - [0.0, 600.0], atol=1e-9)
        np.testing.assert_allclose(
            f["shots/0/sources/1"].attrs["placed_position"], SRC, atol=0)
        assert f.attrs["mesh_id"].startswith("ne=")


def test_a_path_too_short_for_its_channels_is_refused(executable, ridge):
    work, mesh = ridge
    res = _make(executable, _run_config(work, mesh), _description(1000), work / "long.h5")
    assert res.returncode != 0
    assert "do not fit on it" in res.stdout + res.stderr and "room for" in res.stdout + res.stderr


def test_an_absolute_point_above_the_ground_is_refused(executable, ridge):
    from semsws_driver.io.observation import Station
    work, mesh = ridge
    obs = _description(3)
    obs.add_station(Station("AIR", (STATIONS_X[0], 5000.0)))
    res = _make(executable, _run_config(work, mesh), obs, work / "air.h5")
    assert res.returncode != 0
    text = res.stdout + res.stderr
    assert "station 'AIR' is outside the mesh" in text, text[-2000:]


def test_a_run_on_another_mesh_is_refused(executable, ridge, tmp_path):
    """The file records the mesh it was placed on; a run on a flat box of the
    same extent is refused before anything is placed on it, and says how to
    place the file on its mesh."""
    from test_das_topography import NX, SX, SZ
    work, mesh = ridge
    cfg = _run_config(work, mesh)
    out = work / "elsewhere.h5"
    res = _make(executable, cfg, _description(3), out)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    run = yaml.safe_load(cfg.read_text())
    run["mesh"] = {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
                   "elements": [NX, 24], "max_freq": run["mesh"]["max_freq"],
                   "ppw": run["mesh"]["ppw"]}
    for k in ("steps", "t0"):
        run["simulation"].pop(k, None)
    run["simulation"]["directory"] = str(tmp_path)
    run["sources"] = {"file": str(out), "shot_id": 0}
    run["receivers"] = {"type": ["VEL"], "output": {"formats": ["hdf5"], "filename": "seis"}}
    (tmp_path / "flat.yaml").write_text(yaml.safe_dump(run, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", tmp_path / "flat.yaml"),
                         capture_output=True, text=True, timeout=sim_timeout(600))
    text = res.stdout + res.stderr
    assert res.returncode != 0
    assert "was placed on another mesh" in text and "make_observation" in text, text[-2000:]
