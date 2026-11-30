# SPDX-License-Identifier: GPL-3.0-or-later
"""make_observation places a geographic acquisition as a globe run does.

On the chunk of test_relative_to_globe.py: stations given by latitude,
longitude and depth (one down a borehole) and a source with a catalogue's
r/theta/phi moment tensor, described in a geographic observation file and
placed by make_observation, against a run that places the same entries
written in its YAML. Same reading, same radial placement: every station and
the source to a millimetre, and the tensor in x/y/z to rounding.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout, solver_argv  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402
from test_relative_to_globe import STATIONS, _config, _mesh  # noqa: E402

MRR = 1.0e18


@pytest.fixture(scope="module")
def chunk(build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("make_observation_globe")
    return work, _mesh(build_dir, work)


def test_a_geographic_acquisition_lands_where_a_globe_run_puts_it(executable, chunk):
    from semsws_driver.io.observation import (
        Observation, Source, Station, read_records)
    work, mesh = chunk
    out = work / "run_out"
    out.mkdir()
    cfg = _config(mesh, out, None)
    # One latitude convention for the whole file, as the stations' is.
    cfg["sources"]["list"][0]["geocentric_latitude"] = True
    (work / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", work / "run.yaml"),
                         capture_output=True, text=True, timeout=sim_timeout(1800), cwd=work)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    (seis,) = sorted(out.rglob("seis*.h5"))
    run = read_records(seis)
    run_pos = {n: run.positions[i] for i, n in enumerate(run.names)}
    with h5py.File(seis, "r") as f:
        run_src = f["shots/0/sources/1"].attrs["placed_position"][...]
        run_m = f["shots/0/sources/1/m"][...]

    obs = Observation(dt=0.05, n_samples=10, space_dim=3, geographic=True,
                      geocentric_latitude=True)
    for name, lat, lon, depth in STATIONS:
        obs.add_station(Station(name, (lat, lon, depth)))
    src = cfg["sources"]["list"][0]
    obs.add_shot(0, [Source.moment_tensor((src["latitude"], src["longitude"], src["depth"]),
                                          np.ones(10), m_rtp=(MRR, 0, 0, 0, 0, 0))])
    placed = work / "observation.h5"
    raw = obs.write_input(work / "observation.in.h5")
    res = subprocess.run(solver_argv(_tool(executable, "make_observation"), "--config",
                                     work / "run.yaml", "--in", raw, "--out", placed),
                         capture_output=True, text=True, timeout=sim_timeout(900), cwd=work)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    with h5py.File(placed, "r") as f:
        names = [n.decode() for n in f["receivers/name"][...]]
        pos = f["receivers/position"][...]
        src_pos = f["shots/0/sources/1"].attrs["placed_position"][...]
        m = f["shots/0/sources/1/m"][...]
    for i, n in enumerate(names):
        np.testing.assert_allclose(pos[i], run_pos[n], rtol=0, atol=1e-3, err_msg=n)
    np.testing.assert_allclose(src_pos, run_src, rtol=0, atol=1e-3)
    np.testing.assert_allclose(m, run_m, rtol=1e-6, atol=1e-6 * MRR)
