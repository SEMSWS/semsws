# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke test for examples/make_demo_inputs.py: CSV → observation file."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from semsws_driver.io import observation_schema as S
from semsws_driver.io.observation import read_records

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "make_demo_inputs.py"


@pytest.fixture(scope="module")
def make_demo():
    """Load the example script as a module so we can call its functions."""
    spec = importlib.util.spec_from_file_location("make_demo_inputs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_demo_inputs"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _write_csvs(tmp_path: Path, *, multi_shot: bool):
    src = tmp_path / "src.csv"
    rcv = tmp_path / "rcv.csv"
    src.write_text("shot_id,source_id,type,x,y,freq,delay\n"
                    "0,1,pressure,500.0,500.0,10.0,0.1\n" +
                    ("1,1,pressure,700.0,500.0,10.0,0.1\n"
                     if multi_shot else ""))
    rcv.write_text("shot_id,receiver_id,x,y\n"
                    "0,1,600.0,500.0\n"
                    "0,2,700.0,500.0\n" +
                    ("1,1,800.0,500.0\n" if multi_shot else ""))
    return src, rcv


def test_ricker_samples_shape(make_demo):
    samples = make_demo.ricker_samples(n=100, dt=1e-3, freq=10.0, delay=0.1)
    assert samples.shape == (100,)
    assert samples.dtype == np.float64
    # peak roughly at the delay sample
    assert samples.argmax() in range(95, 105)


def test_build_observation_single_shot(make_demo, tmp_path):
    src, rcv = _write_csvs(tmp_path, multi_shot=False)
    obs = make_demo.build_observation(
        sources_csv=src, receivers_csv=rcv,
        dt=1e-3, n_samples=100, space_dim=2,
    )
    assert list(obs.shots) == [0]
    (source,) = obs.shots[0].sources
    assert source.type == "pressure" and source.stf.shape == (100,)
    assert list(obs.stations) == ["R0001", "R0002"]
    assert sorted(obs.shots[0].data) == [("R0001", "PS"), ("R0002", "PS")]


def test_build_observation_multi_shot(make_demo, tmp_path):
    """Receiver 1 moves between the shots: two stations, each recorded by
    the shot that lists it."""
    src, rcv = _write_csvs(tmp_path, multi_shot=True)
    obs = make_demo.build_observation(
        sources_csv=src, receivers_csv=rcv,
        dt=1e-3, n_samples=100, space_dim=2,
    )
    assert list(obs.shots) == [0, 1]
    assert [s.position for s in obs.stations.values()] == [
        (600.0, 500.0), (700.0, 500.0), (800.0, 500.0)]
    assert [n for n, _ in obs.shots[1].data] == ["R0003"]


def test_main_writes_an_observation_file(make_demo, tmp_path):
    src, rcv = _write_csvs(tmp_path, multi_shot=True)
    out = tmp_path / "obs.h5"
    rc = make_demo.main([
        "--sources", str(src),
        "--receivers", str(rcv),
        "--output", str(out),
        "--dt", "1e-3", "--n-samples", "100", "--space-dim", "2",
    ])
    assert rc == 0
    with h5py.File(str(out), "r") as f:
        assert f.attrs[S.ATTR_FORMAT_VERSION] == S.FORMAT_VERSION
        assert int(f.attrs[S.ATTR_N_SAMPLES]) == 100
        assert sorted(f[S.GROUP_SHOTS]) == ["0", "1"]
    rec = read_records(out, 1)
    assert list(rec.data) == [("R0003", 0, "PS")]


def test_unknown_type_rejected(make_demo, tmp_path):
    src = tmp_path / "src.csv"
    src.write_text("shot_id,source_id,type,x,y,freq,delay\n"
                    "0,1,explosion,500.0,500.0,10.0,0.1\n")
    rcv = tmp_path / "rcv.csv"
    rcv.write_text("shot_id,receiver_id,x,y\n0,1,600.0,500.0\n")
    with pytest.raises(ValueError, match="unknown type"):
        make_demo.build_observation(
            sources_csv=src, receivers_csv=rcv,
            dt=1e-3, n_samples=100, space_dim=2,
        )


def test_force_with_direction(make_demo, tmp_path):
    src = tmp_path / "src.csv"
    src.write_text("shot_id,source_id,type,x,y,freq,delay,dx,dy\n"
                    "0,1,force,500.0,500.0,10.0,0.1,0.0,1.0\n")
    rcv = tmp_path / "rcv.csv"
    rcv.write_text("shot_id,receiver_id,x,y\n0,1,600.0,500.0\n")
    obs = make_demo.build_observation(
        sources_csv=src, receivers_csv=rcv,
        dt=1e-3, n_samples=100, space_dim=2,
    )
    (source,) = obs.shots[0].sources
    assert source.type == "force" and list(source.f) == [0.0, 1.0]


def test_moment_tensor_2d(make_demo, tmp_path):
    src = tmp_path / "src.csv"
    src.write_text("shot_id,source_id,type,x,y,freq,delay,mxx,myy,mxy\n"
                    "0,1,moment_tensor,500.0,500.0,10.0,0.1,1.0,2.0,3.0\n")
    rcv = tmp_path / "rcv.csv"
    rcv.write_text("shot_id,receiver_id,x,y\n0,1,600.0,500.0\n")
    obs = make_demo.build_observation(
        sources_csv=src, receivers_csv=rcv,
        dt=1e-3, n_samples=100, space_dim=2,
    )
    (source,) = obs.shots[0].sources
    assert source.type == "moment_tensor" and list(source.m) == [1.0, 2.0, 3.0]
