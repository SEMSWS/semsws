# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI smoke tests via the argparse main()."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import yaml

from semsws_driver.cli.main import build_parser, main
from semsws_driver.core.layout import Layout
from semsws_driver.core.manifest import Manifest, ShotEntry as Ended, recorded_shots
from semsws_driver.io import observation_schema as S
from semsws_driver.io.observation import Observation, Source, Station


def _make_min_hdf5(path: Path, n_shots: int = 1):
    """An observation file, placed (absolute positions): n_shots shots of a
    pressure source and one station."""
    nt = 4
    obs = Observation(dt=1e-3, n_samples=nt, space_dim=2)
    obs.add_station(Station("R0001", (10.0, 0.0)))
    for sid in range(n_shots):
        obs.add_shot(sid, [Source.pressure((0.0, 0.0), stf=np.zeros(nt))])
    obs.write(path)


def _make_template(binary: Path) -> dict:
    return {
        "name": "smoke",
        "simulation": {"dim": 2, "order": 4, "mode": "forward", "dt": 1e-3},
        "mesh": {"type": "internal", "dim": 2,
                 "origin": [0.0, 0.0], "size": [100.0, 100.0],
                 "elements": [4, 4]},
        "material": {"type": "isotropic_acoustic",
                     "vp":  {"type": "constant", "value": 1500.0},
                     "rho": {"type": "constant", "value": 1000.0}},
        "device": {"type": "cpu"},
        "receivers": {"type": ["PS"]},
        "sources": {},
        "run": {"binary": str(binary),
                 "scheduler": "local",
                 "ranks_per_shot": 1},
    }


def test_help_runs():
    p = build_parser()
    args = p.parse_args(["run", "--config", "x.yaml",
                         "--inputs", "y.h5", "--workdir", "z"])
    assert args.cmd == "run"


def test_dry_run_produces_shot_yamls(tmp_path: Path):
    inputs = tmp_path / "obs.h5"
    _make_min_hdf5(inputs, n_shots=2)
    binary = tmp_path / "fakebin" / "semsws"
    binary.parent.mkdir(parents=True)
    binary.write_text("dummy")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(_make_template(binary)))

    workdir = tmp_path / "wd"
    rc = main(["dry-run",
               "--config", str(cfg),
               "--inputs", str(inputs),
               "--workdir", str(workdir)])
    assert rc == 0
    assert (workdir / "shots" / "shot_0000" / "config.yaml").exists()
    assert (workdir / "shots" / "shot_0001" / "config.yaml").exists()
    body = yaml.safe_load(
        (workdir / "shots" / "shot_0001" / "config.yaml").read_text())
    assert "run" not in body
    assert body["sources"]["shot_id"] == 1


def _ended(workdir: Path, codes: dict) -> None:
    m = Manifest(shots=[Ended(shot_id=f"{s:04d}", return_code=c) for s, c in codes.items()])
    m.write(Layout.at(workdir).manifest_path)


def _single_shots(workdir: Path, ids) -> None:
    nt = 4
    for sid in ids:
        d = workdir / "shots" / f"shot_{sid:04d}"
        d.mkdir(parents=True)
        obs = Observation(dt=1e-3, n_samples=nt, space_dim=2)
        obs.add_station(Station("R0001", (0.0, 0.0)))
        shot = obs.add_shot(sid, [Source.pressure((0.0, 0.0), stf=np.zeros(nt))])
        shot.add_data("R0001", "PS", np.full(nt, sid, dtype=float))
        obs.write(d / "seismograms0001.h5")


def _merge(workdir: Path, *args) -> tuple[int, list]:
    out = workdir / "m.h5"
    out.unlink(missing_ok=True)
    code = main(["merge", "--workdir", str(workdir), "-o", str(out), *args])
    if not out.exists():
        return code, []
    with h5py.File(str(out), "r") as f:
        return code, sorted(int(k) for k in f[S.GROUP_SHOTS])


def test_merge_leaves_a_failed_shot_out(tmp_path: Path, capsys):
    """Its file is there, truncated or stale, and looks complete."""
    _single_shots(tmp_path, (0, 1, 2))
    _ended(tmp_path, {0: 0, 1: 139, 2: 0})
    assert _merge(tmp_path) == (0, [0, 2])
    assert "[1]" in capsys.readouterr().err


def test_merge_takes_a_shot_no_manifest_records_only_when_told(tmp_path: Path, capsys):
    """A killed run writes no manifest: how its shots ended is not known."""
    _single_shots(tmp_path, (0, 1, 2))
    assert _merge(tmp_path) == (1, [])
    assert "--unrecorded" in capsys.readouterr().err
    assert _merge(tmp_path, "--unrecorded") == (0, [0, 1, 2])
    _ended(tmp_path, {0: 0, 1: 1})
    assert _merge(tmp_path) == (0, [0])
    assert _merge(tmp_path, "--unrecorded") == (0, [0, 2])


def test_a_run_of_some_shots_keeps_how_the_others_ended(tmp_path: Path, monkeypatch):
    from semsws_driver.core import run as run_mod
    from semsws_driver.runner.base import ShotResult
    binary = tmp_path / "semsws"
    binary.touch()
    cfg, obs, work = tmp_path / "c.yaml", tmp_path / "obs.h5", tmp_path / "w"
    cfg.write_text(yaml.safe_dump({
        "simulation": {"dimension": 2}, "mesh": {"type": "internal"}, "material": {},
        "run": {"binary": str(binary), "scheduler": "local", "launcher": "mpirun"}}))
    _make_min_hdf5(obs, n_shots=3)
    codes = {0: 0, 1: 139, 2: 0}

    class Runner:
        def submit(self, tasks, *, binding=None):
            return [ShotResult(shot_id=t.shot_id, workdir=t.workdir,
                               return_code=codes[int(t.shot_id[-4:])], elapsed_seconds=1.0,
                               stdout_log=t.workdir / "o", stderr_log=t.workdir / "e",
                               config_path=t.config_path) for t in tasks]

    monkeypatch.setattr(run_mod, "make_runner", lambda rc: Runner())
    path = run_mod.run(config=cfg, inputs=obs, workdir=work).manifest_path
    run_mod.run(config=cfg, inputs=obs, workdir=work, only_shots=[2])
    assert {s: e.return_code for s, e in recorded_shots(path).items()} == codes
    codes[1] = 0
    run_mod.run(config=cfg, inputs=obs, workdir=work, only_shots=[1])
    assert {s: e.return_code for s, e in recorded_shots(path).items()} == codes


def test_merge_emits_merged_file(tmp_path: Path):
    """Under the name the solver writes, which is not `seismograms.h5`.

    It writes `seismograms<source_id:04d>.h5`, one per source id.
    """
    workdir = tmp_path / "wd"
    workdir.mkdir()
    _single_shots(workdir, (0, 1))
    _ended(workdir, {0: 0, 1: 0})
    out = workdir / "results" / "merged.h5"
    rc = main(["merge", "--workdir", str(workdir), "-o", str(out)])
    assert rc == 0
    assert out.exists()
    with h5py.File(str(out), "r") as f:
        assert sorted(f[S.GROUP_SHOTS]) == ["0", "1"]
