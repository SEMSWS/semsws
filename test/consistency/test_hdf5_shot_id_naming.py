# SPDX-License-Identifier: GPL-3.0-or-later
"""Verify HDF5 output naming reflects input shot_id.

For each parametrised case, builds an observation file with a known shot_id
and one or more sources, runs semsws, and asserts:

  input shot_id=N, sources 1..M
    → output file: seis<N:04d>.h5
    → internal:    /shots/<N>/ holding sources 1..M

Usage:
    pytest test/consistency/test_hdf5_shot_id_naming.py --build-dir ./build -v
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from conftest import make_observation, sim_timeout  # noqa: E402

TEST_ROOT = Path(__file__).parent.parent
BASE_CONFIG = TEST_ROOT / "waveform" / "2D" / "elastic" / "config.yaml"
SHORT_STEPS = 200


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _ricker_samples(nt: int, dt: float, f0: float, t0: float,
                    amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(nt, dtype=np.float64) * dt - t0
    arg = (np.pi * f0) ** 2 * t * t
    s = (1.0 - 2.0 * arg) * np.exp(-arg)
    return amplitude * s


def _write_input_hdf5(path: Path, *, shot_id: int, source_ids: list[int],
                      space_dim: int, dt: float, n_samples: int,
                      receiver_pos: tuple[float, float], kind: str = "force",
                      executable: Path, config: Path) -> None:
    """An observation file with a given shot_id and its sources, one kind at
    distinct positions, the same Ricker each, and a single station."""
    from semsws_driver.io.observation import Observation, Source, Station
    samples = _ricker_samples(n_samples, dt, f0=10.0, t0=0.15)
    obs = Observation(dt=dt, n_samples=n_samples, space_dim=space_dim)
    obs.add_station(Station("R001", tuple(receiver_pos[:space_dim])))
    sources = []
    for idx, _ in enumerate(source_ids):
        pos = (500.0 + 50.0 * idx, 200.0)[:space_dim]
        sources.append(Source.force(pos, f=(0.0, 1.0), stf=samples) if kind == "force"
                       else Source.pressure(pos, stf=samples))
    obs.add_shot(shot_id, sources)
    make_observation(executable, config, obs, path)


def _materialise_config(base: Path, dst: Path, *, outdir: Path,
                        device: str, h5_input: Path,
                        shot_id: int) -> None:
    """Strip the inline source/receiver lists from base config and point
    sources / receivers at the synthesized HDF5."""
    with open(base) as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault("simulation", {}).pop("steps", None)   # the file sets the window
    cfg["simulation"].pop("t0", None)
    cfg["simulation"]["directory"] = str(outdir)
    vis = cfg.get("vis") or {}
    if "wavefield" in vis:
        vis["wavefield"]["enabled"] = False
    cfg.setdefault("device", {})["type"] = device

    cfg["sources"] = {
        "file": str(h5_input),
        "shot_id": shot_id,
    }

    parent_type = cfg["receivers"]["type"]
    cfg["receivers"] = {
        "type": parent_type,
        "output": {
            "formats": ["hdf5"],
            "filename": "seis",
        },
    }

    with open(dst, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)


def _run(executable: Path, np_procs: int, config: Path,
         mpi_cmd: str, cwd: Path, timeout: int | None = None) -> tuple[bool, str]:
    # The cap belongs with all the others. Sitting in a default argument
    # it survived the sweep that moved the rest to sim_timeout, and on the
    # cluster one of these spent 600.04 s under a 600 s cap on the CPU while
    # the GPU run passed -- which reads as a device-dependent failure and
    # is not one.
    if timeout is None:
        timeout = sim_timeout(900)
    if mpi_cmd == "srun":
        cmd = ["srun", "-n", str(np_procs), str(executable),
               "--config", str(config)]
    else:
        cmd = [mpi_cmd, "-np", str(np_procs), str(executable),
               "--config", str(config)]
    try:
        r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode != 0:
            return False, f"stderr:\n{r.stderr}\nstdout:\n{r.stdout}"
        return True, ""
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"


def _assert_h5_shot(path: Path, expected_shot_id: int,
                    expected_source_ids: list[int]) -> None:
    """Open an output HDF5 and check its one shot is /shots/<N>/ and holds
    the expected sources."""
    assert path.exists(), f"missing output {path}"
    with h5py.File(path, "r") as f:
        keys = sorted(f["/shots"].keys())
        assert keys == [str(expected_shot_id)], (
            f"{path}: /shots/ keys = {keys}, expected ['{expected_shot_id}']")
        gshot = f[f"/shots/{expected_shot_id}"]
        if "sources" in gshot:
            src_keys = sorted(gshot["sources"].keys(), key=int)
            assert src_keys == [str(i) for i in expected_source_ids], (
                f"{path}: /shots/.../sources/ keys = {src_keys}")


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shot_id", [0, 7, 42])
def test_simultaneous_uses_shot_id_for_filename_and_internal(
    shot_id: int,
    executable: Path,
    np_procs: int,
    device_type: str,
    mpi_cmd: str,
    keep_results: bool,
    tmp_path_factory,
):
    """Filename suffix = input shot_id; internal /shots/<NNNN>/ also uses
    input shot_id; all sources fire together into one output file."""
    if not BASE_CONFIG.exists():
        pytest.skip(f"base config not found: {BASE_CONFIG}")

    work = tmp_path_factory.mktemp(f"sim_shot{shot_id}")
    h5_input = work / "input.h5"
    source_ids = [1, 2, 3]
    outdir = work / "out"
    outdir.mkdir()
    cfg = work / "config.yaml"
    _materialise_config(BASE_CONFIG, cfg, outdir=outdir, device=device_type,
                        h5_input=h5_input, shot_id=shot_id)
    _write_input_hdf5(h5_input, shot_id=shot_id, source_ids=source_ids,
                      space_dim=2, dt=1.0e-3, n_samples=SHORT_STEPS,
                      receiver_pos=(800.0, 200.0), executable=executable, config=cfg)

    ok, msg = _run(executable.resolve(), np_procs, cfg, mpi_cmd, cwd=work)
    assert ok, f"semsws run failed:\n{msg}"

    expected_file = outdir / f"seis{shot_id:04d}.h5"
    assert expected_file.exists(), (
        f"simultaneous output should be seis{shot_id:04d}.h5; "
        f"actual files: {sorted(p.name for p in outdir.iterdir())}"
    )
    # No other seis*.h5 should exist (only one file in simultaneous)
    extra = [p.name for p in outdir.glob("seis*.h5")
             if p.name != expected_file.name]
    assert not extra, f"unexpected extra HDF5 files: {extra}"

    _assert_h5_shot(expected_file, shot_id, source_ids)

    if not keep_results:
        shutil.rmtree(work, ignore_errors=True)


def test_a_bundles_source_of_another_medium_is_refused(executable: Path, tmp_path: Path,
                                                       device_type: str, mpi_cmd: str):
    """The medium is elastic: a pressure there was read as a vertical force.
    The kinds of a bundle are known only when it is read."""
    h5_input = tmp_path / "input.h5"
    cfg = tmp_path / "config.yaml"
    _materialise_config(BASE_CONFIG, cfg, outdir=tmp_path / "out", device=device_type,
                        h5_input=h5_input, shot_id=0)
    _write_input_hdf5(h5_input, shot_id=0, source_ids=[1], space_dim=2, dt=1.0e-3,
                      n_samples=SHORT_STEPS, receiver_pos=(800.0, 200.0), kind="pressure",
                      executable=executable, config=cfg)
    ok, msg = _run(executable.resolve(), 1, cfg, mpi_cmd, cwd=tmp_path)
    assert not ok
    assert "moment_tensor with an equal diagonal" in msg, msg[-2000:]
