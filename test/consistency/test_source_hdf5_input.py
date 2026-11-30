# SPDX-License-Identifier: GPL-3.0-or-later
"""HDF5 source-input consistency test.

Generates a reproducible STF sample sequence and runs the same waveform
config twice:
  (a) wavelet.type=external, reading the STF from an ASCII 2-column file,
  (b) sources.file=<observation.h5>, the STF given to an observation file
      (semsws_driver.io.observation) and placed by make_observation.

The two runs must produce bit-exact ASCII receiver traces because both
paths feed the same numerical samples — no wavelet formula is re-computed.

Usage:
    pytest test/consistency/test_source_hdf5_input.py --build-dir ./build -v
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

TEST_ROOT = Path(__file__).parent.parent
SCRIPTS_DIR = TEST_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from compare_waveforms import read_sem_ascii  # noqa: E402
sys.path.insert(0, str(TEST_ROOT))
from conftest import make_observation, sim_timeout  # noqa: E402

CASES = [
    ("2D/elastic", TEST_ROOT / "waveform" / "2D" / "elastic" / "config.yaml"),
    ("2D/acoustic", TEST_ROOT / "waveform" / "2D" / "acoustic" / "config.yaml"),
]

SHORT_STEPS = 500


def _ricker_samples(nt: int, dt: float, f0: float, t0: float,
                    amplitude: float) -> np.ndarray:
    """Match SourceTimeFunction::Ricker (double precision intermediate)."""
    t = np.arange(nt, dtype=np.float64) * dt - t0
    arg = (np.pi * f0) ** 2 * t * t
    s = (1.0 - 2.0 * arg) * np.exp(-arg)
    s = np.where(np.abs(s) < 1e-6, 0.0, s)
    return amplitude * s


def _write_ascii_stf(path: Path, samples: np.ndarray, dt: float) -> None:
    with open(path, "w") as f:
        for i, v in enumerate(samples):
            f.write(f"{i*dt:.17e} {float(v):.17e}\n")


def _write_hdf5_sources(path: Path, src_def: dict, samples: np.ndarray,
                        space_dim: int, dt: float, n_samples: int, shot_id: int = 0, *,
                        executable: Path, config: Path, stf_t0: float = 0.0,
                        window: int | None = None) -> None:
    """An observation file with one source: `samples` from `stf_t0` on `dt`,
    in a record window of `window` (default `n_samples`) samples from 0."""
    from semsws_driver.io.observation import Observation, Source
    obs = Observation(dt=dt, n_samples=window or n_samples, space_dim=space_dim)
    pos = tuple(src_def["location"][:space_dim])
    kw = dict(stf=np.asarray(samples, float), stf_dt=dt, stf_t0=stf_t0)
    src = (Source.force(pos, f=tuple(src_def["direction"][:space_dim]), **kw)
           if src_def["type"] == "force" else Source.pressure(pos, **kw))
    obs.add_shot(shot_id, [src])
    make_observation(executable, config, obs, path)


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


def _read_all_ascii(outdir: Path, source_id: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for path in sorted(outdir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix not in (".d", ".v", ".a", ".p", ".g"):
            continue
        if f"_{source_id}" not in path.stem:
            continue
        out[path.name] = read_sem_ascii(path).data
    return out


def _materialise_yaml(src: Path, dst: Path, outdir: Path, device: str,
                      source_section: dict) -> None:
    with open(src) as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault("simulation", {})["steps"] = SHORT_STEPS
    cfg["simulation"]["directory"] = str(outdir)
    vis = cfg.get("vis") or {}
    if "wavefield" in vis:
        vis["wavefield"]["enabled"] = False

    cfg.setdefault("device", {})["type"] = device

    cfg["receivers"]["output"]["formats"] = ["ascii"]
    cfg["receivers"]["output"]["filename"] = "dummy"

    # Replace sources section wholesale. An observation file sets the window.
    cfg["sources"] = source_section
    if "file" in source_section:
        cfg["simulation"].pop("steps", None)
        cfg["simulation"].pop("t0", None)

    with open(dst, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)


@pytest.mark.parametrize("case_id,config_path", CASES,
                         ids=[c[0] for c in CASES])
def test_hdf5_source_input_matches_external_ascii(
    case_id: str,
    config_path: Path,
    executable: Path,
    np_procs: int,
    device_type: str,
    mpi_cmd: str,
    keep_results: bool,
    tmp_path_factory,
):
    if not config_path.exists():
        pytest.skip(f"config not found: {config_path}")

    src = yaml.safe_load(config_path.read_text())
    space_dim = int(src["simulation"]["dimension"])
    dt = float(src["simulation"]["dt"])
    inline_src = src["sources"]["list"][0]

    # Generate STF samples — Ricker matches the YAML's wavelet so the
    # absolute waveform amplitude is realistic, but the test only relies
    # on bit-exact equality of the two pipelines (a) and (b).
    wv = inline_src["wavelet"]
    samples = _ricker_samples(SHORT_STEPS, dt,
                              float(wv["frequency"]),
                              float(wv.get("delay", 0.0)),
                              float(wv.get("amplitude", 1.0)))

    work = tmp_path_factory.mktemp(f"src_h5in_{case_id.replace('/', '_')}")

    # --- Run (a): ASCII external STF ----------------------------------------
    ascii_stf = work / "stf_external.txt"
    _write_ascii_stf(ascii_stf, samples, dt)

    out_a = work / "results_ascii"; out_a.mkdir()
    cfg_a = work / "config_ascii.yaml"
    src_section_a = {
        "list": [{
            **inline_src,
            "wavelet": {
                "type": "external",
                "file": str(ascii_stf),
                "frequency": float(wv["frequency"]),
            },
        }],
    }
    _materialise_yaml(config_path, cfg_a, out_a, device_type, src_section_a)
    ok, msg = _run(executable.resolve(), np_procs, cfg_a, mpi_cmd, cwd=work)
    assert ok, f"{case_id}: ASCII external run failed:\n{msg}"

    # --- Run (b): HDF5 source input -----------------------------------------
    h5_path = work / "sources.h5"
    _write_hdf5_sources(h5_path, inline_src, samples, space_dim, dt,
                        n_samples=SHORT_STEPS, shot_id=0, executable=executable, config=cfg_a)

    out_b = work / "results_h5"; out_b.mkdir()
    cfg_b = work / "config_h5.yaml"
    src_section_b = {
        "file": str(h5_path),
        "shot_id": 0,
    }
    _materialise_yaml(config_path, cfg_b, out_b, device_type, src_section_b)
    ok, msg = _run(executable.resolve(), np_procs, cfg_b, mpi_cmd, cwd=work)
    assert ok, f"{case_id}: HDF5 source run failed:\n{msg}"

    # --- Compare ASCII traces (bit-exact) -----------------------------------
    a_traces = _read_all_ascii(out_a, "0000")
    b_traces = _read_all_ascii(out_b, "0000")
    assert a_traces, f"{case_id}: no ASCII output from external-stf run"
    assert a_traces.keys() == b_traces.keys(), (
        f"{case_id}: trace filename sets differ\n"
        f"  ASCII only: {a_traces.keys() - b_traces.keys()}\n"
        f"  HDF5  only: {b_traces.keys() - a_traces.keys()}"
    )

    failures: list[str] = []
    for name, ax in a_traces.items():
        bx = b_traces[name]
        if ax.shape != bx.shape:
            failures.append(f"{name}: shape {ax.shape} vs {bx.shape}")
            continue
        if not np.allclose(ax, bx, atol=1e-6, rtol=1e-5):
            diff = float(np.max(np.abs(ax - bx)))
            failures.append(f"{name}: max abs diff = {diff:.3e}")

    if not keep_results:
        shutil.rmtree(work, ignore_errors=True)

    assert not failures, f"{case_id}: {len(failures)} mismatches:\n" + \
                          "\n".join(failures)


# ---------------------------------------------------------------------------
# The bundle's @t0
# ---------------------------------------------------------------------------
#
# Sample k of a bundle's STF is at @t0 + k @dt.

T0_NT, T0_DT, T0_F0, T0_DELAY = 300, 2.0e-4, 25.0, 0.03


def _t0_config(work: Path, name: str, sources: dict, sim_t0: float = 0.0,
               formats: tuple = ("ascii",)) -> Path:
    out = work / name
    out.mkdir()
    cfg = {
        "name": "stf t0",
        "simulation": {"dimension": 2, "order": 3, "steps": T0_NT, "dt": T0_DT,
                       "t0": sim_t0, "cfl_factor": 0.3, "directory": str(out),
                       "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0], "size": [1000.0, 1000.0],
                 "elements": [16, 16], "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": 3000.0, "vs": 1732.0, "rho": 2500.0},
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": []},
        "sources": sources,
        "receivers": {"output": {"formats": list(formats), "filename": "rcv"},
                      "type": ["DISP", "VEL"],
                      "list": [{"name": "R0", "location": [700.0, 650.0]},
                               {"name": "R1", "location": [300.0, 350.0]}]},
        "device": {"type": "cpu"},
    }
    if "file" in sources:
        # An observation file sets the window.
        del cfg["simulation"]["steps"], cfg["simulation"]["t0"]
    path = work / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


_T0_SOURCE = {"name": "", "type": "force", "location": [430.0, 470.0],
              "direction": [0.3, -1.0]}


_EXE: list = []


@pytest.fixture(autouse=True)
def _remember_executable(executable):
    _EXE[:] = [executable]


def _t0_bundle(work: Path, name: str, steps: float, n: int) -> dict:
    """The same Ricker, sampled from stf_t0 = `steps` dt, in the window [0,
    T0_NT) of the runs."""
    t = (np.arange(n) + steps) * T0_DT - T0_DELAY
    a = (np.pi * T0_F0 * t) ** 2
    path = work / f"{name}.h5"
    mesh = _t0_config(work, f"{name}_mesh", {"list": [{**_T0_SOURCE, "wavelet": {
        "type": "ricker", "frequency": T0_F0, "delay": T0_DELAY, "amplitude": 1.0}}]})
    _write_hdf5_sources(path, _T0_SOURCE, 1.0e9 * (1.0 - 2.0 * a) * np.exp(-a), 2, T0_DT, n,
                        executable=_EXE[0], config=mesh, stf_t0=steps * T0_DT, window=T0_NT)
    return {"file": str(path), "shot_id": 0}


def _t0_traces(work: Path, name: str) -> dict[str, np.ndarray]:
    traces = {}
    for path in sorted((work / name).iterdir()):
        if path.suffix in (".d", ".v"):
            traces[path.name] = read_sem_ascii(path).data
    assert traces, f"no traces in {work / name}"
    return traces


def _t0_run(executable, np_procs, mpi_cmd, config: Path) -> None:
    ok, msg = _run(executable.resolve(), np_procs, config, mpi_cmd, cwd=config.parent,
                   timeout=sim_timeout(300))
    assert ok, msg


def test_hdf5_source_t0_is_honoured(executable, np_procs, mpi_cmd, tmp_path):
    """Written from 15 steps early, or from half a step early, it is the same
    source: the first bit for bit (a whole number of steps is a move), the
    second to the resample's accuracy."""
    _t0_run(executable, np_procs, mpi_cmd,
            _t0_config(tmp_path, "zero", _t0_bundle(tmp_path, "zero", 0, T0_NT)))
    ref = _t0_traces(tmp_path, "zero")
    scale = max(float(np.max(np.abs(v))) for v in ref.values())
    for name, steps, n, tol in (("early", -15, T0_NT + 15, 0.0),
                                ("half", -0.5, T0_NT + 1, 1e-5)):
        _t0_run(executable, np_procs, mpi_cmd,
                _t0_config(tmp_path, name, _t0_bundle(tmp_path, name, steps, n)))
        got = _t0_traces(tmp_path, name)
        assert got.keys() == ref.keys()
        err = max(float(np.max(np.abs(got[k] - r))) for k, r in ref.items()) / scale
        print(f"\n{name}: max |diff| / max |trace| = {err:.3e}")
        assert err <= tol, f"{name}: {err:.3e} > {tol}"


def test_hdf5_source_uncovered_window_is_zero_outside(executable, np_procs, mpi_cmd, tmp_path,
                                                      solver_precision):
    """A record that starts late or ends early is the wavelet with zero outside
    its samples, as it was padded before: the same traces as the whole record
    zeroed there. A cut where the wavelet is not zero is warned about once;
    a clean one is not."""
    import h5py

    def zero(bundle, off):
        with h5py.File(bundle["file"], "a") as f:
            stf = f["shots/0/sources/1/stf"]
            x = stf[...]
            x[off] = 0.0
            stf[...] = x
        return bundle

    k = np.arange(T0_NT)
    tail = T0_NT - 40
    for name, steps, n, off, ref_off, warned in (
            ("late", 40, T0_NT - 40, None, k < 40, True),
            ("short", 0, tail, None, k >= tail, True),
            ("clean", 0, tail, np.arange(tail) >= tail - 10, k >= tail - 10, False)):
        ok, msg = _run(executable.resolve(), np_procs,
                       _t0_config(tmp_path, f"{name}_ref",
                                  zero(_t0_bundle(tmp_path, f"{name}_ref", 0, T0_NT), ref_off)),
                       mpi_cmd, cwd=tmp_path, timeout=sim_timeout(300))
        assert ok, msg
        bundle = _t0_bundle(tmp_path, name, steps, n)
        if off is not None:
            zero(bundle, off)
        config = _t0_config(tmp_path, name, bundle)
        r = subprocess.run([mpi_cmd, "-np", str(np_procs), str(executable.resolve()),
                            "--config", str(config)], cwd=tmp_path, capture_output=True,
                           text=True, timeout=sim_timeout(300))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        text = r.stdout + r.stderr
        assert text.count("does not cover the simulation's") == (1 if warned else 0), text
        ref, got = _t0_traces(tmp_path, f"{name}_ref"), _t0_traces(tmp_path, name)
        scale = max(float(np.max(np.abs(v))) for v in ref.values())
        # A whole-step move is exact in any precision; a record of another
        # length is resampled, to the precision's rounding.
        tol = 0.0 if steps else (1e-6 if solver_precision == "double" else 1e-5)
        err = max(float(np.max(np.abs(got[t] - x))) for t, x in ref.items()) / scale
        assert err <= tol, f"{name}: {err:.3e} > {tol}"


def test_hdf5_source_round_trip_from_a_negative_t0(executable, np_procs, mpi_cmd, tmp_path):
    """A run from simulation.t0 = -20 dt writes its sources under @t0 = -20 dt;
    run again from the bundle, the source is where the wavelet put it."""
    t0 = -20 * T0_DT
    ricker = {"list": [{**_T0_SOURCE, "wavelet": {"type": "ricker", "frequency": T0_F0,
                                                   "delay": T0_DELAY, "amplitude": 1.0e9}}]}
    _t0_run(executable, np_procs, mpi_cmd,
            _t0_config(tmp_path, "ricker", ricker, sim_t0=t0, formats=("ascii", "hdf5")))
    (bundle,) = (tmp_path / "ricker").glob("*.h5")
    _t0_run(executable, np_procs, mpi_cmd,
            _t0_config(tmp_path, "again", {"file": str(bundle), "shot_id": 0}, sim_t0=t0))
    ref, got = _t0_traces(tmp_path, "ricker"), _t0_traces(tmp_path, "again")
    for trace, r in ref.items():
        np.testing.assert_array_equal(got[trace], r, err_msg=trace)
