# SPDX-License-Identifier: GPL-3.0-or-later
"""The last samples of the record reach the kernel.

J reads every recorded sample up to nt-1, and a VEL, ACC or PS sample there
reads one state further: v and a at nt-1 are exactly the central differences
of u with u[nt] = u + dt v + dt^2/2 a, the state the step after the record
would start from. The adjoint source is the transpose of that, one sample
longer than the record, and the backward sweep starts at level nt with the
central difference's own start (AdjointSimulation::AdjointStep).

Starting from rest at nt-1 would leave the record's last two samples
uninjected (the end taper only zeroes the weight of the last).

1. One sample: a DISP channel weighted at sample nt-2 only.
2. Every channel, with the default end taper and without it, against a
   fourth-order difference: the coupled box (seafloor stations, PS in the
   water) and a solid one.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import box_run, sim_timeout  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402

DT, NT = 4.0e-4, 1000
FLUID = {"vp": 1500.0, "rho": 1000.0}
SOLID = {"vp": 3000.0, "vs": 1732.0, "rho": 2500.0}
TRUE = {"vp": 1.02, "vs": 1.03}
STATIONS = {"U1": [700.0, -400.0], "U2": [1300.0, -400.0]}   # on the seafloor
HYDROPHONES = {"P1": [700.0, -300.0], "P2": [1300.0, -300.0]}
EPS = {"double": 0.005, "single": 0.03}
RTOL = {"double": 1e-4, "single": 1e-2}


def _launch(argv) -> str:
    p = subprocess.run(argv, capture_output=True, text=True, timeout=sim_timeout(900))
    assert p.returncode == 0, f"{argv[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return p.stdout


@pytest.fixture
def run(executable, mpi_cmd, np_procs):
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def go(tool, *args):
        exe = executable if tool == "semsws" else _tool(executable, tool)
        return _launch([*launch, str(np_procs), str(exe), *map(str, args)])
    return go


def _mesh(work: Path, exe) -> Path:
    mesh = work / "box.mesh"
    if not mesh.exists():
        box = {"box": {"dimension": 2, "origin": [0.0, -1400.0], "size": [2000.0],
                       "elements": [20], "geometry_order": 1, "bands": [
                           {"name": "water", "thickness": 400.0, "elements": 4,
                            "attribute": 1, "fluid": True},
                           {"name": "crust", "thickness": 1000.0, "elements": 10,
                            "attribute": 2}]}}
        (work / "box.yaml").write_text(yaml.safe_dump(box_run(box, mesh)))
        _launch([str(_tool(exe, "box_mesh")), "--config", str(work / "box.yaml")])
    return mesh


def _material(medium: str, scale: dict) -> dict:
    solid = {"type": "isotropic_elastic", "format": "constant",
             **{k: v * scale.get(k, 1.0) for k, v in SOLID.items()}}
    if medium == "solid":
        return solid
    return {"type": "coupled",
            "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
                      **FLUID},
            "solid": {"attribute": 2, **solid}}


def _config(path: Path, work: Path, exe, mode: str, scale: dict, device: str,
            bundle: Path | None = None, kdir: Path | None = None,
            medium: str = "coupled", taper: bool = True) -> Path:
    # The solid box: the same domain, one medium, and no sponge either.
    mesh = ({"type": "internal", "origin": [0.0, -1400.0], "size": [2000.0, 1400.0],
             "elements": [20, 14]} if medium == "solid" else
            {"type": "external", "file": str(_mesh(work, exe))})
    cfg = {
        "name": "adjoint record end",
        "simulation": {"dimension": 2, "order": 4, "dt": DT, "steps": NT,
                       "directory": str(path.parent / "out"), "log_interval": 100000,
                       "mode": mode},
        "mesh": {**mesh, "max_freq": 20.0, "ppw": 4.0},
        "material": _material(medium, scale),
        "boundary": {},
        "device": {"type": device},
    }
    if mode == "forward":
        cfg["sources"] = {"list": [{"type": "force", "location": [1010.0, -910.0],
                                    "direction": [0.0, -1.0],
                                    "wavelet": {"type": "ricker", "frequency": 10.0,
                                                "delay": 0.1, "amplitude": 1.0e9}}]}
        cfg["receivers"] = {"output": {"formats": ["hdf5"], "filename": "seis"},
                            "type": ["DISP", "VEL", "ACC", "PS"],
                            "list": [{"name": n, "location": p}
                                     for n, p in {**STATIONS, **HYDROPHONES}.items()]}
    else:
        cfg["simulation"].pop("steps")            # the observation file sets the window
        cfg["sources"] = {"file": str(bundle), "shot_id": 0}
        cfg["inversion"] = {"misfit_type": "l2_waveform", "kernel_directory": str(kdir),
                            "checkpoints": {"n_checkpoints": 40},
                            "adjoint_taper": {"enabled": taper}}
    (path.parent / "out").mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _bundle(run, work: Path, exe, device: str, medium: str, channel: str,
            one_sample: int | None) -> Path:
    """The forward of TRUE, its `channel` only; weighted at one sample if asked."""
    data = work / f"data_{medium}"
    out = data / "out"
    if not out.exists():
        run("semsws", "--config", _config(data / "run.yaml", work, exe, "forward", TRUE,
                                          device, medium=medium))
    from semsws_driver.io.observation import merge_sides
    solid = sorted(out.glob("seis_solid*.h5")) or sorted(out.glob("seis*.h5"))
    path = work / f"obs_{medium}_{channel}_{one_sample}.h5"
    # The water's hydrophones are in the fluid's file: one file of both.
    fluid = sorted(out.glob("seis_fluid*.h5")) if channel == "PS" else []
    merge_sides([solid[0], *fluid], path)
    with h5py.File(path, "r+") as f:
        data = f["shots/0/data"]
        for key in list(data):
            if key != channel:
                del data[key]
        if one_sample is not None:
            w = data[channel]["weight"]
            x = np.zeros(w.shape, np.float32)
            x[..., one_sample] = 1.0
            w[...] = x
    return path


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


def _probe(run, work: Path, exe, device: str, eps: float, channel: str,
           one_sample: int | None = None, medium: str = "coupled", taper: bool = True):
    """(<K_vs, vs>, fourth-order difference of J along vs)."""
    bundle = _bundle(run, work, exe, device, medium, channel, one_sample)
    J, cfgs = {}, {}
    for s in (0.0, 1.0, -1.0, 0.5, -0.5):
        kdir = work / f"{channel}_{s:g}" / "k"
        kdir.mkdir(parents=True)
        cfgs[s] = _config(kdir.parent / "run.yaml", work, exe,
                          "inversion" if s == 0.0 else "misfit_only",
                          {"vs": 1.0 + s * eps}, device, bundle, kdir, medium, taper)
        run("semsws", "--config", cfgs[s])
        J[s] = _misfit(kdir)
    d1, d2 = (J[1.0] - J[-1.0]) / (2.0 * eps), (J[0.5] - J[-0.5]) / eps
    fd = (4.0 * d2 - d1) / 3.0
    run("semsws_export_model", "--config", cfgs[0.0], "--output-dir", work / "m")
    o = run("field_dot", "--config", cfgs[0.0],
            "--a", work / f"{channel}_0" / "k" / "kernel_vs_src000.bp",
            "--b", work / "m" / "vs.bp", "--output", work / f"dot_{channel}.txt")
    dot = float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))
    print(f"\n{medium} {channel} taper {taper} sample {one_sample}: FD4 {fd:+.6e}  "
          f"<K,p> {dot:+.6e}  off by {dot / fd - 1 if fd else 0:+.2e}")
    return dot, fd


def test_sample_before_last_reaches_the_kernel(tmp_path, executable, run, device_type,
                                               solver_precision, fd_rtol_floor):
    dot, fd = _probe(run, tmp_path, executable, device_type, EPS[solver_precision],
                     "DISP", one_sample=NT - 2)
    assert fd != 0.0, "J does not read sample nt-2"
    assert abs(dot / fd - 1.0) < 1e-3 + fd_rtol_floor, (dot, fd)


CASES = [(m, ch, taper) for m in ("coupled", "solid") for taper in (True, False)
         for ch in ("DISP", "VEL", "ACC", "PS") if not (m == "solid" and ch == "PS")]


@pytest.mark.parametrize("medium,channel,taper", CASES,
                         ids=[f"{m}-{c}-{'taper' if t else 'no_taper'}" for m, c, t in CASES])
def test_every_channel_at_the_record_end(tmp_path, executable, run, device_type,
                                         solver_precision, fd_rtol_floor, medium, channel,
                                         taper):
    dot, fd = _probe(run, tmp_path, executable, device_type, EPS[solver_precision],
                     channel, medium=medium, taper=taper)
    assert fd != 0.0
    assert abs(dot / fd - 1.0) < RTOL[solver_precision] + fd_rtol_floor, (dot / fd - 1.0)
