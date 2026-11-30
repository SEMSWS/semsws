# SPDX-License-Identifier: GPL-3.0-or-later
"""A coupled run stops on a station that neither side would record.

One receiver list serves both sides of a coupled run: the fluid records PS at
the stations inside it, the solid DISP/VEL/ACC at the stations inside it
(ForwardSide::LoadReceivers). A hydrophone under `type: [VEL]` is kept by
neither, so the run stops at setup, naming the station and why.

Water below, rock above (mesher_probe.fluid_over_solid), one station in each.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from conftest import sim_timeout
from mesher_probe import fluid_over_solid

LX, LZ = 1200.0, 800.0
WATER = (310.0, 110.0)      # z < LZ / 2
ROCK = (890.0, 610.0)       # z > LZ / 2


def _yaml(path: Path, types: list[str]) -> None:
    path.write_text(textwrap.dedent(f"""\
        simulation:
          dimension: 2
          order: 4
          dt: 2.0e-4
          steps: 20
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
        mesh:
          type: external
          file: probe.msh
          max_freq: 20.0
          ppw: 2.0
        material:
          type: coupled
          fluid: {{attribute: 1, type: isotropic_acoustic, format: constant,
                  vp: 1500.0, rho: 1000.0}}
          solid: {{attribute: 2, type: isotropic_elastic, format: constant,
                  vp: 3000.0, vs: 1732.0, rho: 2500.0}}
        boundary: {{}}
        sources:
          list:
          - {{type: force, location: [600.0, 600.0], direction: [0.0, 1.0],
              wavelet: {{type: ricker, frequency: 10.0, delay: 0.15, amplitude: 1.0}}}}
        receivers:
          type: [{", ".join(types)}]
          output: {{formats: [ascii]}}
          list:
          - {{name: HYD, location: [{WATER[0]}, {WATER[1]}]}}
          - {{name: NODE, location: [{ROCK[0]}, {ROCK[1]}]}}
        device:
          type: cpu
        """))


@pytest.fixture(scope="module")
def run(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    exe = find_binary(build_dir, "semsws")
    np_procs = int(request.config.getoption("--np"))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    work = tmp_path_factory.mktemp("coupled_unrecorded")
    mesh = fluid_over_solid(build_dir, work, "probe", lx=LX, ly=None, lz=LZ,
                            nx=6, ny=None, nz_half=2)

    def _run(name: str, types: list[str]) -> subprocess.CompletedProcess:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _yaml(d / "run.yaml", types)
        return subprocess.run([*launch, str(np_procs), str(exe), "--config", "run.yaml"],
                              cwd=d, capture_output=True, text=True,
                              timeout=sim_timeout(300))
    return _run


def test_both_sides_record_their_station(run):
    proc = run("both", ["PS", "VEL"])
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("types, station, why", [
    (["VEL"], "HYD", "has no PS"),
    (["PS"], "NODE", "none of DISP, VEL, ACC"),
])
def test_a_station_neither_side_records_stops_the_run(run, types, station, why):
    proc = run("only_" + "_".join(types), types)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert f"'{station}'" in out and why in out, out[-2000:]
