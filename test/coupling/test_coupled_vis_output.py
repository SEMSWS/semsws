# SPDX-License-Identifier: GPL-3.0-or-later
"""Does a coupled run write its wavefield and material snapshots?

A coupled run puts each side's output under <directory>/vis/<side>/. This runs
a small coupled 2D case, asks for every grid/GLVis output on both
sides, and checks the files are there. Two output directories: one whose parent
exists and one two levels deep.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from mesher_probe import fluid_over_solid
from conftest import sim_timeout  # noqa: E402


LX, LZ = 1200.0, 800.0
#: A node of the GMT grid (24 x 16 points over the whole 1200 x 800 box) in
#: the water: a station there is sampled by the snapshot without interpolation.
PX, PY = 11 * LX / 23, 5 * LZ / 15
DT, NT, INTERVAL = 2.0e-4, 40, 20


def _write_yaml(path: Path, mesh: Path, outdir: str) -> None:
    path.write_text(textwrap.dedent(f"""\
        name: "coupled vis output"
        simulation:
          dimension: 2
          order: 3
          dt: {DT}
          steps: {NT}
          cfl_factor: 0.3
          directory: "{outdir}"
          log_interval: 10000
        mesh:
          type: external
          file: {mesh}
          max_freq: 20.0
          ppw: 5.0
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: constant
            vp: 1500.0
            rho: 1000.0
          solid:
            attribute: 2
            type: isotropic_elastic
            format: constant
            vp: 3000.0
            vs: 1732.0
            rho: 2500.0
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: [outer]
        sources:
          list:
            - type: force
              location: [600.0, 600.0]
              direction: [0.0, -1.0]
              wavelet:
                type: ricker
                frequency: 10.0
                delay: 0.1
                amplitude: 1.0e9
        receivers:
          output:
            formats: [ascii]
            filename: rcv
          type: [VEL, PS]
          list:
            - name: R01
              location: [600.0, 700.0]
            - name: P01
              location: [{PX}, {PY}]
        device:
          type: cpu
        vis:
          mesh:
            enabled: true
          wavefield:
            enabled: true
            interval: {INTERVAL}
            formats:
              - type: gmt
                resolution: [24, 16]
              - type: glvis
            fluid:
              fields: [PS]
            solid:
              fields: [VEL]
          material:
            enabled: true
            fields: [vp]
            formats:
              - type: glvis
    """))


@pytest.fixture(scope="module", params=["out", "runs/out"])
def coupled_run(tmp_path_factory, executable, build_dir, mpi_cmd, request):
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp("coupled_vis_output")
    mesh = fluid_over_solid(build_dir, work, "vis_probe", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)
    outdir = work / request.param
    cfg = work / "coupled.yaml"
    _write_yaml(cfg, mesh, str(outdir))
    launcher = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    proc = subprocess.run([*launcher, str(np_procs), str(executable), "--config", str(cfg)],
                          capture_output=True, text=True, timeout=sim_timeout(300),
                          cwd=work)
    assert proc.returncode == 0, f"semsws failed\n{proc.stdout}\n{proc.stderr}"
    return outdir


@pytest.mark.parametrize("side,field", [("fluid", "PS"), ("solid", "VEL")])
def test_gmt_snapshots_are_written(coupled_run, side, field):
    gmt = coupled_run / "vis" / side / "wavefield" / "gmt"
    frames = sorted(gmt.glob(f"{field}*_{INTERVAL:06d}.xyz"))
    assert frames, f"no {field} GMT snapshot under {gmt}"
    assert all(f.stat().st_size > 0 for f in frames)
    assert (gmt / "grid_info.txt").is_file()


@pytest.mark.parametrize("side,field", [("fluid", "p"), ("solid", "v")])
def test_glvis_snapshots_are_written(coupled_run, side, field):
    """The fields asked for, PS and VEL; it wrote the displacement whatever
    `fields` said."""
    glvis = coupled_run / "vis" / side / "wavefield" / "glvis"
    # One file per rank (MFEM's parallel format): <name>.gf.<rank>.
    found = sorted(glvis.glob(f"*{INTERVAL:06d}.gf.*"))
    assert found, f"no GLVis snapshot under {glvis}"
    assert all(f.name.startswith(f"{field}_") for f in found), found


def test_the_parent_mesh_is_saved(coupled_run):
    """vis.mesh, which a coupled run did not read."""
    assert (coupled_run / "vis" / "mesh.mesh").read_text().startswith("MFEM mesh")


@pytest.mark.parametrize("side", ["fluid", "solid"])
def test_material_snapshot_is_written(coupled_run, side):
    found = list((coupled_run / "vis" / side).rglob("vp*"))
    assert found, f"no material output under {coupled_run / 'vis' / side}"


def test_pressure_snapshot_is_the_recorded_pressure(coupled_run, solver_precision):
    """The PS snapshot is P = -phi_tt, the field the PS station records. It
    was the solver's unknown phi -- two time integrals and a sign away from
    the seismogram of the same run. A station on a grid node, where the
    snapshot needs no interpolation, against the snapshot at that node (the
    record's last sample is step NT - 1, so the first snapshot)."""
    import numpy as np
    step = INTERVAL
    grid = np.loadtxt(coupled_run / "vis" / "fluid" / "wavefield" / "gmt"
                      / f"PS_0000_{step:06d}.xyz")
    node = np.argmin(np.hypot(grid[:, 0] - PX, grid[:, 1] - PY))
    assert np.hypot(grid[node, 0] - PX, grid[node, 1] - PY) < 1e-3
    # Named by the shot id (sources.shot_id, 0 here), as the snapshot is.
    trace = np.loadtxt(coupled_run / "P01_0000.p")
    row = np.argmin(np.abs(trace[:, 0] - step * DT))
    assert abs(trace[row, 0] - step * DT) < 1e-3 * DT
    snap, rec = grid[node, 2], trace[row, 1]
    print(f"\nstep {step}: snapshot {snap:+.6e}, station {rec:+.6e}")
    assert rec != 0.0
    # The snapshot is written with 9 significant digits.
    assert snap == pytest.approx(rec, rel=1e-5 if solver_precision == "single" else 1e-7)
