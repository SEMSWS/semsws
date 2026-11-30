# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: born` linearises a coupled run with an anisotropic solid.

test_born_linearisation_2d.py with a tilted transversely isotropic rock in
Thomsen's parameters. With the model m and the perturbation v = 2 % of every
solid parameter (vp0, vs0, epsilon, delta, tilt and rho), the born run records the
background s(m) and J v at the same stations, and forward runs at m + h v give
s(m + h v). For a correct derivative

    e(h) = || s(m + h v) - s(m) - h J v ||

falls as h^2: halving h divides it by four. A J v that is right in shape but
wrong in amplitude, sign or time alignment leaves an O(h) term, and the ratio
goes to two. The background of the born run must also be the forward run
itself, bit for bit: the scattered state is carried next to it and must not
touch it.

The Born source is J dp: the parameterization's Jacobian, taken where the
kernels take it, times the perturbation of each parameter.

The geometry is the 2D smoke test's: solid over fluid, a force in the solid,
stations in the solid (the solid's own scattered field) and none in the fluid.
"""

from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pytest

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "consistency"))
from sem_tools import station_traces  # noqa: E402

from mesher_probe import fluid_over_solid
from conftest import sim_timeout  # noqa: E402

#: The device the generated configs run on (--device), set once per module.
DEVICE = "cpu"


@pytest.fixture(scope="module", autouse=True)
def _device(device_type):
    global DEVICE
    DEVICE = device_type


LX, LZ = 1200.0, 800.0
VP_FLUID, RHO_FLUID = 1500.0, 1000.0
ROCK = dict(vp0=3000.0, vs0=1732.0, epsilon=0.15, delta=0.05, tilt=30.0, rho=2500.0)
PERT = 0.02
FREQ, DELAY = 10.0, 0.1
DT, NT = 2.0e-4, 1200
SOURCE_XY = (600.0, 600.0)
STATIONS = [(300.0, 700.0), (600.0, 500.0), (900.0, 650.0), (450.0, 420.0)]


def _yaml(path: Path, *, mode: str, scale: float, born: dict | None = None) -> None:
    born_block = ""
    if born:
        born_block = "born:\n" + "".join(f"  {k}: {v}\n" for k, v in born.items())
    rock = "".join(f"    {k}: {v * scale!r}\n" for k, v in ROCK.items())
    stations = "".join(
        f"    - name: \"R{i + 1:02d}\"\n      location: [{x}, {y}]\n"
        for i, (x, y) in enumerate(STATIONS))
    path.write_text(textwrap.dedent(f"""\
        name: "born linearisation 2D anisotropic"
        simulation:
          dimension: 2
          order: 4
          dt: {DT}
          steps: {NT}
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
          mode: {mode}
        mesh:
          type: external
          file: probe.msh
          max_freq: {FREQ * 2.0}
          ppw: 5.0
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: constant
            vp: {VP_FLUID}
            rho: {RHO_FLUID}
          solid:
            attribute: 2
            type: anisotropic_elastic
            parameterization: thomsen
            format: constant
        """) + rock + textwrap.dedent(f"""\
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: [outer]
        sources:
          list:
            - id: 1
              name: "solid-force-y"
              type: "force"
              location: [{SOURCE_XY[0]}, {SOURCE_XY[1]}]
              direction: [0.0, -1.0]
              wavelet:
                type: ricker
                frequency: {FREQ}
                delay: {DELAY}
                amplitude: 1.0e9
        receivers:
          output:
            formats: [hdf5]
            filename: "rcv"
          type: [VEL]
          list:
        """) + stations + f"device:\n  type: {DEVICE}\n" + born_block)


def _run(exe: Path, cfg: Path, np_procs: int, mpi_cmd: str, *extra: str) -> None:
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    proc = subprocess.run([*launch, str(np_procs), str(exe), *extra, "--config", str(cfg)]
                          if not extra else
                          [*launch, str(np_procs), str(exe), *extra],
                          capture_output=True, text=True, timeout=sim_timeout(300),
                          cwd=cfg.parent)
    assert proc.returncode == 0, f"{exe.name} failed:\n{proc.stdout}\n{proc.stderr}"


def _traces(path: Path) -> np.ndarray:
    return np.stack([v for _, v in sorted(station_traces(path, ["VEL"]).items())])


def _one(outdir: Path, stem: str) -> Path:
    found = sorted(outdir.glob(f"{stem}*.h5"))
    assert len(found) == 1, f"expected one {stem}*.h5 in {outdir}: {found}"
    return found[0]


@pytest.fixture(scope="module")
def born_runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    exe = find_binary(build_dir, "semsws")
    export = find_binary(build_dir, "semsws_export_model")
    np_procs = int(request.config.getoption("--np"))
    keep = bool(request.config.getoption("--keep-results"))
    work = tmp_path_factory.mktemp("born_2d_aniso")
    mesh = fluid_over_solid(build_dir, work, "born_2d_aniso", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _yaml(d / "run.yaml", **kw)
        return d

    # The perturbation as fields: the model itself exported at PERT times
    # its values, with the fluid half zeroed -- the forward runs at m + h v
    # scale the solid only, and the born run perturbs the fluid as well when
    # its fields say so.
    pert = case("pert", mode="forward", scale=PERT)
    _run(export, pert / "run.yaml", np_procs, mpi_cmd,
         "-config", str(pert / "run.yaml"), "-out", str(pert / "bp"))
    mask = find_binary(build_dir, "mask")
    for f in ROCK:
        _run(mask, pert / "run.yaml", np_procs, mpi_cmd,
             "--config", str(pert / "run.yaml"), "--input", str(pert / "bp" / f"{f}.bp"),
             "--output", str(pert / f"d{f}.bp"), "--no-sponge", "--freeze-attr", "1")
    born = case("born", mode="born", scale=1.0,
                born={f"d{f}": pert / f"d{f}.bp" for f in ROCK})
    _run(exe, born / "run.yaml", np_procs, mpi_cmd)
    runs = {"born": born}
    for h in (1.0, 0.5, 0.25):
        runs[h] = case(f"h{h}", mode="forward", scale=1.0 + h * PERT)
        _run(exe, runs[h] / "run.yaml", np_procs, mpi_cmd)
    runs["fwd"] = case("fwd", mode="forward", scale=1.0)
    _run(exe, runs["fwd"] / "run.yaml", np_procs, mpi_cmd)
    yield runs
    if keep:
        print(f"\n[--keep-results] born workspace retained: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)


def test_born_residual_falls_as_h_squared(born_runs) -> None:
    out = born_runs["born"] / "out"
    s0 = _traces(_one(out, "rcv_solid"))
    jv = _traces(_one(out, "rcv_born_solid"))
    assert np.linalg.norm(jv) > 0.0, "J v is identically zero"
    err = {}
    for h in (1.0, 0.5, 0.25):
        sh = _traces(_one(born_runs[h] / "out", "rcv_solid"))
        err[h] = np.linalg.norm(sh - s0 - h * jv)
    r1, r2 = err[1.0] / err[0.5], err[0.5] / err[0.25]
    print(f"\nanisotropic coupled Born: e(h) {err}, ratios {r1:.3f} {r2:.3f}")
    # Second order: ratios near 4. A first-order error would give 2.
    assert 3.3 < r1 < 4.7 and 3.3 < r2 < 4.7, (err, r1, r2)


def test_born_background_is_the_forward_run(born_runs, device_type) -> None:
    """Bit for bit on the CPU. On a GPU the stiffness is gathered by atomic
    additions, ordered afresh each run, so two runs of the same forward
    differ by rounding (about 1.5e-5 of the largest sample in single
    precision over 300 steps). 1e-4 clears that and stays far inside
    what a dropped term or a field left on the host costs, O(1)."""
    a = _traces(_one(born_runs["born"] / "out", "rcv_solid"))
    b = _traces(_one(born_runs["fwd"] / "out", "rcv_solid"))
    if device_type == "cpu":
        np.testing.assert_array_equal(a, b)
        return
    rel = float(np.abs(a - b).max() / np.abs(b).max())
    print(f"\nBorn background vs forward on {device_type}: {rel:.2e}")
    assert rel < 1e-4, rel
