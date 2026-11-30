# SPDX-License-Identifier: GPL-3.0-or-later
"""S6b — the 3D `cc_pair` sensitivity kernel against finite differences.

The 2D companion (`test_cc_kernel_fd.py`) states why this comparison is built
the way it is; that reasoning is not repeated here. What 3D adds:

- **The full strain contraction.** `IsotropicElasticSensitivity3D` accumulates
  `ε(u):ε(λ*)` with three shear terms (`exy`, `exz`, `eyz`) and needs all nine
  rows of `invJ`. 2D reaches none of `exz`, `eyz` or the z rows, so a sign or an
  index slip confined to them survives the 2D check untouched. `vp_offz` is the
  probe aimed at it: a bump displaced along z only.

- **A tilted source.** With a vertical force and stations strung along x the y
  component is nearly dead, and the pairs built on it contribute nothing. The
  direction below is a unit vector with no zero component, which puts all three
  displacement components within a factor of ~3 of each other at R0001.

- **Two declared shapes for one layout.** `semsws_export_model` packs a 3D model
  as a 2D `MaterialField` of (ne, ngll³, 1) while the kernels write a true
  `MaterialField3D`. Same flat data, same ordering, different declared shape —
  `field_dot` reads both through `LoadFieldFlatBP` for exactly this reason. If
  that regresses, this test fails at the `field_dot` call, not in the ratio.

The ρ probe is the one this file exists for. `IsotropicElasticSensitivity3D` got
`dJ/dρ = K_ρ + (λ/ρ)·K_λ + (μ/ρ)·K_μ` with no coverage of its own.

The source frequency is set by the *shear* wavelength, which is the one thing
that cannot be inherited from 2D. At the 20 Hz the 2D module uses, Vs = 1732 m/s
gives an 87 m shear wavelength — under one 100 m element, about 2.6 GLL points.
The check still closes for Vp and ρ there (both within 0.6%) but the Vs ratio
comes out at 1.055: the adjoint gap is first order in dt with a constant set by
how well the wavefield is resolved, and Vs is by far the worst-resolved channel.
That is a property of the discretisation and not of the kernel — it is exactly
proportional to dt (halving dt halves it) and independent of the bump amplitude
over a 4x sweep. 12 Hz gives a 144 m shear wavelength, ~4.3 GLL points, and all
five probes then land inside 0.7%. Anyone shortening the record or raising the
frequency should expect the Vs probe to be the first to go.

Runtime is roughly 8x the 2D module — one `mode: inversion` sweep per rank count
plus two `misfit_only` runs per probe, on 1440 hexes at order 3. That is the
reason the probe list is five entries and not more.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

NT = 1600
DT = 2.5e-4
SPACE_DIM = 3
SHOT_ID = 0

VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0

# Mesh and source. Kept as module constants rather than inlined so the geometry
# and frequency can be varied without touching the body of the test.
MESH_ORIGIN = (0.0, 0.0, 0.0)
MESH_SIZE = (1200.0, 1200.0, 1000.0)
MESH_ELEMENTS = (12, 12, 10)
MAX_FREQ = 15.0
ABSORBING_SIDES: list[str] = []
ABSORBING_THICKNESS = 300.0

# Every source and receiver coordinate sits mid-element (element size 100 m), so
# the solver's "Source is on element boundary. Nudging inward" path is never
# taken. The direction is a unit vector with no zero component: a vertical force
# leaves the y component of a station strung along x essentially unexcited, and
# the pairs built on it would then measure nothing. f0 is set by the shear
# wavelength — see the module docstring.
SRC_POS = (350.0, 650.0, 550.0)
SRC_DIR = (0.267, 0.535, -0.802)
SRC_F0 = 12.0
SRC_T0 = 0.10

# Model grid: fine enough that the bump below is well resolved by the trilinear
# interpolation onto GLL nodes (element size is 100 m).
GRID_N = (49, 49, 41)
GRID_D = 25.0

STATIONS = {"R0001": (550.0, 650.0, 550.0), "R0002": (950.0, 650.0, 550.0)}
# All three components of both stations, so every component of the adjoint
# source is driven; every endpoint is referenced by a pair.
ENDPOINTS = [("R0001", 0), ("R0001", 1), ("R0001", 2),
             ("R0002", 0), ("R0002", 1), ("R0002", 2)]
PAIRS = [(0, 3), (1, 4), (2, 5), (0, 5)]

# Probe bumps: centre, width, which parameter, and peak amplitude. Centres sit
# in the illuminated region between the source at (350, 650, 550) and the two
# stations, well clear of the domain edges.
BUMP_SIGMA = 150.0
PROBES = [
    ("vp_mid", "vp", (600.0, 650.0, 550.0), 3.0),
    ("vp_off", "vp", (700.0, 770.0, 550.0), 3.0),
    ("vp_offz", "vp", (600.0, 650.0, 700.0), 3.0),
    ("vs_mid", "vs", (600.0, 650.0, 550.0), 2.0),
    ("rho_mid", "rho", (600.0, 650.0, 550.0), 3.0),
]

# Ratio FD / DOT_WEIGHTED. As in 2D, what is left after the taper is switched
# off is the gap between the *continuous* adjoint this code discretises and the
# exact adjoint of the discrete forward operator, and it is first order in dt.
# Measured here: Vp 0.1%, Vs 0.7%, rho 0.6%, identical at one and two ranks.
RTOL = 3e-2


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path, cc_rows: np.ndarray | None = None) -> None:
    """A cc_pair file with no traces. `cc_rows` defaults to an all-zero
    observed CC, which makes the residual the whole modelled correlation."""
    n_lag = 2 * NT - 1
    rows = np.zeros((len(PAIRS), n_lag)) if cc_rows is None else cc_rows
    ref = [(e[0], "DISP", "xyz"[e[1]]) for e in ENDPOINTS]
    write_observation(path, dt=DT, nt=NT, dim=SPACE_DIM, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": SRC_POS, "f": SRC_DIR,
                                "stf": 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS,
                      cc=([(ref[a], ref[b]) for a, b in PAIRS], np.asarray(rows, float),
                          -(NT - 1) * DT))


def _bump(param: str, centre: tuple[float, float, float],
          amp: float, scale: float = 1.0) -> np.ndarray:
    """A Gaussian bump on the (vp, vs, rho) grid, additive on one parameter.

    `scale` widens the perturbation for a single-precision build, where the
    double-tuned `amp` is below the step at which the two misfits still
    differ by more than rounding noise; it is 1 in double. See the
    fd_bump_scale fixture in test/conftest.py.
    """
    nx, ny, nz = GRID_N
    ax = np.arange(nx) * GRID_D
    ay = np.arange(ny) * GRID_D
    az = np.arange(nz) * GRID_D
    # z slowest, x fastest, matching the file order below.
    gz, gy, gx = np.meshgrid(az, ay, ax, indexing="ij")
    r2 = ((gx - centre[0]) ** 2 + (gy - centre[1]) ** 2
          + (gz - centre[2]) ** 2)
    b = scale * amp * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2))
    d = np.zeros((nx * ny * nz, 3))
    d[:, {"vp": 0, "vs": 1, "rho": 2}[param]] = b.reshape(-1)
    return d


def _write_grid_model(path: Path, delta: np.ndarray | None = None) -> None:
    """Grid material file: a `columns` header naming the columns, then one
    `x y z vp vs rho` per point. Every row carries its own coordinates, so the
    row order is free; it stays x fastest then y then z, matching `_bump`."""
    nx, ny, nz = GRID_N
    vals = np.tile(np.array([VP0, VS0, RHO0]), (nx * ny * nz, 1))
    if delta is not None:
        vals = vals + delta
    gz, gy, gx = np.meshgrid(np.arange(nz) * GRID_D, np.arange(ny) * GRID_D,
                             np.arange(nx) * GRID_D, indexing="ij")
    rows = np.column_stack((gx.reshape(-1), gy.reshape(-1), gz.reshape(-1),
                            vals))
    with path.open("w") as fh:
        fh.write("columns x y z vp vs rho\n")
        # ~120k rows rewritten once per probe per sign, so this is savetxt and
        # not a Python join.
        np.savetxt(fh, rows, fmt="%.12g")


def _config(path: Path, bundle: Path, model: Path, outdir: Path,
            kernel_dir: Path, mode: str, device: str) -> Path:
    cfg = {
        "name": "cc kernel fd 3d",
        "simulation": {"scaling": scaling_mode(),
            "dimension": 3,
            "order": 3,
            "dt": DT,
            "mode": mode,
            "directory": str(outdir),
            "log_interval": 100000,
        },
        "mesh": {
            "type": "internal",
            "origin": list(MESH_ORIGIN),
            "size": list(MESH_SIZE),
            "elements": list(MESH_ELEMENTS),
            "max_freq": MAX_FREQ,
            "ppw": 3.0,
        },
        "material": {
            "type": "isotropic_elastic",
            "format": "grid",
            "file": str(model),
            "attenuation": {"enabled": False},
        },
        "boundary": {"absorbing": {"sides": list(ABSORBING_SIDES),
                                   "thickness": ABSORBING_THICKNESS,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "inversion": {
            "misfit_type": "cc_pair",
            "kernel_directory": str(kernel_dir),
            "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
            # The end taper is not reflected in J, so while it is on the kernel
            # is the gradient of a slightly different functional and this
            # comparison cannot close.
            "adjoint_taper": {"enabled": False},
            # J is 7.5e-26 in SI here, and the kernels smaller still: below
            # the smallest float, so a single build wrote them as zeros and
            # partial underflow left the ratio at a steady 0.205. The driver
            # scales J to order one from the observed data
            # (inversion.misfit_scale); this sets the same order by hand.
            "misfit_scale": 1.0e25,
        },
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH; pass --mpi-cmd or add it")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


from sem_tools import tool_path as _tool, scaling_mode
from conftest import write_observation, sim_timeout  # noqa: E402



def _misfit(kernel_dir: Path) -> float:
    f = kernel_dir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert f.exists(), f"no misfit file; ls={list(kernel_dir.iterdir())}"
    return float(f.read_text().strip())


def _read_dots(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = float(v)
    return out


@pytest.fixture(scope="module", params=[1, 2], ids=["np1", "np2"])
def base_run(request, tmp_path_factory, executable, mpi_cmd, device_type):
    """One `mode: inversion` run on the unperturbed model, plus its exported
    model. Module-scoped: every probe reuses the same kernel.

    Run at one and two ranks. Two is not redundant: the kernel is accumulated
    on each rank's own elements and `field_dot` reduces across ranks, so a
    partitioning or reduction mistake shows up only here. Every tool in the
    chain is launched at the same rank count as the solver, because the .bp
    files carry that partition.
    """
    root = tmp_path_factory.mktemp("cc_kernel_fd_3d")
    nprocs = request.param

    bundle = root / "bundle.h5"
    _write_bundle(bundle)

    model = root / "model_base.txt"
    _write_grid_model(model)

    kernel_dir = root / "kernels"
    outdir = root / "out"
    kernel_dir.mkdir()
    outdir.mkdir()
    cfg = _config(root / "config_base.yaml", bundle, model, outdir,
                  kernel_dir, "inversion", device_type)

    _launch(executable, ["--config", str(cfg)], mpi_cmd, nprocs)

    kernels = {p: kernel_dir / f"kernel_{p}_src{SHOT_ID:03d}.bp"
               for p in ("vp", "vs", "rho")}
    for p, k in kernels.items():
        assert k.exists(), (f"no {p} kernel; kernel_dir contains "
                            f"{[q.name for q in kernel_dir.iterdir()]}")

    # The model as the solver interpolated it, and its negation, so a probe's
    # perturbation is one `sum_kernels` away.
    export = _tool(executable, "semsws_export_model")
    base_export = root / "export_base"
    base_export.mkdir()
    _launch(export, ["--config", str(cfg), "--output-dir", str(base_export)],
            mpi_cmd, nprocs)

    scale = _tool(executable, "scale_field")
    neg = {}
    for p in ("vp", "vs", "rho"):
        neg[p] = root / f"neg_{p}.bp"
        _launch(scale, ["--input", str(base_export / f"{p}.bp"),
                        "--output", str(neg[p]), "--scale", "-1"],
                mpi_cmd, nprocs)

    return {
        "root": root, "bundle": bundle, "cfg": cfg, "nprocs": nprocs,
        "kernels": kernels, "neg": neg,
        "misfit0": _misfit(kernel_dir),
    }


@pytest.mark.parametrize("probe", PROBES, ids=[p[0] for p in PROBES])
def test_cc_kernel_matches_finite_difference(base_run, executable, mpi_cmd,
                                             device_type, probe,
                                             fd_bump_scale,
        fd_rtol_floor,
        solver_precision):
    name, param, centre, amp = probe
    root = base_run["root"]
    nprocs = base_run["nprocs"]
    work = root / name
    work.mkdir()

    delta = _bump(param, centre, amp, fd_bump_scale)

    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        model = work / f"model_{tag}.txt"
        _write_grid_model(model, sign * delta)
        kdir = work / f"kernels_{tag}"
        odir = work / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(work / f"config_{tag}.yaml", base_run["bundle"], model,
                      odir, kdir, "misfit_only", device_type)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, nprocs)
        misfits[tag] = _misfit(kdir)
        if tag == "plus":
            plus_cfg = cfg

    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    # δm as the solver saw it: interpolate(m0 + δ) − interpolate(m0).
    export_plus = work / "export_plus"
    export_plus.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(plus_cfg), "--output-dir", str(export_plus)],
            mpi_cmd, nprocs)

    dm = work / f"d{param}.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(base_run["cfg"]),
             "--inputs", f"{export_plus / f'{param}.bp'},{base_run['neg'][param]}",
             "--output", str(dm)],
            mpi_cmd, nprocs)

    dot_file = work / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(base_run["cfg"]),
             "--a", str(base_run["kernels"][param]),
             "--b", str(dm),
             "--output", str(dot_file)],
            mpi_cmd, nprocs)
    dots = _read_dots(dot_file)

    # The finite difference must be resolvable: if the perturbation moved J by
    # less than the misfit file's own precision, any agreement below is noise.
    assert abs(fd) > 1e-9 * abs(base_run["misfit0"]), (
        f"perturbation too small to measure: J0={base_run['misfit0']:.6e}, "
        f"J+={misfits['plus']:.12e}, J-={misfits['minus']:.12e}"
    )

    ratio_w = fd / dots["DOT_WEIGHTED"]
    ratio_p = fd / dots["DOT"]

    # Reported on every run, not only on failure: the ratio's distance
    # from 1 is the discrete-adjoint gap and shrinks with dt, so the
    # number is worth seeing when the geometry or dt is changed.
    print(f"\n{name}: FD={fd:+.6e} weighted={dots['DOT_WEIGHTED']:+.6e} "
          f"ratio={ratio_w:.6f} (plain ratio {ratio_p:.3e})")

    assert abs(ratio_w - 1.0) < RTOL + fd_rtol_floor, (
        f"{name}: adjoint kernel disagrees with the finite difference.\n"
        f"  FD           = {fd:.12e}\n"
        f"  DOT_WEIGHTED = {dots['DOT_WEIGHTED']:.12e}  (ratio {ratio_w:.6f})\n"
        f"  DOT          = {dots['DOT']:.12e}  (ratio {ratio_p:.6e})\n"
        f"  J0={base_run['misfit0']:.12e} J+={misfits['plus']:.12e} "
        f"J-={misfits['minus']:.12e}"
    )

    # The measure convention is identified, not assumed: the unweighted sum
    # must not also match, or the test would not distinguish the two.
    assert abs(ratio_p - 1.0) > 10 * RTOL, (
        f"{name}: the unweighted sum matches the finite difference too "
        f"(ratio {ratio_p:.6f}); this test cannot tell the two measure "
        f"conventions apart."
    )
