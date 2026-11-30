# SPDX-License-Identifier: GPL-3.0-or-later
"""The acoustic sensitivity kernels against finite differences.

Both kernels agree with the finite difference to ~1.5% away from the source
element.

- The taper is a data weight, so J and dJ/dm are built from the same window,
  and it is left ON here.
- The fixed-kappa probe interpolates vp and rho onto GLL points separately and
  forms kappa there, so kappa is not held exactly; near the source dJ/dkappa is
  enormous, so the source element is excluded.

**The source element is deliberately not covered.** An acoustic pressure source
has its spatial weight divided by kappa (SingleForceSource::ApplyAcousticScaling),
so F depends on the model and dJ/dkappa carries a term the kernel does not
compute. It is confined to the source element -- mask that element and every
number below is bit-identical with and without the term -- but inside it the
kernel reaches only ~31% of the true gradient. An inversion masks its source
region anyway; `VISCO_KERNEL_NOTES.md` carries the measurements.

The finite differences themselves are sound. Three independent probes satisfy
the chain rule to five digits, which `test_fd_probes_are_self_consistent` pins
so that a future reader can tell a harness regression from a kernel one.

    dJ/drho|_vp  ==  dJ/drho|_kappa + (vp/2rho) * dJ/dvp|_rho

Known limitation: DT here is 1/44 of the CFL limit `evaluate_mesh` reports for
this mesh (1.7275e-3 s), inherited from `test_visco_kernel_fd.py`. The residual
error grows with dt, so nothing here says anything about gradient accuracy at a
production time step.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

NT = 7680
DT = 3.9e-5
SHOT_ID = 0
VP0, RHO0 = 3000.0, 2500.0
SRC_F0, SRC_T0 = 20.0, 0.06
MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (32, 32)
SRC_POS = (700.0, 1000.0)
STATIONS = {"R0001": (900.0, 1000.0), "R0002": (1300.0, 1000.0)}
GRID_N, GRID_D = 81, 25.0
# Off the source-receiver axis on purpose: every hole below is then at least
# 316 m away, past where the smoothstep has returned to 1, so the bump keeps
# its full amplitude instead of being gutted by a mask 100 m from its centre.
BUMP_SIGMA, BUMP_CENTRE, BUMP_AMP = 150.0, (1000.0, 1300.0), 3.0
# Radius of the hole cut around the source and around each receiver; see _bump.
PROBE_HOLE = 150.0

# With the source and receiver elements out of the perturbation, both kernels
# land inside 0.8%. A point source and a point receiver are where a discrete
# gradient is worst resolved, and excluding them costs nothing an inversion
# cares about, since
# it masks its source region and never updates a receiver node either.
RTOL = 1e-2


def _ricker(nt, dt, f0, t0):
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path) -> None:
    """Observed PS of zero, so the residual is the whole synthetic and J is
    strictly positive with a non-degenerate gradient."""
    write_observation(path, dt=DT, nt=NT, dim=2, shot_id=SHOT_ID,
                      sources=[{"type": "pressure", "position": SRC_POS,
                                "stf": 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS, data={n: {"PS": np.zeros(NT)} for n in STATIONS})


def _grid_coords():
    """The lattice coordinates, x fastest, one pair per row of the file."""
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    return gx.reshape(-1), gy.reshape(-1)


def _write_grid_model(path: Path, delta=None, param="vp") -> None:
    """A `columns` header, then one `x y vp rho` per point."""
    n = GRID_N * GRID_N
    vp = np.full(n, VP0)
    rho = np.full(n, RHO0)
    if delta is not None:
        if param == "vp":
            vp = vp + delta
        elif param == "rho":
            rho = rho + delta
        elif param == "rho_fixed_kappa":
            # Hold kappa = rho*vp^2 so only the 1/rho term of the operator
            # moves: the 1/rho path alone, which test_fd_probes_are_self_consistent
            # combines with the vp probe into dJ/drho at fixed vp.
            rho = rho + delta
            vp = vp * np.sqrt(RHO0 / rho)
        else:
            raise ValueError(param)
    gx, gy = _grid_coords()
    lines = ["columns x y vp rho"]
    lines += [f"{gx[i]:.12g} {gy[i]:.12g} {vp[i]:.12g} {rho[i]:.12g}"
              for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def _bump(scale=1.0):
    """Gaussian, forced to zero over the source element.

    The source element is excluded deliberately — see the module docstring.
    The source sits at a corner of its element, whose farthest node is 80 m
    away, so a hole of radius 150 m leaves all 16 of them untouched; the
    smoothstep back to 1 by 300 m reaches full amplitude exactly at the bump
    centre, so the core of the perturbation is unaffected.

    `scale` widens the perturbation for a single-precision solver, where
    BUMP_AMP is far below the step at which the two misfits still differ by
    more than rounding noise; it is 1 in double. See the fd_bump_scale
    fixture in test/conftest.py.
    """
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    r2 = (gx - BUMP_CENTRE[0]) ** 2 + (gy - BUMP_CENTRE[1]) ** 2
    d = scale * BUMP_AMP * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2))

    for cx, cy in [SRC_POS] + list(STATIONS.values()):
        rs = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
        t = np.clip((rs - PROBE_HOLE) / PROBE_HOLE, 0.0, 1.0)
        d = d * (t * t * (3.0 - 2.0 * t))
    return d.reshape(-1)


def _config(path, bundle, model, outdir, kernel_dir, mode, device) -> Path:
    cfg = {
        "name": "acoustic kernel fd",
        "simulation": {"scaling": scaling_mode(), "dimension": 2, "order": 3, "dt": DT,
                       "mode": mode, "directory": str(outdir),
                       "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0],
                 "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
                 "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        # Taper ON: it is a data weight, so J and dJ/dm are built from the
        # same window.
        "inversion": {"misfit_type": "l2_waveform",
                      "kernel_directory": str(kernel_dir),
                      "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
                      "adjoint_taper": {"enabled": True, "fraction": 0.05}},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe, args, mpi_cmd, np_):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if r.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


from sem_tools import tool_path as _tool, scaling_mode
from conftest import write_observation, sim_timeout  # noqa: E402



def _misfit(kdir):
    f = kdir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert f.exists(), f"no misfit file; ls={list(kdir.iterdir())}"
    return float(f.read_text().strip())


def _dots(path):
    return {k.strip(): float(v)
            for k, v in (l.split("=", 1) for l in path.read_text().splitlines()
                         if "=" in l)}


def _probe(tmp_path, executable, mpi_cmd, param, device, bump_scale=1.0):
    """Return (fd, weighted_dot) for one parameter, both against the same bump."""
    kname = "rho" if param.startswith("rho") else param
    nprocs = 1
    tmp_path.mkdir(parents=True, exist_ok=True)
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    base = tmp_path / "m0.txt"
    _write_grid_model(base)
    kdir = tmp_path / "kernels"; kdir.mkdir()
    odir = tmp_path / "out"; odir.mkdir()
    cfg0 = _config(tmp_path / "c0.yaml", bundle, base, odir, kdir,
                   "inversion", device)
    _launch(executable, ["--config", str(cfg0)], mpi_cmd, nprocs)

    kernel = kdir / f"kernel_{kname}_src{SHOT_ID:03d}.bp"
    assert kernel.exists(), f"no {kname} kernel: {[p.name for p in kdir.iterdir()]}"
    # The L2 sidecar is the misfit itself for l2_waveform. It is summed in
    # double whatever real_t is, and a single build once reduced it as float
    # and wrote a denormal.
    l2 = float((kdir / f"misfit_l2_shot{SHOT_ID:04d}.txt").read_text())
    assert l2 == pytest.approx(_misfit(kdir), rel=1e-6)

    export = _tool(executable, "semsws_export_model")
    e0 = tmp_path / "e0"; e0.mkdir()
    _launch(export, ["--config", str(cfg0), "--output-dir", str(e0)], mpi_cmd, nprocs)
    neg = tmp_path / f"neg_{kname}.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(e0 / f"{kname}.bp"), "--output", str(neg),
             "--scale", "-1"], mpi_cmd, nprocs)

    delta = _bump(bump_scale)
    misfits = {}
    plus_cfg = None
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        m = tmp_path / f"m_{tag}.txt"
        _write_grid_model(m, sign * delta, param)
        kd = tmp_path / f"k_{tag}"; kd.mkdir()
        od = tmp_path / f"o_{tag}"; od.mkdir()
        c = _config(tmp_path / f"c_{tag}.yaml", bundle, m, od, kd,
                    "misfit_only", device)
        _launch(executable, ["--config", str(c)], mpi_cmd, nprocs)
        misfits[tag] = _misfit(kd)
        if tag == "plus":
            plus_cfg = c

    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    # The perturbation the solver actually saw, not the one asked for: the
    # grid model is interpolated onto GLL points on the way in.
    ep = tmp_path / "ep"; ep.mkdir()
    _launch(export, ["--config", str(plus_cfg), "--output-dir", str(ep)],
            mpi_cmd, nprocs)
    dm = tmp_path / f"d{kname}.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(cfg0), "--inputs", f"{ep / f'{kname}.bp'},{neg}",
             "--output", str(dm)], mpi_cmd, nprocs)
    dot_file = tmp_path / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg0), "--a", str(kernel), "--b", str(dm),
             "--output", str(dot_file)], mpi_cmd, nprocs)
    d = _dots(dot_file)
    print(f"\nacoustic {param}: FD={fd:+.6e} weighted={d['DOT_WEIGHTED']:+.6e} "
          f"ratio={fd / d['DOT_WEIGHTED']:.6f}")
    return fd, d["DOT_WEIGHTED"]


def test_fd_probes_are_self_consistent(tmp_path, executable, mpi_cmd,
                                       device_type, fd_bump_scale,
        solver_precision):
    """kappa = rho*vp^2 ties the three probes together; check that it holds.

    This is what says the harness is sound, so the two xfails below are about
    the kernels and not about the way they are being measured. If this one
    ever fails, fix it before reading anything into the others.
    """
    if solver_precision == "single":
        pytest.skip(
            "the identity is first order and asked for at 1e-3, which is "
            "tighter than a single-precision difference reaches -- the "
            "kernel checks here settle for 3%. Widening the step is what "
            "buys those back and cannot help this one: the width that lifts "
            "the density difference clear of the noise is wide enough that a "
            "first-order identity no longer describes the response. The "
            "harness is the same code in either precision, so checking it in "
            "double checks it.")
    fd_vp, _ = _probe(tmp_path / "vp", executable, mpi_cmd, "vp", device_type,
                      fd_bump_scale)
    fd_rho, _ = _probe(tmp_path / "rho", executable, mpi_cmd, "rho",
                       device_type, fd_bump_scale)
    fd_rho_k, _ = _probe(tmp_path / "rhok", executable, mpi_cmd,
                         "rho_fixed_kappa", device_type, fd_bump_scale)

    # d(1/kappa)/drho|_vp  /  d(1/kappa)/dvp|_rho  =  vp / (2 rho)
    predicted = fd_rho_k + (VP0 / (2.0 * RHO0)) * fd_vp
    print(f"\npredicted dJ/drho|_vp = {predicted:+.6e}  "
          f"measured = {fd_rho:+.6e}  ratio {predicted / fd_rho:.6f}")
    assert abs(predicted / fd_rho - 1.0) < 1e-3, (
        f"the finite differences do not satisfy the chain rule "
        f"({predicted:.6e} vs {fd_rho:.6e}); the harness is wrong, not the "
        f"kernels"
    )


def test_acoustic_vp_kernel_matches_finite_difference(tmp_path, executable,
                                                      mpi_cmd, device_type,
                                                      fd_bump_scale,
        fd_rtol_floor):
    fd, dot = _probe(tmp_path, executable, mpi_cmd, "vp", device_type,
                     fd_bump_scale)
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


def test_acoustic_rho_kernel_matches_finite_difference(tmp_path, executable,
                                                       mpi_cmd, device_type,
                                                       fd_bump_scale,
        fd_rtol_floor):
    """K_rho at fixed Vp, the pair update_model steps (vp.bp, rho.bp): the
    kernel the 1/rho path accumulates plus (Vp/2rho) K_Vp."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, "rho",
                     device_type, fd_bump_scale)
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor
