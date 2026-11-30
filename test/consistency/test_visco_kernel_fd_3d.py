# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the 3D moduli kernels the gradient when attenuation is on?

The 2D companion (`test_visco_kernel_fd.py`) states why the comparison is built
this way -- zero observed traces so the residual is the whole synthetic, the end
taper off so the adjoint source is exactly -dJ/dm, `delta-m` taken from two
`semsws_export_model` outputs so it is what the solver actually interpolated,
and an elastic control running the identical harness so attenuation is the only
variable. `rho` is parametrised for the same reason it is there: `rho` at
Q = 20 is the case that sees the density chain rule, and `rho` at Q = 0 cannot.

The 3D kernel carries the SLS memory term derived from the 3D stress (the
volumetric weight is 2/3 and the deviatoric diagonals cross;
IsotropicElasticSensitivity3D.cpp), and the Save-time coefficients carry the
unrelaxed factors c_kappa, c_mu. With them

    kernel_vp  = coeff_vp * K_lambda
    kernel_vs  = coeff_vs_mu * K_mu + coeff_vs_lam * K_lambda
    kernel_rho = K_rho + (lambda_u/rho) K_lambda + (mu_u/rho) K_mu

Measured (ratio FD / DOT_WEIGHTED):

    case              kernel_vp  kernel_vs  kernel_rho
    elastic control   0.999310   1.001981   0.999952
    kappa_only        0.999857   1.001997
    mu_only           0.999979   1.000022
    Q = 20 both       1.000007   1.000019   1.000001

`kappa_only` (Qkappa = 20, Qmu = 1e6) and `mu_only` (Qkappa = 1e6, Qmu = 20)
drive one mechanism at a time. The residual left in every case is the gap
between the continuous adjoint this code discretises and the exact adjoint of
the discrete operator, first order in dt; attenuation damps the poorly resolved
content, so the attenuating probes sit tighter than the control (the `vs`
residual is 2.0e-3 where shear is not attenuated and 2e-5 where it is).

The Q kernels `kernel_qinv_kappa` and `kernel_qinv_mu` carry all three terms of
`Q_KERNEL.md` section 3 and are checked below.

Do not relax the tolerance here, and do not weaken the control: it is what makes
a future failure attributable.

This is a single-probe test: one Gaussian bump per parameter, one position, in
the illuminated zone (the bump sits an order of magnitude above the kernel's
domain RMS, for all three parameters alike). A number near 1 is weaker evidence
than a scan; a number far from 1 falsifies the gradient.

The control's `vs` sits at 0.20%, a factor of 1.5 inside RTOL: dt here is 5e-4,
and a shorter record, a coarser mesh or a higher `f0` will move `vs` first.

Geometry: order 4 on 8000 elements (1.59M DOFs), 1600 steps, at a fixed 4
ranks (`test_cc_kernel_fd_3d.py` carries the rank-invariance check). `f0` is set
by the shear wavelength: at 12 Hz, Vs = 1732 m/s gives a 144 m wavelength
against 125 m elements at order 4, about 4.6 GLL points. `mesh.max_freq` has to
stay under 23 Hz here: that check aborts rather than warns.

One `mode: inversion` run yields all three kernels, so the base run is a
module-scoped fixture parametrised on Q and the probes share it, as in
`test_cc_kernel_fd_3d.py`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

NT = 1600
DT = 5.0e-4
SPACE_DIM = 3
SHOT_ID = 0

# Fixed at 4: see the module docstring. Every tool in the chain runs at the same
# count as the solver, because the .bp files carry that partition.
NPROCS = 4

VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0
N_UNITS = 3

MESH_ORIGIN = (0.0, 0.0, 0.0)
MESH_SIZE = (2500.0, 2500.0, 2500.0)
MESH_ELEMENTS = (20, 20, 20)          # h = 125 m
ORDER = 4
MAX_FREQ = 15.0

# No absorbing boundary, as in the 2D module: the Cerjan sponge is a
# multiplicative taper applied after each step, and leaving it out keeps
# attenuation the only thing that differs from the control. Everything below is
# at least 800 m from a face.
ABSORBING_SIDES: list[str] = []
ABSORBING_THICKNESS = 300.0

# The 2D layout scaled into the box: source off-centre, both stations on the far
# side of the bump, so each ray path crosses it. Every coordinate is
# mid-element (125 m elements, so 62.5 + 125k) -- on a face the solver nudges
# the source inward by h*0.001 while the finite difference perturbs the model
# around the un-nudged point, which is worth several per cent at the source
# element (`FD_VERIFICATION.md` section 12).
SRC_POS = (812.5, 1187.5, 1187.5)
# A unit vector with no zero component. A vertical force leaves the y component
# of stations strung along x essentially unexcited, and in 3D that is a third of
# the adjoint source doing nothing.
SRC_DIR = (0.267, 0.535, -0.802)
SRC_F0 = 12.0
SRC_T0 = 0.10
STATIONS = {"R0001": (1062.5, 1187.5, 1187.5),
            "R0002": (1562.5, 1187.5, 1187.5)}

# The model lattice matches the mesh: 21 nodes at 125 m spans 0..2500 m.
GRID_N = (21, 21, 21)
GRID_D = 125.0

BUMP_SIGMA = 150.0
BUMP_CENTRE = (1187.5, 1187.5, 1187.5)
BUMP_AMP = 3.0

# Set by the elastic control, which is what pins the harness: measured at
# 6.9e-4 (vp), 2.0e-3 (vs) and 4.8e-5 (rho). The same 3e-3 as the 2D module,
# which leaves the worst of the three a factor of 1.5 rather than 2D's 2.5 --
# see the docstring. Two orders of magnitude below what Q = 20 reads either
# way, so no plausible retuning of this number changes a verdict.
RTOL = 3e-3

# Single-precision step, as a multiple of BUMP_AMP, inherited from the 2D
# module: RTOL here is the same 3e-3, so the step that suits it is the same.
# Not the shared fd_bump_scale, which is calibrated against a 1% tolerance.
SINGLE_BUMP_SCALE = 5.0

# A case is None (no attenuation), a scalar Q (both mechanisms), or a
# (Qkappa, Qmu) pair. The pairs are the split-mechanism probes: see "Separating
# the two defects" in the docstring.
Q_INF = 1.0e6
Q_CASES = [
    pytest.param(None, id="elastic_control"),
    pytest.param(20.0, id="Q20"),
    pytest.param((20.0, Q_INF), id="kappa_only"),
    pytest.param((Q_INF, 20.0), id="mu_only"),
]

# `rho` is measured only where both mechanisms act. The base `mode: inversion`
# run is 330 s of the ~440 s a case costs and the two misfit_only runs of a
# probe are ~55 s, so a third parameter on each split case is ~110 s for a
# channel whose combined-Q value is already measured. The decomposition is
# carried by `vp`, which is the one channel that reduces to a single
# coefficient -- see the docstring.
SPLIT_PARAMS = ("vp", "vs")


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path, nt: int = NT) -> None:
    """Observed traces of zero, on all three components of both stations: the
    residual is then the whole synthetic, so J is strictly positive and its
    gradient is not degenerate."""
    write_observation(path, dt=DT, nt=nt, dim=SPACE_DIM, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": SRC_POS, "f": SRC_DIR,
                                "stf": 1e9 * _ricker(nt, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS,
                      data={n: {"DISP": np.zeros((SPACE_DIM, nt))} for n in STATIONS})


def _grid_axes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lattice, z slowest and x fastest, matching the file order below."""
    nx, ny, nz = GRID_N
    gz, gy, gx = np.meshgrid(np.arange(nz) * GRID_D, np.arange(ny) * GRID_D,
                             np.arange(nx) * GRID_D, indexing="ij")
    return gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)


def _bump(scale: float = 1.0,
          centre: tuple[float, float, float] = BUMP_CENTRE) -> np.ndarray:
    """Gaussian perturbation on the lattice, widened by `scale` for a
    single-precision build (1 in double). See SINGLE_BUMP_SCALE.

    `centre` defaults to the single probe position every other case uses; the
    scan below moves it."""
    gx, gy, gz = _grid_axes()
    r2 = ((gx - centre[0]) ** 2 + (gy - centre[1]) ** 2
          + (gz - centre[2]) ** 2)
    return scale * BUMP_AMP * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2))


def _write_grid_model(path: Path, delta: np.ndarray | None = None,
                      q: float | tuple[float, float] | None = None,
                      param: str = "vp") -> None:
    """Grid material file: a `columns` header naming the columns, then one
    `x y z vp vs rho [qkappa qmu]` per point. A 3D run needs all of `x y z`
    (`CartesianGrid::CheckDimension`), and the Q columns are present exactly
    when attenuation is on -- with `format: grid` the config rejects
    `material.attenuation.qkappa` and takes Q from the file instead."""
    gx, gy, gz = _grid_axes()
    n = gx.size
    vp = np.full(n, VP0)
    vs = np.full(n, VS0)
    rho = np.full(n, RHO0)
    if delta is not None:
        # kernel_rho is dJ/drho at fixed (Vp, Vs) -- Save carries lambda and mu
        # along itself -- so the density probe moves that column alone.
        if param == "vp":
            vp = vp + delta
        elif param == "vs":
            vs = vs + delta
        elif param == "rho":
            rho = rho + delta
        else:
            raise ValueError(param)

    cols = [gx, gy, gz, vp, vs, rho]
    header = "columns x y z vp vs rho"
    if q is not None:
        qk, qm = q if isinstance(q, tuple) else (q, q)
        cols += [np.full(n, qk), np.full(n, qm)]
        header += " qkappa qmu"
    with path.open("w") as fh:
        fh.write(header + "\n")
        np.savetxt(fh, np.column_stack(cols), fmt="%.12g")


def _config(path: Path, bundle: Path, model: Path, outdir: Path,
            kernel_dir: Path, mode: str, attenuation: bool,
            device: str, nt: int = NT,
            q_kernel: bool | None = None) -> Path:
    cfg = {
        "name": "visco kernel fd 3d",
        "simulation": {"scaling": scaling_mode(),
            "dimension": 3, "order": ORDER, "dt": DT,
            "mode": mode, "directory": str(outdir), "log_interval": 100000,
        },
        "mesh": {
            "type": "internal", "origin": list(MESH_ORIGIN),
            "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
            "max_freq": MAX_FREQ, "ppw": 3.0,
        },
        "material": {
            "type": "isotropic_elastic",
            "format": "grid",
            "file": str(model),
            # qkappa is NOT a config key here: with format=grid it lives in the
            # data file, and the validator rejects it.
            "attenuation": ({"enabled": True, "f0": SRC_F0,
                             "n_units": N_UNITS}
                            if attenuation else {"enabled": False}),
        },
        "boundary": {"absorbing": {"sides": list(ABSORBING_SIDES),
                                   "thickness": ABSORBING_THICKNESS,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "inversion": {
            "misfit_type": "l2_waveform",
            "kernel_directory": str(kernel_dir),
            "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
            # Exact -dJ/dm; the taper is not reflected in J.
            "adjoint_taper": {"enabled": False},
        },
    }
    # Left out unless a case asks, so every test above runs on the solver's
    # own default (build the Q kernel whenever the model carries Q).
    if q_kernel is not None:
        cfg["inversion"]["sensitivity_q_kernel"] = q_kernel
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH; pass --mpi-cmd or add it")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")


from sem_tools import tool_path as _tool, scaling_mode  # noqa: E402
from conftest import write_observation, sim_timeout  # noqa: E402


def _misfit(kernel_dir: Path) -> float:
    f = kernel_dir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert f.exists(), f"no misfit file; ls={list(kernel_dir.iterdir())}"
    return float(f.read_text().strip())


def _dots(path: Path) -> dict[str, float]:
    return {k.strip(): float(v)
            for k, v in (l.split("=", 1)
                         for l in path.read_text().splitlines() if "=" in l)}


@pytest.fixture(scope="module", params=Q_CASES)
def base_run(request, tmp_path_factory, executable, mpi_cmd, device_type):
    """One `mode: inversion` run on the unperturbed model at this Q, plus the
    exported model and its negation. Module-scoped: all three probes share the
    kernel, since one run writes kernel_vp, kernel_vs and kernel_rho."""
    q = request.param
    attenuation = q is not None
    label = (f"Qkappa={q[0]:g} Qmu={q[1]:g}" if isinstance(q, tuple)
             else f"Q={q:g}" if attenuation else "elastic_control")
    root = tmp_path_factory.mktemp("visco_kernel_fd_3d")

    bundle = root / "bundle.h5"
    _write_bundle(bundle)

    model = root / "model_base.txt"
    _write_grid_model(model, q=q)

    kernel_dir = root / "kernels"
    outdir = root / "out"
    kernel_dir.mkdir()
    outdir.mkdir()
    cfg = _config(root / "config_base.yaml", bundle, model, outdir, kernel_dir,
                  "inversion", attenuation, device_type)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)

    kernels = {p: kernel_dir / f"kernel_{p}_src{SHOT_ID:03d}.bp"
               for p in ("vp", "vs", "rho")}
    for p, k in kernels.items():
        assert k.exists(), (f"no {p} kernel; kernel_dir contains "
                            f"{[q.name for q in kernel_dir.iterdir()]}")

    # The model as the solver interpolated it, and its negation, so a probe's
    # perturbation is one `sum_kernels` away.
    #
    # Both ends of delta-m come from an export on purpose: the export writes
    # the user-facing velocity (`test_export_roundtrip.py` guards that), so
    # delta-m is in the user parameterisation, which is the one the kernels
    # claim to differentiate --
    # taking it from two exports rather than from `_bump` is what keeps it the
    # field the solver actually interpolated, not what it was asked for.
    export = _tool(executable, "semsws_export_model")
    base_export = root / "export_base"
    base_export.mkdir()
    _launch(export, ["--config", str(cfg), "--output-dir", str(base_export)],
            mpi_cmd, NPROCS)

    scale = _tool(executable, "scale_field")
    neg = {}
    for p in ("vp", "vs", "rho"):
        neg[p] = root / f"neg_{p}.bp"
        _launch(scale, ["--input", str(base_export / f"{p}.bp"),
                        "--output", str(neg[p]), "--scale", "-1"],
                mpi_cmd, NPROCS)

    return {"root": root, "bundle": bundle, "cfg": cfg, "q": q,
            "label": label, "kernels": kernels, "neg": neg,
            "kernel_dir": kernel_dir, "export": base_export,
            "misfit0": _misfit(kernel_dir)}


@pytest.mark.parametrize("param", ["vp", "vs", "rho"])
def test_moduli_kernel_matches_finite_difference(base_run, executable, mpi_cmd,
                                                 device_type, param,
                                                 solver_precision,
                                                 fd_rtol_floor):
    q = base_run["q"]
    attenuation = q is not None
    split = isinstance(q, tuple)
    if split and param not in SPLIT_PARAMS:
        pytest.skip(f"{param} is not probed on the split-mechanism cases; "
                    f"see SPLIT_PARAMS")
    what = f"{param} {base_run['label']}"
    work = base_run["root"] / param
    work.mkdir()

    delta = _bump(SINGLE_BUMP_SCALE if solver_precision == "single" else 1.0)

    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        model = work / f"model_{tag}.txt"
        _write_grid_model(model, sign * delta, q=q, param=param)
        kdir = work / f"kernels_{tag}"
        odir = work / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(work / f"config_{tag}.yaml", base_run["bundle"], model,
                      odir, kdir, "misfit_only", attenuation, device_type)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)
        misfits[tag] = _misfit(kdir)
        if tag == "plus":
            plus_cfg = cfg

    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    # delta-m as the solver saw it: interpolate(m0 + delta) - interpolate(m0).
    export_plus = work / "export_plus"
    export_plus.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(plus_cfg), "--output-dir", str(export_plus)],
            mpi_cmd, NPROCS)

    dm = work / f"d{param}.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(base_run["cfg"]),
             "--inputs",
             f"{export_plus / (param + '.bp')},{base_run['neg'][param]}",
             "--output", str(dm)], mpi_cmd, NPROCS)

    dot_file = work / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(base_run["cfg"]),
             "--a", str(base_run["kernels"][param]), "--b", str(dm),
             "--output", str(dot_file)], mpi_cmd, NPROCS)
    d = _dots(dot_file)

    ratio = fd / d["DOT_WEIGHTED"]
    ratio_plain = fd / d["DOT"]
    print(f"\n{what}: FD={fd:+.6e} weighted={d['DOT_WEIGHTED']:+.6e} "
          f"ratio={ratio:.6f} (plain ratio {ratio_plain:.3e})  "
          f"J0 J+ J- = {base_run['misfit0']:.6e} {misfits['plus']:.6e} "
          f"{misfits['minus']:.6e}")

    assert abs(fd) > 1e-9 * abs(base_run["misfit0"]), (
        "perturbation too small to measure; the comparison below would be "
        f"noise. J0={base_run['misfit0']:.6e} J+={misfits['plus']:.12e} "
        f"J-={misfits['minus']:.12e}")

    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"{what}: kernel_{param} disagrees with finite differences by "
        f"{abs(ratio - 1.0) * 100:.1f}%.\n"
        f"  FD           = {fd:.12e}\n"
        f"  DOT_WEIGHTED = {d['DOT_WEIGHTED']:.12e}\n"
        f"If the elastic control passes and this does not, the fault is in the "
        f"attenuating path alone. Two candidates are known and this number "
        f"cannot separate them: `AccumulateAttenuation` has no 3D override, so "
        f"the SLS memory term is absent from K_lambda and K_mu "
        f"(include/fwi/SensitivityKernel.hpp:156), and "
        f"IsotropicElasticSensitivity3D.cpp:110 drops c_kappa/c_mu from the "
        f"Save-time chain rule. See VERIFICATION_TODO.md section 3.1.")

    assert abs(ratio_plain - 1.0) > 10 * RTOL, (
        f"{what}: the unweighted sum matches too (ratio {ratio_plain:.6f}); "
        f"this test cannot tell the two measure conventions apart.")


# =============================================================================
# What licenses Q = 1e6 as the "off" setting of one mechanism
# =============================================================================

# How close the Q = 1e6 misfit has to sit to the non-attenuating one. The
# Emmerich & Korn fit at Q = 1e6, N = 3, f0 = 12 Hz gives relaxation weights
# N*kappa_l of 5.2e-6, 4.2e-6, 5.2e-6 and an unrelaxed correction of
# 1.0000024, so the mechanism is off to a couple of parts in a million rather
# than exactly -- which is well above double's epsilon and has to be measured,
# not assumed. Measured: J moves by 1.551e-5 between `enabled: false` and
# Q = 1e6, so 1e-4 leaves a factor of six on the reading and is four orders
# below the 31-43% the split cases are built to attribute.
QINF_RTOL = 1e-4


def test_q_infinity_is_the_no_attenuation_limit(tmp_path, executable, mpi_cmd,
                                                device_type):
    """Qkappa = Qmu = 1e6 must reproduce `attenuation.enabled: false`.

    The split-mechanism cases turn one mechanism off by setting its Q to 1e6,
    and every conclusion drawn from them rests on that being a true no-
    attenuation limit rather than a small finite attenuation or, worse, a
    clamped Q (`CheckQualityFactor` asks only for `q > 0`, and `FitConstantQ`
    fits whatever positive Q it is given).

    Two `misfit_only` runs on the same base model, one with attenuation off and
    one at Q = 1e6. The whole forward path is in the comparison -- the
    unrelaxed correction to the stored moduli, the memory recursion, and the
    Zener coefficient fit -- so a mechanism that is not really off shows up
    here before it can be mistaken for a kernel defect. Mirrors
    `test_visco_qlimit_3d.py`, which does this for the viscoacoustic operator.
    """
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    misfits = {}
    for tag, q, attenuation in (("off", None, False),
                                ("qinf", (Q_INF, Q_INF), True)):
        model = tmp_path / f"model_{tag}.txt"
        _write_grid_model(model, q=q)
        kdir = tmp_path / f"kernels_{tag}"
        odir = tmp_path / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(tmp_path / f"config_{tag}.yaml", bundle, model, odir,
                      kdir, "misfit_only", attenuation, device_type)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)
        misfits[tag] = _misfit(kdir)

    rel = abs(misfits["qinf"] / misfits["off"] - 1.0)
    print(f"\nQ->inf limit: J(off)={misfits['off']:.12e} "
          f"J(Q=1e6)={misfits['qinf']:.12e} rel={rel:.3e}")

    assert rel < QINF_RTOL, (
        f"Q = 1e6 is not the no-attenuation limit: J moved by {rel:.3e}.\n"
        f"  J(attenuation off) = {misfits['off']:.12e}\n"
        f"  J(Qkappa=Qmu=1e6)  = {misfits['qinf']:.12e}\n"
        f"Until this closes, the kappa_only and mu_only cases do not isolate "
        f"one mechanism and nothing can be attributed from them.")


# =============================================================================
# The Q kernels
# =============================================================================

# dJ/d(1/Q), and the parameter is 1/Q rather than Q because that is what the
# kernel differentiates and what an inversion would step
# (`Q_PARAMETERISATION.md`). A uniform perturbation lets the inner product be
# taken against a constant field, which sidesteps needing a delta-m in BP form
# -- `semsws_export_model` writes velocities and density, not Q. Any constant
# field will do and rho.bp is already produced by the fixture, so
#     <K, delta>_w = (delta / RHO0) * dot_weighted(K, rho)
# Same construction as the 2D module's Q cases.
#
# `Q_KERNEL.md` section 3 splits dJ/d(1/Q) into three terms;
# `IsotropicElasticSensitivity3D` carries all three -- (1)+(2), the unrelaxed
# moduli moving, as a Save-time chain rule, and (3), the relaxation weights
# moving, accumulated against the adjoint memory in `AccumulateAttenuation`.
# Measured: qinv_kappa 1.000009, qinv_mu 1.000060. In 3D term (3) carries
# most of both (about 83% and 74%).
#
# The 3D `D`-weighted contraction term (3) needs is NOT the 2D one. In 2D
# `D = diag(kappa, 2mu, 2mu)` acts componentwise on (ekk, d11, d12); in 3D the
# deviatoric diagonals are coupled by d33 = -(d11 + d22), so the mu side is
#   mu [ (2N2+N3) d11(u) + (N2+2N3) d22(u)
#        + 2 (N4 d12(u) + N5 d13(u) + N6 d23(u)) ]
# which is the same bilinear form as the moduli memory term with the forward
# and adjoint roles swapped.
QINV_REL_STEP = 2.0e-2


def _q_pair(q_base: float, mech: str, dqinv: float) -> tuple[float, float]:
    """(Qkappa, Qmu) with 1/Q shifted by dqinv on the chosen mechanism only."""
    shifted = 1.0 / (1.0 / q_base + dqinv)
    return (shifted, q_base) if mech == "kappa" else (q_base, shifted)


@pytest.mark.parametrize("mech", ["kappa", "mu"])
def test_q_kernel_matches_finite_difference(base_run, executable, mpi_cmd,
                                            device_type, mech,
                                            fd_rtol_floor):
    """dJ/d(1/Q) against finite differences, one mechanism at a time.

    Runs only on the `Q20` case, where both mechanisms are driven at Q = 20.
    The others have no Q probe worth making:

      * `elastic_control` has `attenuation.enabled: false`, so there are no Q
        fields and no `kernel_qinv_*.bp` is written at all.
      * `kappa_only` and `mu_only` each hold one mechanism at Q = 1e6. For the
        mechanism that is off, both the kernel and the finite difference are
        ~0 and the ratio is noise over noise; for the one that is on, the probe
        duplicates the `Q20` reading at the cost of a whole extra inversion
        sweep. Splitting the mechanisms separated defect 2 from defect 1 in the
        moduli kernels, but it does not separate term (3) from (1)+(2) -- both
        terms live in both mechanisms -- so there is nothing to buy here.

    Unlike the adjoint-operator check, finite differences are the right
    instrument: the Q kernel is a plain gradient with no cancellation
    structure, so an error shows up at first order.
    """
    q = base_run["q"]
    if not isinstance(q, float):
        pytest.skip(f"the Q probe runs on the Q20 case only; this is "
                    f"{base_run['label']} -- see the docstring")

    work = base_run["root"] / f"qinv_{mech}"
    work.mkdir()

    kernel = (base_run["kernel_dir"]
              / f"kernel_qinv_{mech}_src{SHOT_ID:03d}.bp")
    assert kernel.exists(), (
        f"no qinv_{mech} kernel; kernel_dir has "
        f"{[p.name for p in base_run['kernel_dir'].iterdir()]}")

    dqinv = QINV_REL_STEP / q
    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        model = work / f"model_{tag}.txt"
        _write_grid_model(model, q=_q_pair(q, mech, sign * dqinv))
        kdir = work / f"kernels_{tag}"
        odir = work / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(work / f"config_{tag}.yaml", base_run["bundle"], model,
                      odir, kdir, "misfit_only", True, device_type)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)
        misfits[tag] = _misfit(kdir)

    fd = 0.5 * (misfits["plus"] - misfits["minus"]) / dqinv

    dot_file = work / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(base_run["cfg"]), "--a", str(kernel),
             "--b", str(base_run["export"] / "rho.bp"),
             "--output", str(dot_file)], mpi_cmd, NPROCS)
    d = _dots(dot_file)
    weighted = d["DOT_WEIGHTED"] / RHO0

    ratio = fd / weighted
    print(f"\nq{mech}: FD={fd:+.6e} weighted={weighted:+.6e} "
          f"ratio={ratio:.6f}  J0 J+ J- = {base_run['misfit0']:.6e} "
          f"{misfits['plus']:.6e} {misfits['minus']:.6e}")

    assert abs(fd) > 1e-9 * abs(base_run["misfit0"]), (
        "perturbation too small to measure; the comparison below would be "
        "noise")

    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"kernel_qinv_{mech} disagrees with finite differences by "
        f"{abs(ratio - 1.0) * 100:.1f}%.\n"
        f"  FD       = {fd:.12e}\n"
        f"  <K,d>_w  = {weighted:.12e}\n"
        f"dJ/d(1/Q) has three terms (Q_KERNEL.md section 3) and this kernel "
        f"carries all three: (1)+(2), the unrelaxed moduli moving, as a "
        f"Save-time chain rule in `Save`, and (3), the relaxation weights "
        f"moving, accumulated against the adjoint memory in "
        f"`AccumulateAttenuation`. Measured, (1)+(2) alone read 5.759801 and "
        f"3.863827, so term (3) is 83% and 74% of the total -- a failure here "
        f"of roughly that size means term (3) is not reaching the "
        f"accumulators, and one of a few per cent means the D-weighted "
        f"contraction is wrong in detail. The 3D D is not the 2D one; the "
        f"comment in `InitQCoefficients` says how.")


# =============================================================================
# Validating the single probe: a longer record, and a scan
# =============================================================================
#
# Everything above measures one Gaussian bump per parameter at one position in
# a 0.8 s record. That was the right place to start -- `VERIFICATION_TODO.md`
# section 3.1 says to measure one probe before committing to a scan, and while
# the kernels were unverified the far-from-1 readings were what mattered and a
# single point was enough to produce them. It is the wrong place to stop: a
# near-1 ratio at one point is weak evidence, and the 2D module's claim rests
# on a 960-point scan reported as a distribution of `|ratio - 1|`.
#
# Both cases below are OFF by default, because together they are about 50
# minutes of solver time against the module's own 29. Enable with
#     SEMSWS_TEST_LONG_RECORD=1     the 2.0 s record
#     SEMSWS_TEST_SCAN=1            the 18-point scan
# They are in the module rather than in a gitignored probe script (which is
# where the 2D scan lives) so that the geometry, the harness and the tolerance
# cannot drift away from the cases they are validating.
#
# They share no code with the probe above, on purpose. Extracting a common
# helper would have meant editing a body whose output is verified to six
# digits, and re-verifying it costs 29 minutes; a little duplication is the
# cheaper risk. `_probe_ratio` below is used only by these two.

# Results of both, so a reader does not have to run 46 minutes to see them.
#
# A. LONGER RECORD, 2.0 s against 0.8 s (2.5x the steps), Q = 20:
#
#     param   0.8 s      2.0 s      |r-1| 0.8 s   |r-1| 2.0 s   change
#     vp      1.000007   1.000001   7.0e-06       1.2e-06       0.18x
#     vs      1.000019   1.000001   1.9e-05       8.3e-07       0.04x
#     rho     1.000001   1.000001   1.0e-06       1.1e-06       1.12x
#
# All three pass, and the residual **shrank** rather than grew -- by 23x on
# `vs`. That refutes the "accumulated per step, so a longer record accumulates
# more of it" reading of the leftover residual, which is what was predicted
# here and what the round-5 analysis had assumed.
#
# What it supports instead: the residual is dominated by **record truncation**,
# not by per-step accumulation. J barely moves between the two records
# (9.648e-12 to 9.674e-12, 0.3%), so the extra 2400 steps add almost no signal
# -- the attenuated field has decayed. What they do is let it decay *before*
# the record ends. At 0.8 s the window closes while the field is still ringing
# in the box, and the adjoint is initialised to zero at t = T against a forward
# field that is not; that end mismatch is the residual, and extending the
# record removes most of it. All three channels converge on ~1e-6, where at
# 0.8 s they spanned 1e-6 to 1.9e-5.
#
# This also unifies the round-5 observation that the residual tracked Qmu by a
# factor of ninety: damping the shear field and lengthening the record do the
# same thing -- they reduce how much energy is still live at t = T.
#
# The 1e-6 floor is real and not a readout limit: `misfit_shot0000.txt` carries
# 13 significant digits (9.674039494535e-12), and the probe moves J by 4e-3
# relative, so the difference has ~10 digits.
#
# B. SCAN, 18 positions, `vs`, Q = 20. Reported as a distribution:
#
#     median |ratio - 1|   3.30e-05
#     worst                3.40e-04   (x1437-dz)
#     best                 2.66e-06   (x1937-on)
#     spread               128x,  all 18 inside RTOL = 3e-3 (worst 8.8x inside)
#     |weighted| range     1.46e-17 .. 3.45e-14  (2365x)
#
# The single probe every other case uses is `x1187-on`, which reads 1.93e-05 --
# essentially the median. It was a representative point, not a lucky one. But
# it understates the worst case by 18x, so what the scan converts the claim
# into is "verified to 3.4e-04 across the illuminated zone", not to 1.9e-05.
#
# There is structure, and it is not what was predicted:
#
#   * **A bad patch flanking the far station.** Mean |ratio-1| by x:
#     2.1e-05, 7.0e-06, 2.5e-05, **2.1e-04**, **1.2e-04**, 2.8e-05 for
#     x = 687.5 .. 1937.5. The two worst groups, x = 1437.5 and 1687.5, are
#     the two that sit one element (125 m) either side of R0002 at 1562.5,
#     where a BUMP_SIGMA = 150 bump still has 0.71 of its peak. A candidate is
#     that a bump overlapping the point where the adjoint source is injected is
#     the least well resolved -- the same kind of effect as the 0.85% the 2D
#     work records at the acoustic source element. But it is only a candidate,
#     and this scan does not establish it: x = 937.5 and 1187.5 are the same
#     125 m from R0001 at 1062.5 and are among the *best* groups. Whatever
#     distinguishes the two stations -- R0002 is the far one, at a third of
#     R0001's amplitude -- is not resolved here.
#   * **It is NOT a simple function of kernel amplitude**, which was the
#     prediction. The lowest-amplitude point in the set, x1937-on at
#     |weighted| = 6.2e-17, is the single best reading (2.7e-06), while the
#     worst sits at mid-amplitude. A ratio being least constrained where the
#     kernel is weak is the obvious guess and it is wrong here.
#   * **A y/z asymmetry.** Mean |ratio-1| is 3.0e-05 on-axis, 7.0e-05 for the
#     y-offset and 1.1e-04 for the z-offset. Some of that is amplitude -- the
#     dz points carry about half the |weighted| of the dy points -- and this
#     design cannot separate the two, because it never matches amplitude across
#     y and z. Worth noting rather than concluding: 2D reaches neither `exz`
#     nor `eyz`, and `test_cc_kernel_fd_3d.py` carries a `vp_offz` probe for
#     exactly this. At 1e-04 it is 30x inside tolerance and not a defect.
#
# Both runs: 23:30 and 22:21, 46 minutes of solver time, peak 813 MB per rank
# at 4 ranks.

LONG_NT = 4000          # 2.0 s at DT = 5e-4, against the module's 1600


def _probe_ratio(executable, mpi_cmd, device_type, work: Path, bundle: Path,
                 base_cfg: Path, kernel: Path, neg: Path, q, param: str,
                 delta: np.ndarray, nt: int) -> tuple[float, float, dict]:
    """One finite-difference probe: returns (fd, weighted, misfits).

    Same construction as `test_moduli_kernel_matches_finite_difference` --
    two `misfit_only` runs, delta-m from an export so it is the field the
    solver interpolated, and a quadrature-weighted inner product against the
    kernel.
    """
    misfits = {}
    plus_cfg = None
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        model = work / f"model_{tag}.txt"
        _write_grid_model(model, sign * delta, q=q, param=param)
        kdir = work / f"kernels_{tag}"
        odir = work / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(work / f"config_{tag}.yaml", bundle, model, odir, kdir,
                      "misfit_only", q is not None, device_type, nt=nt)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)
        misfits[tag] = _misfit(kdir)
        if tag == "plus":
            plus_cfg = cfg

    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    export_plus = work / "export_plus"
    export_plus.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(plus_cfg), "--output-dir", str(export_plus)],
            mpi_cmd, NPROCS)
    dm = work / f"d{param}.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(base_cfg), "--inputs",
             f"{export_plus / (param + '.bp')},{neg}",
             "--output", str(dm)], mpi_cmd, NPROCS)
    dot_file = work / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(base_cfg), "--a", str(kernel), "--b", str(dm),
             "--output", str(dot_file)], mpi_cmd, NPROCS)
    d = _dots(dot_file)
    return fd, d["DOT_WEIGHTED"], misfits


# -----------------------------------------------------------------------------
# A. The longer record
# -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def long_record_run(tmp_path_factory, executable, mpi_cmd, device_type):
    """The Q = 20 inversion at LONG_NT, everything else identical."""
    if not os.environ.get("SEMSWS_TEST_LONG_RECORD"):
        pytest.skip("set SEMSWS_TEST_LONG_RECORD=1; one inversion sweep plus "
                    "three probes at 2.5x the steps is ~21 min")
    root = tmp_path_factory.mktemp("visco_kernel_fd_3d_long")
    bundle = root / "bundle.h5"
    _write_bundle(bundle, nt=LONG_NT)
    model = root / "model_base.txt"
    _write_grid_model(model, q=20.0)
    kernel_dir = root / "kernels"; kernel_dir.mkdir()
    outdir = root / "out"; outdir.mkdir()
    cfg = _config(root / "config_base.yaml", bundle, model, outdir, kernel_dir,
                  "inversion", True, device_type, nt=LONG_NT)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)

    export = _tool(executable, "semsws_export_model")
    base_export = root / "export_base"; base_export.mkdir()
    _launch(export, ["--config", str(cfg), "--output-dir", str(base_export)],
            mpi_cmd, NPROCS)
    scale = _tool(executable, "scale_field")
    neg = {}
    for p in ("vp", "vs", "rho"):
        neg[p] = root / f"neg_{p}.bp"
        _launch(scale, ["--input", str(base_export / f"{p}.bp"),
                        "--output", str(neg[p]), "--scale", "-1"],
                mpi_cmd, NPROCS)
    return {"root": root, "bundle": bundle, "cfg": cfg, "neg": neg,
            "kernels": {p: kernel_dir / f"kernel_{p}_src{SHOT_ID:03d}.bp"
                        for p in ("vp", "vs", "rho")},
            "misfit0": _misfit(kernel_dir)}


@pytest.mark.parametrize("param", ["vp", "vs", "rho"])
def test_moduli_kernel_at_a_longer_record(long_record_run, executable, mpi_cmd,
                                          device_type, param,
                                          solver_precision, fd_rtol_floor):
    """The same probes over 2.0 s instead of 0.8 s.

    Two things the short record cannot test. The discrete-adjoint gap is
    accumulated per step, so a longer record accumulates more of it and
    `|ratio - 1|` should grow -- sub-linearly in the step count, because the
    kernel and the finite difference are both sums over the record. Growth
    much faster than the 2.5x step ratio would refute that attribution, which
    is the whole explanation of the leftover residual.

    And the first boundary reflection on this 2500 m box arrives near 0.73 s,
    so 0.8 s barely sees it while 2.0 s contains multiples and later arrivals
    that sample the model differently. A kernel right only for the direct
    arrival would break here.
    """
    delta = _bump(SINGLE_BUMP_SCALE if solver_precision == "single" else 1.0)
    work = long_record_run["root"] / param
    work.mkdir()
    fd, weighted, misfits = _probe_ratio(
        executable, mpi_cmd, device_type, work, long_record_run["bundle"],
        long_record_run["cfg"], long_record_run["kernels"][param],
        long_record_run["neg"][param], 20.0, param, delta, LONG_NT)

    ratio = fd / weighted
    short = {"vp": 1.000007, "vs": 1.000019, "rho": 1.000001}[param]
    print(f"\nlong_record {param} Q=20: FD={fd:+.6e} weighted={weighted:+.6e} "
          f"ratio={ratio:.6f}  |ratio-1|={abs(ratio - 1):.2e} "
          f"(0.8 s: {abs(short - 1):.2e}, growth "
          f"{abs(ratio - 1) / abs(short - 1):.2f}x)  "
          f"J0={long_record_run['misfit0']:.6e}")

    assert abs(fd) > 1e-9 * abs(long_record_run["misfit0"]), (
        "perturbation too small to measure")
    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"long_record {param}: {abs(ratio - 1) * 100:.3f}% against "
        f"{abs(short - 1) * 100:.4f}% at 0.8 s. If this fails while the 0.8 s "
        f"case passes, the kernel is record-length dependent -- look at the "
        f"boundary reflections the longer window admits, and at whether the "
        f"residual grew faster than the 2.5x step ratio.")


# -----------------------------------------------------------------------------
# B. The scan
# -----------------------------------------------------------------------------

# 18 positions: six along x crossed with on-axis, y-offset and z-offset.
#
# Design, and what it trades away. One parameter deeply rather than three
# shallowly, and `vs` is the one: it is the channel the deviatoric memory term
# dominates, the one the AD measurement found 3.6x wrong, and the one whose
# residual tracks Qmu by a factor of ninety. A `vs` ratio is the most
# load-bearing number in this module, so it is the one worth a distribution.
# What that gives up is any statement about `vp`, `rho` or the Q kernels away
# from their single point -- they stay single-probe, and this file says so.
#
# The x range runs from behind the source (812.5) to beyond the far station
# (1562.5), so it spans strong and weak illumination rather than clustering at
# the bump the other cases use. The transverse offsets are 250 m -- about 1.7
# shear wavelengths -- and y and z are offset separately on purpose: 2D reaches
# neither `exz` nor `eyz`, so a y/z asymmetry is a real possibility and
# `test_cc_kernel_fd_3d.py` carries a `vp_offz` probe for exactly that reason.
# Every position is mid-element and at least 4.5 elements from a face.
SCAN_X = (687.5, 937.5, 1187.5, 1437.5, 1687.5, 1937.5)
SCAN_TRANSVERSE = (("on", 1187.5, 1187.5),
                   ("dy", 1437.5, 1187.5),
                   ("dz", 1187.5, 1437.5))
SCAN_POINTS = [(f"x{int(x)}-{tag}", (x, y, z))
               for x in SCAN_X for tag, y, z in SCAN_TRANSVERSE]


@pytest.fixture(scope="module")
def scan_run(tmp_path_factory, executable, mpi_cmd, device_type):
    """The Q = 20 inversion sweep the scan points share.

    Its own fixture rather than the parametrised `base_run`, for two reasons.
    The gate has to be checked before any solver runs, and a fixture can skip
    where a test body cannot -- hung off `base_run` the scan would spin up all
    four of its inversion sweeps, three of them only to skip 54 points. And it
    makes the scan runnable on its own, which is how it will be used.
    """
    if not os.environ.get("SEMSWS_TEST_SCAN"):
        pytest.skip("set SEMSWS_TEST_SCAN=1; 18 points at ~70 s each plus one "
                    "inversion sweep is ~27 min")
    root = tmp_path_factory.mktemp("visco_kernel_fd_3d_scan")
    bundle = root / "bundle.h5"
    _write_bundle(bundle)
    model = root / "model_base.txt"
    _write_grid_model(model, q=20.0)
    kernel_dir = root / "kernels"; kernel_dir.mkdir()
    outdir = root / "out"; outdir.mkdir()
    cfg = _config(root / "config_base.yaml", bundle, model, outdir, kernel_dir,
                  "inversion", True, device_type)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)

    base_export = root / "export_base"; base_export.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(base_export)],
            mpi_cmd, NPROCS)
    neg = root / "neg_vs.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(base_export / "vs.bp"), "--output", str(neg),
             "--scale", "-1"], mpi_cmd, NPROCS)
    return {"root": root, "bundle": bundle, "cfg": cfg, "neg": neg,
            "kernel": kernel_dir / f"kernel_vs_src{SHOT_ID:03d}.bp",
            "misfit0": _misfit(kernel_dir)}


@pytest.mark.parametrize("name,centre", SCAN_POINTS,
                         ids=[n for n, _ in SCAN_POINTS])
def test_vs_kernel_scan(scan_run, executable, mpi_cmd, device_type,
                        name, centre, solver_precision, fd_rtol_floor):
    """`kernel_vs` against finite differences at 18 positions, Q = 20.

    Reported as a distribution, not a verdict: what matters is the median and
    the worst `|ratio - 1|` over the set, which is the statistic the 2D
    module's 960-point scan is summarised by. The per-point assertion is here
    so a gross failure is not silent, but a single point near the tolerance is
    not the thing to read -- `|weighted|` is printed alongside because a ratio
    is least constrained where the kernel is weak, and that is expected to be
    where the worst points are.

    The 18 points share one inversion sweep, so the marginal cost of a point
    is two `misfit_only` forwards.
    """
    delta = _bump(SINGLE_BUMP_SCALE if solver_precision == "single" else 1.0,
                  centre=centre)
    work = scan_run["root"] / f"scan_{name}"
    work.mkdir()
    fd, weighted, misfits = _probe_ratio(
        executable, mpi_cmd, device_type, work, scan_run["bundle"],
        scan_run["cfg"], scan_run["kernel"], scan_run["neg"],
        20.0, "vs", delta, NT)

    ratio = fd / weighted
    print(f"\nscan vs {name} centre={centre}: FD={fd:+.6e} "
          f"weighted={weighted:+.6e} ratio={ratio:.6f} "
          f"|ratio-1|={abs(ratio - 1):.3e} |weighted|={abs(weighted):.3e}")

    assert abs(fd) > 1e-9 * abs(scan_run["misfit0"]), (
        f"scan point {name}: perturbation too small to measure")
    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"scan point {name} at {centre}: kernel_vs disagrees with finite "
        f"differences by {abs(ratio - 1) * 100:.2f}%. Read this alongside the "
        f"other points and the |weighted| column before treating it as a "
        f"kernel defect: a low-amplitude point is the least constrained, and "
        f"the single probe at {BUMP_CENTRE} reads 1.000019.")


# `inversion.sensitivity_q_kernel: false` withholds the material's Q fields
# from the kernel, which is what a run inverting for Vs alone wants: the Q
# kernel costs one least-squares fit per quadrature point at setup (the fit
# cache gets a key per point once Q comes from a grid) plus a term accumulated
# every adjoint step.
#
# What must not move is the rest of the gradient. The Q term shares
# `AccumulateAttenuation` with the viscoelastic part of the moduli kernels:
# both contract memory variables against a strain, the moduli term the forward
# memory against the adjoint strain and the Q term its mirror. Only the second
# sits behind the switch, so the moduli kernels have to come back identical --
# not close, identical, since the arithmetic is the same arithmetic.
def test_q_kernel_switch_leaves_the_moduli_kernels_alone(
    tmp_path, executable, mpi_cmd, device_type, same_answer_rtol
):
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)
    model = tmp_path / "model.txt"
    _write_grid_model(model, q=20.0)

    runs = {}
    for want in (True, False):
        tag = "on" if want else "off"
        kernel_dir = tmp_path / f"kernels_{tag}"
        outdir = tmp_path / f"out_{tag}"
        kernel_dir.mkdir()
        outdir.mkdir()
        cfg = _config(tmp_path / f"config_{tag}.yaml", bundle, model, outdir,
                      kernel_dir, "inversion", True, device_type,
                      q_kernel=want)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, NPROCS)
        runs[want] = {"cfg": cfg, "dir": kernel_dir,
                      "misfit": _misfit(kernel_dir)}

    # The two Q kernels are the switch working. Their absence is also what
    # tells the gradient pipeline nothing was computed, rather than leaving it
    # to read a file of zeros.
    for p in ("qinv_kappa", "qinv_mu"):
        on = runs[True]["dir"] / f"kernel_{p}_src{SHOT_ID:03d}.bp"
        off = runs[False]["dir"] / f"kernel_{p}_src{SHOT_ID:03d}.bp"
        assert on.exists(), (f"no kernel_{p} with the switch on; dir has "
                             f"{[q.name for q in runs[True]['dir'].iterdir()]}")
        assert not off.exists(), (
            f"kernel_{p} was written although sensitivity_q_kernel is false")

    # The forward pass never sees the switch: bit for bit on the CPU, and on a
    # GPU, whose atomic additions are ordered afresh each run, to the rounding
    # of a reordered sum.
    tol = 0.0 if device_type == "cpu" else same_answer_rtol
    assert runs[True]["misfit"] == pytest.approx(runs[False]["misfit"], rel=tol, abs=0.0), (
        f"the misfit moved with the Q kernel switch: "
        f"{runs[True]['misfit']!r} vs {runs[False]['misfit']!r}")

    # <a,a> == <b,b> == <a,b> is equality by the Cauchy-Schwarz equality case,
    # two inner products rather than a file comparison because .bp is a
    # directory the writer is free to lay out as it likes.
    for param in ("vp", "vs", "rho"):
        a = runs[True]["dir"] / f"kernel_{param}_src{SHOT_ID:03d}.bp"
        b = runs[False]["dir"] / f"kernel_{param}_src{SHOT_ID:03d}.bp"
        assert a.exists() and b.exists(), f"missing kernel_{param}"

        dots = {}
        for name, (x, y) in {"aa": (a, a), "bb": (b, b), "ab": (a, b)}.items():
            out = tmp_path / f"dot_{param}_{name}.txt"
            _launch(_tool(executable, "field_dot"),
                    ["--config", str(runs[True]["cfg"]),
                     "--a", str(x), "--b", str(y), "--output", str(out)],
                    mpi_cmd, NPROCS)
            dots[name] = _dots(out)["DOT"]

        print(f"\nq_kernel on/off kernel_{param}: <a,a>={dots['aa']:.12e} "
              f"<b,b>={dots['bb']:.12e} <a,b>={dots['ab']:.12e}")
        assert dots["aa"] != 0.0, f"kernel_{param} is identically zero"
        for name in ("bb", "ab"):
            rel = abs(dots[name] - dots["aa"]) / abs(dots["aa"])
            assert rel <= tol, (
                f"kernel_{param} moved when the Q kernel was switched off: "
                f"<{name}> differs from <a,a> by {rel:.3e}. The moduli term "
                f"is accumulated outside the Q term and may not depend on it")
