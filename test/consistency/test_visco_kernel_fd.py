# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the moduli kernels the gradient when attenuation is on?

This is the suite's `mode: inversion` check with attenuation.

    Q          kernel_vp   kernel_vs   kernel_rho
    20          1.000012    1.000111    1.000016
    200         0.999947    1.001047    ~1
    elastic     0.999927    1.001214    1.000059   <- control, all three

Every attenuating case sits at or inside the elastic control, so the tolerance
below is set by the harness and not by attenuation.

What the attenuating kernels rest on:

  1. The memory variables enter the stress multiplied by the moduli, so with
     sigma:eps* decomposed on the adjoint volumetric/deviatoric strains,
         sigma:eps* = kappa (ekk - sum m1) ekk*
                    + 2 mu (2 d11 - sum m2) d11* + 2 mu (2 d12 - sum m3) d12*
     the m-sums belong to d/d lambda and d/d mu. `Accumulate` forms only the
     m = 0 part; the rest is its attenuation half (`AttenuationFields`).
  2. `semsws_export_model` writes the user-facing (relaxed) velocity, which is
     what `delta-m` is built from (`test_export_roundtrip.py` guards it).
  3. The memory term pairs M^n with lambda^{n+1}, but once the replay has
     produced u^{n+1} the operator already holds M^{n+1}, so it is contracted
     against the adjoint field one backward step older than the one the
     elastic term uses -- `adj_u_prev_` in `AdjointSimulation`.
  4. `kappa_` and `mu_` are scaled by different factors c_kappa and c_mu, so
     `ApplyAttenuationCorrection` re-forms `lambda_` from the corrected pair.
  5. The Save-time chain rule for density uses the unrelaxed moduli: since
     c_kappa and c_mu depend on Q alone, `d mu_u / d rho` at fixed (Vp, Vs, Q)
     is c_mu Vs^2 = mu_u / rho, and likewise for lambda. Pure elastic has c = 1,
     so only an attenuating density probe sees it; `rho` is parametrised below
     for that reason.

Item 4 reaches `vp` in the Save-time chain rule but not `vs`, which is built
from mu alone; the two mechanisms are driven separately (Qkappa or Qmu at 20,
the other at 1e6) so their errors would show up apart.

The elastic control is the point of the design. It runs the identical harness
with `attenuation.enabled: false`, so attenuation is the only variable. Without
it a failure would be unattributable -- harness, geometry and record length
would all be live at once.

Structure mirrors `test_cc_kernel_fd.py`: a separate solver process per probe,
`delta-m` taken from two `semsws_export_model` outputs so it is what the solver
actually interpolated, the end taper off so the adjoint source is exactly
-dJ/dm, and the plain unweighted sum asserted NOT to match.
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

VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0

# Elastic, not acoustic, on purpose. The non-attenuating elastic kernel is
# verified to 0.5% by test_cc_kernel_fd.py, so the control here is known-good
# and attenuation is the only variable.
N_UNITS = 3
SRC_F0 = 20.0
SRC_T0 = 0.06

MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (32, 32)
SRC_POS = (700.0, 1000.0)
STATIONS = {"R0001": (900.0, 1000.0), "R0002": (1300.0, 1000.0)}

GRID_N = 81
GRID_D = 25.0
BUMP_SIGMA = 150.0
BUMP_CENTRE = (1000.0, 1000.0)
BUMP_AMP = 3.0

# The elastic control pins the harness; the viscoelastic case is the question.
# Worst case measured is the Vs control at 1.2e-3, and the defects this test
# found were 2-4%, so this catches a regression with room to spare.
# Measured in double precision. This is the tightest of the FD kernel
# tolerances, so a single-precision build -- which is what a GPU run is
# usually configured as -- is the one likely to sit near it. Read the ratios
# the run prints before reading a failure there as a kernel defect.
RTOL = 3e-3

# Single-precision step for this file, as a multiple of BUMP_AMP. It is not
# the shared fd_bump_scale from test/conftest.py: that one is calibrated on
# the acoustic vp probe against a 1% tolerance, and RTOL here is three times
# tighter, so the step that suits it is far smaller. Measured in single, the
# vs probes read 4.1% (elastic control) and 3.3% (Q=200) high at 30x and 2.1%
# at 20x -- truncation, which falls as h^2 -- against 0.5% at 8x, 0.3% at 6x
# and 4x, and everything under RTOL at 5x. 5x is the floor of that V, and it
# is worth knowing that the floor is only just below the tolerance: unlike in
# double there is no decade of slack on either side here.
SINGLE_BUMP_SCALE = 5.0


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path) -> None:
    """Observed displacement of zero: the residual is then the whole synthetic,
    so J is strictly positive and its gradient is not degenerate."""
    write_observation(path, dt=DT, nt=NT, dim=2, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": SRC_POS, "f": (0.0, -1.0),
                                "stf": 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS, data={n: {"DISP": np.zeros((2, NT))} for n in STATIONS})


def _write_grid_model(path: Path, delta: np.ndarray | None = None,
                      q: float | None = None, param: str = "vp") -> None:
    """Elastic grid file, x fastest: a `columns` header, then one
    `x y vp vs rho [qkappa qmu]` per point. The Q columns are present exactly
    when attenuation is on -- with `format: grid` the config rejects
    `material.attenuation.qkappa` and takes Q from the file instead."""
    n = GRID_N * GRID_N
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
    ax = np.arange(GRID_N) * GRID_D
    gxa, gya = np.meshgrid(ax, ax, indexing="xy")
    gx, gy = gxa.reshape(-1), gya.reshape(-1)
    if q is not None:
        qk, qm = q if isinstance(q, tuple) else (q, q)
        lines = ["columns x y vp vs rho qkappa qmu"]
        lines += [f"{gx[i]:.12g} {gy[i]:.12g} "
                  f"{vp[i]:.12g} {vs[i]:.12g} {rho[i]:.12g} "
                  f"{qk:.12g} {qm:.12g}" for i in range(n)]
    else:
        lines = ["columns x y vp vs rho"]
        lines += [f"{gx[i]:.12g} {gy[i]:.12g} "
                  f"{vp[i]:.12g} {vs[i]:.12g} {rho[i]:.12g}"
                  for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def _bump(scale: float = 1.0) -> np.ndarray:
    """Gaussian perturbation, widened by `scale` for a single-precision build.

    BUMP_AMP is sized for double, where it sits far above the arithmetic noise
    and far below where truncation starts; in single the two limits close in
    on each other and the step has to be re-chosen between them. `scale` is 1
    in double, so nothing here moves. See SINGLE_BUMP_SCALE.
    """
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    r2 = (gx - BUMP_CENTRE[0]) ** 2 + (gy - BUMP_CENTRE[1]) ** 2
    return (scale * BUMP_AMP
            * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2))).reshape(-1)


def _config(path: Path, bundle: Path, model: Path, outdir: Path,
            kernel_dir: Path, mode: str, attenuation: bool,
            device: str) -> Path:
    material = {
        "type": "isotropic_elastic",
        "format": "grid",
        "file": str(model),
        # qkappa is NOT a config key here: with format=grid it lives in the
        # data file, and the validator rejects it.
        "attenuation": ({"enabled": True, "f0": SRC_F0, "n_units": N_UNITS}
                        if attenuation else {"enabled": False}),
    }
    cfg = {
        "name": "visco kernel fd",
        "simulation": {"scaling": scaling_mode(),
            "dimension": 2, "order": 3, "dt": DT,
            "mode": mode, "directory": str(outdir), "log_interval": 100000,
        },
        "mesh": {
            "type": "internal", "origin": [0.0, 0.0],
            "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
            "max_freq": 25.0, "ppw": 3.0,
        },
        "material": material,
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0,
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
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


from sem_tools import tool_path as _tool, scaling_mode
from conftest import write_observation, sim_timeout  # noqa: E402



def _misfit(kernel_dir: Path) -> float:
    f = kernel_dir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert f.exists(), f"no misfit file; ls={list(kernel_dir.iterdir())}"
    return float(f.read_text().strip())


def _dots(path: Path) -> dict[str, float]:
    return {k.strip(): float(v)
            for k, v in (l.split("=", 1) for l in path.read_text().splitlines()
                         if "=" in l)}


@pytest.mark.parametrize("q,param", [
    pytest.param(None, "vp", id="elastic_control-vp"),
    pytest.param(None, "vs", id="elastic_control-vs"),
    pytest.param(None, "rho", id="elastic_control-rho"),
    pytest.param(20.0, "vp", id="Q20-vp"),
    pytest.param(20.0, "vs", id="Q20-vs"),
    pytest.param(20.0, "rho", id="Q20-rho"),
    pytest.param(200.0, "vp", id="Q200-vp"),
    pytest.param(200.0, "vs", id="Q200-vs"),
    pytest.param(200.0, "rho", id="Q200-rho"),
])
def test_moduli_kernel_matches_finite_difference(tmp_path, executable, mpi_cmd,
                                                 device_type, q, param,
                                                 solver_precision,
        fd_rtol_floor):
    attenuation = q is not None
    what = f"{param} {'Q=%g' % q if attenuation else 'elastic_control'}"
    nprocs = 1
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    base_model = tmp_path / "m0.txt"
    _write_grid_model(base_model, q=q, param=param)
    kdir = tmp_path / "kernels"; kdir.mkdir()
    odir = tmp_path / "out"; odir.mkdir()
    cfg0 = _config(tmp_path / "c0.yaml", bundle, base_model, odir, kdir,
                   "inversion", attenuation, device_type)
    _launch(executable, ["--config", str(cfg0)], mpi_cmd, nprocs)

    kernel = kdir / f"kernel_{param}_src{SHOT_ID:03d}.bp"
    assert kernel.exists(), (
        f"no {param} kernel; kernel_dir has {[p.name for p in kdir.iterdir()]}")

    export = _tool(executable, "semsws_export_model")
    e0 = tmp_path / "e0"; e0.mkdir()
    _launch(export, ["--config", str(cfg0), "--output-dir", str(e0)], mpi_cmd, nprocs)
    neg = tmp_path / f"neg_{param}.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(e0 / f"{param}.bp"), "--output", str(neg),
             "--scale", "-1"],
            mpi_cmd, nprocs)

    delta = _bump(SINGLE_BUMP_SCALE if solver_precision == "single" else 1.0)
    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        m = tmp_path / f"m_{tag}.txt"
        _write_grid_model(m, sign * delta, q=q, param=param)
        kd = tmp_path / f"k_{tag}"; kd.mkdir()
        od = tmp_path / f"o_{tag}"; od.mkdir()
        c = _config(tmp_path / f"c_{tag}.yaml", bundle, m, od, kd,
                    "misfit_only", attenuation, device_type)
        _launch(executable, ["--config", str(c)], mpi_cmd, nprocs)
        misfits[tag] = _misfit(kd)
        if tag == "plus":
            plus_cfg = c

    fd = 0.5 * (misfits["plus"] - misfits["minus"])

    ep = tmp_path / "ep"; ep.mkdir()
    _launch(export, ["--config", str(plus_cfg), "--output-dir", str(ep)],
            mpi_cmd, nprocs)
    dm = tmp_path / f"d{param}.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(cfg0), "--inputs", f"{ep / (param + '.bp')},{neg}",
             "--output", str(dm)], mpi_cmd, nprocs)
    dot_file = tmp_path / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg0), "--a", str(kernel), "--b", str(dm),
             "--output", str(dot_file)], mpi_cmd, nprocs)
    d = _dots(dot_file)

    ratio = fd / d["DOT_WEIGHTED"]
    print(f"\n{what}: "
          f"FD={fd:+.6e} weighted={d['DOT_WEIGHTED']:+.6e} ratio={ratio:.6f} "
          f"(plain ratio {fd / d['DOT']:.3e})  "
          f"J0 J+ J- = {_misfit(kdir):.6e} {misfits['plus']:.6e} "
          f"{misfits['minus']:.6e}")

    assert abs(fd) > 1e-9 * abs(_misfit(kdir)), (
        "perturbation too small to measure; the comparison below would be noise")

    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"{what}: "
        f"kernel_{param} disagrees with finite differences by "
        f"{abs(ratio - 1.0) * 100:.1f}%.\n"
        f"  FD           = {fd:.12e}\n"
        f"  DOT_WEIGHTED = {d['DOT_WEIGHTED']:.12e}\n"
        f"If the elastic control passes and this does not, the adjoint field is "
        f"wrong under attenuation: the solver runs the forward memory recursion "
        f"on the adjoint field, which is only the true adjoint if the coupling "
        f"is symmetric."
    )

    assert abs(fd / d["DOT"] - 1.0) > 10 * RTOL, (
        "the unweighted sum matches too; this test cannot tell the two measure "
        "conventions apart")


# =============================================================================
# Q kernels
# =============================================================================

# The parameter is 1/Q, not Q: that is what the kernel differentiates and what
# an inversion would step. A uniform perturbation lets the inner product be
# taken against a constant field, which sidesteps needing a delta-m in BP form
# -- `semsws_export_model` writes velocities and density, not Q. Any constant
# field will do and rho.bp is already produced, so
#     <K, delta>_w = (delta / RHO0) * dot_weighted(K, rho)
QINV_REL_STEP = 2.0e-2


def _q_pair(q_base: float, mech: str, dqinv: float) -> tuple[float, float]:
    """(Qkappa, Qmu) with 1/Q shifted by dqinv on the chosen mechanism only."""
    shifted = 1.0 / (1.0 / q_base + dqinv)
    return (shifted, q_base) if mech == "kappa" else (q_base, shifted)


@pytest.mark.parametrize("mech", ["kappa", "mu"])
def test_q_kernel_matches_finite_difference(tmp_path, executable, mpi_cmd,
                                            device_type, mech,
        fd_rtol_floor):
    """dJ/d(1/Q) against finite differences, one mechanism at a time.

    Splitting the mechanisms is what makes a failure attributable: Qkappa and
    Qmu enter through different components of the memory state, and at
    Qkappa == Qmu a defect in one can be masked by the other -- which is
    exactly how the stale-lambda bug hid for a whole session.

    Unlike the adjoint-operator check, finite differences are the right
    instrument here. The Q kernel is a plain gradient with no cancellation
    structure, so an error shows up at first order.

    Both cases land at 1.0001, i.e. the harness floor. That is only meaningful
    alongside how far off the classic form is: dropping the dU/d(1/Q) term --
    the one carried by the unrelaxed correction rather than the relaxation
    weights -- was measured here at ratio -4.22 for qkappa and 1.16 for qmu.
    For the bulk mechanism it does not merely degrade the gradient, it
    reverses its sign.
    """
    q_base = 20.0
    nprocs = 1
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    base_model = tmp_path / "m0.txt"
    _write_grid_model(base_model, q=(q_base, q_base))
    kdir = tmp_path / "kernels"; kdir.mkdir()
    odir = tmp_path / "out"; odir.mkdir()
    cfg0 = _config(tmp_path / "c0.yaml", bundle, base_model, odir, kdir,
                   "inversion", True, device_type)
    _launch(executable, ["--config", str(cfg0)], mpi_cmd, nprocs)

    kernel = kdir / f"kernel_qinv_{mech}_src{SHOT_ID:03d}.bp"
    assert kernel.exists(), (
        f"no qinv_{mech} kernel; kernel_dir has "
        f"{[p.name for p in kdir.iterdir()]}")

    dqinv = QINV_REL_STEP / q_base
    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        m = tmp_path / f"m_{tag}.txt"
        _write_grid_model(m, q=_q_pair(q_base, mech, sign * dqinv))
        kd = tmp_path / f"k_{tag}"; kd.mkdir()
        od = tmp_path / f"o_{tag}"; od.mkdir()
        c = _config(tmp_path / f"c_{tag}.yaml", bundle, m, od, kd,
                    "misfit_only", True, device_type)
        _launch(executable, ["--config", str(c)], mpi_cmd, nprocs)
        misfits[tag] = _misfit(kd)

    fd = 0.5 * (misfits["plus"] - misfits["minus"]) / dqinv

    e0 = tmp_path / "e0"; e0.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg0), "--output-dir", str(e0)], mpi_cmd, nprocs)
    dot_file = tmp_path / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg0), "--a", str(kernel),
             "--b", str(e0 / "rho.bp"), "--output", str(dot_file)],
            mpi_cmd, nprocs)
    d = _dots(dot_file)
    weighted = d["DOT_WEIGHTED"] / RHO0

    ratio = fd / weighted
    print(f"\nq{mech}: FD={fd:+.6e} weighted={weighted:+.6e} ratio={ratio:.6f} "
          f"J+ J- = {misfits['plus']:.6e} {misfits['minus']:.6e}")

    assert abs(fd) > 1e-9 * abs(_misfit(kdir)), (
        "perturbation too small to measure; the comparison below would be noise")

    assert abs(ratio - 1.0) < RTOL + fd_rtol_floor, (
        f"kernel_qinv_{mech} disagrees with finite differences by "
        f"{abs(ratio - 1.0) * 100:.1f}%.\n"
        f"  FD       = {fd:.12e}\n"
        f"  <K,d>_w  = {weighted:.12e}\n"
        f"dJ/d(1/Q) has two parts: the memory-constraint term accumulated per "
        f"step, and dU/d(1/Q) moving the stored moduli, which is a Save-time "
        f"chain rule on the moduli kernels. Dropping the second is the classic "
        f"omission and would show up here as a large, Q-dependent shortfall. "
        f"See VISCO_KERNEL_NOTES.md section 6."
    )
