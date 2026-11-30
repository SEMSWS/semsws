# SPDX-License-Identifier: GPL-3.0-or-later
"""S6b — the `cc_pair` sensitivity kernel against finite differences.

S6a checked that the adjoint source is dJ/du: the measurement itself. This one
checks what the measurement is *for* — that the model kernel the backward sweep
accumulates really is dJ/dm.

The comparison is a directional derivative, not an integral of the kernel:

    J(m + δm) − J(m − δm)
    ───────────────────── ≈ Σ_q w_q · detJ_q · K_q · δm_q
              2

`δm` is a smooth bump of a few wavelengths — a single-node spike is a
sub-element feature the wavefield cannot resolve, so its difference drowns in
round-off.

Three things make this test what it is:

- **A separate solver process per probe.** `StiffnessIntegratorFactory` *copies*
  the material fields at setup, so mutating the material in-process after setup
  does not change the forward solution: the difference comes out identically
  zero and the test passes while verifying nothing.

- **`δm` is what the solver used, not what we asked for.** The grid model is
  bilinearly interpolated onto GLL nodes, so the perturbation that actually
  reached the operator is the difference of two `semsws_export_model` outputs.
  Taking it from the ASCII grid instead would compare against a perturbation
  the solver never saw.

- **The measure is established, not assumed.** The kernels accumulate a
  *density* — `K_λ += -(∇·u)(∇·λ*)·dt` carries no quadrature weight — while the
  material enters the partial-assembly stiffness kernel as a raw nodal value
  with `w·detJ` applied separately. That predicts the weighted sum, but the
  prediction is checked: `field_dot` reports both sums and the test asserts
  which one the finite difference agrees with.

- **The end taper is switched off** (`inversion.adjoint_taper`). It is not
  reflected in J, so while it is on the kernel is the gradient of a slightly
  different functional and this comparison cannot close — it measures 1.09-1.15
  instead of 1. Production keeps the taper by default; a gradient check is
  exactly the case that needs it off.

All three parameters are probed, and none is redundant:

- **Vp** moves λ only, so it isolates `K_λ`.
- **Vs** moves μ *and* λ (λ = ρ(Vp²−2Vs²)), so `K_Vs = 2ρVs·K_μ − 4ρVs·K_λ`
  exercises the Save-time chain rule including the sign of its λ term.
- **ρ** moves λ, μ *and* ρ, so it needs the full
  `K_ρ + (λ/ρ)·K_λ + (μ/ρ)·K_μ`. Before this test existed, `Save()` wrote
  `K_ρ` alone, which made the exported ρ gradient a partial derivative at fixed
  Lamé parameters while Vp and Vs were partials at fixed (Vp, Vs, ρ) — a mixed
  parameterisation that `update_model` then consumed as if it were one
  gradient. The ρ probe is what pins that down.

The observed CC is all zeros, so the residual is the whole modelled correlation
and J depends on the model everywhere the wavefield does. That does mean the
lag alignment of the *observed* CC is not exercised here — with an all-zero
observation a mis-shifted read of it changes nothing. `cc_misfit_test` covers
that separately, by generating the observed CC from the recorded traces
themselves and requiring J = 0.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

NT = 1200
DT = 2.5e-4
SPACE_DIM = 2
SHOT_ID = 0

VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0

# Mesh and source. Kept as module constants rather than inlined so the geometry
# and frequency can be varied without touching the body of the test.
MESH_ORIGIN = (0.0, 0.0)
MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (20, 20)
MAX_FREQ = 25.0
ABSORBING_SIDES: list[str] = []
# Sponge thickness is a LENGTH, so it has to be set against the element size and
# the wavelength, not left at a value that suited an earlier domain. A few
# hundred metres in a 36 km domain with 600 m elements is under one element and
# absorbs nothing, which shows up as a coda that never decays.
ABSORBING_THICKNESS = 300.0

SRC_POS = (700.0, 1000.0)
SRC_DIR = (0.0, -1.0)
SRC_F0 = 20.0
SRC_T0 = 0.06

# Model grid: fine enough that the bump below is well resolved by the bilinear
# interpolation onto GLL nodes (element size is 100 m).
GRID_N = 81
GRID_D = 25.0

STATIONS = {"R0001": (900.0, 1000.0), "R0002": (1300.0, 1000.0)}
ENDPOINTS = [("R0001", 0), ("R0001", 1), ("R0002", 0), ("R0002", 1)]
PAIRS = [(0, 2), (1, 3), (0, 3)]

# Probe bumps: centre, width, which parameter, and peak amplitude. Centres sit
# in the illuminated region between the source at (700, 1000) and the two
# stations, well clear of the domain edges.
BUMP_SIGMA = 150.0
PROBES = [
    ("vp_mid", "vp", (1000.0, 1000.0), 3.0),
    ("vp_off", "vp", (1100.0, 1120.0), 3.0),
    ("vp_near", "vp", (850.0, 920.0), 3.0),
    ("vs_mid", "vs", (1000.0, 1000.0), 2.0),
    ("rho_mid", "rho", (1000.0, 1000.0), 3.0),
]

# Ratio FD / DOT_WEIGHTED. Measured at this config: Vp 1.018, Vs 0.997,
# rho 0.995. What is left is not finite-difference truncation -- the ratio is
# unchanged when the bump amplitude varies by 10x -- but it is not one single
# effect either, and the dt behaviour says so:
#
#   dt        Vp       Vs       rho
#   2.5e-4    1.0184   0.9967   0.9949
#   1.25e-4   1.0122   0.9859   0.9977
#   6.25e-5   1.0092   0.9794   0.9991
#
# rho converges to 1. Vs *diverges*, which rules out a discretisation gap in
# time: the mesh is spatially under-resolved for shear at this frequency
# (Vs/f0 = 87 m inside a 100 m element, ~2.6 GLL points; evaluate_mesh reports
# PPW 2.77 for every element), and refining dt only strips away the temporal
# error that was partly cancelling it. The 3D sibling module resolves S
# properly and lands at 0.993-1.007 for the same quantities.
#
# So RTOL is set by the resolution of this deliberately cheap mesh, not by the
# kernel. It is still far tighter than the three defects this test found:
# the adjoint sign error read -1.1, the rho chain-rule omission -0.21, and the
# end taper 1.09-1.15. Lowering f0 here does NOT help -- it needs the domain
# and record length rescaled with it, which is what the 3D module does.
RTOL = 3e-2


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _noise_rows(n_lag: int) -> np.ndarray:
    """A non-zero observed CC for the noise-model variant: the jitter
    directions are IFFT[phi_j C_obs], so an all-zero observation would leave
    the low-rank term empty and the variant would test the whitening alone.
    A 20 Hz wavelet at a few lags. Its size, 3e-13, is about a four-
    thousandth of the modelled correlation's (~1e-9 here), which with
    jitter_var 0.05 still puts the diagonal of V^T V at 6-7 per direction
    (0.02 to 38 across them; measured with the writer's prototype), so the
    low-rank term is far from negligible in J."""
    lag = (np.arange(n_lag) - (NT - 1)) * DT
    rows = np.zeros((len(PAIRS), n_lag))
    for m in range(len(PAIRS)):
        a = (np.pi * SRC_F0 * (lag - 0.02 * (m + 1))) ** 2
        rows[m] = 3e-13 * (1.0 - 2.0 * a) * np.exp(-a)
    return rows


def _write_noise_model(cc) -> None:
    """noise_psd_CC on 0..119 Hz at 1 Hz, used over 3..60 Hz, and the jitter
    over the same band. The scale is arbitrary for a gradient check -- the
    finite difference and the kernel see the same J -- and it is not a
    realistic one: J comes out near 1e12."""
    nf = 120
    f = np.arange(nf) * 1.0
    psd = np.zeros((len(PAIRS), nf))
    band = (f >= 3.0) & (f <= 60.0)
    for m in range(len(PAIRS)):
        psd[m, band] = 1e-30 * (1.0 + 0.3 * np.sin(f[band] / 7.0 + m))
    cc.create_dataset("noise_psd_CC", data=psd)
    cc.attrs["noise_df"] = 1.0
    cc.attrs["jitter_var"] = 0.05
    cc.attrs["jitter_width"] = 10.0
    cc.attrs["jitter_band"] = np.array([5.0, 55.0])
    cc.attrs["n_rep"] = np.int64(6)


def _write_bundle(path: Path, cc_rows: np.ndarray | None = None,
                  noise: bool = False) -> None:
    """A cc_pair file with no traces. `cc_rows` defaults to an all-zero
    observed CC, which makes the residual the whole modelled correlation.
    `noise` adds the noise model, and with it a non-zero observation."""
    n_lag = 2 * NT - 1
    if cc_rows is None:
        cc_rows = _noise_rows(n_lag) if noise else np.zeros((len(PAIRS), n_lag))
    ref = [(e[0], "DISP", "xyz"[e[1]]) for e in ENDPOINTS]
    write_observation(path, dt=DT, nt=NT, dim=SPACE_DIM, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": SRC_POS, "f": SRC_DIR,
                                "stf": 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS,
                      cc=([(ref[a], ref[b]) for a, b in PAIRS], np.asarray(cc_rows, float),
                          -(NT - 1) * DT))
    if noise:
        with h5py.File(path, "r+") as f:
            _write_noise_model(f[f"shots/{SHOT_ID}/cc"])


def _bump(param: str, centre: tuple[float, float], amp: float,
          scale: float = 1.0) -> np.ndarray:
    """A Gaussian bump on the (vp, vs, rho) grid, additive on one parameter.

    `scale` widens the perturbation for a single-precision build, where the
    double-tuned `amp` is below the step at which the two misfits still
    differ by more than rounding noise; it is 1 in double. See the
    fd_bump_scale fixture in test/conftest.py.
    """
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")   # x fastest, matching the file
    r2 = (gx - centre[0]) ** 2 + (gy - centre[1]) ** 2
    b = scale * amp * np.exp(-r2 / (2.0 * BUMP_SIGMA ** 2))
    d = np.zeros((GRID_N * GRID_N, 3))
    d[:, {"vp": 0, "vs": 1, "rho": 2}[param]] = b.reshape(-1)
    return d


def _write_grid_model(path: Path, delta: np.ndarray | None = None) -> None:
    """Grid material file: a `columns` header naming the columns, then one
    `x y vp vs rho` per point. Every row carries its own coordinates, so the
    row order is free; it stays x fastest to match `_bump`'s meshgrid."""
    vals = np.tile(np.array([VP0, VS0, RHO0]), (GRID_N * GRID_N, 1))
    if delta is not None:
        vals = vals + delta
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    lines = ["columns x y vp vs rho"]
    lines += [f"{x:.12g} {y:.12g} {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}"
              for x, y, v in zip(gx.reshape(-1), gy.reshape(-1), vals)]
    path.write_text("\n".join(lines) + "\n")


def _config(path: Path, bundle: Path, model: Path, outdir: Path,
            kernel_dir: Path, mode: str, device: str, normalize: bool = False) -> Path:
    cfg = {
        "name": "cc kernel fd",
        "simulation": {"scaling": scaling_mode(),
            "dimension": 2,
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
            # comparison cannot close: it measures 1.09-1.15 instead of 1.
            # Off is what makes the adjoint source exactly -dJ/dm.
            "adjoint_taper": {"enabled": False},
        },
    }
    if normalize:
        cfg["inversion"]["cc_pair_normalize"] = True
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH; pass --mpi-cmd or add it")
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


def _read_dots(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = float(v)
    return out


@pytest.fixture(scope="module",
                params=[(1, "plain"), (2, "plain"), (1, "noise"), (2, "noise"),
                        (1, "normalized"), (2, "normalized")],
                ids=["np1", "np2", "np1-noise", "np2-noise", "np1-normalized",
                     "np2-normalized"])
def base_run(request, tmp_path_factory, executable, mpi_cmd, device_type):
    """One `mode: inversion` run on the unperturbed model, plus its exported
    model. Module-scoped: every probe reuses the same kernel.

    Run at one and two ranks. Two is not redundant: the kernel is accumulated
    on each rank's own elements and `field_dot` reduces across ranks, so a
    partitioning or reduction mistake shows up only here. Every tool in the
    chain is launched at the same rank count as the solver, because the .bp
    files carry that partition.

    The `-noise` runs carry `noise_psd_CC` and the jitter attributes, so J is
    the Gaussian likelihood and the adjoint source its whitened gradient. The
    kernel must still be dJ/dm.

    The `-normalized` runs set `inversion.cc_pair_normalize`, so each pair's
    correlations are divided by their own norms. An all-zero observation has
    no shape and is refused there, so they read the noise variant's wavelets,
    whose shape is nothing like the modelled correlation's: the residual is of
    order one, and J near its largest, where it moves least with the model.
    Not the correlations of a nearby medium: the stations stand on the
    horizontal line through a vertical force in a box symmetric about it, so
    their x motion is the mesh's asymmetry alone, 1e-3 to 1e-2 of the
    vertical, and divided by its own norm that is a shape any bump off the
    line remakes -- one 3 m/s Vp bump took J from 0.085 to 0.25.
    """
    root = tmp_path_factory.mktemp("cc_kernel_fd")
    nprocs, variant = request.param
    normalize = variant == "normalized"

    bundle = root / "bundle.h5"
    _write_bundle(bundle, _noise_rows(2 * NT - 1) if normalize else None,
                  noise=variant == "noise")

    model = root / "model_base.txt"
    _write_grid_model(model)

    kernel_dir = root / "kernels"
    outdir = root / "out"
    kernel_dir.mkdir()
    outdir.mkdir()
    cfg = _config(root / "config_base.yaml", bundle, model, outdir,
                  kernel_dir, "inversion", device_type, normalize)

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
        "normalize": normalize,
        "kernels": kernels, "neg": neg,
        "misfit0": _misfit(kernel_dir),
    }


@pytest.mark.parametrize("probe", PROBES, ids=[p[0] for p in PROBES])
def test_cc_kernel_matches_finite_difference(base_run, executable, mpi_cmd,
                                             device_type, probe,
                                             fd_bump_scale,
        fd_rtol_floor, solver_precision):
    name, param, centre, amp = probe
    root = base_run["root"]
    nprocs = base_run["nprocs"]
    work = root / name
    work.mkdir()

    # The widened step is for a J that is the square of the traces, whose
    # relative change under a bump is small beside its rounding. The
    # normalised J is a sum of 1 - cos, of order one, rounded at 1e-7 of
    # that, and far from quadratic in the model: the 30x bump read its
    # kernel 0.07 to 31 times the difference, the plain step agrees.
    delta = _bump(param, centre, amp, 1.0 if base_run["normalize"] else fd_bump_scale)

    misfits = {}
    for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
        model = work / f"model_{tag}.txt"
        _write_grid_model(model, sign * delta)
        kdir = work / f"kernels_{tag}"
        odir = work / f"out_{tag}"
        kdir.mkdir()
        odir.mkdir()
        cfg = _config(work / f"config_{tag}.yaml", base_run["bundle"], model,
                      odir, kdir, "misfit_only", device_type, base_run["normalize"])
        _launch(executable, ["--config", str(cfg)], mpi_cmd, nprocs)
        misfits[tag] = _misfit(kdir)
        if tag == "plus":
            plus_cfg = cfg

    fd = 0.5 * (misfits["plus"] - misfits["minus"])
    # In single precision the normalised J of a perturbed model carries
    # about 1e-4 of rounding from the forward run (the shapes of float
    # correlations; 1.1e-4 and 0.7e-4 off on vp_mid at np 1 and 2, 2e-5 on
    # rho_mid, whose kernels matched double's to 0.1% and 0.3%), and the step
    # cannot widen to beat it (above). A difference under 2e-3 is then not
    # resolved to the tolerance, and is not taken as a check.
    if base_run["normalize"] and solver_precision == "single" and abs(fd) < 2e-3:
        pytest.skip(f"{name}: a normalised difference of {fd:.2e} is not resolved in "
                    f"single precision (rounding ~1e-4)")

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
