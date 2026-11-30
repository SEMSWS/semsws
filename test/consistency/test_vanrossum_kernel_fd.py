# SPDX-License-Identifier: GPL-3.0-or-later
"""vanrossum kernels against finite differences, every option, on the
single-physics inversion (AdjointSimulation), acoustic and elastic.

The coupled inversion has its own checks in test_coupled_kernel_fd.py; this is
the other path to the same adjoint source. Every combination of

    vanrossum_normalization   observed | self
    vanrossum_normalize_unit  trace | window
    vanrossum_polarity_split  true | false
    vanrossum_amplitude_weight 0 | 0.3 (self only)

is run on the 2D harnesses of test_acoustic_kernel_fd.py (vp, PS) and
test_visco_kernel_fd.py (vs, DISP, attenuation off), with their geometry,
their bump and their tolerance (1% acoustic, 0.3% elastic).

`energy_floor_rel: 1e-4` is on, as in the runs. Without it the elastic case
measures noise: the stations sit level with a vertical force in a symmetric
box, so their horizontal displacement is round-off (2e-7 and 1e-9 of the
vertical's weighted energy), and a misfit that divides each component by its
own observed energy blows that up -- the vs ratio is 0.60 for vanrossum
without the floor, 0.9995 with it, while L2 and
normalized_correlation (which do not divide a component by its own energy)
agree either way. The floor is what keeps such a component out of J.

Those harnesses observe zeros, which vanrossum -- normalised by the observed
energy -- cannot use. The observed data here are the synthetic of the
starting model itself, delayed by 6 ms and scaled by 0.8, so both the shape
and the amplitude differ; their weight is two windows, the first and second
halves of the record with a gap and tapered edges, so that the per-window
unit has two windows to normalise.

The self-normalised misfit is more nonlinear in the model than the
observed-normalised one, and the harnesses' bump leaves a truncation error of
a few 1e-3 on it (coupled vp: 1.7e-3 at the default bump, 5e-6 at a quarter
of it). Its probes use a quarter of the bump.

The elastic vs response is curved too, at the 30x bump a single build widens
to: observed/trace/split reads 0.9991 at 3x, 0.9936 at 10x and 0.9464 at 30x,
and the same in double, so that is truncation and not round-off. The elastic
probes stop the widening at 3x (ELASTIC_BUMP_CAP), where single is still
clear of its noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_acoustic_kernel_fd as A  # noqa: E402
import test_visco_kernel_fd as V  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402

SHIFT, SCALE = 6.0e-3, 0.8
SELF_BUMP = 0.25
ELASTIC_BUMP_CAP = 3.0

PATTERNS = []
for _norm in ("observed", "self"):
    for _unit in ("trace", "window"):
        for _split in (True, False):
            for _lam in ((0.0, 0.3) if _norm == "self" else (0.0,)):
                PATTERNS.append(pytest.param(
                    _norm, _unit, _split, _lam,
                    id=f"{_norm}-{_unit}-{'split' if _split else 'nosplit'}-lam{_lam:g}"))


def _two_windows(nt: int) -> np.ndarray:
    t = np.arange(nt) / nt
    w = np.zeros(nt)
    for a, b in ((0.05, 0.45), (0.55, 0.95)):
        e = np.clip(np.minimum((t - a) / 0.05, (b - t) / 0.05), 0.0, 1.0)
        w = np.maximum(w, 0.5 - 0.5 * np.cos(np.pi * e))
    return w


def _setup(mod, kind: str, work: Path, device: str):
    """Zero-trace bundle, starting model, its synthetic; then the observed
    bundle built from that synthetic. Returns (bundle, model, channel)."""
    work.mkdir(parents=True, exist_ok=True)
    zero = work / "zero.h5"
    mod._write_bundle(zero)
    model = work / "m0.txt"
    mod._write_grid_model(model)
    kd = work / "k_syn"; kd.mkdir()
    od = work / "o_syn"; od.mkdir()
    cfg = _config(mod, kind, work / "c_syn.yaml", zero, model, od, kd, "misfit_only",
                  device, {})
    mod._launch(EXE[0], ["--config", str(cfg)], MPI[0], 1)
    syn = kd / f"synthetic{mod.SHOT_ID:04d}.h5"
    assert syn.exists(), f"no synthetic: {list(kd.iterdir())}"
    channel = "PS" if kind == "acoustic" else "DISP"
    bundle = work / "obs.h5"
    bundle.write_bytes(zero.read_bytes())
    from semsws_driver.io.observation import read_records
    rec = read_records(syn, mod.SHOT_ID)
    with h5py.File(bundle, "r+") as f:
        g = f[f"shots/{mod.SHOT_ID}/data/{channel}"]
        nt = int(f.attrs["n_samples"]); dt = float(f.attrs["dt"])
        k = int(round(SHIFT / dt))
        w = _two_windows(nt)
        for i, r in enumerate(n.decode() for n in g["name"][...]):
            x = np.asarray(rec.record(r, channel), dtype=np.float64).reshape(-1, nt)
            o = np.zeros_like(x); o[:, k:] = SCALE * x[:, :nt - k]
            g["data"][i] = o.reshape(g_shape(kind, nt)).astype(np.float32)
            g["weight"][i] = np.broadcast_to(w, o.shape).reshape(g_shape(kind, nt)).astype(np.float32)
    return bundle, model


def g_shape(kind: str, nt: int):
    return (nt,) if kind == "acoustic" else (2, nt)


def _config(mod, kind, path, bundle, model, outdir, kdir, mode, device, inversion):
    if kind == "acoustic":
        p = mod._config(path, bundle, model, outdir, kdir, mode, device)
    else:
        p = mod._config(path, bundle, model, outdir, kdir, mode, False, device)
    cfg = yaml.safe_load(p.read_text())
    cfg["inversion"].update(inversion)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


EXE: list = [None]
MPI: list = [None]


def _probe(mod, kind, param, work, device, inversion, bump_scale):
    bundle, base = _setup(mod, kind, work, device)
    kdir = work / "kernels"; kdir.mkdir()
    odir = work / "out"; odir.mkdir()
    cfg0 = _config(mod, kind, work / "c0.yaml", bundle, base, odir, kdir, "inversion",
                   device, inversion)
    mod._launch(EXE[0], ["--config", str(cfg0)], MPI[0], 1)
    kernel = kdir / f"kernel_{param}_src{mod.SHOT_ID:03d}.bp"
    assert kernel.exists(), f"no kernel: {[p.name for p in kdir.iterdir()]}"
    export = _tool(EXE[0], "semsws_export_model")
    e0 = work / "e0"; e0.mkdir()
    mod._launch(export, ["--config", str(cfg0), "--output-dir", str(e0)], MPI[0], 1)
    neg = work / f"neg_{param}.bp"
    mod._launch(_tool(EXE[0], "scale_field"),
                ["--input", str(e0 / f"{param}.bp"), "--output", str(neg), "--scale", "-1"],
                MPI[0], 1)
    delta = mod._bump(bump_scale)
    misfits, plus_cfg = {}, None
    for sign, tag in ((1.0, "plus"), (-1.0, "minus")):
        m = work / f"m_{tag}.txt"
        mod._write_grid_model(m, sign * delta, param=param)
        kd = work / f"k_{tag}"; kd.mkdir()
        od = work / f"o_{tag}"; od.mkdir()
        c = _config(mod, kind, work / f"c_{tag}.yaml", bundle, m, od, kd, "misfit_only",
                    device, inversion)
        mod._launch(EXE[0], ["--config", str(c)], MPI[0], 1)
        misfits[tag] = mod._misfit(kd)
        if tag == "plus":
            plus_cfg = c
    fd = 0.5 * (misfits["plus"] - misfits["minus"])
    ep = work / "ep"; ep.mkdir()
    mod._launch(export, ["--config", str(plus_cfg), "--output-dir", str(ep)], MPI[0], 1)
    dm = work / f"d{param}.bp"
    mod._launch(_tool(EXE[0], "sum_kernels"),
                ["--config", str(cfg0), "--inputs", f"{ep / (param + '.bp')},{neg}",
                 "--output", str(dm)], MPI[0], 1)
    dot_file = work / "dot.txt"
    mod._launch(_tool(EXE[0], "field_dot"),
                ["--config", str(cfg0), "--a", str(kernel), "--b", str(dm),
                 "--output", str(dot_file)], MPI[0], 1)
    dot = mod._dots(dot_file)["DOT_WEIGHTED"]
    j0 = mod._misfit(kdir)
    return fd, dot, j0


@pytest.mark.parametrize("kind", ["acoustic", "elastic"])
@pytest.mark.parametrize("norm,unit,split,lam", PATTERNS)
def test_vanrossum_kernel_every_option(tmp_path, executable, mpi_cmd, device_type,
                                       fd_bump_scale, fd_rtol_floor, kind, norm, unit,
                                       split, lam):
    EXE[0], MPI[0] = executable, mpi_cmd
    mod, param = (A, "vp") if kind == "acoustic" else (V, "vs")
    inversion = {"misfit_type": "vanrossum", "vanrossum_tau": 0.02,
                 "vanrossum_polarity_split": split,
                 "vanrossum_normalization": norm, "vanrossum_normalize_unit": unit,
                 "energy_floor_rel": 1.0e-4}
    if lam:
        inversion["vanrossum_amplitude_weight"] = lam
    scale = min(fd_bump_scale, ELASTIC_BUMP_CAP) if kind == "elastic" else fd_bump_scale
    scale *= SELF_BUMP if norm == "self" else 1.0
    fd, dot, j0 = _probe(mod, kind, param, tmp_path, device_type, inversion, scale)
    ratio = fd / dot
    print(f"\nvanrossum {kind} {param} {norm}/{unit}/split={split}/lam={lam}: "
          f"FD={fd:+.6e} kernel={dot:+.6e} ratio={ratio:.6f} J0={j0:.6e}")
    assert j0 > 0.0
    assert abs(fd) > 1e-9 * j0, "perturbation too small to measure"
    assert abs(ratio - 1.0) < mod.RTOL + fd_rtol_floor
