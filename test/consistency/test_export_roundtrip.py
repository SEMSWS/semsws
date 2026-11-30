# SPDX-License-Identifier: GPL-3.0-or-later
"""`semsws_export_model` must return the velocities the model file supplied.

Under attenuation the stored moduli are the *unrelaxed* ones -- the material
applies `kappa_u = c_kappa * kappa_user` in `ApplyAttenuationCorrection()` so
that the phase velocity at f0 comes out at the user's value. A velocity formed
naively as `sqrt(M/rho)` is therefore the omega -> infinity velocity, larger by
`sqrt(c)`: 6.3% at Q = 20, 0.6% at Q = 200, and exactly 0 without attenuation.

That mattered because the export is not a diagnostic. The FWI tools consume
these `.bp` fields as the model, so an inversion under attenuation would take
`sqrt(c)` per iteration of pure bookkeeping drift, and a gradient computed
against the model file's parameterisation would not be the gradient of what
`update_model` actually moves. It went unnoticed because every non-attenuating
test has c = 1, where the two velocities coincide identically.

The Q field is deliberately non-uniform. With a single Q the error is one
constant factor on a constant field, which several plausible bugs reproduce;
with two Q values an undivided correction turns a constant Vp into a
two-valued one, so the RMS check below cannot be satisfied by any rescaling.

Velocities are recovered through `field_dot`'s self inner product rather than
by reading ADIOS2 from Python: `DOT` is the plain unweighted sum of squares, so
`sqrt(DOT_f / N)` is the RMS of field f, and N comes from the density field
whose value is known. That keeps the test to the project's own tools.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

VP0, VS0, RHO0 = 3000.0, 1732.0, 2500.0
Q_LO, Q_HI = 20.0, 200.0
N_UNITS = 3
F0 = 20.0

GRID_N = 41
GRID_D = 50.0
MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (10, 10)

# The exported field is constant, so RMS is the value itself and the tolerance
# is only interpolation and float noise. The defect this guards against is
# 6.3e-2 at Q = 20, three orders of magnitude above this.
RTOL = 1e-6


def _write_grid_model(path: Path, attenuation: bool) -> None:
    """A `columns` header, then one `x y vp vs rho [qkappa qmu]` per point."""
    n = GRID_N * GRID_N
    ax = np.arange(GRID_N) * GRID_D
    gxa, gya = np.meshgrid(ax, ax, indexing="xy")
    gx, gy = gxa.reshape(-1), gya.reshape(-1)
    if attenuation:
        # Two Q values, split on the grid's second half. See the docstring.
        q = np.where(np.arange(n) < n // 2, Q_LO, Q_HI)
        lines = ["columns x y vp vs rho qkappa qmu"]
        lines += [f"{gx[i]:.12g} {gy[i]:.12g} "
                  f"{VP0:.12g} {VS0:.12g} {RHO0:.12g} {q[i]:.12g} {q[i]:.12g}"
                  for i in range(n)]
    else:
        lines = ["columns x y vp vs rho"]
        lines += [f"{gx[i]:.12g} {gy[i]:.12g} "
                  f"{VP0:.12g} {VS0:.12g} {RHO0:.12g}" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def _config(path: Path, model: Path, attenuation: bool) -> Path:
    cfg = {
        "name": "export roundtrip",
        "simulation": {
            "dimension": 2, "order": 3, "steps": 1, "dt": 1.0e-4,
            "mode": "forward", "directory": str(path.parent),
            "log_interval": 100000,
        },
        "mesh": {
            "type": "internal", "origin": [0.0, 0.0],
            "size": list(MESH_SIZE), "elements": list(MESH_ELEMENTS),
            "max_freq": 25.0, "ppw": 3.0,
        },
        "material": {
            "type": "isotropic_elastic", "format": "grid", "file": str(model),
            "attenuation": ({"enabled": True, "f0": F0, "n_units": N_UNITS}
                            if attenuation else {"enabled": False}),
        },
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        # export_model validates the whole config, so a source is required even
        # though nothing is propagated here.
        "sources": {"list": [{
            "type": "force",
            "location": [1000.0, 1000.0],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.06,
                        "amplitude": 1.0},
        }]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _adios2_config(path: Path, bp_dir: Path) -> Path:
    """Re-read an exported model through `format: adios2`.

    This is the shape the solver actually accepts: a top-level `format` plus
    `*_file` keys, with the Q paths under `attenuation.files`. The Q entries
    are `qinv_*`, and the files they name hold 1/Q.
    """
    cfg = yaml.safe_load(_config(path.parent / "_base.yaml",
                                 Path("unused"), True).read_text())
    cfg["material"] = {
        "type": "isotropic_elastic",
        "format": "adios2",
        "vp_file": str(bp_dir / "vp.bp"),
        "vs_file": str(bp_dir / "vs.bp"),
        "rho_file": str(bp_dir / "rho.bp"),
        "attenuation": {
            "enabled": True, "f0": F0, "n_units": N_UNITS,
            "files": {"qinv_kappa": str(bp_dir / "qinv_kappa.bp"),
                      "qinv_mu": str(bp_dir / "qinv_mu.bp")},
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


from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402



def _dots(path: Path) -> dict[str, float]:
    return {k.strip(): float(v)
            for k, v in (l.split("=", 1) for l in path.read_text().splitlines()
                         if "=" in l)}


@pytest.mark.parametrize("attenuation", [False, True],
                         ids=["elastic", "attenuating"])
def test_exported_velocities_match_the_model_file(tmp_path, executable,
                                                  mpi_cmd, attenuation,
                                                  same_answer_rtol):
    nprocs = 1
    model = tmp_path / "m.txt"
    _write_grid_model(model, attenuation)
    cfg = _config(tmp_path / "c.yaml", model, attenuation)

    out = tmp_path / "e"; out.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(out)], mpi_cmd, nprocs)

    sums = {}
    for f in ("vp", "vs", "rho"):
        dot = tmp_path / f"dot_{f}.txt"
        _launch(_tool(executable, "field_dot"),
                ["--config", str(cfg), "--a", str(out / f"{f}.bp"),
                 "--b", str(out / f"{f}.bp"), "--output", str(dot)],
                mpi_cmd, nprocs)
        sums[f] = _dots(dot)["DOT"]

    npts = sums["rho"] / (RHO0 ** 2)
    assert npts > 1.0, f"degenerate point count {npts} from the density field"

    for f, want in (("vp", VP0), ("vs", VS0)):
        got = math.sqrt(sums[f] / npts)
        assert abs(got / want - 1.0) < max(RTOL, same_answer_rtol), (
            f"{'attenuating' if attenuation else 'elastic'}: exported {f} RMS "
            f"is {got:.6f}, model file says {want}. Under attenuation this is "
            f"sqrt(unrelaxed correction) -- the export must divide it out so "
            f"the round trip through a model file is the identity."
        )


def _dot(executable, mpi_cmd, cfg: Path, a: Path, b: Path, out: Path,
         nprocs: int = 1) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, nprocs)
    return _dots(out)["DOT"]


def test_exported_q_is_one_over_q_and_survives_a_round_trip(
        tmp_path, executable, mpi_cmd, np_procs):
    """The Q model file holds 1/Q, and export -> load -> export is exact.

    Two separate claims, because they fail differently.

    The first is that the file is in 1/Q at all. Writing Q here would leave
    `update_model` stepping a Q model with a `dJ/d(1/Q)` gradient, which runs
    and produces a step with the wrong sign and a per-point Q^2 scaling error
    -- nothing crashes, the model just drifts the wrong way. The two Q values
    in the model file are 20 and 200, so a Q field has RMS ~1.4e2 and a 1/Q
    field ~3e-2; the check below cannot be fooled by the GLL points not being
    split evenly between the two halves.

    The second is that reading the file back reproduces it. The conversion is
    an involution guarded at zero, so the composite must be the identity; a
    one-sided conversion, or a guard on only one side, shows up here as the
    second export disagreeing with the first. `field_dot` gives this exactly:
    if A and B are the same field then <A,B> equals <A,A>.

    Run at whatever `--np` is given. The .bp writer is MPI-collective and the
    reader enforces a matching rank count, so a conversion or an attribute
    written on only some ranks is a multi-rank failure that a single-rank run
    cannot see.
    """
    model = tmp_path / "m.txt"
    _write_grid_model(model, attenuation=True)
    cfg = _config(tmp_path / "c.yaml", model, attenuation=True)

    e1 = tmp_path / "e1"; e1.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(e1)], mpi_cmd, np_procs)

    for name in ("qinv_kappa.bp", "qinv_mu.bp"):
        assert (e1 / name).exists(), (
            f"{name} missing; export wrote {[p.name for p in e1.iterdir()]}")

    rho_dot = _dot(executable, mpi_cmd, cfg, e1 / "rho.bp", e1 / "rho.bp",
                   tmp_path / "d_rho.txt", np_procs)
    npts = rho_dot / (RHO0 ** 2)

    for name in ("qinv_kappa", "qinv_mu"):
        d = _dot(executable, mpi_cmd, cfg, e1 / f"{name}.bp", e1 / f"{name}.bp",
                 tmp_path / f"d_{name}.txt", np_procs)
        rms = math.sqrt(d / npts)
        assert 1.0 / Q_HI <= rms <= 1.0 / Q_LO, (
            f"{name}.bp has RMS {rms:.6g}, which is outside "
            f"[{1.0 / Q_HI:.4g}, {1.0 / Q_LO:.4g}] -- the range 1/Q must fall "
            f"in for Q between {Q_LO} and {Q_HI}. An RMS near "
            f"{math.sqrt((Q_LO ** 2 + Q_HI ** 2) / 2):.4g} means the file was "
            f"written in Q. See Q_PARAMETERISATION.md."
        )

    cfg2 = _adios2_config(tmp_path / "c2.yaml", e1)
    e2 = tmp_path / "e2"; e2.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg2), "--output-dir", str(e2)], mpi_cmd, np_procs)

    for name in ("qinv_kappa", "qinv_mu"):
        aa = _dot(executable, mpi_cmd, cfg, e1 / f"{name}.bp",
                  e1 / f"{name}.bp", tmp_path / f"r_{name}_aa.txt", np_procs)
        ab = _dot(executable, mpi_cmd, cfg, e1 / f"{name}.bp",
                  e2 / f"{name}.bp", tmp_path / f"r_{name}_ab.txt", np_procs)
        assert abs(ab / aa - 1.0) < RTOL, (
            f"{name} changed across export -> load -> export: <A,B>/<A,A> = "
            f"{ab / aa:.12g}. The Q <-> 1/Q map is an involution, so the "
            f"composite has to be the identity."
        )


def test_update_model_keeps_the_quantity_tag(tmp_path, executable, mpi_cmd):
    """An inversion has to be able to read back its own output.

    `update_model` rewrites the model every iteration. If it drops the
    `quantity` attribute, the next iteration's solver refuses the file it just
    produced -- which is what happened the first time the Q inversion ran: it
    completed iteration 1 and every shot of iteration 2 aborted at config
    validation. Being agnostic about what a field means is what makes these
    tools reusable; discarding what the file says it is turns that into a
    silent loss of identity.
    """
    model = tmp_path / "m.txt"
    _write_grid_model(model, attenuation=True)
    cfg = _config(tmp_path / "c.yaml", model, attenuation=True)

    e1 = tmp_path / "e1"; e1.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(e1)], mpi_cmd, 1)

    # A zero direction: the point is the metadata, not the arithmetic.
    grad = tmp_path / "zero.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(e1 / "qinv_kappa.bp"), "--output", str(grad),
             "--scale", "0.0"], mpi_cmd, 1)

    stepped = tmp_path / "stepped.bp"
    _launch(_tool(executable, "update_model"),
            ["--model", str(e1 / "qinv_kappa.bp"), "--gradient", str(grad),
             "--output", str(stepped), "--lr", "1e-4", "--no-normalize"],
            mpi_cmd, 1)

    # Feed the stepped model back exactly as the next iteration would.
    cfg2 = _adios2_config(tmp_path / "c2.yaml", e1)
    spec = yaml.safe_load(cfg2.read_text())
    spec["material"]["attenuation"]["files"]["qinv_kappa"] = str(stepped)
    cfg2.write_text(yaml.safe_dump(spec, sort_keys=False))

    out = tmp_path / "e2"; out.mkdir()
    tool = _tool(executable, "semsws_export_model")
    res = subprocess.run(launcher_argv() + [str(tool), "--config", str(cfg2), "--output-dir",
                          str(out)], capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode == 0, (
        "the solver refused a model update_model had just written:\n"
        + (res.stdout + res.stderr)[-1500:]
    )


@pytest.mark.parametrize(
    "swap",
    [("qinv_kappa", "vp.bp"), ("vs_file", "rho.bp"), ("vp_file", "qinv_mu.bp")],
    ids=["vp-as-qinv", "rho-as-vs", "qinv-as-vp"],
)
def test_a_path_pointing_at_another_field_is_rejected(tmp_path, executable,
                                                      mpi_cmd, np_procs, swap):
    """A model path must not silently accept whatever file it is given.

    Every field .bp has the same shape, so a wrong path is not a shape error --
    it loads. Vp read as 1/Q becomes a Q of ~3e-4; 1/Q read as Vp becomes a
    velocity of 0.03 m/s. Both are absurd, and both would run. So each file
    records which field it holds and each loader asks for the one it wants.

    Parameterised across the Q and the velocity paths because the point is the
    rule, not the Q special case: a check that only covered Q would leave the
    same mistake unguarded everywhere else.
    """
    key, wrong_file = swap
    model = tmp_path / "m.txt"
    _write_grid_model(model, attenuation=True)
    cfg = _config(tmp_path / "c.yaml", model, attenuation=True)

    e1 = tmp_path / "e1"; e1.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(e1)], mpi_cmd, np_procs)

    cfg2 = _adios2_config(tmp_path / "c2.yaml", e1)
    spec = yaml.safe_load(cfg2.read_text())
    if key.endswith("_file"):
        spec["material"][key] = str(e1 / wrong_file)
    else:
        spec["material"]["attenuation"]["files"][key] = str(e1 / wrong_file)
    cfg2.write_text(yaml.safe_dump(spec, sort_keys=False))

    out = tmp_path / "e2"; out.mkdir()
    tool = _tool(executable, "semsws_export_model")
    # Not _launch: this one is expected to fail, and the message is the point.
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_procs)] + [
        str(tool), "--config", str(cfg2), "--output-dir", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0, (
        f"export accepted {wrong_file} as the {key} model and built a material "
        f"from it. Every field .bp has the same shape, so nothing downstream "
        f"would notice."
    )
    assert "holds" in (res.stdout + res.stderr), (
        f"rejected, but not for the right reason -- the message should say "
        f"which field the file actually holds:\n{res.stdout[-2000:]}"
        f"\n{res.stderr[-2000:]}"
    )
