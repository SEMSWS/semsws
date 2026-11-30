# SPDX-License-Identifier: GPL-3.0-or-later
"""`--space log` on `update_model` and `lbfgs_direction`.

The driver's `optimizer.parameterization: log` inverts for ln m instead of m:
the gradient is dJ/d ln m = m dJ/dm, the L-BFGS secant is s = ln m_k - ln
m_{k-1}, and the step is m * exp(-lr * d). Two tools carry the model side of
that, and this file pins what each one does with the flag:

* `update_model --space log` multiplies by exp(-lr d / max|d|), so `--lr` is
  the largest change of ln m. On a 1/Q field it steps ln of the file as it
  stands -- ln Q = -ln(1/Q), so that is already the log step of Q -- and must
  not take the reciprocal on top.
* `lbfgs_direction --space log` differences ln m, again with no reciprocal on
  a 1/Q field.
* Both refuse or skip a value with no logarithm the way the 1/Q path does for
  1/m: a DOF the step writes must be positive, and a frozen one (a coupled
  run's water, where vs is nought) is left out.

Without the flag both tools behave as before; test_update_model_restrict.py
and test_lbfgs_metric.py cover that path.

The fields are uniform on the four-element row of test_update_model_restrict,
so every number below is exact up to float noise: one L-BFGS pair of uniform
fields gives the direction g_k * s / y whatever the metric, which is what lets
the secant be read straight off the output.
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402

NX, LX, LY = 4, 1000.0, 1000.0
M0 = 1000.0
RTOL = 1e-9


@pytest.fixture(autouse=True)
def _rtol_for_the_build(precision_rtol):
    """RTOL is exact-to-rounding in double; a float carries 1e-5 at best."""
    global RTOL
    RTOL = precision_rtol(1e-9)


def _write_mesh(path: Path) -> Path:
    """Four quads in a row: elements 0,1 attribute 1, elements 2,3 attribute 2."""
    attrs = (1, 1, 2, 2)
    elements = [f"{attrs[e]} 3 {e} {e + 1} {e + NX + 2} {e + NX + 1}"
                for e in range(NX)]
    bdr = ([f"1 1 {i} {i + 1}" for i in range(NX)]
           + [f"3 1 {NX + 1 + i} {NX + 2 + i}" for i in range(NX)]
           + [f"4 1 0 {NX + 1}", f"2 1 {NX} {2 * NX + 1}"])
    vertices = ([f"{i * LX:.12g} 0" for i in range(NX + 1)]
                + [f"{i * LX:.12g} {LY:.12g}" for i in range(NX + 1)])
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", str(NX), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "2", *vertices, "",
    ]))
    return path


def _write_model(path: Path, node_values) -> Path:
    """`columns x y vp vs rho`, vp per column of nodes (NX + 1 values)."""
    rows = ["columns x y vp vs rho"]
    for j in range(2):
        for i in range(NX + 1):
            v = node_values[i]
            rows.append(f"{i * LX:.12g} {j * LY:.12g} {v:.12g} {v / 2.0:.12g} 1000.0")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path) -> Path:
    cfg = {
        "name": "log space tools",
        "simulation": {
            "dimension": 2, "order": 3, "steps": 1, "dt": 1.0e-4,
            "mode": "forward", "directory": str(path.parent),
            "log_interval": 100000,
        },
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [500.0, 500.0],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0},
        }]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + [str(a) for a in args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


def _run(executable, np_procs, tool: str, args) -> subprocess.CompletedProcess:
    """Run a tool and hand back the result, for the cases that must fail."""
    return subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, tool))] + [str(a) for a in args],
        capture_output=True, text=True, timeout=sim_timeout(900))


def _values(executable, mpi_cmd, np_procs, cfg: Path, field: Path,
            out: Path) -> np.ndarray:
    """Every value of a field, through field_raw's flat dump."""
    _launch(_tool(executable, "field_raw"),
            ["--config", cfg, "--dump", field, "--out", out], mpi_cmd, np_procs)
    b = out.read_bytes()
    assert b[:8] == b"SEMRAW1\0"
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
    return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof)[0].copy()


class Fields:
    """Uniform fields on the row, made by scaling one exported model."""

    def __init__(self, tmp: Path, executable, mpi_cmd, np_procs) -> None:
        self.tmp, self.exe, self.mpi, self.np = tmp, executable, mpi_cmd, np_procs
        mesh = _write_mesh(tmp / "row.mesh")
        self.cfg = _config(tmp / "cfg.yaml", mesh,
                           _write_model(tmp / "flat.txt", [M0] * (NX + 1)))
        bp = tmp / "bp"
        _launch(_tool(executable, "semsws_export_model"),
                ["--config", self.cfg, "--output-dir", bp], mpi_cmd, np_procs)
        self.base = bp / "vp.bp"
        # Nought in attribute 2 only, M0 in attribute 1: clip_field leaves the
        # frozen elements at zero in its output, element by element, so the
        # interface keeps M0 on the attribute-1 side and nought on the other.
        self.zero_right = tmp / "zero_right.bp"
        _launch(_tool(executable, "clip_field"),
                ["--input", self.base, "--output", self.zero_right,
                 "--mode", "absolute", "--value", "1e30",
                 "--config", self.cfg, "--freeze-attr", "2"], mpi_cmd, np_procs)
        self._n = 0

    def uniform(self, value: float, quantity: str | None = None) -> Path:
        self._n += 1
        out = self.tmp / f"u{self._n:02d}.bp"
        args = ["--input", self.base, "--output", out,
                "--scale", f"{value / M0:.17g}"]
        if quantity is not None:
            args += ["--as", quantity]
        _launch(_tool(self.exe, "scale_field"), args, self.mpi, self.np)
        return out

    def values(self, field: Path) -> np.ndarray:
        self._n += 1
        return _values(self.exe, self.mpi, self.np, self.cfg, field,
                       self.tmp / f"v{self._n:02d}.raw")


@pytest.fixture
def fields(tmp_path, executable, mpi_cmd, np_procs) -> Fields:
    return Fields(tmp_path, executable, mpi_cmd, np_procs)


def _update(f: Fields, model: Path, direction: Path, lr: float, *extra) -> Path:
    f._n += 1
    out = f.tmp / f"upd{f._n:02d}.bp"
    _launch(_tool(f.exe, "update_model"),
            ["--model", model, "--gradient", direction, "--output", out,
             "--lr", lr, *extra], f.mpi, f.np)
    return out


# ---------------------------------------------------------------------------
# update_model
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["down", "up"])
def test_log_step_multiplies_by_exp_lr(fields, sign):
    """A unit direction moves ln m by exactly `--lr`, either way."""
    lr = 0.05
    out = _update(fields, fields.uniform(M0), fields.uniform(sign), lr,
                  "--space", "log")
    np.testing.assert_allclose(fields.values(out), M0 * math.exp(-sign * lr),
                               rtol=RTOL)


def test_log_step_normalises_by_max(fields):
    """`--lr` is the largest change of ln m, as it is of m in linear space."""
    lr = 0.02
    out = _update(fields, fields.uniform(M0), fields.uniform(-250.0), lr,
                  "--space", "log")
    np.testing.assert_allclose(fields.values(out), M0 * math.exp(lr), rtol=RTOL)


def test_log_step_unnormalised_is_the_direction_itself(fields):
    """With --no-normalize the step is exp(-lr d), d in ln units."""
    out = _update(fields, fields.uniform(M0), fields.uniform(-0.3), 0.1,
                  "--space", "log", "--no-normalize")
    np.testing.assert_allclose(fields.values(out), M0 * math.exp(0.03), rtol=RTOL)


def test_linear_is_the_default(fields):
    """No flag and `--space linear` are the same additive step."""
    model, d = fields.uniform(M0), fields.uniform(-1.0)
    a = fields.values(_update(fields, model, d, 40.0))
    b = fields.values(_update(fields, model, d, 40.0, "--space", "linear"))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, M0 + 40.0, rtol=RTOL)


@pytest.mark.parametrize("q", [34.0, 349.0], ids=["Q34", "Q349"])
def test_log_step_on_qinv_takes_no_reciprocal(fields, q):
    """ln Q = -ln(1/Q): the log step of the file is the log step of Q.

    A direction of -1 raises ln(1/Q) by lr, so 1/Q is multiplied by exp(lr)
    and Q divided by it -- the same relative change at Q = 34 and at Q = 349.
    Taking the reciprocal as well, as the linear path does on a "qinv" file,
    would move it the other way.
    """
    lr = 0.1
    qinv = fields.uniform(1.0 / q, quantity="qinv")
    out = _update(fields, qinv, fields.uniform(-1.0), lr, "--space", "log")
    got = fields.values(out)
    np.testing.assert_allclose(got, math.exp(lr) / q, rtol=RTOL)
    np.testing.assert_allclose(1.0 / got, q * math.exp(-lr), rtol=RTOL)


def test_log_step_keeps_the_quantity_tag(fields, executable, mpi_cmd, np_procs):
    """The stepped 1/Q is still a "qinv" file, so the linear tool reads it as one.

    Stepped on, in linear space, by a unit direction and `--lr 3`, a file
    still tagged "qinv" moves Q by 3; a file that lost its tag would move
    1/Q by 3 and come out negative.
    """
    qinv = fields.uniform(1.0 / 50.0, quantity="qinv")
    stepped = _update(fields, qinv, fields.uniform(-1.0), 1e-12,
                      "--space", "log")
    again = _update(fields, stepped, fields.uniform(1.0), 3.0)
    np.testing.assert_allclose(1.0 / fields.values(again), 47.0, rtol=max(RTOL, 1e-6))


def test_log_step_clamps_to_the_bounds(fields):
    out = _update(fields, fields.uniform(M0), fields.uniform(-1.0), 0.5,
                  "--space", "log", "--max", "1200")
    np.testing.assert_allclose(fields.values(out), 1200.0, rtol=RTOL)
    out = _update(fields, fields.uniform(M0), fields.uniform(1.0), 0.5,
                  "--space", "log", "--min", "900")
    np.testing.assert_allclose(fields.values(out), 900.0, rtol=RTOL)


def test_log_step_refuses_a_value_with_no_log(fields):
    out = fields.tmp / "nolog.bp"
    res = _run(fields.exe, fields.np, "update_model",
               ["--model", fields.zero_right, "--gradient", fields.uniform(1.0),
                "--output", out, "--lr", "0.1", "--space", "log"])
    assert res.returncode != 0
    assert "ln m" in res.stderr
    assert not out.exists()


def test_log_step_leaves_a_frozen_zero_alone(fields):
    """The water's vs is nought and frozen: the step neither needs nor writes it."""
    out = _update(fields, fields.zero_right, fields.uniform(-1.0), 0.1,
                  "--space", "log", "--config", fields.cfg, "--freeze-attr", "2")
    before, after = fields.values(fields.zero_right), fields.values(out)
    live, water = np.isclose(before, M0, rtol=1e-12), before == 0.0
    assert live.any() and water.any() and (live | water).all()
    np.testing.assert_allclose(after[live], M0 * math.exp(0.1), rtol=RTOL)
    np.testing.assert_array_equal(after[water], 0.0)


def test_unknown_space_is_refused(fields):
    res = _run(fields.exe, fields.np, "update_model",
               ["--model", fields.uniform(M0), "--gradient", fields.uniform(1.0),
                "--output", fields.tmp / "bad.bp", "--lr", "1", "--space", "ln"])
    assert res.returncode != 0
    assert "--space" in res.stderr


# ---------------------------------------------------------------------------
# lbfgs_direction
# ---------------------------------------------------------------------------

def _direction(f: Fields, *, g_prev: float, g_k: float, m_prev: Path,
               m_k: Path, space: str | None, freeze: bool = False) -> np.ndarray:
    f._n += 1
    tag = f"{f._n:02d}"
    args = ["--gradient", f.uniform(g_k), "--prev-gradient", f.uniform(g_prev),
            "--prev-model", m_prev, "--current-model", m_k,
            "--output", f.tmp / f"dir{tag}.bp",
            "--output-history", f.tmp / f"hist{tag}.bp",
            "--config", f.cfg]
    if space is not None:
        args += ["--space", space]
    if freeze:
        args += ["--freeze-attr", "2"]
    _launch(_tool(f.exe, "lbfgs_direction"), args, f.mpi, f.np)
    return f.values(f.tmp / f"dir{tag}.bp")


# One pair of uniform fields: the gradient falls from 2 to 1 while the model
# falls from 1000 to 900, so y = -1 and y.s > 0 in either space, and the
# direction is g_k s / y = -s.
M_PREV, M_K = 1000.0, 900.0


def test_lbfgs_log_secant_is_the_log_ratio(fields):
    d = _direction(fields, g_prev=2.0, g_k=1.0, m_prev=fields.uniform(M_PREV),
                   m_k=fields.uniform(M_K), space="log")
    np.testing.assert_allclose(d, -math.log(M_K / M_PREV), rtol=RTOL)


def test_lbfgs_linear_secant_is_unchanged(fields):
    """No flag: s = m_k - m_{k-1}, as before, and `--space linear` agrees."""
    a = _direction(fields, g_prev=2.0, g_k=1.0, m_prev=fields.uniform(M_PREV),
                   m_k=fields.uniform(M_K), space=None)
    b = _direction(fields, g_prev=2.0, g_k=1.0, m_prev=fields.uniform(M_PREV),
                   m_k=fields.uniform(M_K), space="linear")
    np.testing.assert_allclose(a, M_PREV - M_K, rtol=RTOL)
    np.testing.assert_array_equal(a, b)


def test_lbfgs_log_secant_on_qinv_takes_no_reciprocal(fields):
    """A "qinv" pair differences ln of the file, not 1/m: ln Q = -ln(1/Q).

    The file goes from 1/1000 to 1/900, so Q falls from 1000 to 900. The
    linear path differences the reciprocal, s = 900 - 1000 in Q; the log path
    differences ln of the file, s = ln(1000/900), with no reciprocal taken.
    The gradients are chosen so y.s > 0 in each case.
    """
    m_prev = fields.uniform(1.0 / M_PREV, quantity="qinv")
    m_k = fields.uniform(1.0 / M_K, quantity="qinv")
    d_log = _direction(fields, g_prev=1.0, g_k=2.0, m_prev=m_prev, m_k=m_k,
                       space="log")
    # s = ln(1/900) - ln(1/1000) = ln(1000/900) > 0, y = +1, d = g_k s / y.
    np.testing.assert_allclose(d_log, 2.0 * math.log(M_PREV / M_K), rtol=RTOL)
    d_lin = _direction(fields, g_prev=2.0, g_k=1.0, m_prev=m_prev, m_k=m_k,
                       space=None)
    # s = 1/m_k - 1/m_prev = 900 - 1000 = -100, y = -1, d = g_k s / y = 100.
    np.testing.assert_allclose(d_lin, M_PREV - M_K, rtol=RTOL)


@pytest.mark.parametrize("freeze", [True, False], ids=["frozen", "unfrozen"])
def test_lbfgs_log_skips_a_zero(fields, freeze):
    """A nought (the water's vs) has no ln; it adds nothing to the pair.

    The live part falls by 10%, so its s is ln 0.9 and its direction
    -ln 0.9. Frozen, the water is masked out of everything; unfrozen, the
    guard keeps the inf of ln 0 out of the pair, and the water's direction is
    whatever the recursion gives a zero s -- finite, which is the point.
    """
    m_k = fields.tmp / "zero_right_90.bp"
    _launch(_tool(fields.exe, "scale_field"),
            ["--input", fields.zero_right, "--output", m_k, "--scale", "0.9"],
            fields.mpi, fields.np)
    d = _direction(fields, g_prev=2.0, g_k=1.0, m_prev=fields.zero_right,
                   m_k=m_k, space="log", freeze=freeze)
    assert np.isfinite(d).all()
    before = fields.values(fields.zero_right)
    live = np.isclose(before, M0, rtol=1e-12)
    if freeze:
        np.testing.assert_allclose(d[live], -math.log(0.9), rtol=RTOL)
        assert (d[before == 0.0] == 0.0).all()
