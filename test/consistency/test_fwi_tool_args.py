# SPDX-License-Identifier: GPL-3.0-or-later
"""The FWI pipeline tools refuse what they cannot do, and say so the same way.

Each case here was a run that went on: an option out of range read as "off",
two fields of different sizes added past the end of the shorter, a history
that was never trimmed, a half-given secant pair read as the first iteration.
None of them failed, so the inversion carried on from a wrong number. The
refusals all end through RunToolMain or ToolArgs: "Error on rank N: ..." or
"tool: why" plus the usage, exit status 1.

Everything runs at two ranks, so a partition seam exists for the counts that
have to see one, and every field is written and read at the same rank count.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402
from test_update_model_restrict import (  # noqa: E402
    G_SPIKE, M0, _config, _write_gradient_model, _write_mesh,
)

NP = 2

TOOLS = ("sum_kernels", "lbfgs_direction", "precondition_gradient",
         "clip_field", "smooth_kernel", "scale_field", "update_model", "mask")


def _run(executable, name, *args):
    return subprocess.run(
        launcher_argv(NP) + [str(_tool(executable, name)), *map(str, args)],
        capture_output=True, text=True, timeout=sim_timeout(900))


def _ok(executable, name, *args):
    res = _run(executable, name, *args)
    if res.returncode != 0:
        pytest.fail(f"{name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


def _refused(res, *phrases):
    """Exit status 1 and every phrase in the message."""
    assert res.returncode == 1, (
        f"exit {res.returncode}, not a refusal:\n{res.stdout[-2000:]}\n"
        f"{res.stderr[-2000:]}")
    for p in phrases:
        assert p in res.stderr, f"{p!r} not in:\n{res.stderr[-2000:]}"


def _max_abs(executable, field: Path) -> float:
    out = field.parent / (field.name + ".max.txt")
    _ok(executable, "max_abs", "--field", field, "--output", out)
    return float(out.read_text().split("=", 1)[1])


@pytest.fixture(scope="module")
def f(tmp_path_factory, executable):
    """Fields on one order-3 space, and one order-2 field that fits no other."""
    d = tmp_path_factory.mktemp("fwi_tool_args")
    mesh = _write_mesh(d / "row.mesh")
    out = {"dir": d}

    def export(tag, model, order=3):
        cfg = _config(d / f"{tag}.yaml", mesh, model)
        if order != 3:
            cfg.write_text(cfg.read_text().replace("order: 3", f"order: {order}"))
        _ok(executable, "semsws_export_model", "--config", cfg,
            "--output-dir", d / f"bp_{tag}")
        return cfg, d / f"bp_{tag}" / "vp.bp"

    out["cfg"], out["a"] = export("a", _write_gradient_model(d / "a.txt"))
    _, out["flat"] = export("flat", _write_gradient_model(
        d / "flat.txt", spike=M0, base=M0))
    _, out["a2"] = export("a2", _write_gradient_model(d / "a2.txt"), order=2)

    def scaled(src, tag, s, *extra):
        p = d / f"{tag}.bp"
        _ok(executable, "scale_field", "--input", src, "--output", p,
            "--scale", s, *extra)
        return p

    # Two secant pairs with y . s > 0: the model steps by 0.1 M0, and the
    # gradient grows by `a` (positive everywhere) each time.
    for k in range(3):
        out[f"m{k}"] = scaled(out["flat"], f"m{k}", 1.0 + 0.1 * k)
        out[f"g{k}"] = scaled(out["a"], f"g{k}", k + 1)
    # A 1/Q field: positive, and tagged so update_model steps it in Q.
    out["qinv"] = scaled(out["flat"], "qinv", 1e-5, "--as", "qinv")
    return out


# ------------------------------------------------------------------ shared


def test_precondition_config_error_through_shared_path(executable, f):
    res = _run(executable, "precondition_gradient", "--gradient", f["a"],
               "--hessian", f["a"], "--output", f["dir"] / "pre_cfg.bp",
               "--config", f["dir"] / "none.yaml", "--freeze-attr", "1")
    _refused(res, "Error on rank", "none.yaml")


def test_clip_field_refuses_non_finite_max(executable, f):
    """max|x| over a NaN skipped it, and the clip went on from the rest."""
    d = f["dir"]
    _ok(executable, "field_raw", "--config", f["cfg"], "--dump", f["a"],
        "--output", d / "a.raw")
    raw = (d / "a.raw").read_bytes()
    nprocs = struct.unpack("<q", raw[8:16])[0]
    head = 8 + 32 + 8 * nprocs
    values = np.frombuffer(raw[head:], "<f8").copy()
    values[3] = np.nan
    (d / "nan.raw").write_bytes(raw[:head] + values.tobytes())
    _ok(executable, "field_raw", "--config", f["cfg"], "--load", d / "nan.raw",
        "--like", f["a"], "--output", d / "nan.bp")
    res = _run(executable, "clip_field", "--input", d / "nan.bp",
               "--output", d / "clip_nan.bp", "--mode", "of_max",
               "--fraction", "0.5")
    _refused(res, "Error on rank", "not finite")


# -------------------------------------------------------------- sum_kernels


def test_sum_kernels_refuses_fields_of_different_sizes(executable, f):
    """Order 3 plus order 2 is refused."""
    out = f["dir"] / "sum_mixed.bp"
    res = _run(executable, "sum_kernels", "--config", f["cfg"],
               "--inputs", f"{f['a']},{f['a2']}", "--output", out)
    _refused(res, "Error on rank", str(f["a2"]))
    assert not out.exists()


def test_sum_kernels_reads_its_config(executable, f):
    res = _run(executable, "sum_kernels", "--config", f["dir"] / "none.yaml",
               "--inputs", f"{f['a']},{f['a']}",
               "--output", f["dir"] / "sum_nocfg.bp")
    _refused(res, "Error on rank")


def test_sum_kernels_sums(executable, f):
    out = f["dir"] / "sum.bp"
    _ok(executable, "sum_kernels", "--config", f["cfg"],
        "--inputs", f"{f['a']},{f['a']},{f['a']}", "--output", out)
    assert _max_abs(executable, out) == pytest.approx(3 * G_SPIKE, rel=1e-6)


# ---------------------------------------------------------- lbfgs_direction


def _lbfgs(executable, f, tag, *extra):
    return _run(executable, "lbfgs_direction", "--config", f["cfg"],
                "--gradient", f["g2"], "--output", f["dir"] / f"dir_{tag}.bp",
                *extra)


def _pairs(res) -> int:
    for line in res.stdout.splitlines():
        if line.startswith("Saving history:"):
            return int(line.rsplit("(", 1)[1].split()[0])
    raise AssertionError(res.stdout)


def test_lbfgs_refuses_memory_zero(executable, f):
    """--memory 0 erased from an empty history: a segfault."""
    res = _lbfgs(executable, f, "mem0", "--output-history", f["dir"] / "h0.bp",
                 "--prev-gradient", f["g1"], "--prev-model", f["m1"],
                 "--current-model", f["m2"], "--memory", "0")
    _refused(res, "--memory")


def test_lbfgs_refuses_part_of_a_secant_pair(executable, f):
    """Two of the three secant files without the third are refused."""
    res = _lbfgs(executable, f, "part", "--output-history", f["dir"] / "hp.bp",
                 "--prev-gradient", f["g1"], "--prev-model", f["m1"])
    _refused(res, "--current-model")


def test_lbfgs_trims_history_to_memory(executable, f):
    """A lower --memory drops the oldest pairs of an existing history."""
    h = f["dir"] / "h_trim.bp"
    res = _lbfgs(executable, f, "t1", "--output-history", h,
                 "--prev-gradient", f["g0"], "--prev-model", f["m0"],
                 "--current-model", f["m1"])
    assert res.returncode == 0, res.stderr
    # In place, as the driver runs it: the same path in and out.
    res = _lbfgs(executable, f, "t2", "--history", h, "--output-history", h,
                 "--prev-gradient", f["g1"], "--prev-model", f["m1"],
                 "--current-model", f["m2"])
    assert res.returncode == 0, res.stderr
    assert _pairs(res) == 2
    res = _lbfgs(executable, f, "t3", "--history", h, "--output-history", h,
                 "--memory", "1")
    assert res.returncode == 0, res.stderr
    assert _pairs(res) == 1
    assert sorted(p.name for p in f["dir"].glob("h_trim.bp*")) == ["h_trim.bp"]


# ----------------------------------------------------- precondition_gradient


def _precondition(executable, f, tag, *extra, hessian=None):
    return _run(executable, "precondition_gradient", "--gradient", f["a"],
                "--hessian", hessian or f["a"],
                "--output", f["dir"] / f"pre_{tag}.bp", *extra)


@pytest.mark.parametrize("delta", ["0", "-0.01"])
def test_precondition_refuses_delta(executable, f, delta):
    """0 divided by zero in frozen elements; a negative one flipped signs."""
    _refused(_precondition(executable, f, "delta", "--delta", delta), "--delta")


def test_precondition_refuses_percentile_with_max(executable, f):
    _refused(_precondition(executable, f, "pmax", "--percentile", "50"),
             "--percentile")


def test_precondition_size_mismatch_through_shared_path(executable, f):
    _refused(_precondition(executable, f, "size", hessian=f["a2"]),
             "Error on rank", "values on this rank", str(f["a2"]))


# ---------------------------------------------------------------- clip_field


@pytest.mark.parametrize("opt", [
    ("percentile", "--percentile", "-5"),
    ("percentile", "--percentile", "150"),
    ("of_max", "--fraction", "-1"),
    ("of_max", "--fraction", "1.5"),
])
def test_clip_field_refuses_out_of_range(executable, f, opt):
    mode, name, value = opt
    res = _run(executable, "clip_field", "--input", f["a"],
               "--output", f["dir"] / "clip_bad.bp", "--mode", mode, name, value)
    _refused(res, name)


def test_clip_field_unknown_mode_exits_1(executable, f):
    res = _run(executable, "clip_field", "--input", f["a"],
               "--output", f["dir"] / "clip_mode.bp", "--mode", "bogus")
    _refused(res, "bogus")


@pytest.mark.parametrize("name", TOOLS)
def test_help_names_device(executable, name):
    """The driver passes --device to every tool; --help says what it does."""
    res = _ok(executable, name, "--help")
    assert "--device" in res.stdout, res.stdout


# ------------------------------------------------------------- smooth_kernel


def _smooth(executable, f, tag, *extra, field=None):
    return _run(executable, "smooth_kernel", "--config", f["cfg"],
                "--input", field or f["a"],
                "--output", f["dir"] / f"smooth_{tag}.bp", "--constant", *extra)


@pytest.mark.parametrize("extra", [
    ("--alpha", "100", "--niter", "0"),
    ("--alpha", "100", "--alpha-x", "50", "--alpha-y", "60"),
])
def test_smooth_kernel_refuses(executable, f, extra):
    _refused(_smooth(executable, f, "bad", *extra), extra[-2])


# ------------------------------------------------------------- scale_field


def test_scale_field_size_mismatch_through_shared_path(executable, f):
    res = _run(executable, "scale_field", "--input", f["a"],
               "--output", f["dir"] / "sc_bad.bp", "--by-field", f["a2"])
    _refused(res, "Error on rank", "--by-field size")


# ------------------------------------------------------------ update_model


@pytest.mark.parametrize("bound", [("--max", "0"), ("--min", "-1e-3")])
def test_update_model_refuses_qinv_bounds_without_reciprocal(executable, f, bound):
    """1/0 and a negative reciprocal are no bounds on Q."""
    res = _run(executable, "update_model", "--model", f["qinv"],
               "--gradient", f["a"], "--output", f["dir"] / "q_bad.bp",
               "--lr", "3", *bound)
    _refused(res, bound[0])


def test_update_model_qinv_floor_zero_still_runs(executable, f):
    """--min 0 on 1/Q is no ceiling on Q, which a user writes and means."""
    _ok(executable, "update_model", "--model", f["qinv"], "--gradient", f["a"],
        "--output", f["dir"] / "q_ok.bp", "--lr", "3", "--min", "0",
        "--max", "0.2")


def test_update_model_size_mismatch_through_shared_path(executable, f):
    res = _run(executable, "update_model", "--model", f["a"],
               "--gradient", f["a2"], "--output", f["dir"] / "u_bad.bp",
               "--lr", "1")
    _refused(res, "Error on rank", "values on this rank", str(f["a2"]))


# --------------------------------------------------------------------- mask


def test_mask_refuses_taper_with_no_sponge(executable, f):
    res = _run(executable, "mask", "--config", f["cfg"], "--input", f["a"],
               "--output", f["dir"] / "mask_bad.bp", "--taper", "--no-sponge")
    _refused(res, "--taper")
