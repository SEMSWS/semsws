# SPDX-License-Identifier: GPL-3.0-or-later
"""Does `lbfgs_direction` contract in the metric its fields live in?

The two-loop recursion contracts sensitivity kernels and model differences.
Kernels are stored as *densities* -- the accumulation carries no quadrature
weight, and `dJ/dm_q = w_q detJ_q K_q` -- so the inner product that matches them
is `sum_q m_q a_q b_q`, which is what `field_dot` reports as `DOT_WEIGHTED`.
`FD_VERIFICATION.md` section 8 has the convention and the finite differences
that pin it; section 8.3 has why a plain sum is a different metric rather than
an approximation to this one.

Two things are checked, and neither is visible from any other test in the suite
because nothing else invokes this tool:

  1. The measure the tool builds is the one `field_dot` uses. `BuildMeasure`
     indexes `w_ix w_iy detJ` into the MaterialField layout by hand; a
     transposed loop or the wrong `invJ_packed` component would leave every
     inner product quietly wrong, with the recursion still running and still
     producing a plausible descent direction.
  2. Without `--config` the tool refuses rather than falling back. There is no
     unweighted path to fall back to, and a warning would not help: the FWI
     driver captures the tool's output and discards it unless the tool fails.

The first iteration is deliberately exempt from needing `--config` -- with no
history it copies the gradient through and takes no inner product -- so that is
checked too.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import sim_timeout  # noqa: E402
from test_acoustic_kernel_fd import (  # noqa: E402
    GRID_D, GRID_N, SHOT_ID, _config, _dots, _launch, _misfit, _tool,
    _write_bundle, _write_grid_model,
)

# The tool prints with std::cout's default six significant digits, so no
# comparison against its stdout can be tighter than that rounding.
PRINT_RTOL = 1e-5


def _inversion(d, bundle, model_txt, executable, mpi_cmd, device_type):
    """One inversion; returns (kernel_vp.bp, exported vp.bp, config)."""
    kdir = d / "kernels"; kdir.mkdir()
    odir = d / "out"; odir.mkdir()
    cfg = _config(d / "c.yaml", bundle, model_txt, odir, kdir, "inversion",
                  device_type)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, 1)
    ex = d / "ex"; ex.mkdir()
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(ex)], mpi_cmd, 1)
    return kdir / f"kernel_vp_src{SHOT_ID:03d}.bp", ex / "vp.bp", cfg


def _difference(a, b, out, tmp, tag, cfg, executable, mpi_cmd):
    """out = a - b, with the tools the pipeline already has."""
    neg = tmp / f"neg_{tag}.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(b), "--output", str(neg), "--scale", "-1"],
            mpi_cmd, 1)
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(cfg), "--inputs", f"{a},{neg}",
             "--output", str(out)], mpi_cmd, 1)
    return out


@pytest.fixture(scope="module")
def secant(tmp_path_factory, executable, mpi_cmd, device_type):
    """A real (s, y) pair: two inversions at models one step apart."""
    tmp = tmp_path_factory.mktemp("lbfgs_metric")
    bundle = tmp / "bundle.h5"
    _write_bundle(bundle)

    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    step = (20.0 * np.exp(-((gx - 1000.0) ** 2 + (gy - 1000.0) ** 2)
                          / (2.0 * 300.0 ** 2))).reshape(-1)

    m0 = tmp / "m0.txt"; _write_grid_model(m0)
    m1 = tmp / "m1.txt"; _write_grid_model(m1, step)
    d0 = tmp / "prev"; d0.mkdir()
    d1 = tmp / "cur"; d1.mkdir()
    g_prev, m_prev, cfg = _inversion(d0, bundle, m0, executable, mpi_cmd,
                                     device_type)
    g_cur, m_cur, _ = _inversion(d1, bundle, m1, executable, mpi_cmd,
                                 device_type)
    return dict(tmp=tmp, cfg=cfg, g_prev=g_prev, g_cur=g_cur,
                m_prev=m_prev, m_cur=m_cur)


def _lbfgs(secant, executable, extra, out_tag):
    tmp = secant["tmp"]
    argv = ["mpirun", "-np", "1", str(_tool(executable, "lbfgs_direction")),
            "--gradient", str(secant["g_cur"]),
            "--output", str(tmp / f"d_{out_tag}.bp"),
            "--output-history", str(tmp / f"h_{out_tag}.bp"),
            "--prev-gradient", str(secant["g_prev"]),
            "--prev-model", str(secant["m_prev"]),
            "--current-model", str(secant["m_cur"]),
            "--memory", "10"] + extra
    return subprocess.run(argv, capture_output=True, text=True, timeout=sim_timeout(900))


def test_inner_product_is_the_weighted_one(secant, executable, mpi_cmd):
    """The tool's `y * s` equals `field_dot`'s DOT_WEIGHTED on the same pair."""
    tmp, cfg = secant["tmp"], secant["cfg"]
    s_bp = _difference(secant["m_cur"], secant["m_prev"], tmp / "s.bp", tmp,
                       "s", cfg, executable, mpi_cmd)
    y_bp = _difference(secant["g_cur"], secant["g_prev"], tmp / "y.bp", tmp,
                       "y", cfg, executable, mpi_cmd)

    dot = tmp / "dot.txt"
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(y_bp), "--b", str(s_bp),
             "--output", str(dot)], mpi_cmd, 1)
    reference = _dots(dot)

    r = _lbfgs(secant, executable, ["--config", str(cfg)], "w")
    assert r.returncode == 0, r.stderr[-2000:]
    tool_ys = float(next(l.split("=")[-1] for l in r.stdout.splitlines()
                         if "y * s" in l))

    assert abs(tool_ys / reference["DOT_WEIGHTED"] - 1.0) < PRINT_RTOL, (
        f"lbfgs_direction contracted to {tool_ys:.6e} where field_dot's "
        f"weighted sum is {reference['DOT_WEIGHTED']:.6e}. BuildMeasure's "
        f"indexing into the MaterialField layout is wrong.")

    # And it is not accidentally the unweighted sum, which on this mesh differs
    # by a factor of ~45 -- so the assertion above has teeth.
    assert abs(tool_ys / reference["DOT"] - 1.0) > 10 * PRINT_RTOL, (
        "the weighted and plain sums agree here, so this test cannot tell the "
        "two metrics apart")


def test_refuses_without_config(secant, executable):
    """No unweighted fallback: a secant pair without --config is an error."""
    r = _lbfgs(secant, executable, [], "p")
    assert r.returncode != 0, (
        "lbfgs_direction accepted a secant pair with no --config; it cannot "
        "build the quadrature measure without a mesh, so it must refuse "
        "rather than contract in a different metric")
    assert "--config is required" in r.stderr, r.stderr[-800:]


def test_first_iteration_needs_no_config(secant, executable):
    """With no history and no secant pair there is no inner product to weight,
    so the mesh is not needed and must not be demanded."""
    tmp = secant["tmp"]
    r = subprocess.run(
        ["mpirun", "-np", "1", str(_tool(executable, "lbfgs_direction")),
         "--gradient", str(secant["g_cur"]),
         "--output", str(tmp / "d_first.bp"),
         "--output-history", str(tmp / "h_first.bp")],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert r.returncode == 0, r.stderr[-2000:]
    assert (tmp / "d_first.bp").exists()
