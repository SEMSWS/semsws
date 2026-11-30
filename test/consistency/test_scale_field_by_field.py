# SPDX-License-Identifier: GPL-3.0-or-later
"""`scale_field --by-field` multiplies two fields point by point.

Nothing else in the tool set does. `field_dot` contracts its two arguments to
one number and `--scale` takes a scalar, so before this the pipeline had no way
to form a product that stays a field.

It is there for the change of variables an attenuation field runs in. The .bp
holds 1/Q and the step is taken in Q, so the direction has to be
`dJ/d(1/m) = -m^2 dJ/dm`, and the solver hands back `dJ/dm`; multiplying the
kernel by the model it was taken at, twice, is the whole of the transform. The
preconditioner carries the square of that Jacobian and takes the product four
times.

A scalar `max(m)` in place of the field would leave every gradient pointing the
same way it did before, only smaller -- the run would descend, converge, and
never change the balance between the two ends of the field, which is the one
thing the product is for.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402
from test_update_model_restrict import (  # noqa: E402
    G_LIVE, G_SPIKE, M0, _config, _launch, _max_abs, _write_gradient_model,
    _write_mesh,
)

# Both fields are piecewise polynomials the tools carry as doubles, and the
# product is taken DOF by DOF, so this is float noise only.
# The double-calibrated value; single builds take it from the
# same_answer_rtol fixture instead. See test/conftest.py.
RTOL = 1e-12


@pytest.fixture
def fields(tmp_path, executable, mpi_cmd, np_procs):
    """A spiked field and a uniform one, exported onto the same space."""
    mesh = _write_mesh(tmp_path / "row.mesh")
    out = {}
    for tag, model in (
        ("spiked", _write_gradient_model(tmp_path / "spiked.txt")),
        ("flat", _write_gradient_model(tmp_path / "flat.txt",
                                       spike=M0, base=M0)),
    ):
        cfg = _config(tmp_path / f"{tag}.yaml", mesh, model)
        bp = tmp_path / f"bp_{tag}"
        _launch(_tool(executable, "semsws_export_model"),
                ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
        out[tag] = bp / "vp.bp"
    return out


def _product(tmp_path, executable, mpi_cmd, np_procs, a, b, tag, *extra):
    out = tmp_path / f"{tag}.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(a), "--output", str(out), "--by-field", str(b),
             *extra], mpi_cmd, np_procs)
    return _max_abs(executable, mpi_cmd, np_procs, out, tmp_path / f"{tag}.txt")


def test_the_product_is_pointwise(tmp_path, executable, mpi_cmd, np_procs,
                                  fields, same_answer_rtol):
    """max(a * b) is max(a) * max(b) here only because the product is pointwise.

    The uniform field is the discriminator: scaling by any single number drawn
    off it -- its maximum, its mean -- gives `G_SPIKE * M0` as well. Multiplying
    by the spiked field instead squares the spike, which no scalar taken from
    one field can reproduce.
    """
    p = _product(tmp_path, executable, mpi_cmd, np_procs,
                 fields["spiked"], fields["flat"], "mixed")
    assert p == pytest.approx(G_SPIKE * M0, rel=max(RTOL, same_answer_rtol))

    q = _product(tmp_path, executable, mpi_cmd, np_procs,
                 fields["spiked"], fields["spiked"], "squared")
    assert q == pytest.approx(G_SPIKE * G_SPIKE, rel=max(RTOL, same_answer_rtol))


def test_it_composes_with_scale(tmp_path, executable, mpi_cmd, np_procs,
                                fields, same_answer_rtol):
    """`--scale` and `--by-field` both apply, rather than one replacing the other."""
    p = _product(tmp_path, executable, mpi_cmd, np_procs,
                 fields["spiked"], fields["flat"], "scaled",
                 "--scale", "-2")
    assert p == pytest.approx(2.0 * G_SPIKE * M0, rel=max(RTOL, same_answer_rtol))


def test_a_mismatched_field_is_refused(tmp_path, executable, mpi_cmd,
                                       np_procs, fields):
    """Two fields off different spaces have no pointwise product to take."""
    import subprocess

    coarse = _write_mesh(tmp_path / "coarse.mesh")
    cfg = _config(tmp_path / "coarse.yaml", coarse,
                  _write_gradient_model(tmp_path / "coarse.txt"))
    # Same mesh, lower order: a field with a different number of DOFs.
    text = cfg.read_text().replace("order: 3", "order: 2")
    cfg.write_text(text)
    bp = tmp_path / "bp_coarse"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)

    res = subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, "scale_field")),
         "--input", str(fields["spiked"]),
         "--output", str(tmp_path / "bad.bp"),
         "--by-field", str(bp / "vp.bp")],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0
    assert "--by-field size" in res.stderr, (
        f"refused, but not for the size mismatch:\n{res.stderr[-2000:]}")
    assert not (tmp_path / "bad.bp").exists()
