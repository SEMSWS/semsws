# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: linearized_residual` in a coupled medium.

The coupled counterpart of consistency/test_linearized_residual.py, on the
2D smoke geometry of test_gn_hvp_2d.py (solid over fluid, a force in the
solid, VEL stations in the solid). The coupled gn_hvp writes its Born traces, a misfit_only run of the
same model its background synthetics; the mode is handed exactly those, and its
linearised misfit must be gn_hvp's own, and what it writes per station the
gradient of that quadratic form in J v: <g, J v> = 2 J_lin. The observed
data are the synthetics of a 1% faster solid, so normalized_correlation and
vanrossum are taken away from the zero-residual point.
"""

from __future__ import annotations

import textwrap

import h5py
import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import LX, LZ, PERT, STATIONS, _bundle, _Runner, _traces, _yaml

MISFITS = ["l2_waveform", "normalized_correlation", "vanrossum"]


@pytest.mark.parametrize("misfit", MISFITS)
def test_coupled_linearized_residual_reproduces_gn_hvp_data_term(
        tmp_path, build_dir, find_binary, mpi_cmd, request, misfit):
    np_procs = int(request.config.getoption("--np"))
    run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, tmp_path)
    mesh = fluid_over_solid(build_dir, tmp_path, "lin_coupled", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)

    def case(name, data, **kw):
        d = tmp_path / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", data)
        _yaml(d / "run.yaml", kernel_dir=d / "k", misfit=misfit, **kw)
        return d

    # Observed: the synthetics of a 1% faster solid.
    obs = case("obs", None, mode="misfit_only", scale=1.01)
    run("semsws", "--config", obs / "run.yaml", cwd=obs)
    data = _traces(next((obs / "k").glob("synthetic_solid*.h5")))

    pert = case("pert", data, mode="forward", scale=PERT)
    cfg = pert / "run.yaml"
    run("semsws_export_model", "-config", cfg, "-out", pert / "bp", cwd=pert)
    for f in ("vp", "vs"):
        run("mask", "--config", cfg, "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"d{f}.bp", "--no-sponge", "--freeze-attr", "1", cwd=pert)

    hvp = case("hvp", data, mode="gn_hvp", scale=1.0,
               born=(pert / "dvp.bp", pert / "dvs.bp"))
    run("semsws", "--config", hvp / "run.yaml", cwd=hvp)
    j_hvp = float((hvp / "k" / "misfit_shot0000.txt").read_text().split()[0])
    born = next((hvp / "k").glob("born_solid*.h5"))
    # The coupled gn_hvp writes its Born traces only; the background is the
    # misfit_only run of the same model, which records the same synthetics.
    lin = case("lin", data, mode="misfit_only", scale=1.0)
    run("semsws", "--config", lin / "run.yaml", cwd=lin)
    background = next((lin / "k").glob("synthetic_solid*.h5"))
    out = lin / "gradient.h5"
    text = (lin / "run.yaml").read_text()
    (lin / "run.yaml").write_text(text.replace("mode: misfit_only",
                                               "mode: linearized_residual"))
    with open(lin / "run.yaml", "a") as fh:
        fh.write(textwrap.dedent(f"""\
            linearized:
              background: {background}
              perturbation: {born}
              output: {out}
            """))
    run("semsws", "--config", lin / "run.yaml", cwd=lin)
    j_lin = float((lin / "k" / "misfit_shot0000.txt").read_text().split()[0])

    jv = _traces(born)                                 # [station, 2, NT]
    with h5py.File(out, "r") as f:
        assert float(f.attrs["misfit"]) == pytest.approx(j_lin, rel=1e-12)
        dt = float(f.attrs["dt"])
        stations = sorted(f["gradient"])
        assert len(stations) == len(STATIONS)
        g = np.stack([np.asarray(f["gradient"][s]["VEL"][...]).T for s in stations])
    assert g.shape == jv.shape
    two_j = float(np.sum(g * jv) * dt)
    print(f"\n{misfit}: <g, Jv> {two_j:.9e}  2 J_lin {2 * j_lin:.9e};  gn_hvp J_lin "
          f"{j_hvp:.9e}  linearized_residual {j_lin:.9e}  rel {abs(j_lin / j_hvp - 1):.2e}")
    assert two_j == pytest.approx(2.0 * j_lin, rel=1e-6)
    assert j_hvp > 0.0
    assert j_lin == pytest.approx(j_hvp, rel=1e-7)
