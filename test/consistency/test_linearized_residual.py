# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: linearized_residual`: the Gauss-Newton data term without a solve.

The mode reads background synthetics and their perturbation J v from two
bundles and writes, per station, the linearised misfit's gradient in J v --
what gn_hvp's adjoint pipeline turns into its adjoint source
(AdjointSource::ComputeLinearizedResidual, LinearizedDataGradient). It
exists so that a Gauss-Newton product built outside the solver -- the FWI
driver's reciprocity Jacobian -- applies the one definition of H_d that
gn_hvp does, for every trace misfit.

Here gn_hvp runs on a 2D elastic medium, writing its background synthetics
and its Born traces; the new mode is handed exactly those two files. Its
linearised misfit, 1/2 (Jv)^T H_d (Jv), must be gn_hvp's own, and what it
writes per station is that quadratic form's gradient in J v: contracted with
J v it gives 2 J_lin. The observed data are the
synthetics of a 1% faster medium, so normalized_correlation, vanrossum and envelope,
whose Gauss-Newton terms depend on the background, are taken away from the
zero-residual point.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pytest

from conftest import sim_timeout  # noqa: E402
from test_gn_hvp_elastic_2d import NT, PERT, STATIONS, _bundle, _traces, _yaml

MISFITS = ["l2_waveform", "normalized_correlation", "vanrossum", "envelope"]


@pytest.mark.parametrize("misfit", MISFITS)
def test_linearized_residual_reproduces_gn_hvp_data_term(
        tmp_path, build_dir, find_binary, mpi_cmd, request, misfit):
    np_procs = int(request.config.getoption("--np"))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(300), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"

    def case(name, data, **kw):
        d = tmp_path / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", data, misfit)
        _yaml(d / "run.yaml", kernel_dir=d / "k", misfit=misfit, **kw)
        return d

    # Observed: the synthetics of a 1% faster medium.
    obs = case("obs", None, mode="forward", scale=1.01)
    run("semsws", "--config", obs / "run.yaml", cwd=obs)
    data = _traces(next((obs / "out").glob("*.h5")))

    pert = case("pert", data, mode="forward", scale=PERT)
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)

    hvp = case("hvp", data, mode="gn_hvp", scale=1.0,
               born=(pert / "bp" / "vp.bp", pert / "bp" / "vs.bp"))
    run("semsws", "--config", hvp / "run.yaml", cwd=hvp)
    j_hvp = float((hvp / "k" / "misfit_shot0000.txt").read_text().split()[0])
    background = next((hvp / "k").glob("synthetic*.h5"))
    born = next((hvp / "k").glob("born*.h5"))

    # The misfit_only config (inversion block and all), turned into the mode.
    lin = case("lin", data, mode="misfit_only", scale=1.0)
    out = lin / "adjoint.h5"
    cfg = (lin / "run.yaml").read_text()
    (lin / "run.yaml").write_text(cfg.replace("mode: misfit_only",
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
    # The gradient of the quadratic form J_lin = 1/2 Jv^T H_d Jv: <g, Jv> = 2 J_lin.
    two_j = float(np.sum(g * jv) * dt)
    print(f"\n{misfit}: <g, Jv> {two_j:.9e}  2 J_lin {2 * j_lin:.9e}")
    assert two_j == pytest.approx(2.0 * j_lin, rel=1e-6)
    print(f"\n{misfit}: gn_hvp J_lin {j_hvp:.9e}  linearized_residual {j_lin:.9e}  "
          f"rel {abs(j_lin / j_hvp - 1):.2e}")
    assert j_hvp > 0.0
    # Same function, same traces through the synthetics files: 1e-9 measured.
    assert j_lin == pytest.approx(j_hvp, rel=1e-7)
