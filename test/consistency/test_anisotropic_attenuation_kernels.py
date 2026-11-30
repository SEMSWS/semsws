# SPDX-License-Identifier: GPL-3.0-or-later
"""The attenuating anisotropic solid's kernels are the misfit's derivatives.

A tilted VTI medium in Thomsen's parameters, attenuating through its nearest
isotropic medium (test_anisotropic_attenuation.py), against data from the
same medium with every parameter and both Q moved: <K_p, p> for each
parameter and for 1/Qkappa and 1/Qmu (kernel_qinv_*, paired with the 1/Q the
export writes) against the central difference of the misfit, in 2D and 3D.
And gn_hvp along all of them at once (zero residual): J v is the derivative
of the synthetics -- the Born run moves the moduli, the unrelaxed shift and
the memory's coefficients -- and <v, Hv> = 2 J. Steps and tolerances as
test_anisotropic_parameterization.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout  # noqa: E402
from test_anisotropic_elastic import CASES, EPS, PERT, _bundle, _central, _misfit, _steps, _traces  # noqa: E402,E501
from test_anisotropic_parameterization import THOMSEN, _dot, _yaml  # noqa: E402

QKAPPA, QMU = 60.0, 30.0


def _material(values: dict, qk: float, qm: float) -> str:
    lines = ["material:", "  type: anisotropic_elastic", "  parameterization: thomsen",
             "  format: constant"] + [f"  {k}: {float(v)!r}" for k, v in values.items()]
    lines += ["  attenuation:", "    enabled: true", "    f0: 10.0", "    n_units: 3",
              f"    qkappa: {qk!r}", f"    qmu: {qm!r}"]
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module", params=[2, 3])
def setup(request, tmp_path_factory, build_dir, find_binary, mpi_cmd, solver_precision):
    dim = request.param
    case = CASES[dim]
    values = THOMSEN[dim]
    eps = EPS[solver_precision]
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(f"aniso_q_kernels_{dim}d")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(900), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout

    def dir_for(name: str, data=None, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", case, data)
        _yaml(d / "run.yaml", case, kernel_dir=d / "k", **kw)
        return d

    m = dir_for("model", mode="forward", material=_material(values, QKAPPA, QMU))
    run("semsws_export_model", "-config", m / "run.yaml", "-out", m / "bp", cwd=m)
    true = {p: v * (1.03 if p != "rho" else 1.01) for p, v in values.items()}
    d = dir_for("true", mode="forward", material=_material(true, 0.8 * QKAPPA, 0.8 * QMU))
    run("semsws", "--config", d / "run.yaml", cwd=d)
    data = _traces(next((d / "out").glob("*.h5")))
    g = dir_for("grad", data=data, mode="inversion", material=_material(values, QKAPPA, QMU))
    run("semsws", "--config", g / "run.yaml", cwd=g)

    fd = {}
    probes = list(values) + ["qinv_kappa", "qinv_mu"]
    for p in probes:
        for e in _steps(eps):
            for sign in (+1, -1):
                med, qk, qm = dict(values), QKAPPA, QMU
                if p == "qinv_kappa":
                    qk = QKAPPA / (1.0 + sign * e)      # 1/Q moved by (1 + sign e)
                elif p == "qinv_mu":
                    qm = QMU / (1.0 + sign * e)
                else:
                    med[p] = values[p] * (1.0 + sign * e)
                dd = dir_for(f"j_{p}_{sign:+d}_{e}", data=data, mode="misfit_only",
                             material=_material(med, qk, qm))
                run("semsws", "--config", dd / "run.yaml", cwd=dd)
                fd[(p, sign, e)] = _misfit(dd / "k")
    # gn_hvp at zero residual along v = pert * (every parameter, both 1/Q)
    pert = PERT[solver_precision]
    for q in probes:
        run("scale_field", "--input", m / "bp" / f"{q}.bp", "--output", m / f"d_{q}.bp",
            "--scale", str(pert), cwd=m)

    def moved(h: float) -> str:
        med = {p: v * (1.0 + h * pert) for p, v in values.items()}
        return _material(med, QKAPPA / (1.0 + h * pert), QMU / (1.0 + h * pert))

    def forward(name: str, material: str) -> np.ndarray:
        d = dir_for(name, mode="forward", material=material)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        return _traces(next((d / "out").glob("*.h5")))

    s0 = forward("own", _material(values, QKAPPA, QMU))
    sh = {h: forward(f"sh{h}", moved(h)) for h in (0.5, 0.25)}
    born = {q: m / f"d_{q}.bp" for q in probes}
    hv = dir_for("hvp", data=s0, mode="gn_hvp", material=_material(values, QKAPPA, QMU),
                 born=born)
    run("semsws", "--config", hv / "run.yaml", cwd=hv)
    yield {"run": run, "model": m, "grad": g, "fd": fd, "eps": eps, "probes": probes,
           "dim": dim, "pert": pert, "s0": s0, "sh": sh, "hvp": hv, "born": born}
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def test_attenuating_kernels_are_the_derivatives(setup, fd_rtol_floor) -> None:
    kdir, m = setup["grad"] / "k", setup["model"]
    fd = {p: _central(setup["fd"], p, setup["eps"]) for p in setup["probes"]}
    scale = max(abs(v) for v in fd.values())
    worst = 0.0
    for p in setup["probes"]:
        adj = _dot(setup, kdir / f"kernel_{p}_src000.bp", m / "bp" / f"{p}.bp")
        rel = abs(adj - fd[p]) / scale
        worst = max(worst, rel)
        print(f"\n{setup['dim']}D {p}: <K,p> {adj:+.6e}  FD {fd[p]:+.6e}  "
              f"|diff| / max FD {rel:.2e}  ratio {fd[p] / adj if adj else float('nan'):.4f}")
    assert scale > 0.0
    assert worst < 1e-2 + fd_rtol_floor, worst


def test_jv_is_the_derivative_of_the_synthetics(setup) -> None:
    jv = _traces(next((setup["hvp"] / "k").glob("born*.h5")))
    s0 = setup["s0"]
    e = {h: np.linalg.norm(setup["sh"][h] - s0 - h * jv) for h in (0.5, 0.25)}
    print(f"\n{setup['dim']}D Jv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, "
          f"ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    assert e[0.5] / e[0.25] > (3.3 if setup["pert"] == PERT["double"] else 3.0), e


def test_vHv_is_twice_the_misfit(setup) -> None:
    kdir = setup["hvp"] / "k"
    vhv = sum(_dot(setup, kdir / f"kernel_{q}_src000.bp", f)
              for q, f in setup["born"].items())
    two_j = 2.0 * _misfit(kdir)
    print(f"\n{setup['dim']}D <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0 and vhv == pytest.approx(two_j, rel=5e-3)
