# SPDX-License-Identifier: GPL-3.0-or-later
"""The anisotropic solid with attenuation: the nearest isotropic medium relaxes.

kappa and mu of C's nearest isotropic medium take the isotropic solid's
Generalized Zener response with Qkappa and Qmu, and dC = C - C_iso stays
elastic (AnisotropicElasticMaterial::ApplyAttenuationCorrection). So:

1. the isotropic tensor, as Voigt moduli and as an untilted Thomsen medium
   with no anisotropy, attenuating, is the attenuating isotropic solid;
2. Q reaches the material in every format the isotropic solid reads it in:
   the attenuation block's constants, a grid's and a table's columns, and the
   1/Q files under attenuation.files read back from the export;
3. attenuation takes energy out of an anisotropic medium (a smaller record,
   not a different one).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from conftest import sim_timeout  # noqa: E402
from test_anisotropic_elastic import CASES, RHO, _bundle, _traces  # noqa: E402
from test_anisotropic_input_formats import _write_grid  # noqa: E402
from test_anisotropic_parameterization import THOMSEN, _yaml  # noqa: E402

VP, VS = 3000.0, 1732.0
QKAPPA, QMU = 80.0, 40.0
ATTEN = ["  attenuation:", "    enabled: true", "    f0: 10.0", "    n_units: 3"]
ATTEN_Q = ATTEN + [f"    qkappa: {QKAPPA}", f"    qmu: {QMU}"]


def _voigt_iso(dim: int) -> dict:
    mu, lam = RHO * VS ** 2, RHO * VP ** 2 - 2 * RHO * VS ** 2
    if dim == 2:
        return dict(c11=lam + 2 * mu, c13=lam, c15=0.0, c33=lam + 2 * mu, c35=0.0,
                    c55=mu, rho=RHO)
    c = {f"c{i}{j}": 0.0 for i in range(1, 7) for j in range(i, 7)}
    for i in (1, 2, 3):
        for j in range(i, 4):
            c[f"c{i}{j}"] = lam + 2 * mu if i == j else lam
    for i in (4, 5, 6):
        c[f"c{i}{i}"] = mu
    return dict(c, rho=RHO)


def _thomsen_iso(dim: int) -> dict:
    t = dict(vp0=VP, vs0=VS, epsilon=0.0, delta=0.0, tilt=0.0, rho=RHO)
    if dim == 3:
        t.update(gamma=0.0, azimuth=0.0)
    return t


def _aniso(param: str, body: list) -> str:
    head = ["material:", "  type: anisotropic_elastic"]
    if param != "voigt":
        head.append(f"  parameterization: {param}")
    return "\n".join(head + body) + "\n"


def _constants(values: dict) -> list:
    return ["  format: constant"] + [f"  {k}: {float(v)!r}" for k, v in values.items()]


@pytest.fixture(scope="module", params=[2, 3])
def runs(request, tmp_path_factory, build_dir, find_binary, mpi_cmd):
    dim = request.param
    case = CASES[dim]
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(f"aniso_atten_{dim}d")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(900), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"

    def forward(name: str, material: str, export: bool = False) -> np.ndarray:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", case, None)
        _yaml(d / "run.yaml", case, mode="forward", material=material)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        if export:
            run("semsws_export_model", "-config", d / "run.yaml", "-out", d / "bp", cwd=d)
        return _traces(next((d / "out").glob("*.h5")))

    out = {"dim": dim}
    out["iso"] = forward("iso", "\n".join(
        ["material:", "  type: isotropic_elastic", "  format: constant", f"  vp: {VP}",
         f"  vs: {VS}", f"  rho: {RHO}"] + ATTEN_Q) + "\n")
    out["voigt"] = forward("voigt", _aniso("voigt", _constants(_voigt_iso(dim)) + ATTEN_Q))
    th = _thomsen_iso(dim)
    out["thomsen"] = forward("thomsen", _aniso("thomsen", _constants(th) + ATTEN_Q),
                             export=True)
    # Q in the other formats, the same medium
    grid_values = dict(th, qkappa=QKAPPA, qmu=QMU)
    _write_grid(work / "grid.txt", dim, case.size, grid_values)
    out["grid"] = forward("grid", _aniso("thomsen", ["  format: grid",
                                                     f"  file: {work / 'grid.txt'}"] + ATTEN))
    names = list(grid_values)
    (work / "attr.txt").write_text("columns attribute " + " ".join(names) + "\n1 "
                                   + " ".join(f"{grid_values[n]:.12g}" for n in names) + "\n")
    out["by_attribute"] = forward("by_attribute", _aniso(
        "thomsen", ["  format: by_attribute", f"  file: {work / 'attr.txt'}"] + ATTEN))
    bp = work / "thomsen" / "bp"
    out["adios2"] = forward("adios2", _aniso(
        "thomsen", ["  format: adios2"] + [f"  {n}_file: {bp / (n + '.bp')}" for n in th]
        + ATTEN + ["    files:", f"      qinv_kappa: {bp / 'qinv_kappa.bp'}",
                   f"      qinv_mu: {bp / 'qinv_mu.bp'}"]))
    # attenuation in an anisotropic medium
    tti = THOMSEN[dim]
    out["tti_elastic"] = forward("tti_elastic", _aniso("thomsen", _constants(tti)))
    out["tti_visco"] = forward("tti_visco", _aniso("thomsen", _constants(tti) + ATTEN_Q))
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(a).max())


@pytest.mark.parametrize("form", ["voigt", "thomsen"])
def test_isotropic_tensor_attenuates_as_the_isotropic_solid(runs, form, solver_precision):
    rel = _rel(runs["iso"], runs[form])
    print(f"\n{runs['dim']}D {form} with attenuation vs isotropic_elastic: {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


@pytest.mark.parametrize("fmt", ["grid", "by_attribute", "adios2"])
def test_q_reaches_the_material_in_every_format(runs, fmt, solver_precision):
    rel = _rel(runs["thomsen"], runs[fmt])
    print(f"\n{runs['dim']}D Q from {fmt} vs constants: {rel:.2e}")
    assert rel < (1e-5 if solver_precision == "single" else 1e-10), rel


def test_attenuation_takes_energy_out_of_an_anisotropic_medium(runs):
    e, v = runs["tti_elastic"], runs["tti_visco"]
    ratio = float(np.linalg.norm(v) / np.linalg.norm(e))
    print(f"\n{runs['dim']}D TTI |visco| / |elastic| = {ratio:.3f}")
    assert 0.3 < ratio < 0.98, ratio
