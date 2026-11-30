# SPDX-License-Identifier: GPL-3.0-or-later
"""The anisotropic solid read from every Cartesian input format.

The same medium given as constants, as a `columns` grid, as a by_attribute
table, as a by_attribute_mixed file (a constant band and a grid band) and as
the .bp fields semsws_export_model writes, gives the same traces: in Thomsen's
parameters in 2D and Montagner & Nataf's in 3D. A grid that varies is checked
against its own export read back through format: adios2.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import sim_timeout  # noqa: E402
from test_anisotropic_elastic import CASES, _bundle, _traces  # noqa: E402
from test_anisotropic_parameterization import AZIMUTHAL, THOMSEN, _yaml  # noqa: E402


def _material_lines(param: str, body: list) -> str:
    return "\n".join(["material:", "  type: anisotropic_elastic",
                      f"  parameterization: {param}"] + body) + "\n"


def _write_grid(path: Path, dim: int, size, values: dict, vary=None) -> None:
    """A `columns x y [z] <parameters>` lattice over the domain; `vary`
    (name, slope per metre in x) makes one parameter a linear function of x."""
    axes = [np.linspace(0.0, size[d], 5) for d in range(dim)]
    names = list(values)
    lines = ["columns " + " ".join("xyz"[:dim]) + " " + " ".join(names)]
    grid = np.meshgrid(*axes, indexing="ij")
    for idx in np.ndindex(*[len(a) for a in axes]):
        xyz = [g[idx] for g in grid]
        row = dict(values)
        if vary:
            row[vary[0]] = values[vary[0]] * (1.0 + vary[1] * xyz[0])
        lines.append(" ".join(f"{v:.12g}" for v in xyz) + " "
                     + " ".join(f"{row[n]:.12g}" for n in names))
    path.write_text("\n".join(lines) + "\n")


SETUPS = {"thomsen_2d": (2, "thomsen", THOMSEN[2], ("epsilon", 1e-4)),
          "azimuthal_3d": (3, "azimuthal", AZIMUTHAL, ("gc", 2e-4))}


@pytest.fixture(scope="module", params=list(SETUPS))
def formats(request, tmp_path_factory, build_dir, find_binary, mpi_cmd):
    dim, param, values, vary = SETUPS[request.param]
    case = CASES[dim]
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(f"formats_{request.param}")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(600), cwd=cwd)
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

    names = list(values)
    out = {"name": request.param}
    out["constant"] = forward("constant", _material_lines(
        param, ["  format: constant"] + [f"  {k}: {float(v)!r}" for k, v in values.items()]))
    _write_grid(work / "grid.txt", dim, case.size, values)
    out["grid"] = forward("grid", _material_lines(
        param, ["  format: grid", f"  file: {work / 'grid.txt'}"]))
    (work / "attr.txt").write_text("columns attribute " + " ".join(names) + "\n1 "
                                   + " ".join(f"{values[n]:.12g}" for n in names) + "\n")
    out["by_attribute"] = forward("by_attribute", _material_lines(
        param, ["  format: by_attribute", f"  file: {work / 'attr.txt'}"]))
    (work / "mixed_c.yaml").write_text(
        "attributes:\n  1:\n    mode: constant\n"
        + "".join(f"    {k}: {float(v)!r}\n" for k, v in values.items()))
    out["mixed_constant"] = forward("mixed_constant", _material_lines(
        param, ["  format: by_attribute_mixed", f"  file: {work / 'mixed_c.yaml'}"]))
    (work / "mixed_g.yaml").write_text(
        f"attributes:\n  1:\n    mode: grid\n    file: {work / 'grid.txt'}\n")
    out["mixed_grid"] = forward("mixed_grid", _material_lines(
        param, ["  format: by_attribute_mixed", f"  file: {work / 'mixed_g.yaml'}"]))

    # A medium that varies, and its export read back.
    _write_grid(work / "vary.txt", dim, case.size, values, vary)
    out["vary"] = forward("vary", _material_lines(
        param, ["  format: grid", f"  file: {work / 'vary.txt'}"]), export=True)
    bp = work / "vary" / "bp"
    out["vary_adios2"] = forward("vary_adios2", _material_lines(
        param, ["  format: adios2"] + [f"  {n}_file: {bp / (n + '.bp')}" for n in names]))
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("fmt", ["grid", "by_attribute", "mixed_constant", "mixed_grid"])
def test_every_format_gives_the_constant_medium(formats, fmt, solver_precision) -> None:
    a, b = formats["constant"], formats[fmt]
    rel = np.abs(a - b).max() / np.abs(a).max()
    print(f"\n{formats['name']} {fmt} vs constant: max |diff| / max |u| {rel:.2e}")
    assert rel < (1e-5 if solver_precision == "single" else 1e-10), rel


def test_a_varying_grid_reads_back_through_its_export(formats, solver_precision) -> None:
    a, b = formats["vary"], formats["vary_adios2"]
    rel = np.abs(a - b).max() / np.abs(a).max()
    differs = np.abs(formats["vary"] - formats["constant"]).max() / np.abs(a).max()
    print(f"\n{formats['name']} varying grid vs its export: {rel:.2e} "
          f"(and vs the constant medium {differs:.2e})")
    assert differs > 1e-4, "the varying grid did not change the medium"
    assert rel < (1e-5 if solver_precision == "single" else 1e-10), rel
