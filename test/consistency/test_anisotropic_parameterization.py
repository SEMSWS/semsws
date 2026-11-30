# SPDX-License-Identifier: GPL-3.0-or-later
"""The anisotropic solid given in a user's parameters (material.parameterization).

A medium in Thomsen's parameters (2D and 3D) or in Montagner & Nataf's
(3D) is the same medium as its Voigt moduli, and its kernels and Born
perturbations are in those parameters. The checks:

1. The parameterized medium reproduces the run of its own Voigt moduli
   (computed here independently) to rounding.
2. Each saved kernel is the derivative of the misfit with respect to that
   parameter: <K_p, p> against the central difference of J along
   p -> p (1 +- e), against data from another medium. Thomsen's map is
   nonlinear and moves the moduli with rho, so every parameter of it is
   checked; Montagner & Nataf's is linear, so a set covering each kind of
   term (background, 2 psi, 4 psi, 1 and 3 psi, rho) is.
3. gn_hvp in Thomsen's parameters (2D, zero residual): J v is the derivative
   of the synthetics, <v, H v> = 2 J and <H v1, v2> = <v1, H v2>; and J v in
   Montagner & Nataf's (3D) is the derivative of the synthetics.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conftest import sim_timeout  # noqa: E402
from test_anisotropic_elastic import (CASES, EPS, FREQ, RHO, _bundle, _central,  # noqa: E402
                                      _misfit, _steps, _traces, tilted_vti)

#: The device the generated configs run on (--device), set once per module.
DEVICE = "cpu"


@pytest.fixture(scope="module", autouse=True)
def _device(device_type):
    global DEVICE
    DEVICE = device_type


PERT = {"double": 0.02, "single": 0.1}

THOMSEN = {
    2: {"vp0": 3000.0, "vs0": 1732.0, "epsilon": 0.15, "delta": 0.05, "tilt": 30.0,
        "rho": RHO},
    # tilted_vti(3) turns its axis 25 degrees counter-clockwise from +x,
    # which is 65 degrees from +y towards +x.
    3: {"vp0": 3000.0, "vs0": 1732.0, "epsilon": 0.15, "delta": 0.05, "gamma": 0.1,
        "tilt": 40.0, "azimuth": 65.0, "rho": RHO},
}
AZIMUTHAL = {
    "a": 2.25e10, "c": 2.25e10, "f": 7.5e9, "l": 7.5e9, "n": 7.5e9,
    "bc": 1.2e9, "bs": -0.7e9, "gc": 0.6e9, "gs": 0.35e9, "hc": 0.2e9, "hs": -0.1e9,
    "ec": 0.15e9, "es": -0.05e9, "p1c": 0.1e9, "p1s": 0.05e9, "p3c": -0.08e9,
    "p3s": 0.07e9, "t1c": -0.02e9, "t1s": 0.04e9, "v1c": 0.03e9, "v1s": -0.06e9,
    "rho": RHO,
}
# The azimuthal map is linear: these cover every kind of term.
AZIMUTHAL_FD = ["a", "l", "gc", "gs", "bc", "ec", "p1c", "t1s", "v1s", "rho"]


def azimuthal_voigt(p: dict) -> dict:
    """The 21 moduli in (x east, y north, z up) of the azimuthal terms, from
    their definitions in the local (north, east, down) frame (see
    Parameterization.hpp), written out again here."""
    M = np.zeros((6, 6))

    def put(i, j, v):
        M[i - 1, j - 1] = M[j - 1, i - 1] = v
    put(1, 1, p["a"] + p["bc"] + p["ec"]); put(2, 2, p["a"] - p["bc"] + p["ec"])
    put(1, 2, p["a"] - 2 * p["n"] - p["ec"]); put(6, 6, p["n"] - p["ec"])
    put(1, 6, p["bs"] / 2 + p["es"]); put(2, 6, p["bs"] / 2 - p["es"])
    put(1, 3, p["f"] + p["hc"]); put(2, 3, p["f"] - p["hc"]); put(3, 6, p["hs"])
    put(3, 3, p["c"]); put(4, 4, p["l"] - p["gc"]); put(5, 5, p["l"] + p["gc"])
    put(4, 5, p["gs"])
    put(1, 5, p["p1c"] + p["p3c"]); put(2, 5, p["p1c"] - p["p3c"] + 2 * p["t1s"])
    put(4, 6, -(p["p3c"] + p["t1s"])); put(2, 4, p["p1s"] - p["p3s"])
    put(5, 6, p["p3s"] + p["t1c"]); put(1, 4, p["p1s"] + p["p3s"] - 2 * p["t1c"])
    put(3, 5, p["v1c"]); put(3, 4, p["v1s"])
    # (north, east, down) -> (east, north, up): x = 2, y = 1, z = -3. A
    # signed permutation, so each Voigt index maps to one with a sign.
    perm = {1: (2, 1), 2: (1, 1), 3: (3, 1), 4: (5, -1), 5: (4, -1), 6: (6, 1)}
    out = {}
    for i in range(1, 7):
        for j in range(i, 7):
            (a, sa), (b, sb) = perm[i], perm[j]
            out[f"c{i}{j}"] = sa * sb * M[a - 1, b - 1]
    return out


def _material(param: str, values: dict) -> str:
    lines = ["material:", "  type: anisotropic_elastic", "  format: constant"]
    if param != "voigt":
        lines.append(f"  parameterization: {param}")
    lines += [f"  {k}: {float(v)!r}" for k, v in values.items()]
    return "\n".join(lines) + "\n"


def _yaml(path: Path, case, *, mode: str, material: str, kernel_dir=None,
          born=None) -> None:
    extra = ""
    if born:
        extra += "born:\n" + "".join(f"  d{p}: {f}\n" for p, f in born.items())
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    if mode == "forward":
        extra += ("receivers:\n  type: [VEL]\n  output:\n    formats: [hdf5]\n"
                  "    filename: seismograms\n")
    sides = ("[left, right, bottom]" if case.dim == 2
             else "[left, right, front, back, bottom]")
    zeros = ", ".join("0.0" for _ in range(case.dim))
    path.write_text(textwrap.dedent(f"""\
        name: "anisotropic parameterization {case.dim}D"
        simulation:
          dimension: {case.dim}
          order: 4
          dt: {case.dt}
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
          mode: {mode}
        mesh:
          type: internal
          origin: [{zeros}]
          size: [{", ".join(map(str, case.size))}]
          elements: [{", ".join(map(str, case.elements))}]
          max_freq: {FREQ * 2.0}
          ppw: 5.0
        boundary:
          absorbing:
            sides: {sides}
            thickness: 250.0
            alpha: 9
          dirichlet: []
        sources:
          file: bundle.h5
          shot_id: 0
        device:
          type: {DEVICE}
        """) + material + extra)


SETUPS = {
    "thomsen_2d": (2, "thomsen", THOMSEN[2], list(THOMSEN[2])),
    "thomsen_3d": (3, "thomsen", THOMSEN[3], list(THOMSEN[3])),
    "azimuthal_3d": (3, "azimuthal", AZIMUTHAL, AZIMUTHAL_FD),
}


@pytest.fixture(scope="module", params=list(SETUPS))
def setup(request, tmp_path_factory, build_dir, find_binary, mpi_cmd, solver_precision):
    dim, param, values, fd_params = SETUPS[request.param]
    case = CASES[dim]
    eps, pert = EPS[solver_precision], PERT[solver_precision]
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(request.param)
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(600), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout

    def dir_for(name: str, data=None, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", case, data)
        _yaml(d / "run.yaml", case, kernel_dir=d / "k", **kw)
        return d

    def forward(name: str, material: str) -> np.ndarray:
        d = dir_for(name, mode="forward", material=material)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        return _traces(next((d / "out").glob("*.h5")))

    names = list(values)
    out = {"run": run, "dim": dim, "param": param, "names": names, "fd_params": fd_params,
           "eps": eps, "pert": pert, "name": request.param}
    # 1. The same medium in its own Voigt moduli.
    if param == "thomsen":
        voigt = tilted_vti(dim)
    else:
        voigt = azimuthal_voigt(values)
    out["own"] = forward("own", _material(param, values))
    out["voigt"] = forward("voigt", _material("voigt", {**voigt, "rho": RHO}))

    m = dir_for("model", mode="forward", material=_material(param, values))
    run("semsws_export_model", "-config", m / "run.yaml", "-out", m / "bp", cwd=m)
    for p in names:
        run("scale_field", "--input", m / "bp" / f"{p}.bp", "--output", m / f"d_{p}.bp",
            "--scale", str(pert), cwd=m)
        run("scale_field", "--input", m / "bp" / f"{p}.bp", "--output", m / f"z_{p}.bp",
            "--scale", "0", cwd=m)
    out["model"] = m

    # 2. Kernels against the misfit's central differences.
    true = {p: v * (1.03 if p != "rho" else 1.01) for p, v in values.items()}
    data = forward("true", _material(param, true))
    g = dir_for("grad", data=data, mode="inversion", material=_material(param, values))
    run("semsws", "--config", g / "run.yaml", cwd=g)
    out["grad"] = g
    out["fd"] = {}
    for p in fd_params:
        for e in _steps(eps):
            for sign in (+1, -1):
                med = dict(values)
                med[p] = values[p] * (1.0 + sign * e)
                d = dir_for(f"j_{p}_{sign:+d}_{e}", data=data, mode="misfit_only",
                            material=_material(param, med))
                run("semsws", "--config", d / "run.yaml", cwd=d)
                out["fd"][(p, sign, e)] = _misfit(d / "k")

    # 3. gn_hvp at zero residual.
    s0 = out["own"]
    out["sh"] = {h: forward(f"sh{h}", _material(
        param, {p: v * (1.0 + h * pert) for p, v in values.items()})) for h in (0.5, 0.25)}
    half = set(names[: len(names) // 2])
    dirs = {"v": {p: m / f"d_{p}.bp" for p in names}}
    if param == "thomsen" and dim == 2:
        dirs["v1"] = {p: m / (f"d_{p}.bp" if p in half else f"z_{p}.bp") for p in names}
        dirs["v2"] = {p: m / (f"z_{p}.bp" if p in half else f"d_{p}.bp") for p in names}
    out["dirs"] = dirs
    out["hvp"] = {}
    for name, born in dirs.items():
        d = dir_for(f"hvp_{name}", data=s0, mode="gn_hvp", material=_material(param, values),
                    born=born)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["hvp"][name] = d
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _dot(setup, a: Path, b: Path) -> float:
    m = setup["model"]
    o = setup["run"]("field_dot", "--config", m / "run.yaml", "--a", a, "--b", b,
                     "--output", m / "dot.txt", cwd=m)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(setup, kdir: Path, field: dict) -> float:
    return sum(_dot(setup, kdir / f"kernel_{p}_src000.bp", field[p]) for p in setup["names"])


def test_parameterized_medium_is_its_voigt_medium(setup, solver_precision) -> None:
    a, b = setup["own"], setup["voigt"]
    rel = np.abs(a - b).max() / np.abs(a).max()
    print(f"\n{setup['name']}: own parameters vs Voigt moduli, max |diff| / max |u| {rel:.2e}")
    # The two media reach the same C_ij by different arithmetic (the Thomsen
    # parameters are converted, the Voigt moduli read), so the traces differ
    # by rounding grown over the time steps: 1.6e-9 on thomsen_3d in double.
    assert rel < (1e-4 if solver_precision == "single" else 1e-8), rel


def test_kernels_are_the_derivatives_in_the_parameters(setup, fd_rtol_floor) -> None:
    kdir, m = setup["grad"] / "k", setup["model"]
    fd = {p: _central(setup["fd"], p, setup["eps"]) for p in setup["fd_params"]}
    scale = max(abs(v) for v in fd.values())
    worst = 0.0
    for p in setup["fd_params"]:
        adj = _dot(setup, kdir / f"kernel_{p}_src000.bp", m / "bp" / f"{p}.bp")
        rel = abs(adj - fd[p]) / scale
        worst = max(worst, rel)
        print(f"\n{setup['name']} {p}: <K,p> {adj:+.6e}  FD {fd[p]:+.6e}  "
              f"|diff| / max FD {rel:.2e}")
    assert scale > 0.0
    assert worst < 1e-2 + fd_rtol_floor, worst


def test_jv_is_the_derivative_of_the_synthetics(setup) -> None:
    jv = _traces(next((setup["hvp"]["v"] / "k").glob("born*.h5")))
    s0 = setup["own"]
    e = {h: np.linalg.norm(setup["sh"][h] - s0 - h * jv) for h in (0.5, 0.25)}
    print(f"\n{setup['name']} Jv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, "
          f"ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    assert e[0.5] / e[0.25] > (3.3 if setup["pert"] == PERT["double"] else 3.0), e


def test_vHv_and_symmetry_in_thomsen(setup) -> None:
    if "v1" not in setup["dirs"]:
        pytest.skip("checked in the 2D Thomsen medium")
    kdir = setup["hvp"]["v"] / "k"
    vhv = _vHv(setup, kdir, setup["dirs"]["v"])
    two_j = 2.0 * _misfit(kdir)
    print(f"\n{setup['name']} <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0 and vhv == pytest.approx(two_j, rel=5e-3)
    d, f = setup["hvp"], setup["dirs"]
    a = _vHv(setup, d["v1"] / "k", f["v2"])
    b = _vHv(setup, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(setup, d["v1"] / "k", f["v1"]) * _vHv(setup, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"{setup['name']} <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < 5e-3, (a, b, scale)
