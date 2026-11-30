# SPDX-License-Identifier: GPL-3.0-or-later
"""`material.type: anisotropic_elastic`: the general-stiffness solid, 2D and 3D.

The medium is a tilted transversely isotropic one -- a VTI tensor turned in
the plane (2D, 30 degrees) or tilted 40 degrees and turned 25 degrees in
azimuth (3D) -- so that every Voigt modulus is non-zero and every kernel is
exercised. The checks, the same in both dimensions:

1. The isotropic tensor (c_II = lambda + 2 mu for the normal I, c_IJ =
   lambda between them, c_II = mu for the shear I) reproduces the
   isotropic_elastic run's traces to rounding.
2. Each kernel is the derivative of the misfit: for every parameter p (the
   6 or 21 moduli and rho), <K_p, p> equals the central difference of J along
   p -> p (1 +- e), against data from a different medium.
3. gn_hvp, with the data the synthetics of m (zero residual, so the
   Gauss-Newton Hessian is the Hessian): J v is the derivative of the
   synthetics, <v, H v> = 2 J of the Born traces, and <H v1, v2> =
   <v1, H v2> for v1 the normal-normal moduli and v2 the rest with rho.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from conftest import write_observation, sim_timeout  # noqa: E402

#: The device the generated configs run on (--device), set once per module.
DEVICE = "cpu"


@pytest.fixture(scope="module", autouse=True)
def _device(device_type):
    global DEVICE
    DEVICE = device_type


RHO = 2500.0
FREQ, DELAY = 10.0, 0.1
# Relative step of the gradient's central difference. In single the misfit
# differences sink into the propagation's rounding at the double step, so the
# step widens to the 3e-2 that conftest's fd_bump_scale was calibrated to
# land on (and the tolerance takes fd_rtol_floor on top). At that width the
# difference is truncation-bound, so in single it is taken at e and e/2 and
# Richardson-extrapolated,
# as test_gn_hvp_media does with its gradient differences.
EPS = {"double": 0.005, "single": 0.03}


def _steps(eps: float) -> tuple:
    """The steps the central difference is taken at: one in double, two in
    single for Richardson's extrapolation."""
    return (eps,) if eps == EPS["double"] else (eps, eps / 2.0)


def _central(fd: dict, p: str, eps: float) -> float:
    """dJ/dp along p itself from the misfits at p (1 +- e): the central
    difference, Richardson-extrapolated over e and e/2 when there are two."""
    d = {e: (fd[(p, +1, e)] - fd[(p, -1, e)]) / (2.0 * e) for e in _steps(eps)}
    if len(d) == 1:
        return d[eps]
    return (4.0 * d[eps / 2.0] - d[eps]) / 3.0
# Relative size of the gn_hvp direction: the Taylor residual of J v has to
# clear the traces' rounding in single, as in test_gn_hvp_media (PERT_SINGLE).
PERT = {"double": 0.02, "single": 0.1}


@dataclass(frozen=True)
class Case:
    dim: int
    size: tuple
    elements: tuple
    nt: int
    dt: float
    source: tuple
    stations: tuple

    @property
    def names(self) -> list:
        if self.dim == 2:
            return ["c11", "c13", "c15", "c33", "c35", "c55"]
        return [f"c{i}{j}" for i in range(1, 7) for j in range(i, 7)]

    @property
    def params(self) -> list:
        return self.names + ["rho"]

    @property
    def normal(self) -> set:
        """The moduli between two normal strains (v1 of the symmetry check)."""
        return {"c11", "c13", "c33"} if self.dim == 2 else \
            {"c11", "c12", "c13", "c22", "c23", "c33"}


CASES = {
    2: Case(2, (1600.0, 1000.0), (24, 15), 6000, 2.0e-4, (800.0, 650.0),
            ((300.0, 850.0), (1300.0, 800.0), (400.0, 450.0), (1200.0, 450.0))),
    3: Case(3, (1200.0, 1200.0, 900.0), (12, 12, 9), 2000, 5.0e-4, (600.0, 600.0, 500.0),
            ((250.0, 300.0, 750.0), (950.0, 850.0, 700.0), (300.0, 900.0, 250.0))),
}


def _kelvin_basis() -> np.ndarray:
    """Symmetric 3 x 3 tensors in Voigt order xx yy zz yz xz xy, orthonormal."""
    h = 1.0 / np.sqrt(2.0)
    E = np.zeros((6, 3, 3))
    E[0, 0, 0] = E[1, 1, 1] = E[2, 2, 2] = 1.0
    E[3, 1, 2] = E[3, 2, 1] = h
    E[4, 0, 2] = E[4, 2, 0] = h
    E[5, 0, 1] = E[5, 1, 0] = h
    return E


def tilted_vti(dim: int, vp0=3000.0, vs0=1732.0, eps=0.15, delta=0.05, gamma=0.1,
               tilt_deg=None, azimuth_deg=25.0) -> dict:
    """The Voigt moduli of a VTI medium (Thomsen) whose axis is tilted -- in
    2D by `tilt_deg` (default 30) in the x-y plane, in 3D by `tilt_deg`
    (default 40) about y and then `azimuth_deg` about z -- rotated in the
    Kelvin form. 2D keeps the x-z plane of the 3D tensor (its z as the
    mesh's y)."""
    c33, c44 = RHO * vp0 ** 2, RHO * vs0 ** 2
    c11, c66 = c33 * (1 + 2 * eps), c44 * (1 + 2 * gamma)
    c13 = np.sqrt((c33 - c44) * (c33 * (1 + 2 * delta) - c44)) - c44
    k = np.zeros((6, 6))
    k[0, 0] = k[1, 1] = c11
    k[2, 2] = c33
    k[0, 1] = k[1, 0] = c11 - 2 * c66
    k[0, 2] = k[2, 0] = k[1, 2] = k[2, 1] = c13
    k[3, 3] = k[4, 4] = 2 * c44
    k[5, 5] = 2 * c66
    if dim == 2:
        t = np.radians(30.0 if tilt_deg is None else tilt_deg)
        # Turning by t in the plane of x and the vertical (the 2D mesh's y)
        # is turning about the 3D y axis.
        r = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    else:
        t, a = np.radians(40.0 if tilt_deg is None else tilt_deg), np.radians(azimuth_deg)
        ry = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
        rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        r = rz @ ry
    E = _kelvin_basis()
    q = np.einsum("aij,ik,bkl,jl->ab", E, r, E, r)
    k = q @ k @ q.T
    s = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    v = k / np.outer(s, s)
    if dim == 2:
        # x (1), z (3) and xz (5) of the 3D tensor.
        idx = {1: 0, 3: 2, 5: 4}
        return {f"c{i}{j}": v[idx[i], idx[j]] for i, j in
                ((1, 1), (1, 3), (1, 5), (3, 3), (3, 5), (5, 5))}
    return {f"c{i}{j}": v[i - 1, j - 1] for i in range(1, 7) for j in range(i, 7)}


def isotropic_tensor(dim: int, vp=3000.0, vs=1732.0) -> dict:
    mu = RHO * vs * vs
    lam = RHO * vp * vp - 2 * mu
    names = CASES[dim].names
    out = {n: 0.0 for n in names}
    normal = (1, 3) if dim == 2 else (1, 2, 3)
    shear = (5,) if dim == 2 else (4, 5, 6)
    for i in normal:
        for j in normal:
            if i <= j:
                out[f"c{i}{j}"] = lam + 2 * mu if i == j else lam
    for i in shear:
        out[f"c{i}{i}"] = mu
    return out


def _ricker(case: Case) -> np.ndarray:
    t = np.arange(case.nt) * case.dt - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, case: Case, data: np.ndarray | None) -> None:
    direction = (0.0, -1.0) if case.dim == 2 else (0.0, 0.0, -1.0)
    names = [f"R{i + 1:04d}" for i in range(len(case.stations))]
    shape = (case.dim, case.nt)
    write_observation(path, dt=case.dt, nt=case.nt, dim=case.dim,
                      sources=[{"type": "force", "position": case.source, "f": direction,
                                "stf": 1.0e9 * _ricker(case)}],
                      stations=dict(zip(names, case.stations)),
                      data={n: {"VEL": np.zeros(shape) if data is None
                                else np.asarray(data[i], dtype=np.float64)}
                            for i, n in enumerate(names)})


def _material(case: Case, medium) -> str:
    if medium == "isotropic":
        return ("material:\n  type: isotropic_elastic\n  format: constant\n"
                "  vp: 3000.0\n  vs: 1732.0\n  rho: 2500.0\n")
    lines = ["material:", "  type: anisotropic_elastic", "  format: constant"]
    lines += [f"  {p}: {float(medium[p])!r}" for p in case.params]
    return "\n".join(lines) + "\n"


def _yaml(path: Path, case: Case, *, mode: str, medium, kernel_dir=None,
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
        name: "anisotropic elastic {case.dim}D"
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
        """) + _material(case, medium) + extra)


def _traces(path: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(path)
    return np.stack([np.asarray(rec.record(n, "VEL"), dtype=np.float64)
                     for n in sorted(n for n, c in zip(rec.names, rec.channels) if not c)])


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


@pytest.fixture(scope="module", params=[2, 3], ids=["2d", "3d"])
def aniso(request, tmp_path_factory, build_dir, find_binary, mpi_cmd, solver_precision):
    case = CASES[request.param]
    eps, pert = EPS[solver_precision], PERT[solver_precision]
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(f"aniso_{case.dim}d")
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

    def forward(name: str, medium) -> np.ndarray:
        d = dir_for(name, mode="forward", medium=medium)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        return _traces(next((d / "out").glob("*.h5")))

    medium = {**tilted_vti(case.dim), "rho": RHO}
    true = {p: v * (1.03 if p != "rho" else 1.01) for p, v in medium.items()}
    out = {"run": run, "case": case, "eps": eps, "pert": pert}
    out["iso"] = forward("iso", "isotropic")
    out["iso_tensor"] = forward("iso_tensor", {**isotropic_tensor(case.dim), "rho": RHO})

    # The model as fields, each parameter's direction (p itself), zeros, and
    # the gn_hvp directions, on the run's own mesh.
    m = dir_for("model", mode="forward", medium=medium)
    run("semsws_export_model", "-config", m / "run.yaml", "-out", m / "bp", cwd=m)
    for p in case.params:
        run("scale_field", "--input", m / "bp" / f"{p}.bp", "--output", m / f"d_{p}.bp",
            "--scale", str(pert), cwd=m)
        run("scale_field", "--input", m / "bp" / f"{p}.bp", "--output", m / f"z_{p}.bp",
            "--scale", "0", cwd=m)
    out["model"] = m

    # Gradient: data from `true`, J at m (kernels) and at m (1 +- eps) along p.
    data = forward("true", true)
    g = dir_for("grad", data=data, mode="inversion", medium=medium)
    run("semsws", "--config", g / "run.yaml", cwd=g)
    out["grad"] = g
    out["fd"] = {}
    for p in case.params:
        for e in _steps(eps):
            for sign in (+1, -1):
                med = dict(medium)
                med[p] = medium[p] * (1.0 + sign * e)
                d = dir_for(f"j_{p}_{sign:+d}_{e}", data=data, mode="misfit_only", medium=med)
                run("semsws", "--config", d / "run.yaml", cwd=d)
                out["fd"][(p, sign, e)] = _misfit(d / "k")

    # gn_hvp at zero residual.
    s0 = forward("s0", medium)
    out["s0"] = s0
    out["sh"] = {h: forward(f"sh{h}", {p: v * (1.0 + h * pert) for p, v in medium.items()})
                 for h in (0.5, 0.25)}
    v1 = case.normal
    dirs = {"v": {p: m / f"d_{p}.bp" for p in case.params},
            "v1": {p: m / (f"d_{p}.bp" if p in v1 else f"z_{p}.bp") for p in case.params},
            "v2": {p: m / (f"z_{p}.bp" if p in v1 else f"d_{p}.bp") for p in case.params}}
    out["dirs"] = dirs
    out["hvp"] = {}
    for name, born in dirs.items():
        d = dir_for(f"hvp_{name}", data=s0, mode="gn_hvp", medium=medium, born=born)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["hvp"][name] = d
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _dot(aniso, a: Path, b: Path) -> float:
    m = aniso["model"]
    o = aniso["run"]("field_dot", "--config", m / "run.yaml", "--a", a, "--b", b,
                     "--output", m / "dot.txt", cwd=m)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(aniso, kdir: Path, field: dict) -> float:
    return sum(_dot(aniso, kdir / f"kernel_{p}_src000.bp", field[p])
               for p in aniso["case"].params)


def test_isotropic_tensor_reproduces_isotropic_run(aniso, solver_precision) -> None:
    """The two kernels form the same stress in a different order of
    operations, so they agree to rounding."""
    a, b = aniso["iso"], aniso["iso_tensor"]
    rel = np.abs(a - b).max() / np.abs(a).max()
    print(f"\n{aniso['case'].dim}D isotropic tensor vs isotropic_elastic: "
          f"max |diff| / max |u| {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


def test_kernels_are_the_derivatives_of_the_misfit(aniso, fd_rtol_floor) -> None:
    """Every parameter at once (one fixture per dimension): measured against
    the largest of the finite differences, so that a parameter the data
    barely sees is not held to a relative error of its own small number."""
    case, kdir, m = aniso["case"], aniso["grad"] / "k", aniso["model"]
    fd = {p: _central(aniso["fd"], p, aniso["eps"]) for p in case.params}
    scale = max(abs(v) for v in fd.values())
    worst = 0.0
    for p in case.params:
        adj = _dot(aniso, kdir / f"kernel_{p}_src000.bp", m / "bp" / f"{p}.bp")
        rel = abs(adj - fd[p]) / scale
        worst = max(worst, rel)
        print(f"\n{case.dim}D {p}: <K,p> {adj:+.6e}  FD {fd[p]:+.6e}  "
              f"|diff| / max FD {rel:.2e}")
    assert scale > 0.0
    # 1% is the kernels' own accuracy (measured in double, 1.6e-3 the worst
    # in 2D); in single the difference itself is only good to fd_rtol_floor.
    assert worst < 1e-2 + fd_rtol_floor, worst


def test_jv_is_the_derivative_of_the_synthetics(aniso) -> None:
    jv = _traces(next((aniso["hvp"]["v"] / "k").glob("born*.h5")))
    s0 = aniso["s0"]
    e = {h: np.linalg.norm(aniso["sh"][h] - s0 - h * jv) for h in (0.5, 0.25)}
    print(f"\n{aniso['case'].dim}D Jv: |s(m+hv)-s(m)-hJv| h=0.5 {e[0.5]:.3e}, "
          f"h=0.25 {e[0.25]:.3e}, ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    # 4 for a second-order remainder, 2 for a wrong J v. 3.3 leaves room for
    # the third-order term at the double step; at the five times wider single
    # step that term pulls elastic 3D to 3.30 in test_gn_hvp_media, so the bar
    # there is 3.0, as it is in that test.
    assert e[0.5] / e[0.25] > (3.3 if aniso["pert"] == PERT["double"] else 3.0), e


def test_vHv_is_twice_the_misfit(aniso) -> None:
    kdir = aniso["hvp"]["v"] / "k"
    vhv = _vHv(aniso, kdir, aniso["dirs"]["v"])
    two_j = 2.0 * _misfit(kdir)
    print(f"\n{aniso['case'].dim}D <v,Hv> {vhv:.6e}  2J {two_j:.6e}  "
          f"rel {abs(vhv / two_j - 1):.2e}")
    assert two_j > 0.0 and vhv >= 0.0
    assert vhv == pytest.approx(two_j, rel=5e-3), (vhv, two_j)


def test_hessian_is_symmetric(aniso) -> None:
    d, f = aniso["hvp"], aniso["dirs"]
    a = _vHv(aniso, d["v1"] / "k", f["v2"])
    b = _vHv(aniso, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(aniso, d["v1"] / "k", f["v1"]) * _vHv(aniso, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n{aniso['case'].dim}D <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  "
          f"|diff| / sqrt(<v1Hv1><v2Hv2>) {rel:.2e}")
    assert rel < 5e-3, (a, b, scale)
