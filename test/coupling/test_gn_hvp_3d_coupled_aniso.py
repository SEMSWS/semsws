# SPDX-License-Identifier: GPL-3.0-or-later
"""A 3D coupled run with an azimuthally anisotropic solid: gradient and
Gauss-Newton product in the Montagner-Nataf parameters.

The seafloor case the anisotropy was built for: water against a rock whose
shear moduli carry a 2psi term (gc, gs) and whose P modulus carries one
(bc), the parameters a Scholte wave's azimuthal variation is inverted for.
test_gn_hvp_3d_coupled.py with that rock:

1. the kernels of gc and gs are the derivatives of the misfit (finite
   differences against data from a rock with half the anisotropy);
2. J v is the derivative of the synthetics (Taylor, h^2), every parameter
   on both sides moving together (the water's vp and rho; the rock's a c f
   l n bc gc gs and rho);
3. <v, H v> = 2 J;
4. H is symmetric between the fluid part v1 and the solid part v2 of v;
5. H v is the derivative of the gradient.

The forward run itself is checked against SPECFEM3D and against the Scholte
velocity in test_scholte_azimuthal_3d.py.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import DT, FREQ, LX, LZ, PERT, RHO_FLUID, VP_FLUID, _Runner, _traces
from test_gn_hvp_3d_coupled import LY, NT, _ricker

#: The device the generated configs run on (--device), set once per module.
DEVICE = "cpu"


@pytest.fixture(scope="module", autouse=True)
def _device(device_type):
    global DEVICE
    DEVICE = device_type


# The interface is at LZ / 2; the rock is the upper half. Source and stations
# just above it, where an interface wave is largest.
SOURCE_XY = (600.0, 450.0, 430.0)
STATIONS = [(300.0, 300.0, 420.0), (900.0, 600.0, 410.0), (450.0, 650.0, 480.0),
            (800.0, 250.0, 440.0)]
RHO = 2500.0
_A, _L = RHO * 3000.0 ** 2, RHO * 1732.0 ** 2
ROCK = dict(a=_A, c=_A, f=_A - 2.0 * _L, l=_L, n=_L, bc=0.05 * _A, gc=0.15 * _L,
            gs=0.10 * _L, rho=RHO)
SOLID = tuple(k for k in ROCK if k != "rho")
PARAMS = ("vp",) + SOLID + ("rho",)
#: The kernels probed by finite differences, and the steps: one in double,
#: two in single for Richardson's extrapolation (test_anisotropic_elastic).
FD_PARAMS = ("gc", "gs")
FD_EPS = {"double": (0.01,), "single": (0.2, 0.1)}


from conftest import write_observation  # noqa: E402


def _bundle(path: Path, data: np.ndarray | None = None) -> None:
    names = [f"R{i + 1:04d}" for i in range(len(STATIONS))]
    write_observation(path, dt=DT, nt=NT, dim=3,
                      sources=[{"type": "force", "position": SOURCE_XY, "f": (0.0, 0.0, -1.0),
                                "stf": 1.0e9 * _ricker(NT)}],
                      stations=dict(zip(names, STATIONS)),
                      data={n: {"VEL": np.zeros((3, NT)) if data is None
                                else np.asarray(data[i], dtype=np.float64)}
                            for i, n in enumerate(names)})


def _yaml(path: Path, *, mode: str, scale: float = 1.0, rock: dict | None = None,
          born: dict | None = None, kernel_dir=None) -> None:
    rock = {k: v * scale for k, v in (rock or ROCK).items()}
    extra = ""
    if born:
        extra += "born:\n" + "".join(f"  d{p}: {f}\n" for p, f in born.items())
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    solid = "".join(f"    {k}: {v!r}\n" for k, v in rock.items())
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp 3D coupled anisotropic"
        simulation:
          dimension: 3
          order: 4
          dt: {DT}
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
          mode: {mode}
        mesh:
          type: external
          file: probe.msh
          max_freq: {FREQ * 2.0}
          ppw: 5.0
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: constant
            vp: {VP_FLUID * scale}
            rho: {RHO_FLUID * scale}
          solid:
            attribute: 2
            type: anisotropic_elastic
            parameterization: azimuthal
            format: constant
        """) + solid + textwrap.dedent(f"""\
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: [outer]
        sources:
          file: bundle.h5
          shot_id: 0
        device:
          type: {DEVICE}
        """) + extra)


def _workspace(tmp_path_factory, build_dir, find_binary, mpi_cmd, request, name):
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(name)
    run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, work)
    mesh = fluid_over_solid(build_dir, work, name, lx=LX, ly=LY, lz=LZ,
                            nx=8, ny=6, nz_half=3)
    data = {"x": None}

    def case(tag: str, **kw) -> Path:
        d = work / tag
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", data["x"])
        _yaml(d / "run.yaml", kernel_dir=d / "k", **kw)
        return d
    return work, run, data, case


def _misfit(d: Path) -> float:
    return float((d / "k" / "misfit_shot0000.txt").read_text().split()[0])


def _dot(run, cfg_dir: Path, a: Path, b: Path) -> float:
    o = run("field_dot", "--config", cfg_dir / "run.yaml", "--a", a, "--b", b,
            "--output", cfg_dir / "dot.txt", cwd=cfg_dir)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


# =============================================================================
# The kernels of gc and gs
# =============================================================================

@pytest.fixture(scope="module")
def grad(tmp_path_factory, build_dir, find_binary, mpi_cmd, solver_precision, request):
    work, run, data, case = _workspace(tmp_path_factory, build_dir, find_binary,
                                       mpi_cmd, request, "aniso_3d_coupled_grad")
    half = dict(ROCK, gc=0.5 * ROCK["gc"], gs=0.5 * ROCK["gs"])
    obs = case("observed", mode="misfit_only", rock=half)
    run("semsws", "--config", obs / "run.yaml", cwd=obs)
    data["x"] = _traces(next((obs / "k").glob("synthetic_solid*.h5")))
    base = case("base", mode="inversion")
    run("semsws", "--config", base / "run.yaml", cwd=base)
    run("semsws_export_model", "-config", base / "run.yaml", "-out", base / "bp", cwd=base)
    eps = FD_EPS[solver_precision]
    misfit = {}
    for p in FD_PARAMS:
        for e in eps:
            for sign in (+1, -1):
                d = case(f"{p}_{sign:+d}_{e}", mode="misfit_only",
                         rock=dict(ROCK, **{p: ROCK[p] * (1.0 + sign * e)}))
                run("semsws", "--config", d / "run.yaml", cwd=d)
                misfit[(p, sign, e)] = _misfit(d)
    yield {"run": run, "base": base, "eps": eps, "misfit": misfit}
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


@pytest.mark.parametrize("p", FD_PARAMS)
def test_kernels_of_gc_and_gs_are_the_derivatives_of_the_misfit(grad, p, fd_rtol_floor):
    eps, m = grad["eps"], grad["misfit"]
    d = {e: (m[(p, +1, e)] - m[(p, -1, e)]) / (2.0 * e) for e in eps}
    fd = d[eps[0]] if len(eps) == 1 else (4.0 * d[eps[1]] - d[eps[0]]) / 3.0
    base = grad["base"]
    adj = _dot(grad["run"], base, base / "k" / f"kernel_{p}_src000.bp", base / "bp" / f"{p}.bp")
    print(f"\n{p}: <K,{p}> {adj:+.6e}  FD {fd:+.6e}  ratio {fd / adj:.6f}")
    assert abs(fd / adj - 1.0) < 1e-2 + fd_rtol_floor


# =============================================================================
# The Gauss-Newton product
# =============================================================================

@pytest.fixture(scope="module")
def hvp(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    work, run, data, case = _workspace(tmp_path_factory, build_dir, find_binary,
                                       mpi_cmd, request, "gn_hvp_3d_coupled_aniso")
    # v = PERT m on both sides; v1 its fluid part, v2 its solid part.
    pert = case("pert", mode="forward", scale=PERT)
    cfg = pert / "run.yaml"
    run("semsws_export_model", "-config", cfg, "-out", pert / "bp", cwd=pert)
    fields: dict[str, dict[str, Path]] = {"v": {}, "v1": {}, "v2": {}}
    for f in PARAMS:
        fields["v"][f] = pert / "bp" / f"{f}.bp"
        for k, frozen in (("v1", "2"), ("v2", "1")):
            out = pert / f"{k}_{f}.bp"
            run("mask", "--config", cfg, "--input", pert / "bp" / f"{f}.bp",
                "--output", out, "--no-sponge", "--freeze-attr", frozen, cwd=pert)
            fields[k][f] = out
    res = {"run": run, "pert": pert, "fields": fields, "dirs": {}}
    for h in (0.0, 0.5, 0.25):
        d = case(f"fwd_h{h}", mode="misfit_only", scale=1.0 + h * PERT)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        res["dirs"][h] = d
    data["x"] = _traces(next((res["dirs"][0.0] / "k").glob("synthetic_solid*.h5")))
    for name, born in fields.items():
        d = case(f"hvp_{name}", mode="gn_hvp", scale=1.0, born=born)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        res["dirs"][name] = d
    for e in (0.5, 0.25):
        for sign in (+1, -1):
            d = case(f"grad_{sign:+d}{e}", mode="inversion", scale=1.0 + sign * e * PERT)
            run("semsws", "--config", d / "run.yaml", cwd=d)
            res["dirs"][("grad", sign, e)] = d
    yield res
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _vHv(hvp, kdir: Path, field: dict) -> float:
    return sum(_dot(hvp["run"], hvp["pert"], kdir / f"kernel_{p}_src000.bp", field[p])
               for p in PARAMS)


def test_jv_is_the_derivative_of_the_synthetics(hvp) -> None:
    d = hvp["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born_solid*.h5")))
    s0 = _traces(next((d[0.0] / "k").glob("synthetic_solid*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "k").glob("synthetic_solid*.h5")))
                           - s0 - h * jv) for h in (0.5, 0.25)}
    print(f"\nJv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    assert e[0.5] / e[0.25] > 3.3, e


def test_vHv_is_twice_the_misfit(hvp) -> None:
    kdir = hvp["dirs"]["v"] / "k"
    vhv = _vHv(hvp, kdir, hvp["fields"]["v"])
    two_j = 2.0 * _misfit(hvp["dirs"]["v"])
    print(f"\n<v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert vhv == pytest.approx(two_j, rel=5e-3)


def test_hessian_is_symmetric_between_the_two_sides(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    a = _vHv(hvp, d["v1"] / "k", f["v2"])
    b = _vHv(hvp, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n<Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < 5e-3


def test_hv_is_the_derivative_of_the_gradient(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    hv = {k: _vHv(hvp, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    err = {}
    for e in (0.5, 0.25):
        for k in ("v1", "v2"):
            fd = (_vHv(hvp, d[("grad", +1, e)] / "k", f[k])
                  - _vHv(hvp, d[("grad", -1, e)] / "k", f[k])) / (2.0 * e)
            err[(k, e)] = abs(fd - hv[k]) / max(abs(hv[k]), scale)
            print(f"\n{k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  rel {err[(k, e)]:.2e}")
    for k in ("v1", "v2"):
        assert err[(k, 0.25)] < 1e-2, err
