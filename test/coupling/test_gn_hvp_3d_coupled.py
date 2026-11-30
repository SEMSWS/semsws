# SPDX-License-Identifier: GPL-3.0-or-later
"""The coupled Gauss-Newton product in 3D, every parameter on both sides.

The 3D counterpart of test_gn_hvp_2d_all: a coupled inversion and its
gn_hvp run in 3D (the kernels in the 3D layout on the parent mesh, the Born
run on both sides), the fluid's vp and rho and the solid's vp, vs and rho
moving together, l2_waveform, the observed data the synthetics of m:

1. J v is the derivative of the synthetics (Taylor, h^2);
2. <v, H v> = 2 J;
3. H is symmetric between the fluid part v1 and the solid part v2 of v;
4. H v is the derivative of the gradient, kernel_vp / vs / rho on the parent
   mesh, both sides.

The source and the stations are in the solid (the upper half). An acoustic source is injected scaled by
kappa where it sits, so one in the water would move with the fluid's
perturbation, which neither the Born run nor the kernels see.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import (DELAY, DT, FREQ, LX, LZ, PERT, RHO_FLUID, RHO_SOLID,
                            VP_FLUID, VP_SOLID, VS_SOLID, _Runner, _traces)

LY = 900.0
NT = 1200
# In the solid, the upper half (the interface is at LZ / 2).
SOURCE_XY = (600.0, 450.0, 600.0)
STATIONS = [(300.0, 300.0, 700.0), (900.0, 600.0, 650.0), (450.0, 450.0, 480.0)]


def _ricker(n: int) -> np.ndarray:
    t = np.arange(n) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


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


def _yaml(path: Path, *, mode: str, scale: float, born: dict | None = None,
          kernel_dir=None) -> None:
    extra = ""
    if born:
        extra += "born:\n" + "".join(f"  d{p}: {f}\n" for p, f in born.items())
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp 3D coupled"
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
            type: isotropic_elastic
            format: constant
            vp: {VP_SOLID * scale}
            vs: {VS_SOLID * scale}
            rho: {RHO_SOLID * scale}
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
          type: cpu
        """) + extra)


PARAMS = ("vp", "vs", "rho")


@pytest.fixture(scope="module")
def hvp(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp("gn_hvp_3d_coupled")
    run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, work)
    mesh = fluid_over_solid(build_dir, work, "gn_hvp_3d_coupled", lx=LX, ly=LY, lz=LZ,
                            nx=8, ny=6, nz_half=3)
    data = {"x": None}

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", data["x"])
        _yaml(d / "run.yaml", kernel_dir=d / "k", **kw)
        return d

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


def _dot(hvp, a: Path, b: Path) -> float:
    pert = hvp["pert"]
    o = hvp["run"]("field_dot", "--config", pert / "run.yaml", "--a", a, "--b", b,
                   "--output", pert / "dot.txt", cwd=pert)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(hvp, kdir: Path, field: dict) -> float:
    return sum(_dot(hvp, kdir / f"kernel_{p}_src000.bp", field[p]) for p in PARAMS)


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
    two_j = 2.0 * float((kdir / "misfit_shot0000.txt").read_text().split()[0])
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
