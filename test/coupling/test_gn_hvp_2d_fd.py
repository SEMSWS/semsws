# SPDX-License-Identifier: GPL-3.0-or-later
"""The coupled Gauss-Newton product by finite difference, Q included.

`born.method: finite_difference` in a coupled run: both sides of m + eta v are
built from their own .bp files (on the parent mesh, as a coupled model is
written) and stepped beside m with operators of their own, the Born state the
difference over eta. With l2_waveform and the observed data the synthetics of
m:

* without attenuation, the fluid's vp and rho and the solid's vp, vs and rho:
  J v agrees with the exact (BornSource) path's to O(eta);
* with an attenuating solid, every one of those and the solid's qinv_kappa and
  qinv_mu: J v is the synthetics' derivative (Taylor), <v, H v> = 2 J, H is
  symmetric between the moduli and the 1/Q parts of v, and H v is the
  gradient's derivative.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import (DT, FREQ, LX, LZ, NT, PERT, RHO_FLUID, RHO_SOLID, VP_FLUID,
                            VP_SOLID, VS_SOLID, _bundle, _Runner, _traces)

QK, QM = 60.0, 30.0
ETA = 0.01                      # m + ETA v: a relative step of 2e-4
MODULI = ("vp", "vs", "rho")
QS = ("qinv_kappa", "qinv_mu")


def _material(visco: bool, files: dict | None) -> str:
    att = (f"    attenuation:\n      enabled: true\n      f0: {FREQ}\n      n_units: 3\n"
           if visco else "")
    if files is None:
        q = f"      qkappa: {QK}\n      qmu: {QM}\n" if visco else ""
        return textwrap.dedent(f"""\
            material:
              type: coupled
              fluid:
                attribute: 1
                type: isotropic_acoustic
                format: constant
                vp: {VP_FLUID}
                rho: {RHO_FLUID}
              solid:
                attribute: 2
                type: isotropic_elastic
                format: constant
                vp: {VP_SOLID}
                vs: {VS_SOLID}
                rho: {RHO_SOLID}
            """) + att + q
    solid_q = "".join(f"    {k}_file: {files[k]}\n" for k in QS if k in files)
    return textwrap.dedent(f"""\
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: adios2
            vp_file: {files["vp"]}
            rho_file: {files["rho"]}
          solid:
            attribute: 2
            type: isotropic_elastic
            format: adios2
            vp_file: {files["vp"]}
            vs_file: {files["vs"]}
            rho_file: {files["rho"]}
        """) + solid_q + att


def _yaml(path: Path, *, mode: str, visco: bool, files: dict | None, born: str = "",
          kernel_dir: Path | None = None) -> None:
    extra = born
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp 2D fd"
        simulation:
          dimension: 2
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
        """) + _material(visco, files) + textwrap.dedent("""\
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


def _setup(work: Path, run, mesh: Path, visco: bool):
    params = MODULI + (QS if visco else ())
    data = {"x": None}

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", data["x"])
        _yaml(d / "run.yaml", kernel_dir=d / "k", visco=visco, **kw)
        return d

    base = case("base", mode="forward", files=None)
    run("semsws_export_model", "-config", base / "run.yaml", "-out", base / "m", cwd=base)
    m = {p: base / "m" / f"{p}.bp" for p in params}

    def scaled(tag: str, factor: float, which=params) -> dict:
        out = {}
        for p in params:
            f = base / f"{tag}_{p}.bp"
            run("scale_field", "--input", m[p], "--output", f, "--scale",
                f"{factor if p in which else (0.0 if factor < 0.5 else 1.0)}", cwd=base)
            out[p] = f
        return out

    return case, base, m, scaled, data, params


def _fd_born(model: dict) -> str:
    return ("born:\n  method: finite_difference\n"
            f"  epsilon: {ETA}\n  model:\n"
            + "".join(f"    {p}: {f}\n" for p, f in model.items()))


def test_finite_difference_jv_is_the_exact_born_jv(tmp_path, build_dir, find_binary,
                                                    mpi_cmd, request, solver_precision):
    run = _Runner(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")),
                  tmp_path)
    mesh = fluid_over_solid(build_dir, tmp_path, "fd", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)
    case, base, m, scaled, data, params = _setup(tmp_path, run, mesh, False)
    v = scaled("v", PERT)
    plus = scaled("plus", 1.0 + ETA * PERT)
    d0 = case("syn", mode="misfit_only", files=m)
    run("semsws", "--config", d0 / "run.yaml", cwd=d0)
    data["x"] = _traces(next((d0 / "k").glob("synthetic_solid*.h5")))
    ex = case("exact", mode="gn_hvp", files=m,
              born="born:\n" + "".join(f"  d{p}: {f}\n" for p, f in v.items()))
    run("semsws", "--config", ex / "run.yaml", cwd=ex)
    fd = case("fd", mode="gn_hvp", files=m, born=_fd_born(plus))
    run("semsws", "--config", fd / "run.yaml", cwd=fd)
    a = _traces(next((ex / "k").glob("born_solid*.h5")))
    b = _traces(next((fd / "k").glob("born_solid*.h5")))
    rel = np.linalg.norm(b - a) / np.linalg.norm(a)
    print(f"\n|Jv_fd - Jv_exact| / |Jv_exact| = {rel:.2e}")
    # 5e-3 was set in double. In single the difference of the two forward
    # runs carries their rounding too: 5.4e-3 on the hosted CPU runner.
    assert rel < (1e-2 if solver_precision == "single" else 5e-3), rel


@pytest.fixture(scope="module")
def visco(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    work = tmp_path_factory.mktemp("gn_hvp_2d_fd_visco")
    run = _Runner(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")),
                  work)
    mesh = fluid_over_solid(build_dir, work, "fdq", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)
    case, base, m, scaled, data, params = _setup(work, run, mesh, True)
    fields = {"v": scaled("v", PERT), "v1": scaled("v1", PERT, MODULI),
              "v2": scaled("v2", PERT, QS)}
    plus = {k: scaled(f"plus_{k}", 1.0 + ETA * PERT,
                      {"v": params, "v1": MODULI, "v2": QS}[k]) for k in fields}
    out = {"run": run, "base": base, "params": params, "fields": fields, "dirs": {}}
    for h in (0.0, 0.5, 0.25):
        files = m if h == 0.0 else scaled(f"h{h}", 1.0 + h * PERT)
        d = case(f"syn_h{h}", mode="misfit_only", files=files)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][h] = d
    data["x"] = _traces(next((out["dirs"][0.0] / "k").glob("synthetic_solid*.h5")))
    for k in fields:
        d = case(f"hvp_{k}", mode="gn_hvp", files=m, born=_fd_born(plus[k]))
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][k] = d
    for e in (0.5, 0.25):
        for sign in (+1, -1):
            d = case(f"grad_{sign:+d}{e}", mode="inversion",
                     files=scaled(f"g{sign:+d}{e}", 1.0 + sign * e * PERT))
            run("semsws", "--config", d / "run.yaml", cwd=d)
            out["dirs"][("grad", sign, e)] = d
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _vHv(c, kdir: Path, field: dict) -> float:
    base = c["base"]
    total = 0.0
    for p in c["params"]:
        o = c["run"]("field_dot", "--config", base / "run.yaml",
                      "--a", kdir / f"kernel_{p}_src000.bp", "--b", field[p],
                      "--output", base / "dot.txt", cwd=base)
        total += float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))
    return total


def test_visco_jv_is_the_derivative_of_the_synthetics(visco) -> None:
    d = visco["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born_solid*.h5")))
    s0 = _traces(next((d[0.0] / "k").glob("synthetic_solid*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "k").glob("synthetic_solid*.h5")))
                           - s0 - h * jv) for h in (0.5, 0.25)}
    print(f"\nJv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, ratio {e[0.5] / e[0.25]:.2f}")
    assert e[0.5] / e[0.25] > 3.3, e


def test_visco_vHv_is_twice_the_misfit(visco) -> None:
    kdir = visco["dirs"]["v"] / "k"
    vhv = _vHv(visco, kdir, visco["fields"]["v"])
    two_j = 2.0 * float((kdir / "misfit_shot0000.txt").read_text().split()[0])
    print(f"\n<v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert vhv == pytest.approx(two_j, rel=5e-3)


def test_visco_hessian_is_symmetric(visco, solver_precision) -> None:
    """<H v1, v2> against <v1, H v2>, relative to sqrt(<v1,Hv1><v2,Hv2>).

    The cross term is 1/200 of <v1, H v1>, so what it carries of H v1's own
    error is magnified: 8.8e-4 in double; in single, on Miyabi-C, 1.9e-2 at
    four ranks and 2.1e-2 at eight, and no wider epsilon helps because the
    error is the float states' and not the difference's. (While the stress
    read the previous step's memory it was 3.0e-3 and 1.4e-2: the rounding
    lands differently, the transpose is exact either way.) 5e-2 in single
    clears that; an asymmetric 1/Q part is a change of order one.
    """
    f, d = visco["fields"], visco["dirs"]
    a = _vHv(visco, d["v1"] / "k", f["v2"])
    b = _vHv(visco, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(visco, d["v1"] / "k", f["v1"]) * _vHv(visco, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n<Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < (5e-3 if solver_precision == "double" else 5e-2)


def test_visco_hv_is_the_derivative_of_the_gradient(visco) -> None:
    f, d = visco["fields"], visco["dirs"]
    hv = {k: _vHv(visco, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    scale = np.sqrt(_vHv(visco, d["v1"] / "k", f["v1"]) * _vHv(visco, d["v2"] / "k", f["v2"]))
    for k in ("v1", "v2"):
        err = {}
        for e in (0.5, 0.25):
            fd = (_vHv(visco, d[("grad", +1, e)] / "k", f[k])
                  - _vHv(visco, d[("grad", -1, e)] / "k", f[k])) / (2.0 * e)
            err[e] = abs(fd - hv[k]) / max(abs(hv[k]), scale)
            print(f"\n{k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  rel {err[e]:.2e}")
        assert err[0.25] < 1e-2, err
