# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: gn_hvp` applies the Gauss-Newton Hessian H = J^T H_d J.

The run records J v at the stations of the observed bundle (the born state)
and back-propagates it as the residual, so its kernel is H v. Three checks,
on the 2D smoke geometry (solid over fluid, a force in the solid):

1. J v is the derivative of the synthetics: ||s(m + h v) - s(m) - h J v||
   falls as h^2.
2. <v, H v> = (J v)^T W (J v) = 2 * the run's misfit, and is non-negative.
   The left side is the kernel contracted with v under the quadrature
   measure (field_dot's DOT_WEIGHTED); the right side is the stations'
   sum. They are computed by different code, so agreement is a check of the
   kernel's scale, sign and of the adjoint being the transpose.
3. H is symmetric: <H v1, v2> = <v1, H v2> for a vp-only v1 and a vs-only v2,
   which exercises the cross terms.
4. H v is the derivative of the gradient along v: the observed data are the
   synthetics of m itself, where the residual is zero and the Gauss-Newton
   Hessian is the whole Hessian, and <v_k, (g(m + e v) - g(m - e v)) / 2e>
   approaches <v_k, H v> as e^2.

Checks 2-4 run for l2_waveform (H_d = W), normalized_correlation and
vanrossum (H_d their Gauss-Newton terms,
AdjointSource::ComputeLinearizedResidual), and all four for l2_waveform with
the solid attenuating (`l2_waveform_q`, Q fixed).

v is zero in the fluid (the mask's job in an inversion; gn_hvp perturbs the
solid only, and so may only be contracted against the solid).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from conftest import write_observation, sim_timeout  # noqa: E402

LX, LZ = 1200.0, 800.0
VP_FLUID, RHO_FLUID = 1500.0, 1000.0
VP_SOLID, VS_SOLID, RHO_SOLID = 3000.0, 1732.0, 2500.0
PERT = 0.02
FREQ, DELAY = 10.0, 0.1
DT, NT = 2.0e-4, 1200
SOURCE_XY = (600.0, 600.0)
STATIONS = [(300.0, 700.0), (600.0, 500.0), (900.0, 650.0), (450.0, 420.0)]


def _ricker(n: int) -> np.ndarray:
    t = np.arange(n) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, data: np.ndarray | None = None) -> None:
    """One shot (a force pointing at the interface), the four stations, VEL,
    weight 1. `data` [station, 2, NT], zeros when not given."""
    names = [f"R{i + 1:04d}" for i in range(len(STATIONS))]
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "force", "position": SOURCE_XY, "f": (0.0, -1.0),
                                "stf": 1.0e9 * _ricker(NT)}],
                      stations=dict(zip(names, STATIONS)),
                      data={n: {"VEL": np.zeros((2, NT)) if data is None
                                else np.asarray(data[i], dtype=np.float64)}
                            for i, n in enumerate(names)})


def _yaml(path: Path, *, mode: str, scale: float, born=None, kernel_dir=None,
          misfit: str = "l2_waveform", q: bool = False) -> None:
    extra = ""
    if born:
        extra += f"born:\n  dvp: {born[0]}\n  dvs: {born[1]}\n"
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: {misfit}\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
        if misfit != "l2_waveform":
            # A 40% end taper. An energy-normalised forcing is the trace times
            # a smooth function of the whole trace, so it does not fall off
            # toward the end of this short, reverberant record (Dirichlet
            # walls), where the backward sweep cannot inject. Field records
            # span tens of periods.
            extra += "  adjoint_taper:\n    enabled: true\n    fraction: 0.4\n"
        if misfit == "vanrossum":
            # A kernel of a fifth of the 10 Hz period: the default 1 s is
            # four times this record, and smears every forcing onto its end.
            extra += "  vanrossum_tau: 0.02\n"
    text = textwrap.dedent(f"""\
        name: "gn_hvp 2D"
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
            vp: {VP_SOLID * scale}
            vs: {VS_SOLID * scale}
            rho: {RHO_SOLID}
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
        """)
    path.write_text((_attenuate(text) if q else text) + extra)


def _attenuate(text: str) -> str:
    """The solid attenuating, Q held fixed (the product is the derivative at
    fixed Q). The fluid stays lossless: the coupled inversion and its model
    export take attenuation in the solid only."""
    rho = f"    rho: {RHO_SOLID}\n"
    assert text.count(rho) == 1
    return text.replace(rho, rho + "    attenuation:\n      enabled: true\n"
                        f"      f0: {FREQ}\n      n_units: 3\n"
                        "      qkappa: 30.0\n      qmu: 20.0\n")


class _Runner:
    def __init__(self, build_dir, find_binary, mpi_cmd, np_procs, work):
        self.find = lambda n: find_binary(build_dir, n)
        self.launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
        self.np = np_procs
        self.work = work

    def __call__(self, tool: str, *args, cwd: Path) -> str:
        proc = subprocess.run([*self.launch, str(self.np), str(self.find(tool)), *map(str, args)],
                              capture_output=True, text=True, timeout=sim_timeout(300), cwd=cwd)
        assert proc.returncode == 0, f"{tool} failed:\n{proc.stdout}\n{proc.stderr}"
        return proc.stdout


def _traces(path: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(path)
    return np.stack([np.asarray(rec.record(n, "VEL"), dtype=np.float64)
                     for n in sorted(n for n, c in zip(rec.names, rec.channels) if not c)])


@pytest.fixture(scope="module", params=["l2_waveform", "normalized_correlation",
                                        "vanrossum", "l2_waveform_q"])
def hvp(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    # `_q`: the solid attenuating.
    misfit = request.param.removesuffix("_q")
    q = request.param.endswith("_q")
    np_procs = int(request.config.getoption("--np"))
    keep = bool(request.config.getoption("--keep-results"))
    work = tmp_path_factory.mktemp(f"gn_hvp_2d_{request.param}")
    run = _Runner(build_dir, find_binary, mpi_cmd, np_procs, work)
    mesh = fluid_over_solid(build_dir, work, "gn_hvp_2d", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)
    data = {"x": None}

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", data["x"])
        _yaml(d / "run.yaml", kernel_dir=d / "k", misfit=misfit, q=q, **kw)
        return d

    # Perturbation fields: the model at PERT times its values, fluid zeroed.
    pert = case("pert", mode="forward", scale=PERT)
    cfg = pert / "run.yaml"
    run("semsws_export_model", "-config", cfg, "-out", pert / "bp", cwd=pert)
    for f in ("vp", "vs"):
        run("mask", "--config", cfg, "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"d{f}.bp", "--no-sponge", "--freeze-attr", "1", cwd=pert)
        run("scale_field", "--input", pert / f"d{f}.bp", "--output", pert / f"zero_{f}.bp",
            "--scale", "0", cwd=pert)
    fields = {
        "v":  (pert / "dvp.bp", pert / "dvs.bp"),
        "v1": (pert / "dvp.bp", pert / "zero_vs.bp"),     # vp only
        "v2": (pert / "zero_vp.bp", pert / "dvs.bp"),     # vs only
    }
    out = {"run": run, "pert": pert, "fields": fields, "dirs": {}, "misfit": misfit}
    for h in (0.0, 0.5, 0.25):
        d = case(f"fwd_h{h}", mode="misfit_only", scale=1.0 + h * PERT)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][h] = d
    # From here on the observed data are the synthetics of m: zero residual.
    data["x"] = _traces(next((out["dirs"][0.0] / "k").glob("synthetic_solid*.h5")))
    for name, born in fields.items():
        d = case(f"hvp_{name}", mode="gn_hvp", scale=1.0, born=born)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][name] = d
    for e in (0.5, 0.25):
        for sign in (+1, -1):
            d = case(f"grad_{sign:+d}{e}", mode="inversion", scale=1.0 + sign * e * PERT)
            run("semsws", "--config", d / "run.yaml", cwd=d)
            out["dirs"][("grad", sign, e)] = d
    yield out
    if keep:
        print(f"\n[--keep-results] gn_hvp workspace retained: {work}")
    else:
        shutil.rmtree(work, ignore_errors=True)


def _dot(hvp, a: Path, b: Path) -> float:
    pert = hvp["pert"]
    o = hvp["run"]("field_dot", "--config", pert / "run.yaml", "--a", a, "--b", b,
                   "--output", pert / "dot.txt", cwd=pert)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(hvp, kdir: Path, field: tuple[Path, Path]) -> float:
    return (_dot(hvp, kdir / "kernel_vp_src000.bp", field[0])
            + _dot(hvp, kdir / "kernel_vs_src000.bp", field[1]))


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


def test_jv_is_the_derivative_of_the_synthetics(hvp) -> None:
    if hvp["misfit"] != "l2_waveform":
        pytest.skip("J v does not depend on the misfit; checked once")
    d = hvp["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born_solid*.h5")))
    s0 = _traces(next((d[0.0] / "k").glob("synthetic_solid*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "k").glob("synthetic_solid*.h5"))) - s0 - h * jv)
         for h in (0.5, 0.25)}
    assert np.linalg.norm(jv) > 0.0
    # one halving: second order gives 4, first order 2
    assert e[0.5] / e[0.25] > 3.3, e


def test_vHv_is_twice_the_misfit_and_non_negative(hvp) -> None:
    kdir = hvp["dirs"]["v"] / "k"
    vhv = _vHv(hvp, kdir, hvp["fields"]["v"])
    two_j = 2.0 * _misfit(kdir)
    assert two_j > 0.0 and vhv >= 0.0
    # measured 4e-4
    assert vhv == pytest.approx(two_j, rel=5e-3), (vhv, two_j)


def test_hessian_is_symmetric(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    a = _vHv(hvp, d["v1"] / "k", f["v2"])     # <H v1, v2>
    b = _vHv(hvp, d["v2"] / "k", f["v1"])     # <H v2, v1>
    # Against the diagonal, sqrt(<v1,Hv1><v2,Hv2>), as the elastic test
    # measures it: the cross term can be small beside the diagonal, and its
    # own relative error then says little.
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n{hvp['misfit']}: <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < 5e-3, (a, b, scale)


def test_hv_is_the_derivative_of_the_gradient(hvp) -> None:
    """At zero residual: <v_k, (g(m + e v) - g(m - e v)) / 2e> -> <v_k, H v>,
    the central difference's error falling as e^2 (by 4 per halving)."""
    f, d = hvp["fields"], hvp["dirs"]
    hv = {k: _vHv(hvp, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    err = {}
    for e in (0.5, 0.25):
        for k in ("v1", "v2"):
            gp = _vHv(hvp, d[("grad", +1, e)] / "k", f[k])
            gm = _vHv(hvp, d[("grad", -1, e)] / "k", f[k])
            fd = (gp - gm) / (2.0 * e)
            err[(k, e)] = abs(fd - hv[k]) / abs(hv[k])
            print(f"{hvp['misfit']} {k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  "
                  f"rel {err[(k, e)]:.2e}")
    for k in ("v1", "v2"):
        assert err[(k, 0.25)] < 2e-2, err
        assert err[(k, 0.25)] < 0.5 * err[(k, 0.5)] or err[(k, 0.25)] < 1e-3, err
