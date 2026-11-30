# SPDX-License-Identifier: GPL-3.0-or-later
"""`born.method: finite_difference`: a Gauss-Newton product for any parameter.

The exact Born run (BornSource) linearises vp, vs and rho. Everything else a
material reads -- 1/Q above all -- is linearised by differencing instead: the
gn_hvp run steps m + eta v beside m, with its own material, operator and
integrator, and takes J v = (u(m + eta v) - u(m)) / eta at the stations. The
rest of the product (the misfit's data term, the adjoint, the kernels) is the
gn_hvp run's as for the exact Born.

Two media, l2_waveform, observed data the synthetics of m (zero residual):

* elastic, no attenuation, vp vs rho: J v agrees with the exact Born's to
  O(eta), so the two paths are one product;
* visco-elastic, vp vs rho qinv_kappa qinv_mu: J v is the derivative of the
  synthetics (Taylor, h^2), <v, H v> = 2 J, H is symmetric between the
  moduli and the 1/Q parts of v, and H v is the derivative of the gradient,
  1/Q kernels included.

m + h v is the constant medium with every parameter scaled by 1 + h PERT,
written as .bp files (format: adios2, which is what an FWI run reads and what
the finite-difference path swaps its perturbed fields into).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conftest import write_observation, sim_timeout  # noqa: E402

LX, LZ = 1600.0, 1000.0
VP, VS, RHO, QK, QM = 3000.0, 1732.0, 2500.0, 40.0, 25.0
PERT = 0.02
ETA = 0.01                       # m + ETA v: a relative step of 2e-4
FREQ, DELAY = 10.0, 0.1
DT, NT = 2.0e-4, 4000
SOURCE_XY = (800.0, 650.0)
STATIONS = [(300.0, 850.0), (1300.0, 800.0), (400.0, 450.0)]


def _ricker() -> np.ndarray:
    t = np.arange(NT) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, data: np.ndarray | None) -> None:
    names = [f"R{i + 1:04d}" for i in range(len(STATIONS))]
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "force", "position": SOURCE_XY, "f": (0.0, -1.0),
                                "stf": 1.0e9 * _ricker()}],
                      stations=dict(zip(names, STATIONS)),
                      data={n: {"VEL": np.zeros((2, NT)) if data is None
                                else np.asarray(data[i], dtype=np.float64)}
                            for i, n in enumerate(names)})


def _material(visco: bool, files: dict | None) -> str:
    att = (f"  attenuation:\n    enabled: true\n    f0: {FREQ}\n    n_units: 3\n"
           if visco else "  attenuation:\n    enabled: false\n")
    if files is None:            # the constant medium, for the export
        q = f"    qkappa: {QK}\n    qmu: {QM}\n" if visco else ""
        return (f"  type: isotropic_elastic\n  format: constant\n  vp: {VP}\n"
                f"  vs: {VS}\n  rho: {RHO}\n" + att + q)
    # The moduli by key; 1/Q under attenuation.files, as an FWI run writes it.
    moduli = {k: v for k, v in files.items() if not k.startswith("qinv_")}
    q = {k: v for k, v in files.items() if k.startswith("qinv_")}
    out = ("  type: isotropic_elastic\n  format: adios2\n"
           + "".join(f"  {k}_file: {v}\n" for k, v in moduli.items()) + att)
    if q:
        out += "    files:\n" + "".join(f"      {k}: {v}\n" for k, v in q.items())
    return out


def _yaml(path: Path, *, mode: str, visco: bool, files: dict | None,
          born: str = "", kernel_dir=None) -> None:
    extra = born
    if mode in ("gn_hvp", "inversion", "misfit_only"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp finite difference"
        simulation:
          dimension: 2
          order: 4
          dt: {DT}
          cfl_factor: 0.3
          directory: "./out"
          log_interval: 100000
          mode: {mode}
        mesh:
          type: internal
          origin: [0.0, 0.0]
          size: [{LX}, {LZ}]
          elements: [24, 15]
          max_freq: {FREQ * 2.0}
          ppw: 5.0
        material:
        """) + _material(visco, files) + textwrap.dedent("""\
        boundary:
          absorbing:
            sides: [left, right, bottom]
            thickness: 250.0
            alpha: 9
          dirichlet: []
        sources:
          file: bundle.h5
          shot_id: 0
        device:
          type: cpu
        """) + extra)


def _traces(path: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(path)
    return np.stack([np.asarray(rec.record(n, "VEL"), dtype=np.float64)
                     for n in sorted(n for n, c in zip(rec.names, rec.channels) if not c)])


def _setup(work: Path, run, visco: bool, params: tuple):
    data = {"x": None}

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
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
            run("scale_field", "--input", m[p], "--output", f,
                "--scale", f"{factor if p in which else (0.0 if factor < 0.5 else 1.0)}",
                cwd=base)
            out[p] = f
        return out

    return case, base, m, scaled, data


def _run_factory(build_dir, find_binary, mpi_cmd, np_procs):
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(900), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout
    return run


def _fd_born(model: dict) -> str:
    return ("born:\n  method: finite_difference\n"
            f"  epsilon: {ETA}\n  model:\n"
            + "".join(f"    {p}: {f}\n" for p, f in model.items()))


def _exact_born(v: dict) -> str:
    return "born:\n" + "".join(f"  d{p}: {f}\n" for p, f in v.items())


def test_finite_difference_jv_is_the_exact_born_jv(tmp_path, build_dir, find_binary,
                                                    mpi_cmd, request):
    """Elastic vp, vs, rho: the two Born paths give one J v, to O(eta)."""
    np_procs = int(request.config.getoption("--np"))
    run = _run_factory(build_dir, find_binary, mpi_cmd, np_procs)
    params = ("vp", "vs", "rho")
    case, base, m, scaled, data = _setup(tmp_path, run, False, params)
    v = scaled("v", PERT)
    plus = scaled("plus", 1.0 + ETA * PERT)
    d0 = case("syn", mode="misfit_only", files=m)
    run("semsws", "--config", d0 / "run.yaml", cwd=d0)
    data["x"] = _traces(next((d0 / "k").glob("synthetic*.h5")))
    ex = case("exact", mode="gn_hvp", files=m, born=_exact_born(v))
    run("semsws", "--config", ex / "run.yaml", cwd=ex)
    fd = case("fd", mode="gn_hvp", files=m, born=_fd_born(plus))
    run("semsws", "--config", fd / "run.yaml", cwd=fd)
    a = _traces(next((ex / "k").glob("born*.h5")))
    b = _traces(next((fd / "k").glob("born*.h5")))
    rel = np.linalg.norm(b - a) / np.linalg.norm(a)
    print(f"\n|Jv_fd - Jv_exact| / |Jv_exact| = {rel:.2e}  (eta PERT = {ETA * PERT:.0e})")
    assert rel < 5e-3


@pytest.fixture(scope="module")
def visco(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    np_procs = int(request.config.getoption("--np"))
    run = _run_factory(build_dir, find_binary, mpi_cmd, np_procs)
    work = tmp_path_factory.mktemp("gn_hvp_fd_visco")
    params = ("vp", "vs", "rho", "qinv_kappa", "qinv_mu")
    case, base, m, scaled, data = _setup(work, run, True, params)
    moduli, q = ("vp", "vs", "rho"), ("qinv_kappa", "qinv_mu")
    fields = {"v": scaled("v", PERT), "v1": scaled("v1", PERT, moduli),
              "v2": scaled("v2", PERT, q)}
    plus = {k: scaled(f"plus_{k}", 1.0 + ETA * PERT,
                      {"v": params, "v1": moduli, "v2": q}[k]) for k in fields}
    out = {"run": run, "base": base, "params": params, "fields": fields, "dirs": {}}
    for h in (0.0, 0.5, 0.25):
        files = m if h == 0.0 else scaled(f"h{h}", 1.0 + h * PERT)
        d = case(f"syn_h{h}", mode="misfit_only", files=files)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][h] = d
    data["x"] = _traces(next((out["dirs"][0.0] / "k").glob("synthetic*.h5")))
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


def _dot(c, a: Path, b: Path) -> float:
    base = c["base"]
    o = c["run"]("field_dot", "--config", base / "run.yaml", "--a", a, "--b", b,
                  "--output", base / "dot.txt", cwd=base)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(c, kdir: Path, field: dict) -> float:
    return sum(_dot(c, kdir / f"kernel_{p}_src000.bp", field[p]) for p in c["params"])


def test_visco_jv_is_the_derivative_of_the_synthetics(visco) -> None:
    d = visco["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born*.h5")))
    s0 = _traces(next((d[0.0] / "k").glob("synthetic*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "k").glob("synthetic*.h5"))) - s0 - h * jv)
         for h in (0.5, 0.25)}
    print(f"\nvisco Jv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, ratio {e[0.5] / e[0.25]:.2f}")
    # O(eta) in J v puts a first-order floor under the h^2 fall; ETA is
    # small enough that it is not reached at these h.
    assert e[0.5] / e[0.25] > 3.3, e


def test_visco_vHv_is_twice_the_misfit(visco) -> None:
    kdir = visco["dirs"]["v"] / "k"
    vhv = _vHv(visco, kdir, visco["fields"]["v"])
    two_j = 2.0 * float((kdir / "misfit_shot0000.txt").read_text().split()[0])
    print(f"\nvisco: <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert vhv == pytest.approx(two_j, rel=5e-3)


def test_visco_hessian_is_symmetric(visco) -> None:
    f, d = visco["fields"], visco["dirs"]
    a = _vHv(visco, d["v1"] / "k", f["v2"])
    b = _vHv(visco, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(visco, d["v1"] / "k", f["v1"]) * _vHv(visco, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\nvisco: <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < 5e-3


def test_visco_hv_is_the_derivative_of_the_gradient(visco) -> None:
    f, d = visco["fields"], visco["dirs"]
    hv = {k: _vHv(visco, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    scale = np.sqrt(_vHv(visco, d["v1"] / "k", f["v1"]) * _vHv(visco, d["v2"] / "k", f["v2"]))
    err = {}
    for e in (0.5, 0.25):
        for k in ("v1", "v2"):
            fd = (_vHv(visco, d[("grad", +1, e)] / "k", f[k])
                  - _vHv(visco, d[("grad", -1, e)] / "k", f[k])) / (2.0 * e)
            err[(k, e)] = abs(fd - hv[k]) / max(abs(hv[k]), scale)
            print(f"\nvisco {k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  rel {err[(k, e)]:.2e}")
    for k in ("v1", "v2"):
        assert err[(k, 0.25)] < 1e-2, err
