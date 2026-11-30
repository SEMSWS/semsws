# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: gn_hvp` in every medium AdjointSimulation linearises.

BornSource turns a perturbation in (vp, vs, rho) into dK and dM for an
isotropic elastic or acoustic medium, in 2D and in 3D, without attenuation
and with it (at fixed Q). For each, with the
l2_waveform misfit and the observed data the synthetics of m itself (zero
residual, where the Gauss-Newton Hessian is the whole Hessian):

1. J v is the derivative of the synthetics: ||s(m + h v) - s(m) - h J v||
   falls as h^2.
2. <v, H v> = 2 * the run's misfit, 1/2 (Jv)^T W (Jv).
3. <H v1, v2> = <v1, H v2>, v1 the vp part of v and v2 the rest (vs and rho,
   or rho alone), against the diagonal scale sqrt(<v1,Hv1><v2,Hv2>).
4. <v_k, (g(m + e v) - g(m - e v)) / 2e> -> <v_k, H v>, g the inversion's
   own gradient: the product is the derivative of the gradient.

v perturbs every parameter by the same fraction. In an elastic medium m + h v
is the constant medium with each parameter scaled by 1 + h PERT. An acoustic
point source is injected scaled by kappa where it sits (SourceFactory), so a
perturbation there moves the source as well as the medium; the Born run
carries that through dM (a - M^-1 F), as the gradient does. There the
perturbation is a bump on a grid model, zero around the source (as in
test_acoustic_kernel_fd) or, in `acoustic_2d_at_source`, through it, and v
is taken from the exported models by field_raw. The misfit's data terms have their own tests
(test_gn_hvp_elastic_2d, gn_linearized_residual_test); this one is about the
media.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from conftest import write_observation, sim_timeout  # noqa: E402

PERT = 0.02
# In single the traces carry rounding the second-order Taylor residual has to
# clear; at 0.02 the acoustic 2D case's residual reaches that floor. Five
# times the step lifts the
# residual 25-fold over the same floor and is still a few per cent of the
# model.
PERT_SINGLE = 0.1
# The gradient differences (test_hv_is_the_derivative_of_the_gradient) step a
# fraction of that in single: at the full step elastic 3D's difference keeps
# a 3% higher-order term even after Richardson extrapolation.
GRAD_FRACTION = 1.0
FREQ, DELAY = 10.0, 0.1


@dataclass(frozen=True)
class Case:
    name: str
    dim: int
    elastic: bool
    size: tuple
    elements: tuple
    nt: int
    dt: float
    source: tuple
    stations: tuple
    #: (Qkappa, Qmu) of an attenuating medium, held fixed: the product is
    #: the derivative at fixed Q. None: no attenuation.
    q: tuple | None = None
    #: acoustic: the bump smoothly zero around the source. False takes it
    #: through the source, where the source moves with kappa too.
    clear_source: bool = True

    @property
    def params(self) -> tuple:
        return self.moduli + self.qinv

    @property
    def moduli(self) -> tuple:
        return ("vp", "vs", "rho") if self.elastic else ("vp", "rho")

    @property
    def qinv(self) -> tuple:
        """The 1/Q targets an attenuating medium perturbs as well."""
        if self.q is None:
            return ()
        return ("qinv_kappa", "qinv_mu") if self.elastic else ("qinv_kappa",)


CASES = [
    Case("elastic_2d", 2, True, (1600.0, 1000.0), (24, 15), 4000, 2.0e-4,
         (800.0, 650.0), ((300.0, 850.0), (1300.0, 800.0), (400.0, 450.0))),
    Case("acoustic_2d", 2, False, (1600.0, 1000.0), (24, 15), 4000, 2.0e-4,
         (800.0, 650.0), ((300.0, 850.0), (1300.0, 800.0), (400.0, 450.0))),
    Case("elastic_3d", 3, True, (1200.0, 1200.0, 900.0), (12, 12, 9), 2000, 5.0e-4,
         (600.0, 600.0, 500.0), ((250.0, 300.0, 750.0), (950.0, 850.0, 700.0))),
    Case("acoustic_3d", 3, False, (1200.0, 1200.0, 900.0), (12, 12, 9), 2000, 5.0e-4,
         (600.0, 600.0, 500.0), ((250.0, 300.0, 750.0), (950.0, 850.0, 700.0))),
]
# The same media attenuating, at a Q low enough that the memory variables
# carry a good part of the stress.
CASES += [Case(c.name + "_q", c.dim, c.elastic, c.size, c.elements, c.nt, c.dt,
               c.source, c.stations, q=(30.0, 20.0)) for c in CASES]
# The acoustic bump through the source: F = N s / kappa moves with the
# model, and the Born run carries that through dM (a - M^-1 F), as the
# gradient does.
CASES += [Case(c.name + "_at_source", c.dim, c.elastic, c.size, c.elements, c.nt,
               c.dt, c.source, c.stations, clear_source=False)
          for c in CASES if c.name == "acoustic_2d"]
VP, VS, RHO = 3000.0, 1732.0, 2500.0


def _channel(case: Case) -> str:
    return "VEL" if case.elastic else "PS"


def _ricker(case: Case) -> np.ndarray:
    t = np.arange(case.nt) * case.dt - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, case: Case, data: np.ndarray | None) -> None:
    names = [f"R{i + 1:04d}" for i in range(len(case.stations))]
    if case.elastic:
        direction = (0.0, -1.0) if case.dim == 2 else (0.0, 0.0, -1.0)
        src = {"type": "force", "position": case.source, "f": direction,
               "stf": 1.0e9 * _ricker(case)}
    else:
        src = {"type": "pressure", "position": case.source, "stf": 1.0e9 * _ricker(case)}
    ch = _channel(case)
    shape = (case.dim, case.nt) if case.elastic else (case.nt,)
    write_observation(path, dt=case.dt, nt=case.nt, dim=case.dim, sources=[src],
                      stations=dict(zip(names, case.stations)),
                      data={n: {ch: np.zeros(shape) if data is None
                                else np.asarray(data[i], dtype=np.float64)}
                            for i, n in enumerate(names)})


def _bump(case: Case, pts: np.ndarray) -> np.ndarray:
    """A Gaussian between the source and the stations, smoothly zero within
    300 m of the source (a wider one through it when not `clear_source`)."""
    centre = np.array([0.5 * (case.source[d] + np.mean([s[d] for s in case.stations]))
                       for d in range(case.dim)])
    if not case.clear_source:
        # wide enough to reach the source at a tenth of its peak or more
        return np.exp(-np.sum((pts - centre) ** 2, axis=1) / (2.0 * 400.0 ** 2))
    b = np.exp(-np.sum((pts - centre) ** 2, axis=1) / (2.0 * 250.0 ** 2))
    r = np.sqrt(np.sum((pts - np.array(case.source)) ** 2, axis=1))
    t = np.clip((r - 150.0) / 150.0, 0.0, 1.0)
    return b * t * t * (3.0 - 2.0 * t)


def _grid_model(path: Path, case: Case, h: float) -> Path:
    """`columns x y [z] vp rho [qkappa]`: the acoustic medium m + h v on a 50 m
    lattice."""
    axes = [np.arange(0.0, case.size[d] + 1e-9, 50.0) for d in range(case.dim)]
    mesh = np.meshgrid(*axes, indexing="ij")
    pts = np.column_stack([m.ravel(order="F") for m in mesh])
    f = 1.0 + h * PERT * _bump(case, pts)
    names = "x y" if case.dim == 2 else "x y z"
    # An attenuating grid model carries its Q as a column.
    qcol = " qkappa" if case.q else ""
    rows = [f"columns {names} vp rho{qcol}"]
    for q, k in zip(pts, f):
        # 1/Q carries the bump too: Q / (1 + h PERT bump).
        qval = f" {case.q[0] / k:.12g}" if case.q else ""
        rows.append(" ".join(f"{c:.12g}" for c in q) + f" {VP * k:.12g} {RHO * k:.12g}"
                    + qval)
    path.write_text("\n".join(rows) + "\n")
    return path


def _yaml(path: Path, case: Case, *, mode: str, scale: float, born=None,
          kernel_dir=None) -> None:
    extra = ""
    if born:
        extra += "born:\n" + "".join(f"  d{p}: {f}\n" for p, f in born.items())
    if mode in ("gn_hvp", "inversion", "misfit_only"):
        extra += (f"inversion:\n  misfit_type: l2_waveform\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n")
    if mode == "forward":
        extra += (f"receivers:\n  type: [{_channel(case)}]\n  output:\n"
                  "    formats: [hdf5]\n    filename: seismograms\n")
    sides = "[left, right, bottom]" if case.dim == 2 else "[left, right, front, back, bottom]"
    if case.elastic:
        mat = (f"  type: isotropic_elastic\n  format: constant\n  vp: {VP * scale}\n"
               f"  vs: {VS * scale}\n  rho: {RHO * scale}\n")
    else:
        # `scale` is 1 + h PERT; the bump carries it.
        model = _grid_model(path.parent / "model.txt", case, (scale - 1.0) / PERT)
        mat = f"  type: isotropic_acoustic\n  format: grid\n  file: {model}\n"
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp {case.name}"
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
          origin: {[0.0] * case.dim}
          size: {list(case.size)}
          elements: {list(case.elements)}
          max_freq: {FREQ * 2.0}
          ppw: 4.0
        material:
        """) + textwrap.indent(mat, "") + _attenuation(case, scale) + textwrap.dedent(f"""\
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
          type: cpu
        """) + extra)


def _attenuation(case: Case, scale: float) -> str:
    """m + h v scales 1/Q with the moduli: Q / scale."""
    if case.q is None:
        return "  attenuation:\n    enabled: false\n"
    return ("  attenuation:\n    enabled: true\n    f0: " + str(FREQ) + "\n"
            "    n_units: 3\n"
            # The acoustic model is a grid, which carries its own Q.
            + (f"    qkappa: {case.q[0] / scale}\n    qmu: {case.q[1] / scale}\n"
               if case.elastic else ""))


def _traces(path: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(path)
    return np.stack([np.asarray(v, dtype=np.float64)
                     for (n, c, k), v in sorted(rec.data.items()) if k in ("VEL", "PS")])


@pytest.fixture(scope="module", params=CASES, ids=[c.name for c in CASES])
def hvp(tmp_path_factory, build_dir, find_binary, mpi_cmd, request, solver_precision):
    global PERT, GRAD_FRACTION
    PERT = PERT_SINGLE if solver_precision == "single" else 0.02
    GRAD_FRACTION = 0.5 if solver_precision == "single" else 1.0
    case: Case = request.param
    np_procs = int(request.config.getoption("--np"))
    # The at-source cases on two ranks at least: there the source sits on the
    # partition seam, where the source term taken out of a0 (a - M^-1 F)
    # reached only the owning rank's copy of the seam DOFs, and Jv fell to
    # first order (2.46) while one and four ranks read 3.97.
    if case.name.endswith("_at_source"):
        np_procs = max(np_procs, 2)
    work = tmp_path_factory.mktemp(f"gn_hvp_{case.name}")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(900), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout

    data = {"x": None}

    def case_dir(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", case, data["x"])
        _yaml(d / "run.yaml", case, kernel_dir=d / "k", **kw)
        return d

    if case.elastic:
        pert = case_dir("pert", mode="forward", scale=PERT)
        run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp",
            cwd=pert)
        # v of a 1/Q target: PERT times the medium's 1/Q, on the same points.
        hdr, vals = _raw_dump(run, pert, pert / "bp" / "vp.bp")
        for f, qv in zip(case.qinv, case.q or ()):
            (pert / f"{f}.raw").write_bytes(
                hdr + np.full_like(vals, PERT / qv).astype("<f8").tobytes())
            run("field_raw", "--config", pert / "run.yaml", "--load", pert / f"{f}.raw",
                "--like", pert / "bp" / "vp.bp", "--out", pert / "bp" / f"{f}.bp",
                cwd=pert)
    else:
        # v = (m + v) - m, exported and differenced at every GLL point.
        pert = case_dir("pert", mode="forward", scale=1.0 + PERT)
        base = case_dir("base", mode="forward", scale=1.0)
        for d in (pert, base):
            run("semsws_export_model", "-config", d / "run.yaml", "-out", d / "m",
                cwd=d)
        (pert / "bp").mkdir()
        diffs = {}
        for f in case.moduli:
            a, b = (_raw_dump(run, pert, d / "m" / f"{f}.bp") for d in (pert, base))
            diffs[f] = (a[0], a[1] - b[1])
        # 1/Q follows the bump: (vp difference / VP) times the medium's 1/Q.
        for f, qv in zip(case.qinv, case.q or ()):
            diffs[f] = (diffs["vp"][0], diffs["vp"][1] / VP / qv)
        for f, (hdr, vals) in diffs.items():
            (pert / f"{f}.raw").write_bytes(hdr + vals.astype("<f8").tobytes())
            run("field_raw", "--config", pert / "run.yaml", "--load", pert / f"{f}.raw",
                "--like", pert / "m" / "vp.bp", "--out", pert / "bp" / f"{f}.bp",
                cwd=pert)
    for f in case.params:
        run("scale_field", "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"zero_{f}.bp", "--scale", "0", cwd=pert)
    full = {p: pert / "bp" / f"{p}.bp" for p in case.params}
    v1 = {p: (full[p] if p == "vp" else pert / f"zero_{p}.bp") for p in case.params}
    v2 = {p: (pert / "zero_vp.bp" if p == "vp" else full[p]) for p in case.params}
    fields = {"v": full, "v1": v1, "v2": v2}
    out = {"case": case, "run": run, "pert": pert, "fields": fields, "dirs": {}}
    # The synthetics of m, m + h v: misfit_only runs, whose forward problem is
    # the inversion's -- an acoustic one injects the STF integrated twice
    # (the phi source), which a `forward` run does not.
    for h in (0.0, 0.5, 0.25):
        d = case_dir(f"fwd_h{h}", mode="misfit_only", scale=1.0 + h * PERT)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][h] = d
    data["x"] = _traces(next((out["dirs"][0.0] / "k").glob("synthetic*.h5")))
    for name, born in fields.items():
        d = case_dir(f"hvp_{name}", mode="gn_hvp", scale=1.0, born=born)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][name] = d
    for e in (0.5, 0.25):
        for sign in (+1, -1):
            d = case_dir(f"grad_{sign:+d}{e}", mode="inversion",
                         scale=1.0 + sign * e * GRAD_FRACTION * PERT)
            run("semsws", "--config", d / "run.yaml", cwd=d)
            out["dirs"][("grad", sign, e)] = d
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _raw_dump(run, d: Path, bp: Path):
    """(header, values) of field_raw --dump: the header is handed back to
    --load as it came."""
    out = d / (bp.parent.name + "_" + bp.stem + ".raw")
    run("field_raw", "--config", d / "run.yaml", "--dump", bp, "--out", out, cwd=d)
    blob = out.read_bytes()
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", blob[8:40])
    hdr = 40 + 8 * nprocs
    return blob[:hdr], np.frombuffer(blob[hdr:], "<f8").copy()


def _dot(hvp, a: Path, b: Path) -> float:
    pert = hvp["pert"]
    o = hvp["run"]("field_dot", "--config", pert / "run.yaml", "--a", a, "--b", b,
                   "--output", pert / "dot.txt", cwd=pert)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(hvp, kdir: Path, field: dict) -> float:
    return sum(_dot(hvp, kdir / f"kernel_{p}_src000.bp", field[p])
               for p in hvp["case"].params)


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


def test_jv_is_the_derivative_of_the_synthetics(hvp) -> None:
    d = hvp["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born*.h5")))
    s0 = _traces(next((d[0.0] / "k").glob("synthetic*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "k").glob("synthetic*.h5"))) - s0 - h * jv)
         for h in (0.5, 0.25)}
    print(f"\n{hvp['case'].name} Jv: h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, "
          f"ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    # Second order reads 4 and a wrong Jv 2. At the single-precision step
    # (PERT_SINGLE) elastic 3D's third-order term pulls 4 down to 3.30 -- in
    # double too at that step, against 3.92 at PERT 0.02 -- so the bar there
    # is set at 3.0, still clear of 2.
    assert e[0.5] / e[0.25] > (3.0 if PERT == PERT_SINGLE else 3.3), e


def test_vHv_is_twice_the_misfit(hvp) -> None:
    kdir = hvp["dirs"]["v"] / "k"
    vhv = _vHv(hvp, kdir, hvp["fields"]["v"])
    two_j = 2.0 * _misfit(kdir)
    print(f"\n{hvp['case'].name}: <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0 and vhv >= 0.0
    assert vhv == pytest.approx(two_j, rel=5e-3), (vhv, two_j)


def test_hessian_is_symmetric(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    a = _vHv(hvp, d["v1"] / "k", f["v2"])
    b = _vHv(hvp, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n{hvp['case'].name}: <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < 5e-3, (a, b, scale)


def test_hv_is_the_derivative_of_the_gradient(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    hv = {k: _vHv(hvp, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    err, fds = {}, {}
    for e in (0.5, 0.25):
        for k in ("v1", "v2"):
            fd = (_vHv(hvp, d[("grad", +1, e)] / "k", f[k])
                  - _vHv(hvp, d[("grad", -1, e)] / "k", f[k])) / (2.0 * e * GRAD_FRACTION)
            fds[(k, e)] = fd
            err[(k, e)] = abs(fd - hv[k]) / max(abs(hv[k]), scale)
            print(f"\n{hvp['case'].name} {k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  "
                  f"rel {err[(k, e)]:.2e}")
    for k in ("v1", "v2"):
        assert err[(k, 0.25)] < 0.5 * err[(k, 0.5)] or err[(k, 0.25)] < 1e-3, err
        if PERT == PERT_SINGLE:
            # The single step is five times as wide, so the central difference
            # is still truncation-bound at e = 0.25 (3.0e-2 and 8.0e-2 in
            # elastic 2D, falling 3.7x per halving: clean second order). Its
            # Richardson extrapolation removes that term: 0.9% from H v.
            rich = (4.0 * fds[(k, 0.25)] - fds[(k, 0.5)]) / 3.0
            rel = abs(rich - hv[k]) / max(abs(hv[k]), scale)
            print(f"{hvp['case'].name} {k} Richardson {rich:+.6e} rel {rel:.2e}")
            assert rel < 2e-2, (k, rich, hv[k])
        else:
            assert err[(k, 0.25)] < 1e-2, err
