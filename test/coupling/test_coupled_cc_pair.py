# SPDX-License-Identifier: GPL-3.0-or-later
"""cc_pair in a coupled run, with pairs across the fluid-solid interface.

Each side records its own endpoints -- PS in the water, VEL in the rock --
and a pair whose two stations sit on different sides takes its partner trace
from the other side's receivers, point to point from the rank that owns it
(ReceiverArray::ExchangeTraces). Three cases, run on four ranks so that pairs
also straddle ranks: rock-rock, water-water, and water-rock both ways round.

1. Observed correlations computed here from the synthetics of m make J vanish:
   the lag axis, the sign of a recorded pressure and which trace is A are the
   same on both sides of the interface.
2. Against zero observed correlations, the kernel is the derivative of J along
   a relative change of the rock's vp and vs (central difference).
3. gn_hvp: <v, H v> = 2 J, and H is symmetric between vp and vs.

With `inversion.cc_pair_normalize`, against the correlations of another
model's synthetics: the kernel is the derivative of J, <v, H v> = 2 J, and J
does not change when the observed correlations or the source are scaled.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from mesher_probe import fluid_over_solid
from test_gn_hvp_2d import (DT, PERT, VP_FLUID, RHO_FLUID, VP_SOLID, VS_SOLID,
                            RHO_SOLID, FREQ, DELAY, _Runner)

# A box wide enough that nothing comes back from its walls within the record:
# a correlation's adjoint source runs to the record's end, and a reverberant
# box (the 1200 x 800 of test_gn_hvp_2d) leaves the end loud, where the
# backward sweep cannot inject -- the gradient then read 1.35 for a pair of
# rock stations alone. The rock is the upper half (z > 1200), where the source
# is, 250 m above the interface; the top wall's echo is 0.6 s away.
LX, LZ, NX, NZ_HALF = 2400.0, 2400.0, 24, 12
NT = 3000
SOURCE_XY = (1200.0, 1450.0)
STATIONS = {"P1": ((1000.0, 1150.0), "PS"), "P2": ((1450.0, 1100.0), "PS"),
            "V1": ((1000.0, 1500.0), "VEL"), "V2": ((1450.0, 1550.0), "VEL")}
# One case per kind of pair, since a correlation of two pressures is 1e13
# times one of two rock velocities and would hide it in a mixed sum.
# (endpoints, pairs); "across" has the water first in one pair and second in
# the other.
CASES = {
    "rock":   ([("V1", "VEL", 0), ("V2", "VEL", 1)], [(0, 1)]),
    "water":  ([("P1", "PS", 0), ("P2", "PS", 0)], [(0, 1)]),
    "across": ([("P1", "PS", 0), ("P2", "PS", 0), ("V1", "VEL", 0), ("V1", "VEL", 1)],
               [(0, 2), (3, 1)]),
}
# Lags within +-0.15 s, not the whole record: a correlation's adjoint source
# at the record's end is sum_k w dC[k] u_B[T + k], which over every lag reaches
# back into the loud middle of u_B however quiet the end is -- and the end is
# where the backward sweep cannot inject. Measured with the full window: FD /
# kernel 1.03 for two pressures, where a pressure's two time derivatives make
# it worst. A window shorter than the quiet tail keeps the source quiet there.
MAX_LAG = 750
N_LAG = 2 * MAX_LAG + 1

# Measured (FD / kernel; <v,Hv> / 2J):  rock 0.9962, 0.9995;  water 1.00003,
# 0.9995;  across 0.9998, 1.0013. The water read 1.031 and the rock 0.9998 while
# the adjoint source of a station on an element face was not the transpose of
# its recording. What the rock leaves is the record's end: the field is at 2 to
# 4 per cent of its peak there, cc_pair's J has no taper to agree with, and
# the backward sweep cannot inject the last samples (0.9979 to 1.0013 with the
# stations inside elements; 0.99999 for l2_waveform on these stations with its
# taper, 0.9987 without).
RTOL = 5e-3
EPS = 0.25


def _ricker(n: int) -> np.ndarray:
    t = np.arange(n) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


from conftest import write_observation  # noqa: E402


def _bundle(path: Path, case: str, cc_rows: np.ndarray | None = None,
            stf_scale: float = 1.0) -> None:
    endpoints, pairs = CASES[case]
    ref = [(name, ch, None if ch == "PS" else "xyz"[c]) for name, ch, c in endpoints]
    rows = np.zeros((len(pairs), N_LAG)) if cc_rows is None else cc_rows
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "force", "position": SOURCE_XY, "f": (0.0, -1.0),
                                "stf": stf_scale * 1.0e9 * _ricker(NT)}],
                      stations={n: STATIONS[n][0] for n in sorted({e[0] for e in endpoints})},
                      cc=([(ref[a], ref[b]) for a, b in pairs], np.asarray(rows, float),
                          -MAX_LAG * DT))


def _yaml(path: Path, *, mode: str, scale: float, kernel_dir: Path, born=None,
          device: str = "cpu", normalize: bool = False) -> None:
    extra = f"born:\n  dvp: {born[0]}\n  dvs: {born[1]}\n" if born else ""
    path.write_text(textwrap.dedent(f"""\
        name: "coupled cc_pair"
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
        inversion:
          misfit_type: cc_pair
          kernel_directory: {kernel_dir}
          checkpoints:
            n_checkpoints: 40
          adjoint_taper:
            enabled: false
          cc_pair_normalize: {"true" if normalize else "false"}
        device:
          type: {device}
        """) + extra)


def _synthetic_cc(kdir: Path, case: str) -> np.ndarray:
    """C_AB[k] = dt sum_n u_A[n] u_B[n+k] over every lag, from the run's
    recorded synthetics, as the solver defines it."""
    tr = {}
    for side, chan in (("fluid", "PS"), ("solid", "VEL")):
        path = next(kdir.glob(f"synthetic_{side}*.h5"), None)
        if path is None:
            continue
        from semsws_driver.io.observation import read_records
        for (name, c, k), v in read_records(path).data.items():
            if k == chan:
                tr[name] = np.atleast_2d(np.asarray(v, dtype=np.float64))
    endpoints, pairs = CASES[case]
    u = [tr[name][c] for name, _, c in endpoints]
    full = [DT * np.correlate(u[b], u[a], "full") for a, b in pairs]
    return np.stack([c[NT - 1 - MAX_LAG:NT + MAX_LAG] for c in full])


@pytest.fixture(scope="module", params=list(CASES))
def runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    kind = request.param
    work = tmp_path_factory.mktemp(f"coupled_cc_pair_{kind}")
    run = _Runner(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")), work)
    mesh = fluid_over_solid(build_dir, work, "cc", lx=LX, ly=None, lz=LZ,
                            nx=NX, ny=None, nz_half=NZ_HALF)

    def case(name: str, cc_rows=None, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", kind, cc_rows)
        _yaml(d / "run.yaml", kernel_dir=d / "k", **kw)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        return d

    pert = work / "pert"
    (pert / "out").mkdir(parents=True)
    (pert / "probe.msh").symlink_to(mesh)
    _bundle(pert / "bundle.h5", kind)
    _yaml(pert / "run.yaml", mode="forward", scale=PERT, kernel_dir=pert / "k")
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)
    for f in ("vp", "vs"):
        run("mask", "--config", pert / "run.yaml", "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"d{f}.bp", "--no-sponge", "--freeze-attr", "1", cwd=pert)
        run("scale_field", "--input", pert / f"d{f}.bp", "--output", pert / f"zero_{f}.bp",
            "--scale", "0", cwd=pert)
    fields = {"v": (pert / "dvp.bp", pert / "dvs.bp"),
              "v1": (pert / "dvp.bp", pert / "zero_vs.bp"),
              "v2": (pert / "zero_vp.bp", pert / "dvs.bp")}
    out = {"run": run, "pert": pert, "fields": fields, "dirs": {}, "kind": kind}
    out["dirs"]["grad"] = case("grad", mode="inversion", scale=1.0)
    for sign in (+1, -1):
        out["dirs"][sign] = case(f"m{sign:+d}", mode="misfit_only", scale=1.0 + sign * EPS * PERT)
    out["dirs"]["self"] = case("self", mode="misfit_only", scale=1.0,
                               cc_rows=_synthetic_cc(out["dirs"]["grad"] / "k", kind))
    # MFEM's debug device: the traces stay in device memory until flushed.
    out["dirs"]["debug"] = case("debug", mode="misfit_only", scale=1.0, device="debug")
    for name, born in fields.items():
        out["dirs"][name] = case(f"hvp_{name}", mode="gn_hvp", scale=1.0, born=born)
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _misfit(d: Path) -> float:
    return float((d / "k" / "misfit_shot0000.txt").read_text().split()[0])


def _vHv(runs, kdir: Path, field) -> float:
    pert = runs["pert"]
    total = 0.0
    for name, f in zip(("vp", "vs"), field):
        o = runs["run"]("field_dot", "--config", pert / "run.yaml",
                        "--a", kdir / f"kernel_{name}_src000.bp", "--b", f,
                        "--output", pert / "dot.txt", cwd=pert)
        total += float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))
    return total


def test_the_synthetics_own_correlations_give_zero_misfit(runs) -> None:
    j0, js = _misfit(runs["dirs"]["grad"]), _misfit(runs["dirs"]["self"])
    print(f"\nJ against zero CC {j0:.6e}, against the synthetics' CC {js:.3e}")
    assert j0 > 0.0
    # float32 rows: the residual is rounding, ~1e-7 of the correlation
    assert js < 1e-10 * j0


def test_a_device_run_has_the_same_misfit(runs, same_answer_rtol) -> None:
    """A pair across the sides reads the other side's traces: the first side's
    residual was taken before the second one's had left the device (12% off)."""
    j, jd = _misfit(runs["dirs"]["grad"]), _misfit(runs["dirs"]["debug"])
    print(f"\nJ {j:.12e}, on the debug device {jd:.12e}")
    assert jd == pytest.approx(j, rel=10.0 * same_answer_rtol)


def test_the_kernel_is_the_derivative_of_the_misfit(runs) -> None:
    d = runs["dirs"]
    fd = (_misfit(d[+1]) - _misfit(d[-1])) / (2.0 * EPS)
    k = _vHv(runs, d["grad"] / "k", runs["fields"]["v"])
    print(f"\nFD {fd:+.6e}  kernel {k:+.6e}  ratio {fd / k:.5f}")
    assert fd / k == pytest.approx(1.0, abs=RTOL)


def test_vHv_is_twice_the_misfit(runs) -> None:
    kdir = runs["dirs"]["v"] / "k"
    vhv = _vHv(runs, kdir, runs["fields"]["v"])
    two_j = 2.0 * _misfit(runs["dirs"]["v"])
    print(f"\n<v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0
    assert vhv == pytest.approx(two_j, rel=RTOL)


def test_hessian_is_symmetric(runs) -> None:
    f, d = runs["fields"], runs["dirs"]
    a = _vHv(runs, d["v1"] / "k", f["v2"])
    b = _vHv(runs, d["v2"] / "k", f["v1"])
    scale = np.sqrt(_vHv(runs, d["v1"] / "k", f["v1"]) * _vHv(runs, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n<Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  rel {rel:.2e}")
    assert rel < RTOL


# --- cc_pair_normalize ---------------------------------------------------------

# The observed correlations are another model's, times an amplitude the
# normalised misfit does not see; the source of `src` is ten times as strong.
OBS_AMPLITUDE = 4.0
# The step of the difference. At EPS the water's read 1.0055, at 0.1 1.0009:
# 6.3 times less for 6.25 times less e^2, the difference's truncation. 1 - cos
# is further from quadratic in the model than the plain misfit is.
EPS_NORMALIZED = 0.1


@pytest.fixture(scope="module", params=list(CASES))
def normalized(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    kind = request.param
    work = tmp_path_factory.mktemp(f"coupled_cc_normalized_{kind}")
    run = _Runner(build_dir, find_binary, mpi_cmd, int(request.config.getoption("--np")), work)
    mesh = fluid_over_solid(build_dir, work, "cc", lx=LX, ly=None, lz=LZ,
                            nx=NX, ny=None, nz_half=NZ_HALF)

    def case(name: str, cc_rows=None, stf_scale=1.0, normalize=True, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", kind, cc_rows, stf_scale)
        _yaml(d / "run.yaml", kernel_dir=d / "k", normalize=normalize, **kw)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        return d

    pert = work / "pert"
    (pert / "out").mkdir(parents=True)
    (pert / "probe.msh").symlink_to(mesh)
    _bundle(pert / "bundle.h5", kind)
    _yaml(pert / "run.yaml", mode="forward", scale=PERT, kernel_dir=pert / "k")
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)
    for f in ("vp", "vs"):
        run("mask", "--config", pert / "run.yaml", "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"d{f}.bp", "--no-sponge", "--freeze-attr", "1", cwd=pert)
    fields = {"v": (pert / "dvp.bp", pert / "dvs.bp")}
    out = {"run": run, "pert": pert, "fields": fields, "dirs": {}, "kind": kind}
    # The data: the synthetics of a faster rock, recorded by a plain run.
    data = case("data", mode="misfit_only", scale=1.0 + PERT, normalize=False)
    obs = OBS_AMPLITUDE * _synthetic_cc(data / "k", kind)
    out["dirs"]["grad"] = case("grad", cc_rows=obs, mode="inversion", scale=1.0)
    for sign in (+1, -1):
        out["dirs"][sign] = case(f"m{sign:+d}", cc_rows=obs, mode="misfit_only",
                                 scale=1.0 + sign * EPS_NORMALIZED * PERT)
    out["dirs"]["amp"] = case("amp", cc_rows=1e-3 * obs, mode="misfit_only", scale=1.0)
    out["dirs"]["src"] = case("src", cc_rows=obs, stf_scale=10.0, mode="misfit_only",
                              scale=1.0)
    out["dirs"]["v"] = case("hvp_v", cc_rows=obs, mode="gn_hvp", scale=1.0, born=fields["v"])
    yield out
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def test_normalized_kernel_is_the_derivative_of_the_misfit(normalized, fd_rtol_floor) -> None:
    d = normalized["dirs"]
    fd = (_misfit(d[+1]) - _misfit(d[-1])) / (2.0 * EPS_NORMALIZED)
    k = _vHv(normalized, d["grad"] / "k", normalized["fields"]["v"])
    print(f"\n{normalized['kind']}: J {_misfit(d['grad']):.6e}  FD {fd:+.6e}  kernel {k:+.6e}"
          f"  ratio {fd / k:.5f}")
    assert _misfit(d["grad"]) > 0.0
    assert fd / k == pytest.approx(1.0, abs=RTOL + fd_rtol_floor)


def test_normalized_misfit_is_blind_to_amplitudes(normalized, same_answer_rtol) -> None:
    """The observed correlations a thousand times smaller, and the source ten
    times stronger -- its correlations a hundred times larger: the same J.
    The rows are float32 in the file and the traces real_t, so the same to
    their rounding, measured against the correlations' unit size (J is a sum
    of 1 - cos over the pairs), not against J."""
    d = normalized["dirs"]
    j = _misfit(d["grad"])
    tol = 10.0 * max(same_answer_rtol, 1e-7)
    for tag in ("amp", "src"):
        print(f"\n{normalized['kind']} {tag}: J {_misfit(d[tag]):.12e} vs {j:.12e}")
        assert abs(_misfit(d[tag]) - j) < tol, (tag, _misfit(d[tag]), j)


def test_normalized_vHv_is_twice_the_misfit(normalized) -> None:
    vhv = _vHv(normalized, normalized["dirs"]["v"] / "k", normalized["fields"]["v"])
    two_j = 2.0 * _misfit(normalized["dirs"]["v"])
    print(f"\n{normalized['kind']}: <v,Hv> {vhv:.6e}  2J {two_j:.6e}")
    assert two_j > 0.0
    assert vhv == pytest.approx(two_j, rel=RTOL)
