# SPDX-License-Identifier: GPL-3.0-or-later
"""`simulation.mode: gn_hvp` in AdjointSimulation: a 2D elastic medium, no fluid.

The Born state is carried next to the background on the first forward sweep
(AdjointSimulation::AdvanceBorn), and the residual is the misfit linearised
along it (AdjointSource::ComputeLinearizedResidual), so the kernel is
H v = J^T H_d J v. The checks, for l2_waveform, normalized_correlation,
vanrossum and cc_pair, with the observed data the synthetics of m itself, so
that the residual is zero and the Gauss-Newton Hessian is the whole Hessian:

1. J v is the derivative of the synthetics: ||s(m + h v) - s(m) - h J v||
   falls as h^2 (once; it does not depend on the misfit).
2. <v, H v> = 2 * the run's misfit, 1/2 (Jv)^T H_d (Jv), and is >= 0.
3. <H v1, v2> = <v1, H v2> for a vp-only v1 and a vs-only v2.
4. <v_k, (g(m + e v) - g(m - e v)) / 2e> -> <v_k, H v> as e^2, g the
   inversion's own gradient: the product is the derivative of the gradient.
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
VP, VS, RHO = 3000.0, 1732.0, 2500.0
PERT = 0.02
FREQ, DELAY = 10.0, 0.1
DT, NT = 2.0e-4, 6000
SOURCE_XY = (800.0, 650.0)
# Every station at least 2.5 S wavelengths (at 10 Hz) from the source. One at
# 200 m put the near-field direct wave, which the adjoint reproduces less
# exactly than the forward on this coarse mesh, into the comparisons: an
# energy-normalised misfit's forcing is proportional to the trace itself,
# and one such kernel then read 7.8% off its finite difference (0.2% with
# the stations here; l2_waveform, whose Gauss-Newton forcing is the Born
# trace, did not notice).
STATIONS = [(300.0, 850.0), (1300.0, 800.0), (400.0, 450.0), (1200.0, 450.0)]
PAIRS = [(0, 1), (1, 2), (0, 2), (3, 1)]
# cc_pair_normalized is cc_pair with inversion.cc_pair_normalize: its observed
# correlations are the synthetics' times an amplitude it does not see, so the
# residual is zero all the same.
MISFITS = ["l2_waveform", "normalized_correlation", "vanrossum", "envelope", "cc_pair",
           "cc_pair_normalized"]
# The record is long enough, and the sponge strong enough, that the field has
# left before it ends: the backward sweep cannot inject the last samples, and
# every check below compares the adjoint with a forward quantity, so a
# forcing still alive at the end of the record would show as a mismatch
# (it did, 1-16%, on a closed box; cc_pair still 3.5% at 0.5 s and 2.4e-3 at
# 1.2 s) where the gradient-difference check, adjoint against adjoint, would
# not see it. The default 5% end taper.
TAPER = {m: "" for m in ("l2_waveform", "normalized_correlation", "vanrossum", "envelope")}
# cc_pair tapers its adjoint source itself, which J does not see (unlike the
# trace misfits, whose taper is a data weight), so the kernel is then not the
# derivative of J; test_cc_kernel_fd switches it off for the same reason.
TAPER["cc_pair"] = "  adjoint_taper:\n    enabled: false\n    fraction: 0.05\n"
TAPER["cc_pair_normalized"] = TAPER["cc_pair"] + "  cc_pair_normalize: true\n"


def _ricker(n: int) -> np.ndarray:
    t = np.arange(n) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _correlate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """dt * sum_n a[n] b[n + lag], lag -(NT-1)..NT-1: the solver's C."""
    m = 2 * NT
    c = np.fft.irfft(np.conj(np.fft.rfft(a, m)) * np.fft.rfft(b, m), m)
    return DT * np.concatenate([c[m - (NT - 1):], c[:NT]])


def _bundle(path: Path, data: np.ndarray | None, misfit: str) -> None:
    """One shot (a vertical force), the four stations. `data` [station, 2, NT]
    are the observed VEL traces; for cc_pair the correlations of their
    vertical components are written instead."""
    names = [f"R{i + 1:04d}" for i in range(len(STATIONS))]
    cc = misfit.startswith("cc_pair")
    pairs = None
    if cc:
        # Lags within +-0.3 s: the adjoint source correlates the residual with
        # the partner trace over that window only, so it is quiet at both ends
        # of the record, where the backward sweep cannot inject. On the full
        # lag axis it is not, and the kernel missed 2 J by 2.2% either way:
        # with the end taper (which J does not see) and without it.
        lag = int(round(0.3 / DT))
        n_lag = 2 * lag + 1
        keep = slice(NT - 1 - lag, NT + lag)
        amplitude = 5.0 if misfit == "cc_pair_normalized" else 1.0
        obs = (np.zeros((len(PAIRS), n_lag)) if data is None else
               amplitude * np.array([_correlate(data[a][1], data[b][1])[keep]
                                     for a, b in PAIRS]))
        pairs = ([((names[a], "VEL", "y"), (names[b], "VEL", "y")) for a, b in PAIRS],
                 obs, -lag * DT)
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "force", "position": SOURCE_XY, "f": (0.0, -1.0),
                                "stf": 1.0e9 * _ricker(NT)}],
                      stations=dict(zip(names, STATIONS)),
                      data=None if cc else {n: {"VEL": np.zeros((2, NT)) if data is None
                                                else np.asarray(data[i], dtype=np.float64)}
                                            for i, n in enumerate(names)},
                      cc=pairs)


def _yaml(path: Path, *, mode: str, scale: float, misfit: str, born=None,
          kernel_dir=None) -> None:
    extra = ""
    if born:
        extra += f"born:\n  dvp: {born[0]}\n  dvs: {born[1]}\n"
    if mode in ("gn_hvp", "misfit_only", "inversion"):
        extra += (f"inversion:\n  misfit_type: {misfit.replace('_normalized', '')}\n"
                  f"  kernel_directory: {kernel_dir}\n  checkpoints:\n    n_checkpoints: 40\n"
                  "  gn_hvp_diagnostics: true\n"
                  + TAPER[misfit])
        if misfit == "vanrossum":
            # Half the 10 Hz period. The default 1 s spans the record, and at
            # zero residual the polarity split's kinks then sit in every
            # difference the gradient check takes.
            extra += "  vanrossum_tau: 0.05\n"
    if mode == "forward":
        extra += ("receivers:\n  type: [VEL]\n  output:\n    formats: [hdf5]\n"
                  "    filename: seismograms\n")
    path.write_text(textwrap.dedent(f"""\
        name: "gn_hvp elastic 2D"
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
          type: isotropic_elastic
          format: constant
          vp: {VP * scale}
          vs: {VS * scale}
          rho: {RHO}
          attenuation:
            enabled: false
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


@pytest.fixture(scope="module", params=MISFITS)
def hvp(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    misfit = request.param
    np_procs = int(request.config.getoption("--np"))
    work = tmp_path_factory.mktemp(f"gn_hvp_el_{misfit}")
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]

    def run(tool, *args, cwd):
        p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(300), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
        return p.stdout

    data = {"x": None}

    def case(name: str, **kw) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        _bundle(d / "bundle.h5", data["x"], misfit)
        _yaml(d / "run.yaml", kernel_dir=d / "k", misfit=misfit, **kw)
        return d

    pert = case("pert", mode="forward", scale=PERT)
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)
    for f in ("vp", "vs"):
        run("scale_field", "--input", pert / "bp" / f"{f}.bp",
            "--output", pert / f"zero_{f}.bp", "--scale", "0", cwd=pert)
    fields = {"v": (pert / "bp" / "vp.bp", pert / "bp" / "vs.bp"),
              "v1": (pert / "bp" / "vp.bp", pert / "zero_vs.bp"),
              "v2": (pert / "zero_vp.bp", pert / "bp" / "vs.bp")}
    out = {"run": run, "pert": pert, "fields": fields, "dirs": {}, "misfit": misfit}
    # The synthetics of m, m + h v: plain forward runs recording VEL.
    for h in (0.0, 0.5, 0.25):
        d = case(f"fwd_h{h}", mode="forward", scale=1.0 + h * PERT)
        run("semsws", "--config", d / "run.yaml", cwd=d)
        out["dirs"][h] = d
    data["x"] = _traces(next((out["dirs"][0.0] / "out").glob("*.h5")))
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
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _dot(hvp, a: Path, b: Path) -> float:
    pert = hvp["pert"]
    o = hvp["run"]("field_dot", "--config", pert / "run.yaml", "--a", a, "--b", b,
                   "--output", pert / "dot.txt", cwd=pert)
    return float(re.search(r"DOT_WEIGHTED=([-+0-9.eE]+)", o).group(1))


def _vHv(hvp, kdir: Path, field) -> float:
    return (_dot(hvp, kdir / "kernel_vp_src000.bp", field[0])
            + _dot(hvp, kdir / "kernel_vs_src000.bp", field[1]))


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().split()[0])


def test_jv_is_the_derivative_of_the_synthetics(hvp) -> None:
    if hvp["misfit"] != "l2_waveform":
        pytest.skip("J v does not depend on the misfit; checked once")
    d = hvp["dirs"]
    jv = _traces(next((d["v"] / "k").glob("born*.h5")))
    s0 = _traces(next((d[0.0] / "out").glob("*.h5")))
    e = {h: np.linalg.norm(_traces(next((d[h] / "out").glob("*.h5"))) - s0 - h * jv)
         for h in (0.5, 0.25)}
    print(f"\nJv: |s(m+hv)-s(m)-hJv| h=0.5 {e[0.5]:.3e}, h=0.25 {e[0.25]:.3e}, "
          f"ratio {e[0.5] / e[0.25]:.2f}")
    assert np.linalg.norm(jv) > 0.0
    assert e[0.5] / e[0.25] > 3.3, e


def test_vHv_is_twice_the_misfit_and_non_negative(hvp) -> None:
    kdir = hvp["dirs"]["v"] / "k"
    vhv = _vHv(hvp, kdir, hvp["fields"]["v"])
    two_j = 2.0 * _misfit(kdir)
    print(f"\n{hvp['misfit']}: <v,Hv> {vhv:.6e}  2J {two_j:.6e}  rel {abs(vhv / two_j - 1):.2e}")
    assert two_j > 0.0 and vhv >= 0.0
    assert vhv == pytest.approx(two_j, rel=5e-3), (vhv, two_j)


def test_hessian_is_symmetric(hvp) -> None:
    f, d = hvp["fields"], hvp["dirs"]
    a = _vHv(hvp, d["v1"] / "k", f["v2"])
    b = _vHv(hvp, d["v2"] / "k", f["v1"])
    # Measured against the diagonal, sqrt(<v1,Hv1><v2,Hv2>): the cross term
    # can be near zero, and its own relative error then says nothing.
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    rel = abs(a - b) / scale
    print(f"\n{hvp['misfit']}: <Hv1,v2> {a:.6e}  <v1,Hv2> {b:.6e}  "
          f"|diff| / sqrt(<v1Hv1><v2Hv2>) {rel:.2e}")
    assert rel < 5e-3, (a, b, scale)


def test_hv_is_the_derivative_of_the_gradient(hvp) -> None:
    """Errors against max(|<v_k, H v>|, sqrt(<v1,Hv1><v2,Hv2>)): one component
    of H v can be small beside the other, and is then measured against the
    diagonal scale, as the symmetry check is."""
    f, d = hvp["fields"], hvp["dirs"]
    hv = {k: _vHv(hvp, d["v"] / "k", f[k]) for k in ("v1", "v2")}
    scale = np.sqrt(_vHv(hvp, d["v1"] / "k", f["v1"]) * _vHv(hvp, d["v2"] / "k", f["v2"]))
    err = {}
    for e in (0.5, 0.25):
        for k in ("v1", "v2"):
            fd = (_vHv(hvp, d[("grad", +1, e)] / "k", f[k])
                  - _vHv(hvp, d[("grad", -1, e)] / "k", f[k])) / (2.0 * e)
            err[(k, e)] = abs(fd - hv[k]) / max(abs(hv[k]), scale)
            print(f"\n{hvp['misfit']} {k} e={e}: FD {fd:+.6e}  Hv {hv[k]:+.6e}  "
                  f"|diff| / scale {err[(k, e)]:.2e}")
    for k in ("v1", "v2"):
        assert err[(k, 0.25)] < 1e-2, err
        # second order: a halving of e takes the error down by about 4
        assert err[(k, 0.25)] < 0.5 * err[(k, 0.5)] or err[(k, 0.25)] < 1e-3, err
