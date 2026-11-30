# SPDX-License-Identifier: GPL-3.0-or-later
"""The kernel must not depend on how many checkpoints the run was given.

`inversion.checkpoints.n` is a memory budget. The sweep spends it: with more
slots it stores more forward states and replays fewer segments, with fewer it
replays more. Which segments get replayed, and from which step, is entirely a
property of that number -- and none of it is supposed to reach the answer.

It did. `NewmarkCentralDifference` keeps a latch so that the first `Step` after
`Init` only zeroes the state: it does not set the operator's time, assemble a
right-hand side or advance. Restoring a checkpoint restored the fields, the
attenuation state and the step counter, and left that latch alone -- by then
always false. So a replay from the step-0 checkpoint ran a real integration
where the first pass had run the no-op, injecting the source sample at `T0 + dt`
that the recorded pass never saw. Every later step used the same source times,
so the replayed trajectory was the recorded one plus the free response to one
extra impulse, and the kernel was contracted against that while the synthetics
and the misfit came from the first pass. Replays from any checkpoint at a step
above zero were exact, so whether it happened at all depended on where the
sweep put its slots.

The source here fires at the start on purpose. With the usual Ricker delay the
wavelet is negligible at sample 1, the extra injection is negligible with it,
and the whole thing hides -- which is why the existing finite-difference tests,
which all use a delayed source, pass either way.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import write_observation, sim_timeout  # noqa: E402

h5py = pytest.importorskip("h5py")

NT = 300
DT = 5.0e-4
SHOT_ID = 0
STATIONS = {"R0001": (900.0, 1000.0), "R0002": (1300.0, 1000.0)}


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path) -> None:
    """One source firing from the first sample, two receivers, zero observed.

    `t0 = 0` puts the wavelet's peak at sample 0, so sample 1 carries most of
    the amplitude, which a replay from step 0 must not inject twice.
    """
    stf = 1.0e9 * _ricker(NT, DT, 20.0, 0.0)
    assert abs(stf[1]) > 0.5 * abs(stf).max(), "the source has to be awake at sample 1"
    # Observed zero: the residual is the whole modelled trace, so the adjoint
    # source is not degenerate.
    write_observation(path, dt=DT, nt=NT, dim=2, shot_id=SHOT_ID,
                      sources=[{"type": "pressure", "position": (700.0, 1000.0), "stf": stf}],
                      stations=STATIONS, data={n: {"PS": np.zeros(NT)} for n in STATIONS})


def _config(path: Path, bundle: Path, outdir: Path, kernel_dir: Path,
            n_checkpoints, device: str = "cpu") -> Path:
    """`n_checkpoints` is the count, or a dict for the whole checkpoints block."""
    block = (n_checkpoints if isinstance(n_checkpoints, dict)
             else {"n_checkpoints": n_checkpoints, "storage": "memory"})
    cfg = {
        "name": f"checkpoints {n_checkpoints}",
        "simulation": {"dimension": 2, "order": 3, "dt": DT,
                       "mode": "inversion", "directory": str(outdir),
                       "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, 0.0],
                 "size": [2000.0, 2000.0], "elements": [20, 20],
                 "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 3000.0, "rho": 2500.0,
                     "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 200.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "inversion": {"misfit_type": "l2_waveform",
                      "kernel_directory": str(kernel_dir),
                      "checkpoints": block,
                      "adjoint_taper": {"enabled": True, "fraction": 0.05}},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-4000:]}\n"
                    f"{res.stderr[-3000:]}")


def _run_inversion(tmp_path, executable, mpi_cmd, np_procs, bundle,
                   n_checkpoints, tag: str, device: str = "cpu"):
    outdir = tmp_path / f"out_{tag}"
    kdir = tmp_path / f"k_{tag}"
    outdir.mkdir()
    kdir.mkdir()
    cfg = _config(tmp_path / f"cfg_{tag}.yaml", bundle, outdir, kdir,
                  n_checkpoints, device)
    _launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)

    misfit = float((kdir / f"misfit_shot{SHOT_ID:04d}.txt").read_text().strip())
    kernels = sorted(p for p in kdir.iterdir() if p.name.endswith(".bp"))
    assert kernels, f"no kernel in {[p.name for p in kdir.iterdir()]}"
    return cfg, misfit, kernels


def _dot(executable, mpi_cmd, np_procs, cfg, a, b, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, np_procs)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


def test_the_kernel_is_the_same_for_two_checkpoint_budgets(
    tmp_path, executable, mpi_cmd, np_procs, solver_precision
):
    """Few slots, so the sweep replays; many, so it barely does.

    `n = 2` forces repeated replays, most of them from the step-0 slot; `n = 40`
    keeps far more of the sweep in store and reaches step 0 much less often.
    Anything the schedule does to the answer shows up between the two.
    """
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    cfg_few, misfit_few, kernels_few = _run_inversion(
        tmp_path, executable, mpi_cmd, np_procs, bundle, 2, "few")
    _cfg_many, misfit_many, kernels_many = _run_inversion(
        tmp_path, executable, mpi_cmd, np_procs, bundle, 40, "many")

    # The misfit comes from the forward pass, which the schedule never touches.
    # If this drifts, the difference below is not about replaying.
    assert misfit_few == pytest.approx(misfit_many, rel=1e-12), (
        f"the misfit itself moved with the checkpoint count: {misfit_few} vs "
        f"{misfit_many}"
    )
    assert misfit_few > 0.0

    by_name = {p.name: p for p in kernels_many}
    assert {p.name for p in kernels_few} == set(by_name), (
        "the two runs wrote different kernels"
    )

    degenerate = 0
    compared = 0
    for k_few in kernels_few:
        k_many = by_name[k_few.name]
        self_dot = _dot(executable, mpi_cmd, np_procs, cfg_few, k_few, k_few,
                        tmp_path / f"s_{k_few.name}.txt")
        cross = _dot(executable, mpi_cmd, np_procs, cfg_few, k_few, k_many,
                     tmp_path / f"c_{k_few.name}.txt")
        other = _dot(executable, mpi_cmd, np_procs, cfg_few, k_many, k_many,
                     tmp_path / f"o_{k_few.name}.txt")
        if self_dot == 0.0:
            # A field that is zero in this arithmetic cannot be compared with
            # itself, and in single one of them is: the pseudo-Hessian sums
            # squares of the forward field, and at the amplitudes this small
            # test reaches, the double build puts <a,a> at 4e-48 -- below what
            # a float can hold at all. That is the precision, not the
            # checkpointing, so it is reported and stepped over rather than
            # failed. In double a zero field is a defect and still fails.
            assert solver_precision == "single", (
                f"{k_few.name} is identically zero")
            print(f"\n{k_few.name}: zero in single precision, not compared")
            degenerate += 1
            continue

        # <a,b> == <a,a> == <b,b> for two vectors of the same norm means a == b:
        # the equality case of Cauchy-Schwarz, so two products settle it.
        rel_norm = abs(other - self_dot) / self_dot
        rel_cross = abs(cross - self_dot) / self_dot
        print(f"\n{k_few.name}: <a,a>={self_dot:.12e} <b,b>={other:.12e} "
              f"<a,b>={cross:.12e}  norm {rel_norm:.3e} cross {rel_cross:.3e}")
        assert rel_norm < 1.0e-10, (
            f"{k_few.name} has a different norm with 2 checkpoints than with "
            f"40: {rel_norm:.3e}. The schedule is a memory budget and may "
            f"not reach the gradient"
        )
        assert rel_cross < 1.0e-10, (
            f"{k_few.name} points somewhere else with 2 checkpoints than with "
            f"40: {rel_cross:.3e}"
        )
        compared += 1

    # So that a build where everything underflowed cannot pass by comparing
    # nothing.
    assert compared > 0, (
        f"no field could be compared: all {degenerate} of them were zero"
    )


def test_a_memory_budget_sets_the_count_and_not_the_kernel(
    tmp_path, executable, mpi_cmd, np_procs, solver_precision
):
    """`checkpoints.memory_mb`: as many checkpoints as fit, up to one per
    step. A budget for every step leaves the sweep nothing to replay, and the
    kernel is the n = 2 run's, which replays most of the sweep."""
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)
    cfg_few, misfit_few, kernels_few = _run_inversion(
        tmp_path, executable, mpi_cmd, np_procs, bundle, 2, "few")
    _cfg_all, misfit_all, kernels_all = _run_inversion(
        tmp_path, executable, mpi_cmd, np_procs, bundle,
        {"memory_mb": 4096.0, "storage": "memory"}, "budget")
    summary = (tmp_path / "out_budget" / "summary.txt").read_text()
    print(summary[-800:])
    assert "Forward recomputations: 0" in summary or f"Checkpoints: {NT}" in summary
    assert misfit_all == pytest.approx(misfit_few, rel=1e-12)
    by_name = {p.name: p for p in kernels_all}
    for k in kernels_few:
        a = _dot(executable, mpi_cmd, np_procs, cfg_few, k, k, tmp_path / "a.txt")
        if a == 0.0:
            assert solver_precision == "single"
            continue
        c = _dot(executable, mpi_cmd, np_procs, cfg_few, k, by_name[k.name],
                 tmp_path / "c.txt")
        b = _dot(executable, mpi_cmd, np_procs, cfg_few, by_name[k.name],
                 by_name[k.name], tmp_path / "b.txt")
        assert abs(b - a) / a < 1e-10 and abs(c - a) / a < 1e-10, (k.name, a, b, c)


def _distance(executable, mpi_cmd, np_procs, cfg, a, b, tmp_path) -> float:
    """How far two runs' kernels and misfits are apart, relatively: the largest
    of |J_a - J_b|/|J_a| and, per kernel, |<b,b> - <a,a>|/<a,a> and
    |<a,b> - <a,a>|/<a,a>. `a` and `b` are (misfit, kernel paths)."""
    (ja, ka), (jb, kb) = a, b
    by_name = {p.name: p for p in ka}
    assert {p.name for p in kb} == set(by_name), "the two runs wrote different kernels"
    worst = abs(jb - ja) / abs(ja)
    nonzero = 0
    for k in kb:
        r = by_name[k.name]
        aa = _dot(executable, mpi_cmd, np_procs, cfg, r, r, tmp_path / "aa.txt")
        bb = _dot(executable, mpi_cmd, np_procs, cfg, k, k, tmp_path / "bb.txt")
        ab = _dot(executable, mpi_cmd, np_procs, cfg, r, k, tmp_path / "ab.txt")
        if aa != 0.0:
            worst = max(worst, abs(bb - aa) / aa, abs(ab - aa) / aa)
            nonzero += 1
    assert nonzero > 0, "every kernel was zero: nothing was compared"
    return worst


def assert_same_run(tmp_path, executable, mpi_cmd, np_procs, device, run, ref,
                    other, same_answer_rtol, what) -> None:
    """`other` must be the run `ref` is. On the CPU that means identical. On a
    device the stiffness scatter adds with atomics and two runs of one thing
    differ in the last bits, so the reference is run twice and `other` may be
    as far from it
    as ten times that measured spread, or same_answer_rtol, whichever is
    larger -- still orders of magnitude inside a dropped or stale value."""
    cfg = ref[0]
    d = _distance(executable, mpi_cmd, np_procs, cfg, ref[1:], other[1:], tmp_path)
    if device == "cpu":
        assert d == 0.0, f"{what}: {d:.3e} from the reference, not identical"
        return
    noise = _distance(executable, mpi_cmd, np_procs, cfg, ref[1:], run("again")[1:], tmp_path)
    bar = max(10.0 * noise, same_answer_rtol)
    print(f"\n{what}: {d:.3e} from the reference; two runs of it {noise:.3e}; bar {bar:.3e}")
    assert d <= bar, f"{what}: {d:.3e} from the reference, past {bar:.3e}"


def test_checkpoints_in_host_memory_give_the_same_kernel(
    tmp_path, executable, mpi_cmd, np_procs, device_type, same_answer_rtol
):
    """`checkpoints.device: host` moves the slots off the GPU and copies the
    state over at each save and restore. A copy changes no value, so with the
    same schedule (n = 2, which replays most of the sweep) the misfit and
    every kernel are the ones the slots kept with the fields give: exactly on
    the CPU, within two runs' own spread on a device (`assert_same_run`)."""
    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle)

    def run(tag, where="auto"):
        return _run_inversion(tmp_path, executable, mpi_cmd, np_procs, bundle,
                              {"n_checkpoints": 2, "storage": "memory", "device": where},
                              tag, device_type)

    ref = run("auto")
    host = run("host", "host")
    summary = (tmp_path / "out_host" / "summary.txt").read_text()
    assert "Checkpoints: 2 (host memory)" in summary, summary[-800:]
    assert_same_run(tmp_path, executable, mpi_cmd, np_procs, device_type, run, ref,
                    host, same_answer_rtol, "checkpoints in host memory")
