# SPDX-License-Identifier: GPL-3.0-or-later
"""`inversion.cc_pair_normalize`: what the normalised cc_pair misfit accepts,
refuses and is blind to, in the 2D solid of test_cc_kernel_fd.

Each pair's correlations are divided by their own weighted norms,

    J = 1/2 sum_pairs | C_syn/|C_syn| - C_obs/|C_obs| |^2,

so (its derivatives are test_cc_kernel_fd's, test_das_kernel_fd's,
test_gn_hvp_elastic_2d's and test_coupled_cc_pair's):

1. J does not change when a pair's observed correlation is scaled, nor when
   the shot's source is -- which scales every synthetic correlation by its
   square.
2. A noise model (noise_psd_CC) is refused: it is a likelihood of the
   correlations' absolute values.
3. A pair with weight whose observed correlation is zero is refused, with the
   pair named; one weighted zero throughout is in no J and runs.
4. A pair whose synthetic correlation is exactly zero wherever it is weighted
   has no shape: it is left out of J and the adjoint, with a warning.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from conftest import write_observation, sim_timeout  # noqa: E402
from test_cc_kernel_fd import (DT, ENDPOINTS, NT, PAIRS, SHOT_ID, SPACE_DIM, SRC_DIR,  # noqa: E402
                               SRC_F0, SRC_POS, SRC_T0, STATIONS, _config, _noise_rows,
                               _ricker, _write_grid_model, _write_noise_model)

N_LAG = 2 * NT - 1


def _bundle(path: Path, rows: np.ndarray, *, weight: np.ndarray | None = None,
            stf_scale: float = 1.0, noise: bool = False) -> Path:
    ref = [(e[0], "DISP", "xyz"[e[1]]) for e in ENDPOINTS]
    write_observation(path, dt=DT, nt=NT, dim=SPACE_DIM, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": SRC_POS, "f": SRC_DIR,
                                "stf": stf_scale * 1e9 * _ricker(NT, DT, SRC_F0, SRC_T0)}],
                      stations=STATIONS,
                      cc=([(ref[a], ref[b]) for a, b in PAIRS], np.asarray(rows, float),
                          -(NT - 1) * DT, weight))
    if noise:
        with h5py.File(path, "r+") as f:
            _write_noise_model(f[f"shots/{SHOT_ID}/cc"])
    return path


@pytest.fixture
def rerun_rtol(solver_precision, device_type) -> float:
    """How close two runs of one inversion come: to the last digits on a
    double CPU build; a GPU's reductions need not add in one order, and in
    single that reaches about 7e-5 of J."""
    return 1e-12 if solver_precision == "double" and device_type == "cpu" else 2e-4


@pytest.fixture
def solve(tmp_path, executable, mpi_cmd, np_procs, device_type):
    """Run one config of `bundle` and return (process, J or None)."""
    model = tmp_path / "model.txt"
    _write_grid_model(model)

    def run(tag: str, bundle: Path, *, mode: str = "misfit_only", normalize: bool = True):
        work = tmp_path / tag
        (work / "k").mkdir(parents=True)
        (work / "out").mkdir()
        cfg = _config(work / "run.yaml", bundle, model, work / "out", work / "k", mode,
                      device_type, normalize)
        p = subprocess.run([mpi_cmd, "-np", str(np_procs), str(executable), "--config",
                            str(cfg)], capture_output=True, text=True,
                           timeout=sim_timeout(900))
        f = work / "k" / f"misfit_shot{SHOT_ID:04d}.txt"
        return p, (float(f.read_text().split()[0]) if p.returncode == 0 else None)
    return run


def _ok(p) -> None:
    assert p.returncode == 0, f"semsws failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"


def _refused(p, *needles) -> None:
    text = p.stdout + p.stderr
    assert p.returncode != 0, "the run was not refused"
    for n in needles:
        assert n in text, f"{n!r} not in the refusal:\n{text[-3000:]}"


def _rows() -> np.ndarray:
    return _noise_rows(N_LAG)


def test_the_misfit_is_blind_to_the_observed_amplitude_and_the_source(
        solve, tmp_path, same_answer_rtol, solver_precision) -> None:
    p, j = solve("base", _bundle(tmp_path / "base.h5", _rows()))
    _ok(p)
    # Each pair's row scaled by its own factor, and the source ten times as
    # strong: its correlations a hundred times larger.
    scaled = _rows() * np.array([[1e3], [0.02], [7.0]])
    p, j_obs = solve("obs", _bundle(tmp_path / "obs.h5", scaled))
    _ok(p)
    p, j_src = solve("src", _bundle(tmp_path / "src.h5", _rows(), stf_scale=10.0))
    _ok(p)
    # The plain misfit is not: the same source change moves it.
    p, j_plain = solve("plain", tmp_path / "base.h5", normalize=False)
    _ok(p)
    p, j_plain_src = solve("plain_src", tmp_path / "src.h5", normalize=False)
    _ok(p)
    print(f"\nJ {j:.12e}  obs scaled {j_obs:.12e}  source x10 {j_src:.12e}  "
          f"plain {j_plain:.6e} -> {j_plain_src:.6e}")
    # J is a sum of 1 - cos: of order one, and rounded on that scale. The
    # observed rows are scaled after the run, so to that rounding; a source
    # ten times as strong is another forward run, whose float fields round
    # differently: 1.6e-4 apart in single, the same twelve digits in double.
    assert 0.0 < j < 2.0 * len(PAIRS)
    tol = 10.0 * max(same_answer_rtol, 1e-7)
    assert abs(j_obs - j) < tol
    assert abs(j_src - j) < (1e-3 if solver_precision == "single" else tol)
    assert j_plain_src > 50.0 * j_plain


def test_a_noise_model_is_refused(solve, tmp_path) -> None:
    p, _ = solve("noise", _bundle(tmp_path / "noise.h5", _rows(), noise=True))
    _refused(p, "cc_pair_normalize", "noise_psd_CC")
    # The same file runs with the plain misfit, whose likelihood it is.
    p, _ = solve("noise_plain", tmp_path / "noise.h5", normalize=False)
    _ok(p)


def test_a_weighted_pair_with_no_observed_correlation_is_refused(solve, tmp_path,
                                                                  rerun_rtol) -> None:
    rows = _rows()
    rows[1] = 0.0
    p, _ = solve("zero", _bundle(tmp_path / "zero.h5", rows))
    _refused(p, "cc_pair_normalize", "R0001/DISP component 1", "R0002/DISP component 1",
             "is zero")
    # Weighted zero throughout it is in no J, and the run goes on: the same J
    # as without the pair's observation mattering at all.
    weight = np.ones_like(rows)
    weight[1] = 0.0
    p, j_muted = solve("muted", _bundle(tmp_path / "muted.h5", rows, weight=weight))
    _ok(p)
    p, j_ref = solve("muted_ref", _bundle(tmp_path / "muted_ref.h5", _rows(), weight=weight))
    _ok(p)
    assert j_muted > 0.0
    assert j_muted == pytest.approx(j_ref, rel=rerun_rtol)


def test_a_pair_with_a_silent_synthetic_is_left_out_with_a_warning(solve, tmp_path,
                                                                    rerun_rtol) -> None:
    """Pair (0, 2) weighted at its three most negative lags only, -(NT-1) dt
    and the two after: C[L] = dt sum_n u_A[n] u_B[n + L] reads R0002's first
    three samples there, before anything has reached it (600 m from the
    source over 100 m elements), so the synthetic is exactly zero where it
    counts. It is in no J -- the run's J is that of the other two pairs -- and
    the run says so once."""
    rows = _rows()
    rows[0, :3] = 1e-12
    weight = np.ones_like(rows)
    weight[0] = 0.0
    weight[0, :3] = 1.0
    p, j = solve("silent", _bundle(tmp_path / "silent.h5", rows, weight=weight),
                 mode="inversion")
    _ok(p)
    text = p.stdout + p.stderr
    assert text.count("WARNING: inversion.cc_pair_normalize: 1 pair(s)") == 1, text[-3000:]
    weight[0] = 0.0
    p, j_without = solve("without", _bundle(tmp_path / "without.h5", rows, weight=weight),
                         mode="inversion")
    _ok(p)
    assert "cc_pair_normalize: " not in p.stdout + p.stderr
    assert j_without > 0.0
    assert j == pytest.approx(j_without, rel=rerun_rtol)
