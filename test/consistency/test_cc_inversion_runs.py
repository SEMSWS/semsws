# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end `mode: inversion` with `misfit_type: cc_pair`.

The unit tests pin the pieces — the correlation core, the reader, the misfit,
the adjoint kernels — each against a closed-form expectation. This one checks
that the pieces are wired together: the solver reads a CC bundle whose
receivers carry no traces at all, runs a forward sweep, builds paired adjoint
sources at both ends of each measurement, back-propagates, and writes a
sensitivity kernel.

It deliberately does not check the kernel's values. That is S6's finite-
difference gradient test, which is the only thing that can.

The observed CC is all zeros, so the residual is the whole modelled
correlation and the misfit must come out strictly positive. That matters: with
a degenerate observation the adjoint source would be identically zero and "it
ran" would prove nothing. The degenerate direction is covered at unit level by
cc_misfit_test, which can compare against a closed form.

Run at one and two ranks. Two is not redundant here — a measurement whose two
stations land on different ranks is the case where the traces must come from
AllgatherTraces and each kernel must be built on its own station's owner.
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

NT = 400
DT = 5e-4
SPACE_DIM = 2
SHOT_ID = 0
# Two stations, correlated on both components, plus one cross-component pair.
STATIONS = {"R0001": (900.0, 1000.0), "R0002": (1300.0, 1000.0)}
ENDPOINTS = [("R0001", 0), ("R0001", 1), ("R0002", 0), ("R0002", 1)]
PAIRS = [(0, 2), (1, 3), (0, 3)]


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


def _write_bundle(path: Path, cc_rows: np.ndarray) -> None:
    """A cc_pair file: the source, the stations with no records -- a CC file
    must run exactly like this -- and the observed correlations."""
    ref = [(e[0], "VEL", "xyz"[e[1]]) for e in ENDPOINTS]
    write_observation(path, dt=DT, nt=NT, dim=SPACE_DIM, shot_id=SHOT_ID,
                      sources=[{"type": "force", "position": (700.0, 1000.0), "f": (0.0, -1.0),
                                "stf": 1e9 * _ricker(NT, DT, 20.0, 0.06)}],
                      stations=STATIONS,
                      cc=([(ref[a], ref[b]) for a, b in PAIRS], np.asarray(cc_rows, float),
                          -(NT - 1) * DT))


def _config(tmp: Path, bundle: Path, outdir: Path, kernel_dir: Path,
            device: str) -> Path:
    cfg = {
        "name": "cc inversion smoke",
        "simulation": {
            "dimension": 2,
            "order": 3,
            "dt": DT,
            "mode": "inversion",
            "directory": str(outdir),
            "log_interval": 100000,
        },
        "mesh": {
            "type": "internal",
            "origin": [0.0, 0.0],
            "size": [2000.0, 2000.0],
            "elements": [20, 20],
            "max_freq": 25.0,
            "ppw": 3.0,
        },
        "material": {
            "type": "isotropic_elastic",
            "format": "constant",
            "vp": 3000.0,
            "vs": 1732.0,
            "rho": 2500.0,
            "attenuation": {"enabled": False},
        },
        "boundary": {"absorbing": {"sides": [], "thickness": 200.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
        "inversion": {
            "misfit_type": "cc_pair",
            "kernel_directory": str(kernel_dir),
            "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
        },
    }
    p = tmp / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _run(executable: Path, cfg: Path, mpi_cmd: str, np_: int) -> subprocess.CompletedProcess:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH; pass --mpi-cmd or add it")
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(executable), "--config", str(cfg)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))


@pytest.mark.parametrize("nprocs", [1, 2], ids=["np1", "np2"])
def test_cc_inversion_runs_and_writes_kernel(tmp_path, executable, mpi_cmd,
                                             device_type, nprocs):
    n_lag = 2 * NT - 1
    cc_rows = np.zeros((len(PAIRS), n_lag), dtype=np.float32)

    bundle = tmp_path / "bundle.h5"
    _write_bundle(bundle, cc_rows)
    outdir = tmp_path / "out"
    kernel_dir = tmp_path / "kernels"
    outdir.mkdir()
    kernel_dir.mkdir()
    cfg = _config(tmp_path, bundle, outdir, kernel_dir, device_type)

    res = _run(executable, cfg, mpi_cmd, nprocs)
    if res.returncode != 0:
        pytest.fail("solver failed:\n" + res.stdout[-3000:] + "\n" +
                    res.stderr[-3000:])

    misfit_file = kernel_dir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert misfit_file.exists(), f"no misfit file; ls={list(kernel_dir.iterdir())}"
    misfit = float(misfit_file.read_text().strip())
    # Observed CC of zero against a real wavefield: the residual is the whole
    # modelled correlation, so J must be strictly positive. A zero here would
    # mean the adjoint source was zero and "it ran" proved nothing.
    assert misfit > 0.0, f"expected a positive misfit, got {misfit}"

    # `.bp` only. The forward sweep writes its synthetics into this same
    # directory as `synthetic_shotNNNN.h5` before any kernel is saved, so a
    # filter that accepted `.h5` was satisfied whether or not `kernel_->Save`
    # produced anything -- the half of this module's docstring about writing a
    # sensitivity kernel was not checked at all.
    kernels = [p for p in kernel_dir.iterdir() if p.suffix == ".bp"]
    assert kernels, (
        f"inversion completed but wrote no kernel; kernel_dir contains "
        f"{[p.name for p in kernel_dir.iterdir()]}"
    )

    # And a kernel of zeros is a file, not a gradient. `<k, k>` is the cheapest
    # statement that it carries something; the values themselves are S6's
    # finite-difference test, as the docstring says.
    for kernel in kernels:
        out = kernel_dir / f"dot_{kernel.name}.txt"
        cmd = [mpi_cmd, "-np", str(nprocs)] + [
            str(_tool(executable, "field_dot")), "--config", str(cfg),
            "--a", str(kernel), "--b", str(kernel), "--output", str(out)]
        dot_run = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=sim_timeout(900))
        if dot_run.returncode != 0:
            pytest.fail(f"field_dot failed on {kernel.name}:\n"
                        f"{dot_run.stdout[-2000:]}\n{dot_run.stderr[-2000:]}")
        line = next(ln for ln in out.read_text().splitlines()
                    if ln.startswith("DOT="))
        dot = float(line.split("=", 1)[1])
        print(f"{kernel.name}: <k,k> = {dot:.6e}")
        assert dot > 0.0, f"{kernel.name} is identically zero"
