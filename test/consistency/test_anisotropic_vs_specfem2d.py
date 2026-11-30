# SPDX-License-Identifier: GPL-3.0-or-later
"""2D anisotropic elastic waveforms against SPECFEM2D.

A homogeneous tilted transversely isotropic medium (Thomsen eps = 0.15,
delta = 0.05 about an axis tilted 30 degrees, so c15 and c35 are non-zero),
a vertical force at the centre of an 8 km box and six stations on a circle
of 800 m at 0, 30, ..., 150 degrees, where the anisotropy makes the arrivals
differ by direction. The record ends before anything returns from the
edges, so the two codes' boundary conditions do not enter.

`specfem2d_tti/ref/` holds SPECFEM2D's displacement (devel 47b2b79, set up
as in `specfem2d_tti/specfem_DATA/parameters.md`): the same 80 x 80 mesh, NGLL 5, the
same dt and the same Ricker, its t0 = 1.2 / f0 matched by the delay here, so
samples pair by index. SPECFEM2D's z is the mesh's y; its upward force
(anglesource 0) is direction (0, 1).

The isotropic tensor in the same setup agrees to 0.24% (worst channel), so
that is the discretisation's own floor here; the tilted medium comes in at
the same level.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

DATA_DIR = Path(__file__).parent / "specfem2d_tti"
STATIONS = [f"S{i:02d}" for i in range(6)]
L2_TOL = 0.01


@pytest.fixture(scope="module")
def results(tmp_path_factory, build_dir, find_binary, mpi_cmd, np_procs, device_type,
            request):
    work = tmp_path_factory.mktemp("aniso_vs_specfem2d")
    cfg = yaml.safe_load((DATA_DIR / "config.yaml").read_text())
    cfg["device"] = {"type": device_type}
    (work / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, "semsws")),
                        "--config", "config.yaml"], capture_output=True, text=True,
                       timeout=sim_timeout(600), cwd=work)
    assert p.returncode == 0, f"semsws failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    yield work / "results"
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _sem(outdir: Path, station: str, comp: str) -> np.ndarray:
    (path,) = sorted(outdir.glob(f"{station}_{comp}_*.d"))
    return np.loadtxt(path)[:, 1]


def _ref(station: str, comp: str) -> np.ndarray:
    axis = {"x": "X", "y": "Z"}[comp]
    return np.loadtxt(DATA_DIR / "ref" / f"AA.{station}.FX{axis}.semd")[:, 1]


@pytest.mark.parametrize("station", STATIONS)
def test_station_matches_specfem2d(results, station: str) -> None:
    """Both components, each against the larger of the station's two
    reference norms: a component near a nodal direction is measured on the
    station's scale, not on its own small one."""
    ref = {c: _ref(station, c) for c in ("x", "y")}
    sem = {c: _sem(results, station, c) for c in ("x", "y")}
    n = min(len(ref["x"]), len(sem["x"]))
    scale = max(np.linalg.norm(ref[c][:n]) for c in ("x", "y"))
    for c in ("x", "y"):
        err = np.linalg.norm(sem[c][:n] - ref[c][:n]) / scale
        print(f"\n{station} {c}: L2 {err:.4f}")
        assert err < L2_TOL, (station, c, err)
