# SPDX-License-Identifier: GPL-3.0-or-later
"""3D anisotropic elastic waveforms against SPECFEM3D.

A homogeneous tilted transversely isotropic medium -- Thomsen eps = 0.15,
delta = 0.05, gamma = 0.1 about an axis tilted 40 degrees from the vertical
and turned 25 degrees in azimuth, so all 21 moduli are non-zero -- a vertical
force at the centre of a 6 km cube and eight stations 800 m from it in eight
directions (the axes, three diagonals and an oblique one). The record ends
before anything returns from the faces, so the two codes' boundaries do not
enter.

`specfem3d_tti/ref/` holds SPECFEM3D Cartesian's displacement (devel
7e77ed7, set up as in `specfem3d_tti/specfem_DATA/parameters.md`): the same 40^3 mesh
(regular, meshfem3D), NGLL 5, the same dt and Ricker, its t0 = 1.2 / f0
matched by the delay here, so samples pair by index. SPECFEM3D has no input
for a general constant tensor, so its anisotropic materials were made to read
the 21 moduli from `aniso_cij.txt`; the frames are the same
(x = E, y = N, z = up).

The isotropic tensor in the same setup agrees to 0.51% (worst channel), so
that is the discretisation's floor here; the tilted medium comes in at
0.49%.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

DATA_DIR = Path(__file__).parent / "specfem3d_tti"
STATIONS = [f"S{i:02d}" for i in range(8)]
L2_TOL = 0.015


@pytest.fixture(scope="module")
def results(tmp_path_factory, build_dir, find_binary, mpi_cmd, np_procs, device_type,
            request):
    work = tmp_path_factory.mktemp("aniso_vs_specfem3d")
    cfg = yaml.safe_load((DATA_DIR / "config.yaml").read_text())
    cfg["device"] = {"type": device_type}
    (work / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(np_procs), str(find_binary(build_dir, "semsws")),
                        "--config", "config.yaml"], capture_output=True, text=True,
                       timeout=sim_timeout(1800), cwd=work)
    assert p.returncode == 0, f"semsws failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    yield work / "results"
    if not request.config.getoption("--keep-results"):
        shutil.rmtree(work, ignore_errors=True)


def _sem(outdir: Path, station: str, comp: str) -> np.ndarray:
    (path,) = sorted(outdir.glob(f"{station}_{comp}_*.d"))
    return np.loadtxt(path)[:, 1]


def _ref(station: str, comp: str) -> np.ndarray:
    return np.loadtxt(DATA_DIR / "ref" / f"AA.{station}.FX{comp.upper()}.semd")[:, 1]


@pytest.mark.parametrize("station", STATIONS)
def test_station_matches_specfem3d(results, station: str) -> None:
    """All three components, each against the largest of the station's
    reference norms: a component near a nodal direction is measured on the
    station's scale, not on its own small one."""
    comps = ("x", "y", "z")
    ref = {c: _ref(station, c) for c in comps}
    sem = {c: _sem(results, station, c) for c in comps}
    n = min(len(ref["x"]), len(sem["x"]))
    scale = max(np.linalg.norm(ref[c][:n]) for c in comps)
    for c in comps:
        err = np.linalg.norm(sem[c][:n] - ref[c][:n]) / scale
        print(f"\n{station} {c}: L2 {err:.4f}")
        assert err < L2_TOL, (station, c, err)
