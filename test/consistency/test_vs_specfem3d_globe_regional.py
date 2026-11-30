# SPDX-License-Identifier: GPL-3.0-or-later
"""A regional chunk against SPECFEM3D_GLOBE: isotropic PREM, then a local
azimuthally anisotropic mantle.

One chunk 20 degrees wide centred on 38N 141E and cut at 400 km, a moment
tensor at 30 km under (38.3N, 141.3E), five stations 2-4 degrees away, the
displacement in Z/N/E. Both codes with no ocean, crustal variation,
ellipticity, gravity, rotation or attenuation, and free outer faces.

1. PREM (`radial_1d`). SPECFEM3D_GLOBE v8.1.0 (b6fa4b6), NEX 96, set up as in
   `specfem3d_globe_regional/parameters.md`; here n_along 64.
2. A homogeneous mantle with Montagner-Nataf terms in each point's local
   (east, north, up) frame -- a c f l n with 2psi bc bs gc gs and 4psi ec --
   which moves the records by 9-33%. SPECFEM3D_GLOBE has no input for a
   constant local tensor, so it was given a model that reads its 21 moduli from
   `semsws_local_aniso.txt` -- written from the same terms by this repo's
   own definition -- and turns them into its global frame point by point.
   Nothing on this side is adapted to SPECFEM's conventions.

SPECFEM's source is its quasi-Heaviside moment, 0.5 (1 + erf(t / (hdur /
1.628))) with hdur 10 s, given here as an external wavelet centred at 15 s,
so the two records pair with SPECFEM's time + 15 s. Both are low-passed at
0.04 Hz (4-pole Butterworth, zero phase) and every component is measured
against its station's largest reference norm. Worst: PREM 0.11%, the
anisotropic mantle 0.24% (at 0.06 Hz 0.37% and 0.38%).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
signal = pytest.importorskip("scipy.signal")

from conftest import binary_in, sim_timeout, solver_argv  # noqa: E402

DATA = Path(__file__).parent / "specfem3d_globe_regional"
STATIONS = [f"S0{i}" for i in range(1, 6)]
TC = 15.0          # semsws' clock at SPECFEM's origin time
FMAX = 0.04        # low-pass [Hz]
L2_TOL = 0.01


@pytest.fixture(scope="module")
def chunk(build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("globe_regional")
    shutil.copy(DATA / "mesh.yaml", work / "mesh.yaml")
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"), "--config",
                                     "mesh.yaml"),
                         capture_output=True, text=True, timeout=sim_timeout(1800), cwd=work)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    return work


def _run(chunk: Path, executable: Path, mpi_cmd: str, np_procs: int, case: str) -> Path:
    work = chunk / case
    if (work / "results").exists():
        return work / "results"
    work.mkdir()
    for f in chunk.glob("chunk.mesh*"):
        (work / f.name).symlink_to(f)
    shutil.copy(DATA / f"config_{case}.yaml", work / "semsws.yaml")
    shutil.copy(DATA / "stf.txt", work / "stf.txt")
    (work / "results").mkdir()
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(np_procs), str(executable), "--config", "semsws.yaml"],
                       capture_output=True, text=True, timeout=sim_timeout(3600), cwd=work)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return work / "results"


def _compare(results: Path, ref: Path, station: str) -> list[float]:
    (path,) = sorted(results.rglob("seis*.h5"))[-1:]
    from semsws_driver.io.observation import read_records
    with h5py.File(path, "r") as f:
        (shot,) = list(f["shots"])
    rec = read_records(path, int(shot))
    (name,) = [n for n in rec.names if n.startswith(station)]
    mine = np.asarray(rec.record(name, "DISP"), dtype=np.float64)    # Z N E (output.frame zne)
    dt = 0.1
    t = np.arange(-10.0, 230.0, dt)
    sos = signal.butter(4, FMAX, fs=1.0 / dt, output="sos")
    ts = np.arange(mine.shape[1]) * dt - TC
    pairs = []
    for c, comp in enumerate("ZNE"):
        (fref,) = sorted(ref.glob(f"XX.{station}.?X{comp}.sem.ascii"))
        a = np.loadtxt(fref)
        pairs.append((signal.sosfiltfilt(sos, np.interp(t, ts, mine[c])),
                      signal.sosfiltfilt(sos, np.interp(t, a[:, 0], a[:, 1]))))
    scale = max(np.linalg.norm(r) for _, r in pairs)
    return [float(np.linalg.norm(s - r) / scale) for s, r in pairs]


@pytest.mark.parametrize("case", ["prem", "aniso"])
@pytest.mark.parametrize("station", STATIONS)
def test_station_matches_specfem3d_globe(chunk, executable, mpi_cmd, np_procs, case,
                                         station) -> None:
    results = _run(chunk, executable, mpi_cmd, np_procs, case)
    err = _compare(results, DATA / f"ref_{case}", station)
    print(f"\n{case} {station}: L2 Z {err[0]:.4f} N {err[1]:.4f} E {err[2]:.4f}")
    assert max(err) < L2_TOL, err
