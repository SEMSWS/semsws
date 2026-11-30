# SPDX-License-Identifier: GPL-3.0-or-later
"""A coupled run reads a water pressure source's STF as a single-domain one does.

The fluid is solved in phi with the pressure recorded as P = -d^2 phi/dt^2, so
a pressure wavelet has to be turned into a phi source, \\int\\int (-stf) dt dt.
A single-domain acoustic run does that in the modes that run the adjoint --
the FWI driver hands their STF over as a plain pressure wavelet -- and as
`sources.phi_integrate` says when it is given
(YamlConfig::PhiIntegratesPressureSources). The coupled facade did neither: it
never integrated, and dropped the key without a word, so a coupled inversion
read the driver's wavelet as the phi source, a 1/omega^2 filter away from the
pressure it stood for (test_source_mode_consistency measures what that does to
a single-domain inversion).

Three runs of one water-over-rock box with a pressure source in the water:

1. `forward`, the STF as given;
2. `forward` with `sources.phi_integrate: true`, which has to differ from 1;
3. `misfit_only` against 2's pressure traces, which has to report a misfit at
   the arithmetic's floor -- the inversion's synthetics are 2's -- and, against
   1's, a misfit at the data's own energy.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conftest import write_observation, sim_timeout
from mesher_probe import fluid_over_solid

DT, NT = 2.0e-4, 600
FREQ, DELAY = 10.0, 0.1
LX, LZ = 1200.0, 800.0
SOURCE_XY = (610.0, 210.0)                      # in the water (z < LZ / 2)
STATIONS = [(310.0, 110.0), (890.0, 290.0)]    # PS, in the water too


def _ricker(n: int) -> np.ndarray:
    t = np.arange(n) * DT - DELAY
    a = (np.pi * FREQ * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path: Path, observed: dict[str, np.ndarray] | None = None) -> None:
    names = [f"R{i + 1:04d}" for i in range(len(STATIONS))]
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "pressure", "position": SOURCE_XY,
                                "stf": 1.0e6 * _ricker(NT)}],
                      stations=dict(zip(names, STATIONS)),
                      data=None if observed is None else {n: {"PS": observed[n]} for n in names})


def _yaml(path: Path, mode: str, phi_integrate: bool | None = None) -> None:
    extra = ""
    if mode == "misfit_only":
        extra = ("inversion:\n  misfit_type: l2_waveform\n  kernel_directory: ./k\n"
                 "  checkpoints:\n    n_checkpoints: 10\n")
    key = "" if phi_integrate is None else f"  phi_integrate: {str(phi_integrate).lower()}\n"
    path.write_text(textwrap.dedent(f"""\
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
          max_freq: 20.0
          ppw: 2.0
        material:
          type: coupled
          fluid:
            attribute: 1
            type: isotropic_acoustic
            format: constant
            vp: 1500.0
            rho: 1000.0
          solid:
            attribute: 2
            type: isotropic_elastic
            format: constant
            vp: 3000.0
            vs: 1732.0
            rho: 2500.0
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: [outer]
        receivers:
          type: [PS]
          output:
            formats: [hdf5]
            filename: seismograms
        device:
          type: cpu
        sources:
          file: bundle.h5
          shot_id: 0
        """) + key + extra)


def _pressure(run: Path) -> dict[str, np.ndarray]:
    from semsws_driver.io.observation import read_records
    (path,) = sorted((run / "out").glob("seismograms_fluid*.h5"))
    rec = read_records(path)
    return {n: np.asarray(v, dtype=np.float64).reshape(-1) for (n, c, k), v in rec.data.items()
            if k == "PS"}


@pytest.fixture(scope="module")
def runs(tmp_path_factory, build_dir, find_binary, mpi_cmd, request):
    exe = find_binary(build_dir, "semsws")
    np_procs = int(request.config.getoption("--np"))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    work = tmp_path_factory.mktemp("coupled_phi_integrate")
    mesh = fluid_over_solid(build_dir, work, "phi", lx=LX, ly=None, lz=LZ,
                            nx=12, ny=None, nz_half=4)

    def run(name: str, mode: str, phi=None, observed=None) -> Path:
        d = work / name
        (d / "out").mkdir(parents=True)
        (d / "k").mkdir()
        (d / "probe.msh").symlink_to(mesh)
        _bundle(d / "bundle.h5", observed)
        _yaml(d / "run.yaml", mode, phi)
        proc = subprocess.run([*launch, str(np_procs), str(exe), "--config", "run.yaml"],
                              cwd=d, capture_output=True, text=True,
                              timeout=sim_timeout(300))
        assert proc.returncode == 0, f"{name}:\n{proc.stdout}\n{proc.stderr}"
        return d

    plain = _pressure(run("forward_plain", "forward"))
    phi = _pressure(run("forward_phi", "forward", phi=True))

    def misfit(d: Path) -> float:
        return float((d / "k" / "misfit_shot0000.txt").read_text().split()[0])

    energy = {tag: 0.5 * DT * sum(float(np.sum(v ** 2)) for v in obs.values())
              for tag, obs in (("plain", plain), ("phi", phi))}
    return {
        "plain": plain, "phi": phi, "energy": energy,
        "misfit_phi": misfit(run("misfit_phi", "misfit_only", observed=phi)),
        "misfit_plain": misfit(run("misfit_plain", "misfit_only", observed=plain)),
    }


def test_the_key_is_honoured_in_a_forward_run(runs):
    """`sources.phi_integrate: true` changes what the water's source
    injects, so the two runs differ."""
    for name in runs["plain"]:
        a, b = runs["plain"][name], runs["phi"][name]
        assert np.max(np.abs(a)) > 0.0 and np.max(np.abs(b)) > 0.0
        assert not np.allclose(a, b, rtol=1e-3, atol=0.0), (
            f"{name}: the phi-integrated run records what the plain one does")


def test_misfit_only_integrates_the_pressure_source(runs, same_answer_rtol):
    """misfit_only reads its STF as the single-domain inversion does: against
    the phi-integrated forward run it closes, against the plain one it sits at
    the data's own energy. Floor as in test_source_mode_consistency: the
    observed traces are float32."""
    tol = 100.0 * max(2.0 ** -23, same_answer_rtol) ** 2
    rel_phi = runs["misfit_phi"] / runs["energy"]["phi"]
    rel_plain = runs["misfit_plain"] / runs["energy"]["plain"]
    print(f"\nmisfit/energy: against phi {rel_phi:.3e}, against plain {rel_plain:.3e}, "
          f"tol {tol:.3e}")
    assert rel_phi < tol, (
        f"a coupled misfit_only run does not reproduce the phi-integrated forward "
        f"run: misfit is {rel_phi:.3e} of the data energy")
    assert rel_plain > 1e6 * tol, (
        f"a coupled misfit_only run reproduces the un-integrated forward run "
        f"({rel_plain:.3e} of the data energy): its pressure source is not "
        f"phi-integrated")
