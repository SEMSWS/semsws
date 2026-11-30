# SPDX-License-Identifier: GPL-3.0-or-later
"""The two simulation modes read the same STF array differently.

`SimulationFacadeSetup::SetupSourcesFromConfig` double-integrates an acoustic
source time function in `inversion` and `misfit_only`, and injects it as given
in a pure forward run:

    const bool phi_integrate =
        (sim_mode == "inversion" || sim_mode == "misfit_only");

That is deliberate, and documented where it stands: the solve is in phi with
the pressure recorded as P = -d^2 phi/dt^2, the FWI driver hands over a plain
pressure wavelet, and somebody has to turn it into a phi source. The driver
stopped pre-integrating, so the solver does it -- but only in the two modes the
driver drives. A forward run is left alone, because a forward run's STF comes
from a config somebody wrote and means what it says.

The trap is in how synthetic examples are built. Every one of them generates
its observed data with `mode: forward` and then inverts with `mode: inversion`,
handing the *same* STF array to both. The two runs then differ by exactly that
double integral, which is a 1/omega^2 filter: measured on a 4 Hz Ricker,
|synthetic| / |observed| followed 1/omega^2 with a fitted log-log slope of
-1.98, a factor of about 1000 at the peak frequency. No model update can
recover a factor of a thousand in amplitude, and nothing in the run says so --
the FWI misfit sat at 0.06% total reduction over twelve iterations with every
line search accepted at alpha 1.0.

It stayed invisible because a double integral is a linear filter, and the
Wiener STF estimate in `source_inversion` absorbs a linear filter in a single
round. Every example in the tree inverts the source, so every example quietly
repaired its own observed data. The defect surfaced the first time a run turned
source inversion off.

So the invariant is asserted directly, as the equality the examples assume and
do not check:

    a `mode: misfit_only` run whose observed data is the output of a
    `mode: forward` run of the SAME model, with the STF pre-integrated for the
    forward run, must report a misfit of essentially zero.

`test_phi_convention_is_consistent_across_modes` is that. It is not enough on
its own: a change that made both modes integrate, or neither, would leave it
passing while saying nothing, because then the un-integrated STF would be the
consistent pair. `test_unintegrated_observed_data_is_detected` reproduces the
defect -- observed data from a forward run with the plain STF -- and applies
the SAME criterion to it, requiring it to fail by a wide margin. Measured at
this configuration: the consistent pair leaves 7.1e-16 of the data's energy in
the residual, the defect pair leaves 9.979e-01 of it. Fifteen orders of
magnitude apart, against a tolerance of 1.4e-12. The two tests together pin
the convention rather than either side of it.

The phi integration is reproduced here in numpy and has to match the solver's
own arithmetic: `SourceTimeFunction::ApplyPhiIntegration` negates, takes the
mean off (`Demean`), then applies `CumTrapz` twice, all in double whatever
`real_t` is. See `_phi_integrate` below; a cumulative trapezoid that started at
the wrong sample, or a mean taken off an integral instead of the input, would
leave a residual this test reads as a defect.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import make_observation, sim_timeout  # noqa: E402

SHOT_ID = 0
SPACE_DIM = 2

# 0.8 s at 1 ms. dt is well inside the CFL limit for 200 m elements at order 3
# in a 3 km/s medium -- the solver's own CFL check passes it -- and the record
# covers the 4 Hz wavelet (delay 1.2/f0) plus every arrival: the farthest
# station is 600 m out, 0.2 s of travel. Small on purpose: the mesh is 961
# DOFs and the four runs below take about half a second between them.
NT = 800
DT = 1.0e-3

VP0, RHO0 = 3000.0, 2500.0

MESH_ORIGIN = (0.0, 0.0)
MESH_SIZE = (2000.0, 2000.0)
MESH_ELEMENTS = (10, 10)
ORDER = 3
MAX_FREQ = 10.0

# Source and stations sit off the element boundaries on purpose. Elements are
# 200 m, so a source at (700, 1000) lands on an element face and the setup
# nudges it inward by up to 0.2 m with a warning. The nudge is position-based
# and identical in both modes, so it would not break the comparison -- but a
# check on how the STF is read should not carry a second, unrelated adjustment
# in its geometry.
SRC_POS = (710.0, 1010.0)

# 4 Hz is the frequency the defect was measured at, and the one the factor of
# a thousand in the module docstring belongs to. The amplitude is arbitrary --
# both assertions are ratios against the data's own energy -- but it is kept at
# the 1e9 the other bundle-writing modules in this directory use.
SRC_F0 = 4.0
SRC_T0 = 0.3
SRC_AMP = 1e9

STATIONS = {
    "R0001": (910.0, 1010.0),
    "R0002": (1110.0, 1010.0),
    "R0003": (1310.0, 1010.0),
}


def _ricker(nt: int, dt: float, f0: float, t0: float) -> np.ndarray:
    t = np.arange(nt, dtype=np.float64) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1.0 - 2.0 * a) * np.exp(-a)).astype(np.float64)


# ---------------------------------------------------------------------------
# The solver's phi integration, in numpy
# ---------------------------------------------------------------------------
#
# Transcribed from src/srcrecv/source/SourceTimeFunction.cpp: CumTrapz (~144),
# DetrendLinear (~153), ApplyPhiIntegration (~169). Kept as three functions
# with the same names and the same order of operations, so a change on the C++
# side can be diffed against this one by eye.


def _cumtrapz(x: np.ndarray, dt: float) -> np.ndarray:
    """out[0] = 0, out[k] = out[k-1] + dt/2 * (x[k] + x[k-1])."""
    out = np.zeros_like(x, dtype=np.float64)
    out[1:] = np.cumsum(0.5 * dt * (x[1:] + x[:-1]))
    return out


def _phi_integrate(stf: np.ndarray, dt: float) -> np.ndarray:
    """phi = \\int\\int (-stf) dt dt of the demeaned input.

    Nothing is taken off the integrals: a least-squares line removed from
    each (the arithmetic before) is not zero for a Ricker, whose first
    integral is odd about its centre, and started the phi-source at -10 % of
    its peak at t = 0 (semsws test/unit/phi_integration_test.cpp).
    """
    x = -np.asarray(stf, dtype=np.float64)
    x = x - x.sum() / x.size
    return _cumtrapz(_cumtrapz(x, dt), dt)


# ---------------------------------------------------------------------------
# Bundle and config
# ---------------------------------------------------------------------------


def _write_bundle(path: Path, stf: np.ndarray,
                  observed: dict[str, np.ndarray] | None = None, *,
                  executable: Path, config: Path) -> None:
    """An observation file: one shot, one pressure source carrying `stf`, and
    the three stations.

    `observed` fills each station's PS record, which is what a `misfit_only`
    run differences against. Without it the file is source-and-geometry only,
    which is all a forward run reads.
    """
    from semsws_driver.io.observation import Observation, Source, Station
    obs = Observation(dt=DT, n_samples=NT, space_dim=SPACE_DIM)
    for name, pos in STATIONS.items():
        obs.add_station(Station(name, tuple(pos)))
    shot = obs.add_shot(SHOT_ID, [Source.pressure(tuple(SRC_POS), stf=np.asarray(stf, float))])
    if observed is not None:
        for name in STATIONS:
            shot.add_data(name, "PS", observed[name])
    make_observation(executable, config, obs, path)


def _config(path: Path, bundle: Path, outdir: Path, mode: str, device: str,
            kernel_dir: Path | None = None) -> Path:
    """One config for all three modes; `mode` is the only thing under test.

    Everything else is held fixed on purpose -- same mesh, same constant
    model, same dt, same source position -- so the only thing that can move
    the misfit is how the STF was read.
    """
    cfg = {
        "name": "source mode consistency",
        "simulation": {
            "dimension": 2,
            "order": ORDER,
            "dt": DT,
            "mode": mode,
            "directory": str(outdir),
            "log_interval": 100000,
        },
        "mesh": {
            "type": "internal",
            "origin": list(MESH_ORIGIN),
            "size": list(MESH_SIZE),
            "elements": list(MESH_ELEMENTS),
            "max_freq": MAX_FREQ,
            "ppw": 3.0,
        },
        "material": {
            "type": "isotropic_acoustic",
            "format": "constant",
            "vp": VP0,
            "rho": RHO0,
        },
        # No sponge: a reflection off a hard wall is in both runs identically,
        # and leaving the boundary alone keeps one more thing out of the
        # comparison.
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0,
                                   "alpha": 0.0},
                     "dirichlet": []},
        "device": {"type": device},
        "sources": {"file": str(bundle), "shot_id": SHOT_ID},
    }
    if mode == "forward":
        cfg["receivers"] = {
            "output": {"formats": ["hdf5"], "filename": "seismograms"},
            "type": ["PS"],
            "list": [{"name": n, "location": list(p)}
                     for n, p in STATIONS.items()],
        }
    else:
        cfg["inversion"] = {
            "misfit_type": "l2_waveform",
            "kernel_directory": str(kernel_dir),
            "checkpoints": {"n_checkpoints": 5, "storage": "memory"},
            # Off, so the data weight is exactly 1 and the energy scale this
            # test divides by is the plain 0.5 * sum(obs^2) * dt rather than a
            # second copy of TaperWindow living here.
            "adjoint_taper": {"enabled": False},
        }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH; pass --mpi-cmd or add it")
    cmd = [mpi_cmd, "-np", str(np_), str(exe)] + args
    r = subprocess.run(cmd, capture_output=True, text=True,
                       timeout=sim_timeout(900))
    if r.returncode != 0:
        pytest.fail(f"{exe.name} ({' '.join(args)}) failed:\n"
                    f"{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def _read_forward_traces(outdir: Path) -> dict[str, np.ndarray]:
    """The PS record of each station, out of the forward run's HDF5 output.

    The records are float32 whatever `real_t` is (ReceiverIO.cpp), so this is
    where the comparison loses its digits -- see `_misfit_rtol`.
    """
    from semsws_driver.io.observation import read_records
    hits = sorted(outdir.rglob("*.h5"))
    assert hits, f"no HDF5 receiver output under {outdir}"
    rec = read_records(hits[-1], SHOT_ID)
    out: dict[str, np.ndarray] = {}
    for name in STATIONS:
        out[name] = np.asarray(rec.record(name, "PS"), dtype=np.float64)
        assert out[name].size == NT, (
            f"{name} holds {out[name].size} samples, expected {NT}")
    return out


def _misfit(kernel_dir: Path) -> float:
    f = kernel_dir / f"misfit_shot{SHOT_ID:04d}.txt"
    assert f.exists(), f"no misfit file; ls={[p.name for p in kernel_dir.iterdir()]}"
    return float(f.read_text().strip())


def _misfit_rtol(same_answer_rtol: float) -> float:
    """How small `misfit / data energy` has to be for two runs to agree.

    The misfit is quadratic in a relative trace error, so the tolerance on
    misfit/scale is the square of the tolerance on amplitude.

    Two things set the amplitude floor, and the larger wins:

    - The observed traces round-trip through the HDF5 observed schema, which
      is float32 whatever `real_t` is (`ReceiverIO.cpp` says so outright). One
      ulp there is 2^-23 = 1.2e-7 relative, and that is a floor no build gets
      under. In a double build it is the only term that matters: the phi array
      built in numpy here differs from the C++ one by a few ulp of double, and
      the two solves then reproduce each other to the last few digits.
    - `same_answer_rtol`, this suite's measured answer for how close two routes
      to one computation come -- 1e-9 in double, 1e-5 in single, where the
      traces themselves are propagated in floats and the float32 storage stops
      being the binding constraint.

    Squared, that is 1.4e-14 in double and 1e-10 in single. The factor of 100
    is for the accumulation: the floor is per sample and the misfit sums
    NT * n_recv = 2400 of them, so a worst case where every sample's error
    lands at a full ulp and none of it cancels sits a few thousand times above
    the independent-error estimate. 100 covers the realistic end of that.

    Nothing here is delicate. Measured in double at this configuration the
    consistent pair reads 7.1e-16 -- a factor of 2000 inside the tolerance --
    and the defect reads 9.979e-01, a factor of 7e11 outside it.
    """
    f32_ulp = 2.0 ** -23
    return 100.0 * max(f32_ulp, same_answer_rtol) ** 2


def _energy(traces: dict[str, np.ndarray]) -> float:
    """0.5 * sum_recv sum_t obs^2 * dt -- the misfit a synthetic of zero would
    report, and so the scale the reported misfit is small or large against.

    The data weight is 1 everywhere because the end taper is off, so this is
    the same expression `AdjointSource::ComputeResidual` accumulates with the
    residual replaced by the observation.
    """
    return 0.5 * DT * sum(float(np.sum(t * t)) for t in traces.values())


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def runs(tmp_path_factory, executable, mpi_cmd, device_type, np_procs):
    """Four solver runs on one mesh and one model.

    Two forward runs generate observed data -- one from the phi-integrated
    STF, which is the consistent pair for `misfit_only`, and one from the
    plain STF, which is the defect. Two `misfit_only` runs then difference
    each against the same plain-STF bundle the FWI driver would have handed
    over.
    """
    root = tmp_path_factory.mktemp("source_mode_consistency")

    plain = SRC_AMP * _ricker(NT, DT, SRC_F0, SRC_T0)
    phi = _phi_integrate(plain, DT)

    out: dict[str, object] = {}

    # (1) and (2): the two forward runs, each with its own STF.
    for tag, stf in (("phi", phi), ("plain", plain)):
        bundle = root / f"fwd_{tag}.h5"
        odir = root / f"fwd_out_{tag}"
        odir.mkdir()
        cfg = _config(root / f"fwd_{tag}.yaml", bundle, odir, "forward",
                      device_type)
        _write_bundle(bundle, stf, executable=executable, config=cfg)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
        out[f"obs_{tag}"] = _read_forward_traces(odir)

    # (3) and (4): misfit_only against each, always from the plain STF -- the
    # solver integrates it itself.
    for tag in ("phi", "plain"):
        bundle = root / f"mis_{tag}.h5"
        kdir = root / f"kernels_{tag}"
        kdir.mkdir()
        odir = root / f"mis_out_{tag}"
        odir.mkdir()
        cfg = _config(root / f"mis_{tag}.yaml", bundle, odir, "misfit_only",
                      device_type, kdir)
        _write_bundle(bundle, plain, out[f"obs_{tag}"], executable=executable, config=cfg)
        _launch(executable, ["--config", str(cfg)], mpi_cmd, np_procs)
        out[f"misfit_{tag}"] = _misfit(kdir)
        out[f"energy_{tag}"] = _energy(out[f"obs_{tag}"])

    return out


def test_the_forward_runs_are_not_degenerate(runs):
    """Both forward runs recorded something, and they are not the same thing.

    Without this the two assertions below could both be satisfied by a dead
    source: an all-zero record makes the first misfit zero for the wrong
    reason, and the ratio of the second one undefined.
    """
    for tag in ("phi", "plain"):
        peak = max(float(np.max(np.abs(t)))
                   for t in runs[f"obs_{tag}"].values())
        assert peak > 0.0, f"the {tag} forward run recorded nothing"

    # The whole point is that these two differ, and by a lot. The forward run
    # injects whatever it is given, and P = -d^2 phi/dt^2 is read off the
    # result, so handing it the plain wavelet where a phi source belongs costs
    # two derivatives: the recorded pressure comes out omega^2 too large.
    # Measured here at 3.94e+05 in energy, 628 in amplitude -- the same
    # 1/omega^2 the defect was characterised by, at this f0 and record length.
    ratio = runs["energy_plain"] / runs["energy_phi"]
    print(f"\nforward energies: phi={runs['energy_phi']:.6e} "
          f"plain={runs['energy_plain']:.6e} ratio={ratio:.6e}")
    assert not (0.1 < ratio < 10.0), (
        f"the two forward runs carry comparable energy (ratio {ratio:.3e}); "
        f"the STF is reaching the solve the same way in both and this module "
        f"cannot tell the two conventions apart")


def test_phi_convention_is_consistent_across_modes(runs, solver_precision,
                                                   same_answer_rtol):
    """misfit_only against its own forward run, with the STF pre-integrated.

    Same mesh, same model, same dt, same source: the two runs differ only in
    the order floating-point terms are accumulated in, and in the phi
    integration being done in numpy here rather than in C++ there. Both of
    those are bounded, so the misfit has to come out at the arithmetic's floor
    and not at the data's scale.
    """
    misfit = runs["misfit_phi"]
    scale = runs["energy_phi"]
    misfit_rtol = _misfit_rtol(same_answer_rtol)

    assert scale > 0.0, "the observed data carries no energy"
    rel = misfit / scale
    print(f"\nconsistent pair ({solver_precision}): misfit={misfit:.6e} "
          f"energy={scale:.6e} rel={rel:.6e} tol={misfit_rtol:.6e}")

    assert rel < misfit_rtol, (
        f"a misfit_only run against its own forward run does not close: "
        f"J={misfit:.12e} is {rel:.6e} of the data's own energy "
        f"{scale:.12e}, against {misfit_rtol:.6e}.\n"
        f"The two modes are not reading the same STF the same way. "
        f"SimulationFacadeSetup::SetupSourcesFromConfig double-integrates in "
        f"inversion and misfit_only only; if that convention moved, the "
        f"forward run here has to be pre-integrated to match it, and "
        f"_phi_integrate has to still be SourceTimeFunction's own arithmetic."
    )


def test_unintegrated_observed_data_is_detected(runs, same_answer_rtol):
    """The same criterion, applied to the defect, has to fail by a wide margin.

    The pair here is what every synthetic example in the sibling repo builds:
    generate the observed data with `mode: forward`, invert with
    `mode: inversion`, hand the same STF array to both. The misfit it produces
    is what twelve iterations of line search could not reduce.

    It is here so that the assertion above cannot pass for the wrong reason. A
    change that made both modes integrate, or neither, would make THIS pair the
    consistent one and the other the broken one; with only the first assertion,
    that change would go through green.

    Note which way the error points, because it is not the obvious way. The
    `misfit_only` run integrates, so ITS synthetic is the weak one -- 628 times
    smaller in amplitude here -- while the observation it is differenced
    against came from a forward run that did not integrate. The residual is
    then the observation almost untouched, so the ratio approaches 1 from
    below -- measured 9.979e-01 -- rather than blowing up. That is the
    signature in a real run too: a misfit that sits at the data's own energy
    and will not move, while every line search accepts.
    """
    rel = runs["misfit_plain"] / runs["energy_plain"]
    misfit_rtol = _misfit_rtol(same_answer_rtol)
    print(f"\ndefect pair: misfit={runs['misfit_plain']:.6e} "
          f"energy={runs['energy_plain']:.6e} rel={rel:.6e} "
          f"tol={misfit_rtol:.6e}")

    # Asked for at half the data's energy: the model explains less than half
    # of what was recorded. Measured 9.979e-01, so the margin is a factor of
    # two on a quantity whose ceiling is about 1 -- and eleven orders above
    # the tolerance the consistent pair is held to, which is the comparison
    # that matters. There is no rounding story that gets a residual from
    # 7e-16 of the data energy to half of it.
    assert rel > 0.5, (
        f"the un-integrated pair leaves only {rel:.6e} of the data energy in "
        f"the residual, so the two simulation modes now treat the STF the "
        f"same way. Either the phi convention in "
        f"SimulationFacadeSetup::SetupSourcesFromConfig changed -- in which "
        f"case the consistency check in this module is now asserting the "
        f"wrong pair and must be re-derived -- or the forward run here stopped "
        f"reading the STF from the bundle at all."
    )

    # And the explicit statement of what the first test would do here: the
    # same tolerance, on the same quantity, fails on this pair by eleven
    # orders of magnitude. Without this line the two tests could drift apart
    # and each be read as checking something it does not.
    assert rel > 1e6 * misfit_rtol, (
        f"the defect pair reads {rel:.6e} against a consistency tolerance of "
        f"{misfit_rtol:.6e}; that is not a wide enough margin for the first "
        f"assertion in this module to be discriminating"
    )
