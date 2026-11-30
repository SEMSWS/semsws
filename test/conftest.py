# SPDX-License-Identifier: GPL-3.0-or-later
"""
Pytest configuration for SEMSWS waveform validation tests.

Provides fixtures and automatic test discovery for waveform comparison tests.
"""

import pytest
import resource
import os
import shutil
import subprocess
from pathlib import Path
from typing import Generator

# Add scripts to path
import sys
SCRIPT_DIR = Path(__file__).parent / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))


# No core files from the solver runs this suite starts. Many tests expect a
# refusal, which is an MPI_Abort, which on a cluster node with core dumps on
# writes one large file per rank. Children inherit the limit.
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ValueError, OSError):
    pass


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--build-dir",
        action="store",
        default=str(Path(__file__).parent.parent / "build"),
        help="Build directory containing executable"
    )
    parser.addoption(
        "--np",
        action="store",
        default="1",
        help="Number of MPI processes"
    )
    parser.addoption(
        "--threshold",
        action="store",
        default="0.05",
        help="L2 error threshold"
    )
    parser.addoption(
        "--keep-results",
        action="store_true",
        default=False,
        help="Keep simulation results after test"
    )
    parser.addoption(
        "--device",
        action="store",
        default="cpu",
        help="Device type for simulation (cpu, cuda, hip)"
    )
    parser.addoption(
        "--mpi-cmd",
        action="store",
        default="mpirun",
        help="MPI launcher command (default: mpirun, use 'srun' on Cray/SLURM systems)"
    )


    parser.addoption(
        "--scaling",
        action="store",
        default="auto",
        choices=["off", "auto"],
        help="simulation.scaling for the configs the kernel finite-difference "
             "tests write (consistency/sem_tools.scaling_mode). 'auto', the "
             "solver's default, runs them in scaled units; 'off' in SI, "
             "against the same tolerances.",
    )
    parser.addoption(
        "--precision",
        action="store",
        default="auto",
        choices=["auto", "single", "double"],
        help="Solver precision. 'auto' reads it from the MFEM the build links "
             "against, which needs a build tree; point --build-dir at an "
             "install prefix and there is no CMakeCache to read and the "
             "fallback says double. Say it outright when that is wrong -- a "
             "single build measured as double gets a step sized for sixteen "
             "digits and the finite differences come out of the noise.",
    )


@pytest.fixture(scope="session")
def build_dir(request) -> Path:
    """Build directory path."""
    return Path(request.config.getoption("--build-dir"))


@pytest.fixture(scope="session")
def solver_precision(request, build_dir: Path) -> str:
    """"single" or "double", read from the MFEM the build links against.

    A finite-difference check has to size its perturbation against the
    arithmetic it is differencing. The error is the sum of cancellation, which
    grows as eps/h, and truncation, which grows as h^2, so the usable h sits
    near eps^(1/3): about 1e-5 relative in double, about 5e-3 in single. A
    perturbation chosen for double is a hundred times too small for single and
    the difference comes out of the noise.

    Read from what the build wrote down -- `SEM_PRECISION` in its CMakeCache,
    or `precision.txt` beside it or under an install prefix's share/semsws --
    then from MFEM's config header, installed or in an MFEM build tree. If none
    of those says, the run stops and asks for --precision rather than guessing.
    """
    told = request.config.getoption("--precision")
    if told != "auto":
        return told
    found = _read_precision(build_dir)
    if found is None:
        raise pytest.UsageError(
            f"cannot tell the precision of the build in {build_dir}: no "
            "SEM_PRECISION in its CMakeCache.txt, no precision.txt, and no MFEM "
            "config header to read; pass --precision single|double")
    return found


def _read_precision(build_dir: Path) -> str | None:
    for f in (build_dir / "precision.txt",
              build_dir / "share" / "semsws" / "precision.txt"):
        if f.is_file():
            word = f.read_text().strip()
            if word in ("single", "double"):
                return word
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    mfem_dirs = []
    for line in cache.read_text().splitlines():
        if line.startswith("SEM_PRECISION:"):
            word = line.split("=", 1)[1].strip()
            if word in ("single", "double"):
                return word
        if line.startswith(("SEM_MFEM_DIR:", "MFEM_DIR:")):
            mfem_dirs.append(Path(line.split("=", 1)[1].strip()))
    for d in mfem_dirs:
        # An install's .../lib/cmake/mfem, or an MFEM build tree itself.
        for cfg in ((d.parents[2] / "include" / "mfem" / "config" / "_config.hpp")
                    if len(d.parents) > 2 else None,
                    d / "config" / "_config.hpp"):
            if cfg is not None and cfg.is_file():
                text = cfg.read_text()
                if "#define MFEM_USE_SINGLE" in text:
                    return "single"
                if "#define MFEM_USE_DOUBLE" in text:
                    return "double"
    return None


@pytest.fixture(scope="session")
def fd_bump_scale(solver_precision: str) -> float:
    """How much to widen a finite-difference perturbation for the build.

    30x in single, measured rather than derived: a sweep of the acoustic vp
    kernel at 1e-3 relative (the double-tuned value) gives 15% error, 1e-2
    gives 1.7%, 3e-2 passes the unchanged 1% tolerance and so does 5e-2, while
    1e-1 turns back up to 3.5% as truncation takes over. 3e-2 sits at the floor
    of that V. The tolerances are not relaxed for single -- they do not need to
    be once h is right.
    """
    return 30.0 if solver_precision == "single" else 1.0


@pytest.fixture(scope="session")
def fd_rtol_floor(solver_precision: str) -> float:
    """The accuracy the finite-difference reference itself reaches.

    Widening the step recovers most of what single precision costs, and
    accumulating the misfit in double recovers more, but a floor is left that
    is neither: the traces are propagated in single, and a probe that moves J
    by only a part in a thousand cannot be measured to better than a couple of
    percent against that, beside tolerances calibrated in double.

    This is added to each probe's own tolerance rather than substituted for it.
    The two are independent: the per-probe number is how far the kernel stands
    from the derivative it claims, measured in double, and this one is how well
    the difference can be measured at all in single; taking the larger of the
    two would drop one of them. The Q probe cannot use the full widened step
    (a 1/Q perturbation larger than 1/Q makes Q negative), so a coarser
    reference there is expected.

    So a single-precision build checks its kernels to their own tolerance plus
    3.5%. That is coarser, not waived -- a sign error, a factor of two or a
    dropped term are all far outside it, and the same kernels sit inside 0.8%
    when the difference is taken in double. Zero in double, where the
    calibrated tolerances stand unchanged.
    """
    return 3.5e-2 if solver_precision == "single" else 0.0


@pytest.fixture(scope="session")
def same_answer_rtol(solver_precision: str) -> float:
    """How close two routes to one computation come.

    A partition, a rank count, a checkpoint budget, a chain of tools: none of
    them changes what is being computed, only the order the terms are visited
    in, and the checks that say so were written against a double build where
    that costs the last three or four digits. In single the unit in the last
    place is 1.2e-7 and no amount of care gets below a few of those.

    Measured on the Earth Simulator against the tolerances that were there:
    8.3e-8 on the pointwise product, 8.9e-7 and 1.5e-6 on the masked
    fractions, 5.7e-7 between one rank and four through the smoother, 7.3e-7
    on a seismogram across a repartition. So 1e-5, which clears the worst of
    those by a factor of six and is still four orders inside anything a real
    defect costs -- a dropped term, a mask on the wrong DOFs and a field left
    on the host all land at O(1), and the one device bug this suite has caught
    read 64.

    Unchanged in double, where the calibrated numbers stand.
    """
    return 1e-5 if solver_precision == "single" else 1e-9


@pytest.fixture(scope="session")
def precision_rtol(solver_precision: str, same_answer_rtol: float):
    """A relative tolerance written for double, made to hold in single.

    `precision_rtol(1e-12)` is 1e-12 on a double build and same_answer_rtol
    (1e-5) on a single one -- for the checks that compare a tool's output with
    a closed form or with another route, written as exact-to-rounding against
    double and never told what a float carries. Tighter tolerances in double
    stay as written; nothing is loosened there.
    """
    def rtol(tol: float) -> float:
        return tol if solver_precision == "double" else max(tol, same_answer_rtol)
    return rtol


@pytest.fixture(scope="session")
def placement_abs(solver_precision: str) -> float:
    """How exactly a station lands on the surface it was placed against, in metres.

    Placement is a search for where a ray crosses a face, so the answer is a
    coordinate the solve arrives at rather than a number it copies. In double
    it lands on the nanometre these checks were written to; in single the
    search runs in floats and the Earth Simulator puts it at 1.05e-6 m. A
    tenth of a millimetre leaves a hundredfold margin on that and is still
    five orders below the smallest element -- a datum read off the wrong
    surface, or with the sign of the offset flipped, misses by metres.
    """
    return 1e-4 if solver_precision == "single" else 1e-9


@pytest.fixture(scope="session")
def position_ulp(solver_precision: str):
    """`position_ulp(r)`: what a coordinate of magnitude r can be trusted to.

    placement_abs is the search's own accuracy, measured in a box. On a globe
    the coordinate itself is the limit: a float holds 6.37e6 m to 0.5 m, so a
    station placed at the Earth's surface lands within a few tenths of a metre
    whatever the search does (measured locally: 0.02 to 0.16 m). Two units in
    the last place at r in single, nothing in double.
    """
    eps = 1.1920929e-07 if solver_precision == "single" else 0.0
    return lambda r: 2.0 * eps * abs(r)


@pytest.fixture(scope="session")
def datum_equivalence_rtol(solver_precision: str) -> float:
    """How far a datum-placed station's answer may sit from the same station
    named by its coordinate.

    Zero in double: the search lands on the coordinate's own bits and the
    checks that use this were written as exact equality. In single it does not,
    and cannot -- the search works in the element's reference coordinates and
    the placement is good to about a tenth of a millimetre (see placement_abs).

    What that costs downstream is small and bounded. A receiver moved by 1e-4 m
    against a 150 m wavelength changes its trace by around 1e-6 relative, and a
    squared misfit by twice that; the Earth Simulator measures 5.5e-6. A part
    in ten thousand leaves that a factor of eighteen and is nowhere near the
    defect these checks exist for, which is a station that did not move with
    its datum at all -- tens of per cent, not parts per million.
    """
    return 1e-4 if solver_precision == "single" else 0.0


def sim_timeout(default: int = 900) -> int:
    """The cap on one subprocess, with the caller's own default kept.

    Every check that starts the solver or a tool bounds it, and each picked a
    number that suited the machine it was written on. On the Earth Simulator
    the coupling comparisons need longer than the 600 s theirs allows and
    nineteen of them were cut off -- not failing, erroring, and reported in a
    column that a reader compares against the device.

    SEMSWS_TEST_SIM_TIMEOUT raises all of them at once. It is a guard against a
    hang, so a machine that is merely slow should raise it rather than have its
    runs truncated; the default stays whatever the call site chose.
    """
    told = os.environ.get("SEMSWS_TEST_SIM_TIMEOUT")
    return int(told) if told else default


def binary_in(build_dir: Path, name: str) -> Path:
    """A built executable under `build_dir`, or skip saying where it is not.

    A CMake tree puts it in `src/`, the box mesher's in `mesher/box/`, and
    a Spack install in `bin/`. Seventeen fixtures wrote out some subset of
    that list -- sixteen in coupling/ that differed only in the binary's name,
    plus the one below.
    """
    candidates = [
        build_dir / "src" / name,
        build_dir / "mesher" / name,
        build_dir / "mesher" / "box" / name,
        build_dir / "bin" / name,
        build_dir / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    pytest.skip(
        "{n} not found under {b}. Looked in: {c}. To enable: cmake --build "
        "{b} --target {n} (or pass --build-dir <correct-path>).".format(
            n=name, b=build_dir,
            c=", ".join(str(c) for c in candidates),
        )
    )


@pytest.fixture(scope="session")
def find_binary():
    """`binary_in`, for the modules that look up more than one target."""
    return binary_in


@pytest.fixture(scope="session")
def executable(build_dir: Path) -> Path:
    """Path to the SEMSWS executable."""
    return binary_in(build_dir, "semsws")


@pytest.fixture(scope="session")
def np_procs(request) -> int:
    """Number of MPI processes."""
    return int(request.config.getoption("--np"))


@pytest.fixture(scope="session")
def threshold(request) -> float:
    """L2 error threshold."""
    return float(request.config.getoption("--threshold"))


@pytest.fixture(scope="session")
def keep_results(request) -> bool:
    """Whether to keep simulation results."""
    return request.config.getoption("--keep-results")


@pytest.fixture(scope="session")
def device_type(request) -> str:
    """Device type for simulation."""
    return request.config.getoption("--device")


# ---------------------------------------------------------------------------
# Launching the solver
# ---------------------------------------------------------------------------
#
# Every start of the solver goes through here, single rank included. The
# binary calls Mpi::Init, and on an HPC-X installation that call does not
# return in a process the launcher did not start: the test hangs until its own
# timeout rather than failing. Thirty-seven tests on the Earth Simulator spent
# nine hundred seconds each doing exactly that, and every one of them was a
# call site that had spelt the argv out itself.
#
# So the launcher is not a per-call-site decision. `solver_argv` is what the
# call sites use; the flag spelling lives here, once, next to the srun form
# that run_simulation already needed.
_LAUNCHER: list[str] = ["mpirun", "-np", "1"]


def pytest_configure(config) -> None:
    global _LAUNCHER
    os.environ["SEMSWS_TEST_SCALING"] = config.getoption("--scaling")
    cmd = config.getoption("--mpi-cmd")
    _LAUNCHER = [cmd, "-n" if cmd == "srun" else "-np", "1"]


def placed_positions(path) -> dict:
    """Every receiver of a run's HDF5 output (an observation file) by its
    record name -- a station's, "<fibre>:<k>" for a DAS channel -- with its
    placed position."""
    from semsws_driver.io.observation import read_records
    return {n: v["position"] for n, v in read_records(path).receivers().items()}


def make_observation(executable, config, obs, out):
    """Place an `Observation` (semsws_driver.io.observation) on the mesh,
    order and media of `config` with make_observation; the file a run reads.
    Fails the test with the tool's output if it refuses."""
    from sem_tools import tool_path
    out = Path(out)
    raw = obs.write_input(out.with_name(out.stem + ".in.h5"))
    res = subprocess.run(solver_argv(tool_path(executable, "make_observation"),
                                     "--config", config, "--in", raw, "--out", out),
                         capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"make_observation failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return out


def write_observation(path, *, dt, nt, dim, sources, stations=(), data=None,
                      weights=None, cc=None, shot_id=0, t0=0.0):
    """An observation file of absolute positions, written without a mesh
    (Observation.write): `sources` as dicts {type, position, stf, and f /
    direction or m}, `stations` {name: position}, `data` {name: {key: array}}
    with `weights` alike, `cc` (pairs, CC, first_lag[, weight])."""
    from semsws_driver.io.observation import Observation, Source, Station
    import numpy as np
    obs = Observation(dt=dt, n_samples=nt, space_dim=dim, t0=t0)
    for name, pos in dict(stations).items():
        obs.add_station(Station(name, tuple(pos)[:dim]))
    made = []
    for s in sources:
        pos, stf = tuple(s["position"])[:dim], np.asarray(s["stf"], float)
        if s["type"] == "force":
            f = s.get("f", s.get("direction"))
            made.append(Source.force(pos, f=tuple(f)[:dim], stf=stf))
        elif s["type"] == "moment_tensor":
            made.append(Source.moment_tensor(pos, stf, m=s["m"]))
        else:
            made.append(Source.pressure(pos, stf=stf))
    shot = obs.add_shot(shot_id, made)
    for name, keys in (data or {}).items():
        for key, arr in keys.items():
            w = (weights or {}).get(name, {}).get(key)
            shot.add_data(name, key, arr, weight=w)
    if cc is not None:
        shot.add_cc(*cc)
    return obs.write(path)


def box_run(spec: dict, mesh_file) -> dict:
    """The config box_mesh builds `mesh_file` from: a run's own, as much of it
    as a mesh needs. `spec` is `{"box": geometry}` with the dimension in it."""
    geometry = dict(spec["box"])
    return {"simulation": {"dimension": geometry.pop("dimension")},
            "mesh": {"type": "box", "file": str(mesh_file), "box": geometry}}


def solver_argv(exe, *args) -> list[str]:
    """The argv that starts `exe` under the launcher, at one rank."""
    return [*launcher_argv(), str(exe), *(str(a) for a in args)]


def launcher_argv(nprocs: int = 1) -> list[str]:
    """Just the launcher part, for call sites that build the rest themselves.

    A few checks run a tool directly and read its exit status, because a
    refusal is what they are asserting and the shared helper fails the test on
    one. They still have to go through the launcher: the tool calls Mpi::Init
    like everything else, and started outside the launcher on HPC-X that call
    does not return, so the refusal never arrives and the test spends its whole
    timeout waiting for it.

    `nprocs` has to match whatever wrote the `.bp` files the tool reads. A
    field records the rank count it was written with and a reader at any other
    count is refused, so a refusal test that pinned one rank while its fixture
    wrote at `--np` asserted on the rank-count refusal instead of its own.
    """
    return [*_LAUNCHER[:-1], str(nprocs)]


@pytest.fixture(scope="session")
def mpi_cmd(request) -> str:
    """MPI launcher command."""
    return request.config.getoption("--mpi-cmd")


def discover_waveform_tests() -> list[tuple[str, Path, Path]]:
    """
    Discover all waveform test cases.

    Returns:
        List of (test_id, config_path, ref_dir) tuples
    """
    test_root = Path(__file__).parent
    waveform_dir = test_root / "waveform"
    tests = []

    if not waveform_dir.exists():
        return tests

    for dim_dir in sorted(waveform_dir.iterdir()):
        if not dim_dir.is_dir():
            continue

        for material_dir in sorted(dim_dir.iterdir()):
            if not material_dir.is_dir():
                continue

            config_path = material_dir / "config.yaml"
            ref_dir = material_dir / "ref"

            if config_path.exists() and ref_dir.exists():
                test_id = f"{dim_dir.name}/{material_dir.name}"
                tests.append((test_id, config_path, ref_dir))

    return tests


def pytest_generate_tests(metafunc):
    """Parametrize waveform tests automatically."""
    if "waveform_test_case" in metafunc.fixturenames:
        tests = discover_waveform_tests()
        if tests:
            ids = [t[0] for t in tests]
            metafunc.parametrize("waveform_test_case", tests, ids=ids)


@pytest.fixture
def run_simulation(executable: Path, np_procs: int, device_type: str, mpi_cmd: str):
    """Factory fixture to run simulations."""
    # Resolve to an absolute path once; subprocess runs cwd=config_path.parent
    # so relative executable paths (e.g. ./build/src/...) would otherwise fail.
    exe = executable.resolve()

    # The cap on one simulation, from the environment so a slow machine can
    # raise it without editing this.
    #
    # It is a guard against a hang, not a budget: a run that reaches it has not
    # been measured, it has been cut off, and the duration that goes into the
    # CPU-versus-GPU table is then the cap rather than the answer. On the Earth
    # Simulator the 3D cases take longer than 600 s on one CPU rank and 16 to
    # 35 s on a device, so the CPU column read 600.0 exactly for seven of them
    # and the speedups computed from it were lower bounds wearing the clothes
    # of measurements.
    def _run(config_path: Path, timeout: int = 0) -> tuple[bool, str]:
        # Get device-specific config if needed
        if device_type != "cpu":
            config_device = config_path.parent / f"config.{device_type}.yaml"
            if config_device.exists():
                config_path = config_device

        if mpi_cmd == "srun":
            cmd = ["srun", "-n", str(np_procs), str(exe), "--config", str(config_path)]
        else:
            cmd = [mpi_cmd, "-np", str(np_procs), str(exe), "--config", str(config_path)]

        try:
            result = subprocess.run(
                cmd,
                cwd=config_path.parent,
                capture_output=True,
                text=True,
                timeout=timeout or sim_timeout(600)
            )

            if result.stdout:
                print(result.stdout)

            if result.returncode != 0:
                return False, f"Simulation failed:\n{result.stderr}\n{result.stdout}"

            return True, ""

        except subprocess.TimeoutExpired:
            return False, f"Simulation timed out ({timeout}s)"
        except Exception as e:
            return False, f"Failed to run simulation: {e}"

    return _run


def pytest_runtest_logstart(nodeid, location):
    """Announce the test before it runs, not after.

    pytest -v writes the id and the verdict on one line, so nothing appears
    until the test is over. These checks each drive several solver runs and
    take minutes; on a batch node that reads as a hang. Printed with an
    explicit flush because the id alone carries no newline for the line
    buffering to act on.
    """
    import sys, time
    print(f"[{time.strftime('%H:%M:%S')}] START {nodeid}", flush=True)
