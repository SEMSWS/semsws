# SPDX-License-Identifier: GPL-3.0-or-later
"""`geographic_grid` against paths that were already trusted.

The unit tests pin what the reader and the coefficient return at a point. They
never run a wave. This file does: it puts the same material in front of the
solver twice, spelled two different ways, and requires the seismograms to come
back the same.

Four equivalences, each with a reason to be able to fail on its own:

  a constant grid against `format: constant`
        the coefficient reaches the assembly at all, and lands on the value the
        file names rather than near it
  `depth` against `radius`
        the two vertical spellings of one model are one model. The model here
        varies with depth, so a conversion that is off by a sign, an origin or
        a direction moves the material rather than cancelling
  the rows shuffled
        the lattice is recovered from the coordinates each row carries, so row
        order is notation. A reader that leaned on the file's order would read
        a transposed model and say nothing
  1, 2 and 4 ranks
        the file is read per rank and the coefficient is evaluated per element.
        A partition-dependent read is a bug that only a partitioned run sees

`radial_1d: prem` and `mode: crust1` are the two rows of the plan's table that
are not here. Both need their model sampled onto a lattice, and PREM lives in
`RadialModel1D.cpp` as polynomial layers with no way to ask it for values from
outside the library -- transcribing it into Python would compare the code
against the transcription rather than against itself. They want either a dump
mode on a tool or a C++ test, and that is a separate decision.
"""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import binary_in, solver_argv, sim_timeout  # noqa: E402

#: Kyushu, far enough from a pole and a date line that neither is in play.
CENTRE_LAT = 32.0
CENTRE_LON = 131.0

#: The chunk. Small on purpose: this file runs the solver seven times and
#: asserts nothing about accuracy, only about agreement.
WIDTH_DEG = 10.0
DEPTH_M = 300000.0

#: PREM's surface, which is the radius the band's 1D model is framed in and so
#: the origin the `radius` spelling is measured from.
SURFACE_R = 6371000.0

#: The constant model, in SI.
VP0, VS0, RHO0 = 8000.0, 4500.0, 3300.0

#: The gradient the `depth`/`radius` and shuffle cases use. Linear in depth, so
#: the lattice interpolates it exactly and any disagreement is the conversion
#: rather than the interpolation.
DVP, DVS, DRHO = 1.0e-3, 5.0e-4, 1.0e-4

#: Generous against the chunk: the grid has to cover every quadrature point.
LONS = [CENTRE_LON - 20.0, CENTRE_LON, CENTRE_LON + 20.0]
LATS = [CENTRE_LAT - 20.0, CENTRE_LAT, CENTRE_LAT + 20.0]
DEPTHS = [0.0, 100000.0, 200000.0, 300000.0, 400000.0]

STATIONS = [("R01", CENTRE_LAT + 1.0, CENTRE_LON),
            ("R02", CENTRE_LAT, CENTRE_LON + 1.5),
            ("R03", CENTRE_LAT - 2.0, CENTRE_LON - 1.0)]


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


# =============================================================================
# The model file
# =============================================================================

def write_grid(path: Path, *, vertical: str = "depth", constant: bool = False,
               shuffle_seed: int | None = None) -> Path:
    """Write the lattice as a `columns` file.

    `vertical` picks the spelling of the third axis. `constant` drops the
    gradient. `shuffle_seed` permutes the data rows, which must not matter.
    """
    rows: list[str] = []
    for lon in LONS:
        for lat in LATS:
            for depth in DEPTHS:
                vp = VP0 if constant else VP0 + DVP * depth
                vs = VS0 if constant else VS0 + DVS * depth
                rho = RHO0 if constant else RHO0 + DRHO * depth
                third = depth if vertical == "depth" else SURFACE_R - depth
                rows.append(f"{lon!r} {lat!r} {third!r} {vp!r} {vs!r} {rho!r}")

    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)

    path.write_text(f"columns  lon lat {vertical}  vp vs rho\n"
                    + "\n".join(rows) + "\n")
    return path


# =============================================================================
# The mesh and the run
# =============================================================================

def build_mesh(build_dir: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    mesh_file = work / "chunk.mesh"
    spec = {
        "name": "a chunk to compare two spellings of one material on",
        "simulation": {"order": 4},
        "mesh": {
            "type": "cubed_sphere", "model": "prem", "ellipticity": False,
            "file": str(mesh_file), "max_freq": 0.05, "ppw": 5.0,
            "cubed_sphere": {
                "domain": "chunk", "latitude": CENTRE_LAT,
                "longitude": CENTRE_LON, "azimuth": 0.0,
                "width_along": WIDTH_DEG, "width_across": WIDTH_DEG,
                "depth": DEPTH_M, "n_along": 4, "geometry_order": 2,
            },
        },
    }
    p = work / "chunk.mesh.yaml"
    p.write_text(yaml.safe_dump(spec, sort_keys=False))
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"),
                                     "--config", p),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=_repo())
    if res.returncode != 0:
        pytest.fail(f"sphere_mesh failed:\n{res.stdout[-2500:]}\n{res.stderr[-2500:]}")
    return mesh_file


def run_config(mesh_file: Path, out_dir: Path, material: dict) -> dict:
    """One config, one material block. Everything else is held fixed --
    `dt` above all, because a solver that chose its own step could agree on
    the physics and disagree on the samples."""
    return {
        "name": "geographic_grid equivalence",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.05, "steps": 800,
                       "mode": "forward", "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file), "model": "prem",
                 "ellipticity": False, "max_freq": 0.05, "ppw": 5.0},
        "material": material,
        "boundary": {}, "device": {"type": "cpu"},
        # Off the chunk centre: with n_along even the centre is an element
        # corner, and which element the finder puts a point on a corner into
        # is the partition's choice. On this coarse mesh the two sides of the
        # corner radiate slightly different traces, which is the placement,
        # not the model this file is about.
        "sources": {"list": [{
            "type": "moment_tensor", "latitude": CENTRE_LAT + 0.3,
            "longitude": CENTRE_LON + 0.3, "depth": 50000.0,
            "moment_tensor": {"Mrr": 1.0e18, "Mtt": 0.0, "Mpp": 0.0,
                              "Mrt": 0.0, "Mrp": 0.0, "Mtp": 0.0},
            "wavelet": {"type": "ricker", "frequency": 0.05, "delay": 20.0,
                        "amplitude": 1.0}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["VEL"],
                      "list": [{"name": n, "latitude": la, "longitude": lo,
                                "depth": 0.0} for n, la, lo in STATIONS]},
    }


def read_traces(out_dir: Path) -> dict[str, np.ndarray]:
    """{f"{receiver}/{channel}/{component}": samples}."""
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    from semsws_driver.io.observation import read_records
    out: dict[str, np.ndarray] = {}
    for (name, _, ch), arr in read_records(hits[-1]).data.items():
        arr = np.asarray(arr)
        if arr.ndim == 1:
            out[f"{name}/{ch}/0"] = arr
        else:
            for c in range(arr.shape[0]):
                out[f"{name}/{ch}/{c}"] = arr[c, :]
    assert out, f"no receiver datasets in {hits[-1]}"
    return out


def solve(exe: Path, mesh_file: Path, work: Path, tag: str, material: dict,
          mpi_cmd: str, np_: int) -> dict[str, np.ndarray]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(run_config(mesh_file, out_dir, material),
                                  sort_keys=False))
    # One rank goes through the launcher too: the solver calls Mpi::Init, which
    # does not return on HPC-X in a process the launcher did not start.
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=sim_timeout(3600), cwd=_repo())
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag} on {np_} rank(s):\n"
                    f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return read_traces(out_dir)


def assert_same(a: dict[str, np.ndarray], b: dict[str, np.ndarray],
                what: str, rtol: float = 0.0) -> None:
    """Identical, not close. Both sides evaluate the same numbers into the same
    assembly in the same order, so a difference is a difference in the model,
    not in the arithmetic.

    `rtol` is zero, and so exact, for everything but a rank count in single
    precision: there the order the shared terms are summed in is the one thing
    that does change, and `same_answer_rtol` is what that costs in floats."""
    assert a.keys() == b.keys(), (
        f"{what}: different channels came back: "
        f"{sorted(set(a) ^ set(b))}")
    worst_key, worst = "", 0.0
    for k in sorted(a):
        assert a[k].shape == b[k].shape, (
            f"{what}: {k} has {a[k].shape} against {b[k].shape}")
        d = float(np.max(np.abs(a[k] - b[k]))) if a[k].size else 0.0
        if d > worst:
            worst_key, worst = k, d
    scale = max((float(np.max(np.abs(v))) for v in a.values()), default=0.0)
    assert scale > 0.0, f"{what}: every trace is zero, so nothing was compared"
    assert worst <= rtol * scale, (
        f"{what}: traces differ by at most {worst:.3e} at {worst_key}, "
        f"against a peak amplitude of {scale:.3e} "
        f"({worst / scale:.3e} relative)")


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def bench(executable, build_dir, tmp_path_factory):
    """The mesh and the four model files, built once."""
    work = tmp_path_factory.mktemp("gr_geographic_equivalence")
    mesh_file = build_mesh(build_dir, work)
    return {
        "work": work,
        "mesh": mesh_file,
        "constant": write_grid(work / "constant.txt", constant=True),
        "depth": write_grid(work / "by_depth.txt"),
        "radius": write_grid(work / "by_radius.txt", vertical="radius"),
        "shuffled": write_grid(work / "shuffled.txt", shuffle_seed=20260817),
    }


def _grid(path: Path) -> dict:
    return {"type": "isotropic_elastic", "format": "geographic_grid",
            "model": str(path)}


# =============================================================================
# The equivalences
# =============================================================================

def test_a_constant_grid_matches_format_constant(bench, executable, mpi_cmd):
    """The first thing that has to hold before any of the rest means anything."""
    flat = {"type": "isotropic_elastic", "format": "constant",
            "vp": VP0, "vs": VS0, "rho": RHO0}
    a = solve(executable, bench["mesh"], bench["work"], "constant_builtin",
              flat, mpi_cmd, 1)
    b = solve(executable, bench["mesh"], bench["work"], "constant_grid",
              _grid(bench["constant"]), mpi_cmd, 1)
    assert_same(a, b, "a constant grid against format: constant")


def test_depth_and_radius_are_one_model(bench, executable, mpi_cmd):
    """The model varies with depth here, so the conversion has to be right way
    up as well as the right size."""
    a = solve(executable, bench["mesh"], bench["work"], "by_depth",
              _grid(bench["depth"]), mpi_cmd, 1)
    b = solve(executable, bench["mesh"], bench["work"], "by_radius",
              _grid(bench["radius"]), mpi_cmd, 1)
    assert_same(a, b, "the same model written with depth and with radius")


def test_row_order_is_notation(bench, executable, mpi_cmd):
    """Every row carries its own coordinates, which is the whole reason the
    format repeats them."""
    a = solve(executable, bench["mesh"], bench["work"], "by_depth",
              _grid(bench["depth"]), mpi_cmd, 1)
    b = solve(executable, bench["mesh"], bench["work"], "shuffled",
              _grid(bench["shuffled"]), mpi_cmd, 1)
    assert_same(a, b, "the same model with its rows shuffled")


@pytest.mark.parametrize("ranks", [2, 4])
def test_the_partition_does_not_reach_the_model(bench, executable, mpi_cmd,
                                                ranks, solver_precision,
                                                same_answer_rtol):
    """A rank reads the whole file and evaluates its own elements. Neither
    half of that may depend on which elements it got."""
    one = solve(executable, bench["mesh"], bench["work"], "by_depth",
                _grid(bench["depth"]), mpi_cmd, 1)
    many = solve(executable, bench["mesh"], bench["work"], f"by_depth_np{ranks}",
                 _grid(bench["depth"]), mpi_cmd, ranks)
    # Exact in double, as written; single gets the rank-count allowance, three
    # times over here: this chunk's record is long enough for the reordered
    # sums to reach 1.4e-5 of the peak (a local single build, scaled or not),
    # where the box runs same_answer_rtol was set on stay under 1e-6.
    rtol = 3.0 * same_answer_rtol if solver_precision == "single" else 0.0
    assert_same(one, many, f"1 rank against {ranks}", rtol)
