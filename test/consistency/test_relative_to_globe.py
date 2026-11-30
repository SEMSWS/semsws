# SPDX-License-Identifier: GPL-3.0-or-later
"""Placing an array on a globe, and what its depth is measured from.

A station's `depth:` is depth below the ground, and the ground is the mesh's
free surface -- a polynomial through nodes fitted to whatever the mesh was
built to, which is not the 1D model's surface radius. Even on a sphere with no
relief the two differ by metres, and an array written at the table radius sits
above the mesh in some places and inside it in others; `NudgeMissedPointsInward`
exists because about half of them then miss and are dropped.

So a geographic entry is measured from the free surface with nothing asked for,
and `relative_to:` names a *different* boundary when one is wanted. What a
globe cannot do is carry the offset in the position: a radial position is a
direction and a radius, and a radius has no zero in it, so the station states
`latitude`/`longitude` for the one and `depth` for the other.

The assertions are on where the stations ended up, read back from the run's own
HDF5 output, and they are relative to each other so that no analytic model of
the mesh's surface is needed:

    the surface    an array at depth 0 lands on the mesh, not on the table's
                   radius, and not all at the same radius either
    the borehole   a station 3 km down sits exactly 3 km under the one above it
    the direction  nothing moves off its own ray

`relative_to` naming another boundary is `test_moho_datum.py`, and what relief
does to all of this is `test_geographic_depth.py`.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import yaml

h5py = pytest.importorskip("h5py")

#: A small chunk: enough mesh to stand on, quick enough for a test.
MESH = {
    "name": "a chunk for placing stations on",
    "simulation": {"order": 4},
    "mesh": {
        "type": "cubed_sphere",
        "model": "prem",
        "ellipticity": False,
        "file": "chunk.mesh",
        "max_freq": 0.05,
        "ppw": 5.0,
        "cubed_sphere": {
            "domain": "chunk",
            "latitude": 38.0,
            "longitude": 141.0,
            "azimuth": 0.0,
            "width_along": 20.0,
            "width_across": 20.0,
            "depth": 400000.0,
            "n_along": 8,
            "geometry_order": 2,
        },
    },
}

PREM_SURFACE = 6371000.0
BOREHOLE = 3000.0

#: A surface array, and one station down a hole beneath the middle of it.
STATIONS = [
    ("A00", 34.0, 138.0, 0.0),
    ("A01", 38.0, 141.0, 0.0),
    ("A02", 42.0, 144.0, 0.0),
    ("A03", 36.0, 143.0, 0.0),
    ("BH0", 38.0, 141.0, BOREHOLE),      # directly under A01
]


from conftest import binary_in, solver_argv, sim_timeout, placed_positions  # noqa: E402



def _mesh(build_dir: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    spec = work / "chunk.mesh.yaml"
    block = dict(MESH)
    block["mesh"] = dict(MESH["mesh"], file=str(work / "chunk.mesh"))
    spec.write_text(yaml.safe_dump(block, sort_keys=False))
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"),
                                     "--config", spec),
                         capture_output=True, text=True,
                         timeout=sim_timeout(900), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"sphere_mesh failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return work / "chunk.mesh"


def _config(mesh_file: Path, out_dir: Path, datum: str | None,
            depth_below: float | None = None, near: bool = False) -> dict:
    """`near` puts the shot 10 km under A01 and fires it at once, so that the
    few steps run here reach the stations above it and their traces are not
    zero -- which a misfit that has to tell two placements apart needs."""
    receivers = {
        "output": {"formats": ["hdf5"], "filename": "seis"},
        "type": ["VEL"],
        # Geocentric, so that the ray through a station is the spherical one
        # and can be stated in the test without repeating the geodetic
        # flattening. A geographic latitude would swing the direction by up to
        # 0.19 degrees, which is the conversion working, not a station moving.
        "list": [{"name": n, "latitude": la, "longitude": lo, "depth": d,
                  "geocentric_latitude": True}
                 for n, la, lo, d in STATIONS],
    }
    if datum is not None:
        receivers["relative_to"] = datum
    if depth_below is not None:
        receivers["depth_below"] = depth_below
    return {
        "name": "relative_to on a globe",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.05, "steps": 10,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "model": "prem", "ellipticity": False,
                 "max_freq": 0.05, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "radial_1d",
                     "model": "prem", "ellipticity": False},
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor",
            "latitude": 38.0, "longitude": 141.0,
            "depth": 10000.0 if near else 100000.0,
            "moment_tensor": {"Mrr": 1.0e18, "Mtt": 0.0, "Mpp": 0.0,
                              "Mrt": 0.0, "Mrp": 0.0, "Mtp": 0.0},
            "wavelet": {"type": "ricker", "frequency": 0.02,
                        "delay": 0.0 if near else 60.0,
                        "amplitude": 1.0}}]},
        "receivers": receivers,
    }


def _placed(exe: Path, mesh_file: Path, work: Path, tag: str,
            datum: str | None, depth_below: float | None = None,
            said: list | None = None,
            near: bool = False) -> dict[str, tuple[float, float, float]]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, datum,
                                          depth_below, near), sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", cfg),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    if said is not None:
        said.append(res.stdout + res.stderr)
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    out = {}
    for name, g in placed_positions(hits[-1]).items():
        p = g
        out[name] = (float(p[0]), float(p[1]), float(p[2]))
    return out


def _radius(p) -> float:
    return math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])


@pytest.fixture(scope="module")
def chunk(build_dir, tmp_path_factory):
    """The mesh, built once for the module's forward placements."""
    work = tmp_path_factory.mktemp("gr_relative_to")
    return work, _mesh(build_dir, work)


@pytest.fixture(scope="module")
def placements(executable, chunk, mpi_cmd):
    """The array as written, and the same array told to say so.

    `relative_to: surface` is what a geographic entry already does, so the two
    runs must agree to the bit. That is the assertion: the key names the
    default rather than switching it on.
    """
    work, mesh_file = chunk
    return (_placed(executable, mesh_file, work, "plain", None),
            _placed(executable, mesh_file, work, "spelled", "surface"))


def test_naming_the_surface_changes_nothing(placements):
    """Because the ground is where a depth is measured from either way."""
    plain, spelled = placements
    for name, _, _, _ in STATIONS:
        assert _radius(spelled[name]) == pytest.approx(_radius(plain[name]),
                                                       abs=1.0e-9), name


def test_a_depth_is_measured_from_the_mesh_and_not_from_a_table(placements):
    """On the surface the mesh actually has.

    Not all at one radius: the free surface is a polynomial through its nodes,
    so it wanders, and an array that followed it must show that.
    """
    datum, _ = placements
    surface = {n: _radius(datum[n]) for n, _, _, d in STATIONS if d == 0.0}

    moved = max(abs(surface[n] - PREM_SURFACE) for n in surface)
    assert moved > 0.0, (
        "every station sits at exactly the model's surface radius, so its "
        "depth was measured from the table and not from the mesh")

    spread = max(surface.values()) - min(surface.values())
    assert spread > 0.0, (
        "every station landed at the same radius, so the surface was taken "
        "from a number rather than from the mesh")

    # And it is the mesh's own surface, not some other radius: the departure is
    # small next to the mesh, which a wrong boundary would not be.
    assert moved < 100000.0, (
        f"the array moved {moved:.1f} m, which is further than a free surface "
        "wanders; it was placed against something else")


def test_a_borehole_hangs_its_own_depth_below_the_station_above_it(
        placements, placement_abs, position_ulp):
    """BH0 and A01 share a direction, so their radii differ by the depth."""
    datum, _ = placements
    above = _radius(datum["A01"])
    below = _radius(datum["BH0"])
    assert below == pytest.approx(above - BOREHOLE,
                                  abs=max(1.0e-6, placement_abs, position_ulp(above))), (
        f"the borehole sits {above - below:.3f} m under the station above it "
        f"where {BOREHOLE:.0f} m was asked for")


def test_no_station_moved_off_its_own_ray(placements, position_ulp):
    """A radial ray changes the radius and nothing else.

    Measured against the direction the station was written at rather than
    against another run: the mesh carries no ellipticity here, so the ray
    through a latitude and longitude is the spherical one and can be stated.
    """
    datum, _ = placements
    for name, lat, lon, _ in STATIONS:
        a = datum[name]
        ra = _radius(a)
        want = (math.cos(math.radians(lat)) * math.cos(math.radians(lon)),
                math.cos(math.radians(lat)) * math.sin(math.radians(lon)),
                math.sin(math.radians(lat)))
        cos = sum(a[i] * want[i] for i in range(3)) / ra
        angle = math.degrees(math.acos(min(1.0, cos)))
        # A coordinate good to position_ulp(r) puts the direction within that
        # over r, in radians.
        tol = max(1.0e-6, math.degrees(position_ulp(ra) / ra))
        assert angle == pytest.approx(0.0, abs=tol), (
            f"{name} sits {angle:.3e} degrees off the ray it was written at")


# ---------------------------------------------------------------------------
# The round trip: a run's own output read back as observed data
# ---------------------------------------------------------------------------
#
# A forward run writes where it put the stations: its HDF5 is an observation
# file of placed positions. Fed back to an inversion it is read as it stands,
# and a datum stated beside it is refused -- it would have nothing to apply
# to. The observed traces here are the run's own, so a misfit of zero means
# the stations were reached again exactly.


def _inversion_config(mesh_file: Path, bundle: Path, out_dir: Path,
                      kernel_dir: Path, datum: str | None, near: bool = False) -> dict:
    cfg = _config(mesh_file, out_dir, datum, near=near)
    cfg["simulation"]["mode"] = "misfit_only"
    cfg["simulation"].pop("steps")            # the observation file sets the window
    cfg["sources"] = {"file": str(bundle), "shot_id": 0}
    cfg["inversion"] = {"misfit_type": "l2_waveform",
                        "kernel_directory": str(kernel_dir),
                        "checkpoints": {"n_checkpoints": 3, "storage": "memory"}}
    # The stations, placed, come from the file; a datum is only stated to be
    # refused.
    cfg.pop("receivers")
    if datum is not None:
        cfg["receivers"] = {"relative_to": datum}
    return cfg


def _misfit_run(exe: Path, mesh_file: Path, bundle: Path, work: Path, tag: str,
                datum: str | None, near: bool = False) -> subprocess.CompletedProcess:
    out_dir = work / f"{tag}_out"; out_dir.mkdir(parents=True, exist_ok=True)
    kdir = work / f"{tag}_kernels"; kdir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(
        _inversion_config(mesh_file, bundle, out_dir, kdir, datum, near), sort_keys=False))
    return subprocess.run(solver_argv(exe, "--config", cfg),
                          capture_output=True, text=True,
                          timeout=sim_timeout(1800), cwd=work)


def _misfit_of(work: Path, tag: str) -> float:
    f = work / f"{tag}_kernels" / "misfit_shot0000.txt"
    assert f.exists(), f"no misfit file for {tag}"
    return float(f.read_text().strip())


@pytest.fixture(scope="module")
def round_trip(executable, build_dir, tmp_path_factory, mpi_cmd):
    """A forward run that places its stations on the globe, and its output."""
    work = tmp_path_factory.mktemp("gr_relative_to_round_trip")
    mesh_file = _mesh(build_dir, work)
    _placed(executable, mesh_file, work, "fwd", None, near=True)
    hits = sorted((work / "fwd_out").rglob("seis*.h5"))
    assert hits, "the forward run wrote no HDF5 output to read back"
    return work, mesh_file, hits[-1]


def test_a_run_s_output_read_back_reaches_the_same_stations(round_trip, executable):
    """The output is an observation file: its stations as the run placed
    them. Read back with its own traces as the data, the misfit is 0."""
    work, mesh_file, bundle = round_trip
    res = _misfit_run(executable, mesh_file, bundle, work, "back", None, near=True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert _misfit_of(work, "back") == pytest.approx(0.0, abs=1.0e-12)


def test_a_datum_beside_an_observation_file_is_refused(round_trip, executable):
    """Its positions are placed; a datum would have nothing to apply to."""
    work, mesh_file, bundle = round_trip
    res = _misfit_run(executable, mesh_file, bundle, work, "datum", "surface", near=True)
    assert res.returncode != 0, "a datum was applied to placed positions"
    assert "placed already" in res.stdout + res.stderr


# ---------------------------------------------------------------------------
# receivers.depth_below: every station one depth below the mesh's surface
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def hung(executable, chunk, placements):
    """The array again with `depth_below: BOREHOLE` and no `relative_to`."""
    work, mesh_file = chunk
    said: list[str] = []
    return _placed(executable, mesh_file, work, "depth_below", None,
                   BOREHOLE, said, near=True), said[0]


def test_depth_below_hangs_every_station_below_the_surface(
        placements, hung, placement_abs, position_ulp):
    """Each station BOREHOLE below where depth 0 put it, on its own ray: the
    surface stations go down the hole and the one already there stays."""
    plain, _ = placements
    deep, said = hung
    surface_of = {"A00": "A00", "A01": "A01", "A02": "A02", "A03": "A03",
                  "BH0": "A01"}
    for name, above in surface_of.items():
        r = _radius(deep[name])
        want = _radius(plain[above]) - BOREHOLE
        assert r == pytest.approx(
            want, abs=max(1.0e-6, placement_abs, position_ulp(r))), (
            f"{name} sits {_radius(plain[above]) - r:.3f} m below the surface "
            f"where depth_below asked for {BOREHOLE:.0f} m")
    # Four stations stated depth 0 and one the depth itself, so none stated an
    # offset of its own and depth_below overrides nothing worth saying.
    assert "stated an offset of their own" not in said, said[-2000:]


# ---------------------------------------------------------------------------
# relative_to: seafloor where the ocean is a load
# ---------------------------------------------------------------------------

def _seafloor_run(exe, chunk, tag, ocean: bool):
    work, mesh_file = chunk
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config(mesh_file, out_dir, "seafloor")
    if ocean:
        cfg["boundary"] = {"ocean_load": {"enabled": True, "source": "constant",
                                          "thickness": 3000.0}}
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", path),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    return res, out_dir


def test_the_seafloor_under_an_ocean_load_is_the_free_surface(
        executable, chunk, placements):
    """A mesh that carries the ocean as a load has no water in it: the free
    surface is the seafloor, and a station on it lands where `surface` puts
    it."""
    plain, _ = placements
    res, out_dir = _seafloor_run(executable, chunk, "seafloor_load", True)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits
    for name, g in placed_positions(hits[-1]).items():
        assert _radius(g) == _radius(plain[name]), name


def test_the_seafloor_of_a_dry_globe_is_refused(executable, chunk):
    """Without the load, and with no fluid-solid interface, there is no sea."""
    res, _ = _seafloor_run(executable, chunk, "seafloor_dry", False)
    assert res.returncode != 0, "a seafloor was found on a mesh with no sea"
    blob = (res.stdout + res.stderr).lower()
    assert "seafloor" in blob and "ocean_load" in blob, blob[-1500:]
