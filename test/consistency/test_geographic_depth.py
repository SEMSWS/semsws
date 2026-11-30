# SPDX-License-Identifier: GPL-3.0-or-later
"""A geographic depth is depth below the ground, relief and all.

`depth:` on a globe is the one coordinate a station inventory and an earthquake
catalogue both publish, and both mean the same thing by it: how far below the
ground. The ground is the mesh's free surface. It is not the 1D model's surface
radius, which is a number from a table -- with topography the two differ by the
relief, and a station written at depth zero over a 3.5 km dome lands 3.5 km
inside the rock while one over a trench lands in the air and is dropped.

So a geographic entry is measured from the free surface with nothing asked for.
`relative_to:` keeps its own meaning, which is naming a *different* boundary --
a seabed, the Moho -- and is tested in `test_moho_datum.py` where there is one
worth naming.

The relief here is written rather than downloaded: a grid this file makes,
whose shape it therefore knows. That is what lets the assertions be "the
stations followed *this* dome" instead of "they moved, and presumably the
surface explains it".
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import yaml

h5py = pytest.importorskip("h5py")

from gmt_grid import write_grid  # noqa: E402  (same directory)

PREM_SURFACE = 6371000.0

#: A dome broad enough for a mesh this coarse to carry: the mesher low-passes
#: relief to what its nodes can hold, so a narrow peak would be filtered away
#: and the test would be asserting on a surface that is not there.
DOME_PEAK = 4000.0
DOME_SIGMA_DEG = 6.0
DOME_LAT, DOME_LON = 38.0, 141.0

#: On the dome, on its flank, and out where it has nearly died away.
STATIONS = [("PEAK", 38.0, 141.0), ("MID", 35.0, 138.0), ("RIM", 30.0, 133.0)]
BOREHOLE = 3000.0

#: Deep enough that a wrong ray is unmistakable.
SOURCE_DEPTH = 100000.0


from conftest import binary_in, solver_argv, sim_timeout, placed_positions  # noqa: E402



def _dome(path: Path) -> Path:
    lats = [20.0 + 0.5 * j for j in range(73)]
    lons = [123.0 + 0.5 * i for i in range(73)]
    z = [[DOME_PEAK * math.exp(-(((la - DOME_LAT) ** 2 +
                                  (lo - DOME_LON) ** 2) /
                                 (2.0 * DOME_SIGMA_DEG ** 2)))
          for lo in lons] for la in lats]
    return write_grid(path, lats, lons, z)


def _mesh(build_dir: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    mesh_file = work / "chunk.mesh"
    spec = {
        "name": "a chunk with relief",
        "simulation": {"order": 4},
        "mesh": {
            "type": "cubed_sphere", "model": "prem", "ellipticity": False,
            "file": str(mesh_file), "max_freq": 0.05, "ppw": 5.0,
            "cubed_sphere": {
                "domain": "chunk", "latitude": DOME_LAT, "longitude": DOME_LON,
                "azimuth": 0.0, "width_along": 20.0, "width_across": 20.0,
                "depth": 400000.0, "n_along": 8, "geometry_order": 2,
                "topography": str(_dome(work / "dome.grd")),
                "taper_depth": 200000.0,
                "topography_nodes": 3.0,
            },
        },
    }
    p = work / "chunk.mesh.yaml"
    p.write_text(yaml.safe_dump(spec, sort_keys=False))
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"),
                                     "--config", p),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"sphere_mesh failed:\n{res.stdout[-2500:]}\n{res.stderr[-2500:]}")
    return mesh_file


def _config(mesh_file: Path, out_dir: Path, depth: float) -> dict:
    return {
        "name": "a depth below the ground",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.05, "steps": 5,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file), "model": "prem",
                 "ellipticity": False, "max_freq": 0.05, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "radial_1d",
                     "model": "prem", "ellipticity": False},
        "boundary": {}, "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "latitude": DOME_LAT,
            "longitude": DOME_LON, "depth": 100000.0,
            "moment_tensor": {"Mrr": 1.0e18, "Mtt": 0.0, "Mpp": 0.0,
                              "Mrt": 0.0, "Mrp": 0.0, "Mtp": 0.0},
            "wavelet": {"type": "ricker", "frequency": 0.02, "delay": 60.0,
                        "amplitude": 1.0}}]},
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["VEL"],
                      "list": [{"name": n, "latitude": la, "longitude": lo,
                                "depth": depth}
                               for n, la, lo in STATIONS]},
    }


def _placed(exe: Path, mesh_file: Path, work: Path, tag: str,
            depth: float) -> dict[str, float]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, depth),
                                  sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", cfg),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    out = {}
    for name, g in placed_positions(hits[-1]).items():
        p = g
        out[name] = math.sqrt(sum(float(v) ** 2 for v in p))
    return out


@pytest.fixture(scope="module")
def on_the_dome(executable, build_dir, tmp_path_factory, mpi_cmd):
    """The same array at the surface and 3 km under it."""
    work = tmp_path_factory.mktemp("gr_geographic_depth")
    mesh_file = _mesh(build_dir, work)
    return (_placed(executable, mesh_file, work, "ground", 0.0),
            _placed(executable, mesh_file, work, "deep", BOREHOLE))


def test_depth_zero_lands_on_the_relief_not_on_the_table(on_the_dome):
    """Every station rises with the dome, and none sits at the table radius."""
    ground, _ = on_the_dome
    heights = {n: ground[n] - PREM_SURFACE for n, _, _ in STATIONS}

    for name, h in heights.items():
        assert h > 1.0, (
            f"{name} sits {h:.3f} m over the model radius, so its depth was "
            "measured from a number rather than from the ground")

    # The dome's own shape: highest at its centre, lowest at the rim.
    assert heights["PEAK"] > heights["MID"] > heights["RIM"], (
        f"the stations do not follow the dome: {heights}")

    # And its size. The mesher low-passes the relief to what its nodes carry,
    # so the peak arrives reduced -- but not by much, and never beyond what was
    # asked for.
    assert 0.5 * DOME_PEAK < heights["PEAK"] <= DOME_PEAK, (
        f"the peak station rose {heights['PEAK']:.1f} m under a {DOME_PEAK:.0f} m "
        "dome; the surface it followed is not this one")


def test_a_depth_hangs_below_the_ground_it_was_measured_from(on_the_dome,
                                                             placement_abs,
                                                             position_ulp):
    """3 km down is 3 km under the station above it, at every station.

    Which is the point of measuring from the ground: the offset is the same
    everywhere even though the ground is not.
    """
    ground, deep = on_the_dome
    for name, _, _ in STATIONS:
        assert deep[name] == pytest.approx(ground[name] - BOREHOLE,
                                           abs=max(1.0e-6, placement_abs,
                                                   position_ulp(ground[name]))), (
            f"{name} sits {ground[name] - deep[name]:.3f} m below its surface "
            f"station where {BOREHOLE:.0f} m was asked for")


def test_a_source_and_a_station_at_one_point_land_at_one_point(executable,
                                                              build_dir,
                                                              tmp_path_factory,
                                                              mpi_cmd,
                                                              placement_abs,
                                                              position_ulp):
    """The two sides must not drop along different lines.

    A globe's vertical is radial and points a different way at every station,
    so which line a point falls along has to be worked out from the mesh. The
    receiver loader did that and the single-physics source setup did not --
    the coupled facade did, which is why a whole-Earth run looked right --
    so a geographic source with a datum was placed along z instead.

    Measured before the fix, at 38N 141E on a mesh with 3563 m of relief: a
    station asking for 100 km below the ground landed 100000.000 m below it,
    and a source asking for the same landed 60874 m below it. Thirty-nine
    kilometres apart, from one pair of coordinates.
    """
    work = tmp_path_factory.mktemp("gr_source_station_agree")
    mesh_file = _mesh(build_dir, work)
    out_dir = work / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _config(mesh_file, out_dir, 0.0)
    cfg["receivers"]["output"] = {"formats": ["hdf5"], "filename": "seis"}
    cfg["receivers"]["list"] = [
        {"name": "SURF", "latitude": DOME_LAT, "longitude": DOME_LON,
         "depth": 0.0},
        {"name": "DEEP", "latitude": DOME_LAT, "longitude": DOME_LON,
         "depth": SOURCE_DEPTH},
    ]
    cfg["sources"]["list"][0].update(latitude=DOME_LAT, longitude=DOME_LON,
                                     depth=SOURCE_DEPTH)
    p = work / "agree.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", p),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")

    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    def radius(p3):
        return math.sqrt(sum(float(v) ** 2 for v in p3))

    placed = placed_positions(hits[-1])
    surface, station = radius(placed["SURF"]), radius(placed["DEEP"])
    with h5py.File(hits[-1], "r") as f:
        src = f["shots/0/sources"]
        source = radius(src[sorted(src.keys())[0]].attrs["placed_position"])

    assert station == pytest.approx(surface - SOURCE_DEPTH,
                                    abs=max(1.0e-6, placement_abs, position_ulp(surface)))
    assert source == pytest.approx(station, abs=max(1.0e-3, placement_abs,
                                                    position_ulp(station))), (
        f"the source sits {surface - source:.3f} m under the ground where the "
        f"station at the same coordinates sits {surface - station:.3f} m")


def test_the_relief_is_large_enough_for_this_to_mean_anything(on_the_dome):
    """Guards the fixture. A flat mesh would pass the tests above trivially."""
    ground, _ = on_the_dome
    spread = max(ground.values()) - min(ground.values())
    assert spread > 1000.0, (
        f"the stations span only {spread:.1f} m of relief; the grid was not "
        "carried into the mesh, so nothing here is being tested")
