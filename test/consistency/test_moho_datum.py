# SPDX-License-Identifier: GPL-3.0-or-later
"""`relative_to` names a boundary, and a CRUST1.0 Moho is one worth naming.

A geographic `depth:` is measured from the ground, which is what a station or a
hypocentre is published against. Anything else has to be named, and that is all
`relative_to` is: which boundary of the mesh to measure from.

The Moho is the case where the difference is not a detail. PREM puts it at
24.40 km everywhere; CRUST1.0 puts it at 27.8 km under continental Asia and
13.1 km under the Pacific, and the mesher will fit the band boundary to that
surface when asked (`moho: crust1`). A station or a source placed "at the Moho"
then lands on the Moho the model actually has, not on a sphere that is 11 km
away from it under an ocean.

The mesh is what carries the boundary, so the two keys go together: build
without `moho: crust1` and the band boundary stays PREM's sphere while
CRUST1.0's velocities are mapped into the elements around it. Naming that
boundary would then measure from the sphere, correctly and uselessly. This file
tests the case where the mesh was told.

CRUST1.0 is fetched into `data/crust1.0` by `scripts/fetch_crust1.sh` (it is not
shipped), and the mesher finds it there by name.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import yaml

h5py = pytest.importorskip("h5py")

#: The named boundary the mesher writes under the crustal band: the Moho.
MOHO = "base of lower_crust"

#: PREM's Moho, which is what the mesh would carry unasked.
PREM_MOHO_RADIUS = 6346600.0

#: Continent, coast, ocean -- chosen so the crust under them differs by more
#: than any smoothing could invent.
STATIONS = [("ASIA", 44.0, 132.0), ("COAST", 38.0, 141.0), ("OCEAN", 32.0, 148.0)]
BELOW = 10000.0

#: Relative, because the mesh records the path it was built with and the run
#: has to ask for the same one. Both are resolved against the repository root,
#: which is where these subprocesses run.
CRUST1 = "data/crust1.0"


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


from conftest import binary_in, solver_argv, sim_timeout, placed_positions  # noqa: E402



def _mesh(build_dir: Path, work: Path) -> Path:
    if not (_repo() / CRUST1 / "crust1.bnds").exists():
        pytest.skip(f"CRUST1.0 not found under {_repo() / CRUST1}: "
                    "run scripts/fetch_crust1.sh")
    work.mkdir(parents=True, exist_ok=True)
    mesh_file = work / "chunk.mesh"
    spec = {
        "name": "a chunk whose Moho is CRUST1.0's",
        "simulation": {"order": 4},
        "mesh": {
            "type": "cubed_sphere", "model": "prem", "ellipticity": False,
            "file": str(mesh_file), "max_freq": 0.05, "ppw": 5.0,
            "cubed_sphere": {
                "domain": "chunk", "latitude": 38.0, "longitude": 141.0,
                "azimuth": 0.0, "width_along": 20.0, "width_across": 20.0,
                "depth": 400000.0, "n_along": 8, "geometry_order": 2,
                "moho": "crust1",
            },
        },
        # The crust the Moho is fitted to is named, never taken by default.
        "material": {"crust1": {"enabled": True, "directory": CRUST1}},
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


def _config(mesh_file: Path, out_dir: Path, depth: float,
            datum: str | None) -> dict:
    receivers = {"output": {"formats": ["hdf5"], "filename": "seis"},
                 "type": ["VEL"],
                 "list": [{"name": n, "latitude": la, "longitude": lo,
                           "depth": depth} for n, la, lo in STATIONS]}
    if datum is not None:
        receivers["relative_to"] = datum
    return {
        "name": "a datum at the Moho",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.02, "steps": 5,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file), "model": "prem",
                 "ellipticity": False, "max_freq": 0.05, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "radial_1d",
                     "model": "prem", "ellipticity": False,
                     "crust1": {"enabled": True, "directory": CRUST1}},
        "boundary": {}, "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "latitude": 38.0, "longitude": 141.0,
            "depth": 100000.0,
            "moment_tensor": {"Mrr": 1.0e18, "Mtt": 0.0, "Mpp": 0.0,
                              "Mrt": 0.0, "Mrp": 0.0, "Mtp": 0.0},
            "wavelet": {"type": "ricker", "frequency": 0.02, "delay": 60.0,
                        "amplitude": 1.0}}]},
        "receivers": receivers,
    }


def _placed(exe: Path, mesh_file: Path, work: Path, tag: str, depth: float,
            datum: str | None) -> dict[str, float]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, depth, datum),
                                  sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", cfg),
                         capture_output=True, text=True,
                         timeout=sim_timeout(1800), cwd=_repo())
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
def at_the_moho(executable, build_dir, tmp_path_factory, mpi_cmd):
    """The ground, the Moho, and 10 km under the Moho."""
    work = tmp_path_factory.mktemp("gr_moho_datum")
    mesh_file = _mesh(build_dir, work)
    return (_placed(executable, mesh_file, work, "ground", 0.0, None),
            _placed(executable, mesh_file, work, "moho", 0.0, MOHO),
            _placed(executable, mesh_file, work, "under", BELOW, MOHO))


def test_the_moho_datum_follows_the_crust_it_was_built_from(at_the_moho):
    """The crust is thick under Asia and thin under the Pacific."""
    ground, moho, _ = at_the_moho
    crust = {n: ground[n] - moho[n] for n, _, _ in STATIONS}

    assert crust["ASIA"] > crust["COAST"] > crust["OCEAN"], (
        f"the crust does not thin towards the ocean: {crust}")
    assert crust["ASIA"] - crust["OCEAN"] > 8000.0, (
        f"only {crust['ASIA'] - crust['OCEAN']:.0f} m separates continental "
        "crust from oceanic here; the datum is not following CRUST1.0")
    # Both sides of PREM's single number, which is the point of using a 3D one.
    assert crust["ASIA"] > 24400.0 > crust["OCEAN"], (
        f"CRUST1.0 puts the Moho at {crust} against PREM's 24400 m; a mesh "
        "carrying the 3D surface must straddle it")


def test_no_station_sits_on_the_1d_moho(at_the_moho):
    """The control. A sphere at PREM's radius is what this is not."""
    _, moho, _ = at_the_moho
    for name, _, _ in STATIONS:
        assert abs(moho[name] - PREM_MOHO_RADIUS) > 1000.0, (
            f"{name} landed within a kilometre of PREM's Moho radius, which is "
            "what a mesh built without `moho: crust1` would have given")


def test_a_depth_below_the_moho_is_measured_from_the_moho(at_the_moho,
                                                          placement_abs,
                                                          position_ulp):
    """And exactly, at every station, however deep the Moho is there."""
    _, moho, under = at_the_moho
    for name, _, _ in STATIONS:
        assert under[name] == pytest.approx(moho[name] - BELOW,
                                            abs=max(1.0e-6, placement_abs,
                                                    position_ulp(moho[name]))), (
            f"{name} sits {moho[name] - under[name]:.3f} m under the Moho "
            f"where {BELOW:.0f} m was asked for")
