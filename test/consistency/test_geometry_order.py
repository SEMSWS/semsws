# SPDX-License-Identifier: GPL-3.0-or-later
"""The solver computes geometry at the mesh's order, not the field's.

Geometry order and field order are different things and differ as a matter of
course -- a regional box carries its shape at degree 2 while the wavefield runs
at 4, which is what subparametric means and what SPECFEM does with its 27-node
hexahedra. The mesh states the degree its shape was written at, and that is the
degree the mapping, the Jacobian and everything derived from them have to use.

Projecting it onto `simulation.order` would inflate the nodal space below that
order and throw the shape away above it. Neither shows up in a result:
projecting degree 2 into degree 3 is exact,
so the seismogram is identical either way and a waveform comparison cannot tell
them apart. This looks at the geometry itself.

`vis.mesh.enabled` writes the mesh out immediately after the curvature step, so
the file records what the solver decided rather than what it was asked for.
Three cases, and only some of them discriminate:

  geometry 2, simulation 4   a projection would inflate 9 control points to 25
  geometry 3, simulation 2   a projection would throw the shape away
  geometry 1, simulation 3   a straight-sided mesh must stay straight-sided
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

VP, VS, RHO = 3000.0, 1732.0, 2500.0


def _box(geometry_order: int) -> dict:
    return {
        "box": {
            "dimension": 2,
            "origin": [0.0, -1000.0],
            "size": [2000.0],
            "elements": [8],
            "geometry_order": geometry_order,
            "bands": [{"name": "only", "thickness": 1000.0, "elements": 4,
                       "attribute": 1}],
        }
    }


def _config(mesh_file: Path, out_dir: Path, order: int) -> dict:
    return {
        "name": "geometry order",
        "simulation": {"dimension": 2, "order": order, "steps": 4,
                       "dt": 1.0e-4, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 10.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [1000.0, -300.0],
            "direction": [0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": 5.0, "delay": 0.2,
                        "amplitude": 1.0e10}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["DISP"],
            "list": [{"name": "R01", "location": [1200.0, -300.0]}]},
        "vis": {"mesh": {"enabled": True}},
    }


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout  # noqa: E402



def _nodal_order(path: Path) -> int:
    """Degree of the nodal space in an MFEM mesh file.

    A straight-sided mesh has no `nodes` section at all, which is order 1 by
    another name.
    """
    text = path.read_text()
    if "\nnodes\n" not in text:
        return 1
    m = re.search(r"FiniteElementCollection:\s*(\S+)", text)
    assert m, f"{path}: the nodes section names no collection"
    name = m.group(1)                      # H1_2D_P2, L2_T1_2D_P3, ...
    m = re.search(r"_P(\d+)$", name)
    assert m, f"{path}: cannot read an order out of {name!r}"
    return int(m.group(1))


def _run(exe: Path, mesh_tool: Path, work: Path, geometry_order: int,
         sim_order: int, mpi_cmd: str, np_: int) -> tuple[int, int]:
    work.mkdir(parents=True, exist_ok=True)
    box_yaml = work / "box.yaml"
    mesh_file = work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(geometry_order), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    written = _nodal_order(mesh_file)

    out_dir = work / "out"
    out_dir.mkdir()
    cfg = work / "run.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, sim_order),
                                  sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"semsws failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")

    saved = sorted(out_dir.rglob("mesh.mesh"))
    assert saved, (f"the run wrote no mesh under {out_dir}; "
                   f"vis.mesh.enabled should have")
    return written, _nodal_order(saved[-1])


@pytest.mark.parametrize("geometry_order,sim_order",
                         [(2, 4), (3, 2), (1, 3)])
def test_geometry_keeps_the_meshs_order(executable, tmp_path, mpi_cmd,
                                        np_procs, geometry_order, sim_order):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    written, kept = _run(executable, mesh_tool,
                         tmp_path / f"g{geometry_order}s{sim_order}",
                         geometry_order, sim_order, mpi_cmd, np_procs)
    print(f"\n  asked {geometry_order}, mesh file holds {written}, "
          f"simulation order {sim_order}, solver kept {kept}")

    # The mesher wrote what it was asked, first: otherwise a mismatch below
    # could be either end of the pipe.
    assert written == geometry_order, (
        f"box_mesh was asked for geometry order {geometry_order} and wrote "
        f"{written}")
    assert kept == geometry_order, (
        f"the mesh states geometry order {geometry_order} and the run uses "
        f"field order {sim_order}, but the solver computed geometry at order "
        f"{kept}")
