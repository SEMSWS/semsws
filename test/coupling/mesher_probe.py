# SPDX-License-Identifier: GPL-3.0-or-later
"""Probe meshes built by the mesher rather than by gmsh.

The tests under this directory that drive Γ_fs directly need layered boxes,
a fluid half under a solid half, which is what `box_mesh` makes; they do not
skip when the gmsh python module is missing. `box_mesh` also names the seam
`fluid_solid`, which is what a coupled run asks the mesh for.

`test_gmsh_ingestion.py` keeps its gmsh gate. It is a test of reading gmsh.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import box_run, sim_timeout  # noqa: E402


def mesher_exe(build_dir: Path) -> Path:
    """`box_mesh`, or skip the test that wants it."""
    candidates = [
        build_dir / "mesher" / "box" / "box_mesh",   # CMake build tree
        build_dir / "bin" / "box_mesh",      # Spack install prefix
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    pytest.skip("box_mesh not found in any of: "
                + ", ".join(str(c) for c in candidates))


def fluid_over_solid(build_dir: Path, work: Path, name: str, *,
                     lx: float, ly: float | None, lz: float,
                     nx: int, ny: int | None, nz_half: int,
                     geometry_order: int = 1) -> Path:
    """A box split in the middle: fluid below, solid above.

    The layout the gmsh probes made -- lower half attribute 1 and fluid, upper
    half attribute 2 and solid -- so a test swapping one for the other keeps its
    own numbers. `ly`/`ny` are None in 2D.

    Geometry order 1 by default, which is what the gmsh probes wrote: a
    straight-sided box whose vertices are its coordinates. Order 2 interpolates
    a flat face exactly in exact arithmetic but not in floating point, and one
    of these tests asserts a bit-exact extraction -- the interpolated mid-side
    node moves the analytical value it compares against by tens of ulp.
    """
    work.mkdir(parents=True, exist_ok=True)
    dim = 2 if ly is None else 3
    spec = {"box": {
        "dimension": dim,
        "origin": [0.0, 0.0] if dim == 2 else [0.0, 0.0, 0.0],
        "size": [lx] if dim == 2 else [lx, ly],
        "elements": [nx] if dim == 2 else [nx, ny],
        "geometry_order": geometry_order,
        # Top-down. `fluid: true` on the lower band is the only thing that
        # names the seam; nothing else in this file says `fluid_solid`.
        "bands": [
            {"name": "solid", "thickness": lz / 2.0, "elements": nz_half,
             "attribute": 2},
            {"name": "fluid", "thickness": lz / 2.0, "elements": nz_half,
             "attribute": 1, "fluid": True},
        ],
    }}
    spec_path = work / f"{name}.box.yaml"
    mesh_path = work / f"{name}.mesh"
    spec_path.write_text(yaml.safe_dump(box_run(spec, mesh_path), sort_keys=False))
    res = subprocess.run([str(mesher_exe(build_dir)), "--config", str(spec_path)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed for {name}:\n{res.stdout}\n{res.stderr}")
    return mesh_path
