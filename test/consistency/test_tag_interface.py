# SPDX-License-Identifier: GPL-3.0-or-later
"""`tag_interface` names a seam and changes nothing else about the mesh.

"No vertex moves" is what makes it usable on a mesh built to match another
code's run, and at the six digits a stream writes by default it was not so: a
UTM northing landed on a 10 m lattice. The record of how the mesh was built
(`<mesh>.plan`) has to arrive beside the tagged mesh too, or the checks that
read it are switched off by a step that changed nothing they check.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import pytest

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

PLAN = """# semsws mesh plan
# how this mesh was built
built_model prem
built_ellipticity 0
built_order 4
built_geometry_order 1
built_domain chunk
built_topography none
built_crust1 none
"""


def _mesh_text(named: bool) -> tuple[str, list[list[float]]]:
    """Two stacked quads far from the origin, attribute 1 over attribute 2."""
    x = [543210.125 + 1000.0 / 3.0 * i for i in range(2)]
    y = [3912345.625 + 1000.0 / 7.0 * j for j in range(3)]
    vertices = [[a, b] for b in y for a in x]
    boundary = ["1 1 0 1"] + (["2 1 2 3"] if named else [])
    text = [f"MFEM mesh v1.{3 if named else 0}", "", "dimension", "2", "",
            "elements", "2", "2 3 0 1 3 2", "1 3 2 3 5 4", ""]
    if named:
        text += ["attribute_sets", "0", ""]
    text += ["boundary", str(len(boundary)), *boundary, ""]
    if named:
        text += ["bdr_attribute_sets", "1", '"fluid_solid" 1 2', ""]
    text += ["vertices", str(len(vertices)), "2"]
    text += [" ".join(repr(c) for c in v) for v in vertices]
    if named:
        text += ["", "mfem_mesh_end"]
    return "\n".join(text) + "\n", vertices


def _vertices(path: Path) -> list[list[float]]:
    lines = iter(path.read_text().splitlines())
    for line in lines:
        if line.strip() == "vertices":
            n = int(next(lines))
            next(lines)
            return [[float(c) for c in next(lines).split()] for _ in range(n)]
    raise AssertionError(f"no vertices in {path}")


@pytest.mark.parametrize("named", [False, True])
def test_tagging_moves_no_vertex_and_carries_the_record(
        executable, solver_precision, tmp_path, named):
    text, vertices = _mesh_text(named)
    if solver_precision == "single":
        # A single-precision MFEM holds the nearest float, and no more.
        vertices = [[struct.unpack("f", struct.pack("f", c))[0] for c in v]
                    for v in vertices]
    src, out = tmp_path / "in.mesh", tmp_path / "out.mesh"
    src.write_text(text)
    Path(f"{src}.plan").write_text(PLAN)
    res = subprocess.run(
        [str(_tool(executable, "tag_interface")), "--between", "1:2",
         str(src), str(out)],
        capture_output=True, text=True, timeout=sim_timeout(60))
    assert res.returncode == 0, f"{res.stdout}\n{res.stderr}"
    assert "fluid_solid" in out.read_text()
    got = _vertices(out)
    if solver_precision == "single":
        got = [[struct.unpack("f", struct.pack("f", c))[0] for c in v]
               for v in got]
    assert got == vertices

    plan = Path(f"{out}.plan")
    assert plan.exists(), "the build record was not carried"
    assert "built_model prem" in plan.read_text()
