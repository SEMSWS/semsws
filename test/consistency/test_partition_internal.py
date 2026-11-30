# SPDX-License-Identifier: GPL-3.0-or-later
"""`partition_mesh --internal --attr-y-threshold` splits along the vertical.

The flag was written for 2D, where the vertical is y. In 3D it read y as well,
which there is a horizontal axis, so a 3D box meant to be water over rock came
out split side by side -- partitions that load and run, with the fluid in the
wrong half and nothing to say so. The vertical is the last axis in either
dimension, and that is what this checks, partition by partition.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402


def _read_part(path: Path) -> tuple[list[tuple[int, list[int]]], list[list[float]]]:
    """(attribute, vertices) per element, and the vertex coordinates."""
    lines = iter(path.read_text().splitlines())
    elements, vertices = [], []
    for line in lines:
        word = line.strip()
        if word == "elements":
            for _ in range(int(next(lines))):
                f = [int(x) for x in next(lines).split()]
                elements.append((f[0], f[2:]))
        elif word == "vertices":
            n = int(next(lines))
            next(lines)                                   # space dimension
            vertices = [[float(x) for x in next(lines).split()]
                        for _ in range(n)]
            break
    return elements, vertices


@pytest.mark.parametrize("dim", [2, 3])
def test_attribute_threshold_is_vertical(executable, tmp_path, dim):
    tool = _tool(executable, "partition_mesh")
    threshold = -300.0
    origin = ["0.0", "-1000.0"] if dim == 2 else ["0.0", "0.0", "-1000.0"]
    size = ["2000.0", "1000.0"] if dim == 2 else ["2000.0", "2000.0", "1000.0"]
    elements = ["8", "4"] if dim == 2 else ["4", "4", "4"]
    out = tmp_path / "parts"
    res = subprocess.run(
        [str(tool), "-n", "3", "--internal", "--dim", str(dim),
         "--origin", ",".join(origin), "--size", ",".join(size),
         "--elements", ",".join(elements),
         "--attr-y-threshold", str(threshold), str(out)],
        capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"partition_mesh failed:\n{res.stdout}\n{res.stderr}")

    seen = {1: 0, 2: 0}
    for part in sorted(out.glob("mesh.mesh.*")):
        if part.suffix == ".plan":
            continue
        elems, verts = _read_part(part)
        for attr, vs in elems:
            height = sum(verts[v][dim - 1] for v in vs) / len(vs)
            want = 1 if height >= threshold else 2
            assert attr == want, (
                f"{part.name}: an element centred at height {height} has "
                f"attribute {attr}, not {want}")
            seen[attr] += 1
    # Both sides present, so the check above was not vacuous.
    assert seen[1] > 0 and seen[2] > 0, seen
