# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding a built CLI tool, once.

Fifteen consistency modules carried their own `_tool`, in three versions that
searched different places. Eight looked beside the solver and under
`mesher/`; seven looked only beside the solver -- and skipped, saying the tool
was "not built", whenever it was somewhere else. A skip is not a failure, so
those seven read as passing runs for as long as the layout suited them.

The layouts are real: a plain CMake build puts the tools in `<build>/src`
beside `semsws`, the mesher's own tools land in `<build>/mesher`, and a Spack
install puts everything under `<prefix>/bin`. Whether a test can run should
not depend on which of the fifteen copies it inherited, so the union lives
here and every module uses it.

Imported the way `coupling/mesher_probe.py` is -- pytest puts each test file's
own directory on sys.path, so a module beside the tests is importable from
them.
"""

from __future__ import annotations

import collections
import os
from pathlib import Path

import pytest

#: Where a tool can be, relative to the solver binary. In order of how
#: specific they are, so a build tree wins over an install prefix.
_SEARCH = (
    lambda exe, name: exe.parent / name,                      # <build>/src
    lambda exe, name: exe.parent.parent / "mesher" / name,    # <build>/mesher
    lambda exe, name: exe.parent.parent / "mesher" / "box" / name,  # box_mesh
    lambda exe, name: exe.parent / "bin" / name,
    lambda exe, name: exe.parent.parent / "bin" / name,       # <prefix>/bin
)


def scaling_mode() -> str:
    """simulation.scaling for a generated config: what --scaling asked for."""
    return os.environ.get("SEMSWS_TEST_SCALING", "auto")


def tool_path(exe: Path, name: str) -> Path:
    """The built tool `name`, or skip the test saying where it was not.

    `exe` is the `executable` fixture -- the solver binary, which anchors the
    search because every layout places the tools relative to it.
    """
    tried = []
    for where in _SEARCH:
        candidate = where(Path(exe), name)
        tried.append(candidate)
        if candidate.exists():
            return candidate.resolve()
    pytest.skip(f"{name} not built; looked in "
                + ", ".join(str(p.parent) for p in tried))


def mesh_summary(path: Path) -> dict:
    """What makes two MFEM mesh files the same mesh, element order aside:
    the format line, the element and boundary counts per attribute, both
    tables of named sets, the vertex count and the nodes' collection."""
    return read_mesh(path)["summary"]


def read_mesh(path: Path) -> dict:
    """`summary` as above, plus `elements` -- (attribute, vertex ids) each --
    and `vertices`, their coordinates, or None when the mesh keeps its
    coordinates in nodes rather than vertices."""
    lines = iter(Path(path).read_text().splitlines())
    summary = {"version": next(lines).strip()}
    elements, vertices = [], None
    for line in lines:
        word = line.strip()
        if word in ("elements", "boundary"):
            rows = [[int(x) for x in next(lines).split()]
                    for _ in range(int(next(lines)))]
            summary[word] = collections.Counter(r[0] for r in rows)
            if word == "elements":
                elements = [(r[0], r[2:]) for r in rows]
        elif word in ("attribute_sets", "bdr_attribute_sets"):
            sets = {}
            for _ in range(int(next(lines))):
                name = next(lines).strip().strip('"')
                next(lines)                               # how many
                sets[name] = sorted(int(a) for a in next(lines).split())
            summary[word] = sets
        elif word == "vertices":
            n = int(next(lines))
            summary["vertices"] = n
            dim = next(lines).strip()
            if dim:                                       # no nodes
                vertices = [[float(x) for x in next(lines).split()]
                            for _ in range(n)]
        elif word.startswith("FiniteElementCollection:"):
            summary["nodes"] = word.split()[1]
    return {"summary": summary, "elements": elements, "vertices": vertices}


def station_traces(path: Path, kinds=None) -> dict:
    """Every station's trace in a run's output file (format 4.0), keyed by
    (station name, recorded type): rows of `shots/<shot>/data/<type>/data`,
    (ncomp, nt) for a vector type and (nt,) for pressure. One shot per file,
    as a single run writes."""
    import h5py
    import numpy as np
    out = {}
    with h5py.File(path, "r") as f:
        (shot,) = list(f["shots"])
        for kind, g in f["shots"][shot]["data"].items():
            if kinds is not None and kind not in kinds:
                continue
            arr = np.asarray(g["data"], dtype=np.float64)
            for i, name in enumerate(n.decode() for n in g["name"][...]):
                out[(name, kind)] = arr[i]
    return out
