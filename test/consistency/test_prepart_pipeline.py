# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesher's output, delivered to the solver by both available routes.

`mesh.type: external` makes the solver partition the mesh itself at start-up.
`partition_mesh` does it ahead of time and writes one file per rank, which the
solver then reads as `mesh.type: prepart_mfem`. The Python driver uses the second
route in preflight -- it runs partition_mesh once and points every shot at the
result -- so it is the production path.

The two routes must give one answer. Same mesh, same medium, same ranks; only
where the partitioning happened differs. A difference is a defect in one of the
two, and the deformed mesh is the case that would find it: the geometry is a
nodal GridFunction, and it travels through `MeshPart::Print` on this route and
not on the other.

The doubled mesh is used for the same reason it was used for rank invariance --
a transition slab can land on a rank boundary, splitting a block's shared faces
across ranks, which a uniform box never does.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SX = 4000.0
SZ = 2400.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0
F0 = 8.0
NX = 32
ORDER = 3
NT = 2000
DT = 4.0e-4

SRC = (1400.0, -300.0)
RECV = (2600.0, -300.0)


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout  # noqa: E402



def _grid(path: Path, amplitude: float) -> None:
    n, dx = 161, SX / 160
    rows = [amplitude * math.sin(2.0 * math.pi * (i * dx) / SX)
            for i in range(n)]
    path.write_text(f"{n}\n{dx}\n0.0\n" + "\n".join(f"{v:.9g}" for v in rows)
                    + "\n")


def _box(grid_file: Path) -> dict:
    return {"box": {
        "dimension": 2,
        "origin": [0.0, -SZ],
        "size": [SX],
        "elements": [NX],
        "geometry_order": 2,
        "topography_nodes": 5.0,
        "bands": [
            {"name": "upper", "thickness": 1000.0, "elements": 8,
             "attribute": 1, "double_below": True},
            {"name": "lower", "thickness": SZ - 1000.0, "elements": 8,
             "attribute": 1},
        ],
        "surfaces": [{"name": "surface", "at": "top",
                      "file": str(grid_file), "taper_depth": 800.0}],
    }}


def _config(mesh_block: dict, out_dir: Path) -> dict:
    mesh = dict(mesh_block)
    mesh.update({"max_freq": 1.5 * F0, "ppw": 3.0})
    return {
        "name": "prepart pipeline",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": mesh,
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {"absorbing": {"sides": ["left", "bottom", "right"],
                                   "thickness": 500.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": list(SRC), "direction": [0.0, -1.0],
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.2,
                        "amplitude": 1.0e10}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["DISP"],
            "list": [{"name": "R01", "location": list(RECV)}]},
    }


def _trace(out_dir: Path) -> list[float]:
    hits = sorted(out_dir.rglob("*R01*"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}")
    rows = []
    for line in hits[-1].read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(float(line.split()[-1]))
    assert rows
    return rows


def _run(exe: Path, mesh_block: dict, work: Path, tag: str,
         mpi_cmd: str, np_: int) -> list[float]:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_block, out_dir),
                                  sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


@pytest.mark.parametrize("nparts", [2, 4])
def test_prepart_matches_in_process_partitioning(executable, tmp_path, mpi_cmd,
                                                 nparts):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")
    part_tool = _tool(executable, "partition_mesh")

    work = tmp_path / f"np{nparts}"
    work.mkdir(parents=True, exist_ok=True)
    grid_file = work / "relief.grid"
    _grid(grid_file, 140.0)
    box_yaml = work / "box.yaml"
    mesh_file = work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(grid_file), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")

    # The mesh carries relief, so it has nodes; those have to reach the parts.
    assert "\nnodes\n" in mesh_file.read_text(), (
        "the mesh has no nodal section, so this would not test what it claims")

    parts = work / "parts"
    res = subprocess.run([str(part_tool), "-n", str(nparts), str(mesh_file),
                          str(parts)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"partition_mesh failed:\n{res.stdout}\n{res.stderr}")

    written = sorted(parts.glob("mesh.mesh.*"))
    assert len(written) == nparts, (
        f"partition_mesh wrote {len(written)} parts, asked for {nparts}")
    # If the curved geometry did not survive, the parts hold vertices instead
    # of a nodal section and the run below would silently be on straight
    # elements. Say so here rather than let a waveform difference explain it.
    assert "\nnodes\n" in written[0].read_text(), (
        "the partitions carry no nodal section: the curved geometry was lost "
        "in MeshPart")

    direct = _run(executable, {"type": "external", "file": str(mesh_file)},
                  work, "external", mpi_cmd, nparts)
    prepart = _run(executable,
                   {"type": "prepart_mfem",
                    "prepart_mfem": {"directory": str(parts),
                                     "n_parts": nparts}},
                   work, "prepart", mpi_cmd, nparts)

    assert len(direct) == len(prepart) == NT
    # The routes are compared on a trace that has something in it. Nothing can
    # reach the receiver before the 1200 m / 3000 m/s travel time whatever the
    # source does, so that is the quiet window; the arrival itself peaks a
    # source delay later and the run has to outlast it.
    travel = abs(RECV[0] - SRC[0]) / VP
    assert int((travel + 0.2) / DT) < len(direct), (
        f"the arrival peaks at {travel + 0.2:.3f} s, the run ends at "
        f"{len(direct) * DT:.3f} s")
    peak = max(abs(v) for v in direct)
    before = max(abs(v) for v in direct[:int(travel / DT)])
    assert peak > 5.0 * max(before, 1e-300), (
        f"nothing arrived: peak {peak:.3e}, largest before the {travel:.3f} s "
        f"travel time {before:.3e}")
    worst = max(abs(a - b) for a, b in zip(direct, prepart))
    print(f"\n  {nparts} ranks: prepart vs in-process worst {worst:.4e} "
          f"({worst / peak:.4%} of peak)")
    # The two routes partition differently -- one through MeshPartitioner at
    # start-up, one through the tool -- so the element-to-rank map need not
    # match and the reductions sum in a different order. The bound is far below
    # any difference in what was solved.
    assert worst < 1e-8 * peak, (
        f"the pre-partitioned route and the in-process one disagree by "
        f"{worst / peak:.3%} of peak on the same mesh")
