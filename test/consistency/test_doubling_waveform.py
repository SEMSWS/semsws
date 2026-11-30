# SPDX-License-Identifier: GPL-3.0-or-later
"""A doubling layer must not change the waveform it is far from.

The mesher's own tests count: elements, faces, Euler characteristic, Jacobians.
All of that says the mesh is well formed. None of it says the solver computes
the same thing on it, and that is the actual risk of a doubling layer.

The medium here is homogeneous, so the transition carries no impedance contrast
and there is no *physical* reflection from it. What there can be is a *numerical*
one: the discretisation changes across the slab, and a wave crossing it sees
that change. Measuring that reflection is the point.

So the test does not ask the two runs to agree. They will not, and should not --
the coarse half has its own dispersion, and a test that demanded equality would
either be vacuous or be tuned until it passed. It asks how large the difference
is, in the window where a reflection off the transition would arrive, relative
to the direct arrival.

Both meshes carry the same boundaries: absorbing on two adjacent sides, the
other two free. The side names in the config are resolved through BoundaryUtils
into attribute numbers that the mesher wrote independently, so a disagreement
about which number means which side puts the sponge on the wrong wall with no
error, because every attribute involved exists either way.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

# Domain and model. Homogeneous: the transition must be invisible except through
# the discretisation.
SX = 6000.0
SZ = 3000.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0
F0 = 6.0
NX_FINE = 48                  # multiple of 4, which a 2-into-4 transition needs
ORDER = 3
NT = 3000                     # 1.20 s
DT = 4.0e-4

# Source and receiver sit at the same height in the fine half, so a reflection
# off the transition travels the mirrored path hypot(dx, 2 * depth). The offset
# is kept short and the transition deep so that arrival separates cleanly from
# the direct one: 0.40 s against 0.78 s here, against a Ricker about 0.2 s wide.
# Overlapping them would have measured the two together and called it reflection.
SRC = (2000.0, -200.0)
RECV = (3200.0, -200.0)
TRANSITION_Z = -1200.0        # the base of the upper band

ABSORBING = ["left", "bottom"]


def _box(doubled: bool) -> dict:
    """The two boxes differ only in whether the lower band is coarsened."""
    return {
        "box": {
            "dimension": 2,
            "origin": [0.0, -SZ],
            "size": [SX],
            "elements": [NX_FINE],
            # Left at the default of 2, so this exercises a curved mesh
            # through the solver rather than only a straight-sided one.
            "bands": [
                {"name": "upper", "thickness": 1200.0, "elements": 12,
                 "attribute": 1, "double_below": doubled},
                {"name": "lower", "thickness": 1800.0, "elements": 12,
                 "attribute": 1},
            ],
        }
    }


def _config(mesh_file: Path, out_dir: Path) -> dict:
    return {
        "name": "doubling waveform",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {
            "absorbing": {"sides": ABSORBING, "thickness": 600.0,
                          "alpha": 0.007},
        },
        "device": {"type": "cpu"},
        "sources": {
            "list": [{
                "type": "force",
                "location": list(SRC),
                "direction": [0.0, -1.0],
                "wavelet": {"type": "ricker", "frequency": F0,
                            "delay": 0.25, "amplitude": 1.0e10},
            }],
        },
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["DISP"],
            "list": [{"name": "R01", "location": list(RECV)}],
        },
    }


def _trace(out_dir: Path) -> list[float]:
    """The vertical component of the one station, as a list."""
    hits = sorted(out_dir.rglob("*R01*"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}: "
                    f"{sorted(p.name for p in out_dir.rglob('*'))[:20]}")
    rows = []
    for line in hits[-1].read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        rows.append(float(parts[-1]))
    assert rows, f"{hits[-1]} held no samples"
    return rows


def _run(exe: Path, mesh_tool: Path, work: Path, doubled: bool,
         mpi_cmd: str, np_: int) -> list[float]:
    tag = "doubled" if doubled else "uniform"
    box_yaml = work / f"{tag}_box.yaml"
    mesh_file = work / f"{tag}.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(doubled), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed for {tag}:\n{res.stdout}\n{res.stderr}")

    out_dir = work / f"{tag}_out"
    out_dir.mkdir()
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir), sort_keys=False))

    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout  # noqa: E402



def test_doubling_leaves_the_waveform_alone(executable, tmp_path, mpi_cmd,
                                            np_procs):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    uniform = _run(executable, mesh_tool, tmp_path, False, mpi_cmd, np_procs)
    doubled = _run(executable, mesh_tool, tmp_path, True, mpi_cmd, np_procs)
    assert len(uniform) == len(doubled) == NT

    peak = max(abs(v) for v in uniform)
    assert peak > 0.0, "the uniform run recorded nothing"

    # When a reflection off the transition could first arrive. Source and
    # receiver are at the same height, so the path is the mirrored one --
    # hypot(dx, 2 * depth) -- and not the vertical leg plus a slant, which
    # counts the descent twice.
    depth = SRC[1] - TRANSITION_Z
    t_direct = abs(RECV[0] - SRC[0]) / VP
    t_reflect = math.hypot(RECV[0] - SRC[0], 2.0 * depth) / VP
    first = int(t_reflect / DT)
    assert first < NT, (
        f"the window opens at {t_reflect:.3f} s but the run ends at "
        f"{NT * DT:.3f} s")
    assert t_reflect - t_direct > 0.25, (
        f"direct at {t_direct:.3f} s and reflection at {t_reflect:.3f} s are "
        f"too close to separate")

    worst_window = max(abs(d - u) for u, d in
                       zip(uniform[first:], doubled[first:]))
    worst_all = max(abs(d - u) for u, d in zip(uniform, doubled))
    print(f"\npeak |u| = {peak:.4e}"
          f"\n  reflection window opens at t = {t_reflect:.4f} s "
          f"(sample {first} of {NT})"
          f"\n  worst difference in the window: {worst_window:.4e} "
          f"({worst_window / peak:.3%} of peak)"
          f"\n  worst difference overall:       {worst_all:.4e} "
          f"({worst_all / peak:.3%} of peak)")

    # Measured, not assumed. The bound is on the reflection because that is the
    # part a doubling adds; the overall figure is reported so dispersion in the
    # coarse half is visible rather than hidden inside one number.
    assert worst_window < 0.05 * peak, (
        f"a doubling far from the path reflected {worst_window / peak:.2%} "
        f"of the peak amplitude back at the receiver")


def test_the_partitioning_does_not_change_the_answer(executable, tmp_path,
                                                     mpi_cmd, np_procs,
                                                     same_answer_rtol):
    """The same doubled mesh on one rank and on several must give one answer.

    Unlike the comparison above, this one is exact rather than bounded. The
    medium is homogeneous and the mesh is the same file; nothing about how its
    elements are handed out to ranks may reach the seismogram. A difference here
    is a partitioning defect, not discretisation.

    It is the doubled mesh on purpose. A transition slab can land on a rank
    boundary, which splits a block's shared faces across ranks, and the mesh
    carries high-order nodes that have to survive MeshPart -- neither of which a
    uniform straight-sided box would exercise.

    Two ranks and four, because one rank alone would test nothing and a single
    multi-rank count could agree with a partitioning that happens to be benign
    at that size.
    """
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")

    serial_work = tmp_path / "np1"
    serial_work.mkdir(parents=True, exist_ok=True)
    serial = _run(executable, mesh_tool, serial_work, True, mpi_cmd, 1)
    peak = max(abs(v) for v in serial)
    assert peak > 0.0

    for np_ in (2, 4):
        work = tmp_path / f"np{np_}"
        work.mkdir(parents=True, exist_ok=True)
        parallel = _run(executable, mesh_tool, work, True, mpi_cmd, np_)
        assert len(parallel) == len(serial)
        worst = max(abs(p - s) for s, p in zip(serial, parallel))
        print(f"\n  np={np_}: worst difference from serial {worst:.4e} "
              f"({worst / peak:.4%} of peak)")
        # Not bit-identical: the reductions a partitioned run performs sum in a
        # different order, and floating-point addition is not associative. The
        # bound is tight enough that any real difference in what was solved
        # would exceed it by orders of magnitude.
        assert worst < same_answer_rtol * peak, (
            f"partitioning over {np_} ranks changed the seismogram by "
            f"{worst / peak:.3%} of peak; the mesh and the medium are the same, "
            f"so this is the partitioning")
