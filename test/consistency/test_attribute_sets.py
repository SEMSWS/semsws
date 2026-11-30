# SPDX-License-Identifier: GPL-3.0-or-later
"""Selecting boundaries by name, across every combination that can differ.

A mesh states "these elements are attribute 1" and nothing else; a config has to
declare independently that 1 is the fluid or that 4 is the left wall. The two can
disagree with no error anywhere, and the run solves a different problem while
looking entirely normal. Named sets are the mesh saying what its numbers are for,
so that a wrong name fails a lookup instead.

That only helps if the failure is real, so half of what follows is the cases that
must break: a misspelt side, or a set name on a mesh that has no sets.

The matrix, because each axis can fail on its own:

  selection   by number (the six side names)  x  by set name
  mesh route  external (solver partitions)    x  prepart_mfem (tool partitions)
  ranks       1, 2, 4

The claim tying them together is that naming changes nothing about the answer:
`sides: [absorbing]` must give the seismogram `sides: [bottom, left, right]`
gives, on either route, at every rank count. If it differs, the name resolved to
a different set of faces than the numbers did.

The meshers write sets, and MFEM reads gmsh `$PhysicalNames` and Exodus block
and sideset names into them, which is tested on a gmsh file below.
`mesh.type: internal` builds through MakeCartesian, which has none -- so the six
side names must keep resolving through the fixed numbering when a mesh carries
no sets, and that is tested too.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SX, SZ = 4000.0, 2400.0
VP, RHO = 3000.0, 2500.0
F0 = 8.0
NX = 32
ORDER = 3
NT = 1600
DT = 4.0e-4
SRC = (1400.0, -400.0)
RECV = (2600.0, -400.0)

# What `absorbing` expands to in 2D, written out. If the set and the list ever
# disagree the waveform comparison below is what says so.
SIDES_2D = ["bottom", "left", "right"]


from sem_tools import tool_path as _tool
from conftest import box_run, sim_timeout  # noqa: E402



def _box() -> dict:
    return {"box": {
        "dimension": 2,
        "origin": [0.0, -SZ],
        "size": [SX],
        "elements": [NX],
        "geometry_order": 2,
        "bands": [{"name": "crust", "thickness": SZ, "elements": 16,
                   "attribute": 1}],
    }}


def _config(mesh_block: dict, out_dir: Path, absorbing: list[str],
            dirichlet: list[str]) -> dict:
    mesh = dict(mesh_block)
    mesh.update({"max_freq": 1.5 * F0, "ppw": 3.0})
    return {
        "name": "attribute sets",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": mesh,
        # Acoustic on purpose: Dirichlet is applied only for fluid domains --
        # the elastic operator does not implement it, so a Dirichlet test on an
        # elastic run measures nothing at all and passes for the wrong reason.
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": VP, "rho": RHO},
        "boundary": {"absorbing": {"sides": absorbing, "thickness": 500.0,
                                   "alpha": 0.007},
                     "dirichlet": dirichlet},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "pressure", "location": list(SRC),
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.2,
                        "amplitude": 1.0e10}}]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["PS"],
            "list": [{"name": "R01", "location": list(RECV)}]},
    }


def _trace(out_dir: Path) -> list[float]:
    hits = sorted(out_dir.rglob("*R01*"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}")
    rows = [float(l.split()[-1]) for l in hits[-1].read_text().splitlines()
            if l.strip() and not l.startswith("#")]
    assert rows
    return rows


def _build(mesh_tool: Path, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    box_yaml = work / "box.yaml"
    mesh_file = work / "box.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(), mesh_file),
                                       sort_keys=False))
    res = subprocess.run([str(mesh_tool), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(300))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file


def _partition(part_tool: Path, mesh_file: Path, work: Path,
               nparts: int) -> Path:
    parts = work / f"parts{nparts}"
    res = subprocess.run([str(part_tool), "-n", str(nparts), str(mesh_file),
                          str(parts)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"partition_mesh failed:\n{res.stdout}\n{res.stderr}")
    return parts


def _run(exe: Path, mesh_block: dict, work: Path, tag: str,
         absorbing: list[str], dirichlet: list[str], mpi_cmd: str,
         np_: int, expect_failure: bool = False):
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(
        _config(mesh_block, out_dir, absorbing, dirichlet), sort_keys=False))
    cmd = [mpi_cmd, "-np", str(np_)] + \
          [str(exe), "--config", str(cfg)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(1800))
    if expect_failure:
        return res
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return _trace(out_dir)


# ---------------------------------------------------------------------------
# What must work
# ---------------------------------------------------------------------------

def test_the_mesh_carries_the_names(executable, tmp_path):
    """The sets are in the file, and say what they should."""
    mesh_tool = _tool(executable, "box_mesh")
    text = _build(mesh_tool, tmp_path).read_text()
    assert text.startswith("MFEM mesh v1.3"), (
        "sets force the format up to v1.3; without that the reader ignores them")
    assert "bdr_attribute_sets" in text
    for name in ("absorbing", "outer", "lateral", "free_surface", "bottom",
                 "left", "right"):
        assert f'"{name}"' in text, f"no set named {name}"
    assert '"solid"' in text, "the band's fluid flag should have named it"


@pytest.mark.parametrize("nparts", [1, 2, 4])
@pytest.mark.parametrize("route", ["external", "prepart"])
def test_name_and_number_agree(executable, tmp_path, mpi_cmd, nparts, route):
    """`absorbing` must give what listing its sides gives, on either route."""
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    mesh_tool = _tool(executable, "box_mesh")
    work = tmp_path / f"{route}{nparts}"
    mesh_file = _build(mesh_tool, work)

    if route == "external":
        block = {"type": "external", "file": str(mesh_file)}
    else:
        if nparts == 1:
            pytest.skip("prepart with one part is the serial case twice over")
        parts = _partition(_tool(executable, "partition_mesh"), mesh_file,
                           work, nparts)
        block = {"type": "prepart_mfem",
                 "prepart_mfem": {"directory": str(parts), "n_parts": nparts}}

    by_number = _run(executable, block, work, "number", SIDES_2D, ["top"],
                     mpi_cmd, nparts)
    by_name = _run(executable, block, work, "name", ["absorbing"],
                   ["free_surface"], mpi_cmd, nparts)

    assert len(by_number) == len(by_name) == NT
    peak = max(abs(v) for v in by_number)
    assert peak > 0.0
    worst = max(abs(a - b) for a, b in zip(by_number, by_name))
    print(f"\n  {route}, {nparts} rank(s): name vs number worst {worst:.4e} "
          f"({worst / peak:.4%} of peak)")
    # The same faces either way, so the same arithmetic in the same order.
    assert worst == 0.0, (
        f"selecting by name gave a different answer than selecting by number "
        f"({worst:.3e}); the name resolved to different faces")


def test_free_surface_as_dirichlet(executable, tmp_path, mpi_cmd):
    """Clamping the free surface, written both ways.

        boundary:
          dirichlet: [free_surface]     # the set the mesh carries
          dirichlet: [top]              # the side name, on any mesh

    `top` already resolves in either dimension -- BoundaryUtils maps it to 3 in
    2D and 6 in 3D -- so `free_surface` buys readability here rather than
    dimension-independence, which is what `absorbing` buys. Both must select the
    same face, and a clamped surface must not give what a free one gives: if it
    did, the Dirichlet condition would not be reaching the run and both spellings
    would agree for the wrong reason.
    """
    mesh_tool = _tool(executable, "box_mesh")
    work = tmp_path / "freesurf"
    mesh_file = _build(mesh_tool, work)
    block = {"type": "external", "file": str(mesh_file)}

    by_side = _run(executable, block, work, "side", SIDES_2D, ["top"],
                   mpi_cmd, 1)
    by_set = _run(executable, block, work, "set", SIDES_2D, ["free_surface"],
                  mpi_cmd, 1)
    free = _run(executable, block, work, "free", SIDES_2D, [], mpi_cmd, 1)

    peak = max(abs(v) for v in free)
    assert peak > 0.0
    same = max(abs(a - b) for a, b in zip(by_side, by_set))
    assert same == 0.0, (
        f"`dirichlet: [free_surface]` and `dirichlet: [top]` picked different "
        f"faces ({same:.3e})")

    clamped = max(abs(a - b) for a, b in zip(free, by_side))
    print(f"\n  free surface: [top] and [free_surface] identical; clamping it "
          f"moves the seismogram by {clamped:.4e} ({clamped / peak:.2%} of "
          f"peak)")
    assert clamped > 1e-6 * peak, (
        "clamping the free surface changed nothing, so the Dirichlet condition "
        "is not reaching the run and the two spellings agree vacuously")


def test_side_names_still_work_without_sets(executable, tmp_path, mpi_cmd):
    """An internal mesh has no sets, and must keep resolving the six sides.

    Every config written before named sets existed does this, so a resolver that
    demanded a set would break all of them at once.
    """
    work = tmp_path / "internal"
    work.mkdir(parents=True, exist_ok=True)
    block = {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
             "elements": [NX, 16]}
    trace = _run(executable, block, work, "internal", SIDES_2D, ["top"],
                 mpi_cmd, 1)
    assert max(abs(v) for v in trace) > 0.0
    print(f"\n  internal mesh, no sets: the six side names still resolve")


def _gmsh(work: Path, names: dict | None = None) -> Path:
    """The internal mesh's box as a gmsh 2.2 file whose sides carry names.

    The physical tags are the fixed side numbers (bottom 1, right 2, top 3,
    left 4), so the side words select the same faces by number; the names are
    other words, so a run that selects by them can only do so through the sets
    MFEM reads from `$PhysicalNames`.
    """
    nz = 16
    idx = lambda i, j: j * (NX + 1) + i + 1
    nodes = [(SX * i / NX, -SZ + SZ * j / nz)
             for j in range(nz + 1) for i in range(NX + 1)]
    lines = ([(1, idx(i, 0), idx(i + 1, 0)) for i in range(NX)]
             + [(2, idx(NX, j), idx(NX, j + 1)) for j in range(nz)]
             + [(3, idx(i + 1, nz), idx(i, nz)) for i in range(NX)]
             + [(4, idx(0, j + 1), idx(0, j)) for j in range(nz)])
    quads = [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))
             for j in range(nz) for i in range(NX)]
    names = names or {1: "base", 2: "east", 3: "sea_surface", 4: "west"}
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames",
           str(len(names) + 1), *(f'1 {t} "{n}"' for t, n in names.items()),
           '2 1 "water"', "$EndPhysicalNames", "$Nodes", str(len(nodes))]
    out += [f"{k + 1} {x!r} {y!r} 0" for k, (x, y) in enumerate(nodes)]
    out += ["$EndNodes", "$Elements", str(len(lines) + len(quads))]
    k = 0
    for tag, a, b in lines:
        k += 1
        out.append(f"{k} 1 2 {tag} {tag} {a} {b}")
    for q in quads:
        k += 1
        out.append(f"{k} 3 2 1 1 " + " ".join(map(str, q)))
    out.append("$EndElements")
    work.mkdir(parents=True, exist_ok=True)
    path = work / "box.msh"
    path.write_text("\n".join(out) + "\n")
    return path


def test_gmsh_physical_names_select_boundaries(executable, tmp_path, mpi_cmd):
    """A gmsh file's `$PhysicalNames` are sets, and select what the numbers do.

    The refusal for an unknown name once said a gmsh mesh carries no names,
    which sent users to number their sides when the names worked.
    """
    work = tmp_path / "gmsh"
    block = {"type": "external", "file": str(_gmsh(work))}
    named = _run(executable, block, work, "named", ["base", "west", "east"],
                 ["sea_surface"], mpi_cmd, 1)
    numbered = _run(executable, block, work, "numbered", SIDES_2D, ["top"],
                    mpi_cmd, 1)
    assert named == numbered, "the gmsh names selected other faces than the numbers"
    res = _run(executable, block, work, "unknown", ["seafloor"], [],
               mpi_cmd, 1, expect_failure=True)
    _must_fail(res, "seafloor", "sea_surface", "gmsh $physicalnames")
    print("\n  gmsh $PhysicalNames select the same faces as the side numbers")


def test_a_named_set_outranks_a_side_word(executable, tmp_path, mpi_cmd):
    """A set named like a side word is that set: physical 3, the top face,
    named "left", makes `left` the top face, not attribute 4."""
    work = tmp_path / "gmsh_left"
    block = {"type": "external", "file": str(_gmsh(work, {3: "left"}))}
    sides = ["bottom", "right"]
    by = {d: _run(executable, block, work, f"d_{d}", sides, [d], mpi_cmd, 1)
          for d in ("left", 3, 4)}
    assert by["left"] == by[3], "left is not physical 3"
    assert by["left"] != by[4], "left fell back to its number despite the set"


def test_a_side_word_on_a_face_another_side_word_names_is_refused(
        executable, tmp_path, mpi_cmd):
    """`top` falls back to its number, 3, only when that face is not already
    named as another side: here physical 3 is "left", and `top` would have been
    the left face under another name. Aliases that are not side words
    (free_surface, absorbing) are fine and checked by the tests above."""
    work = tmp_path / "gmsh_left_top"
    block = {"type": "external", "file": str(_gmsh(work, {3: "left"}))}
    res = _run(executable, block, work, "top", ["bottom", "right"], ["top"],
               mpi_cmd, 1, expect_failure=True)
    _must_fail(res, "'top'", "'left'")


# ---------------------------------------------------------------------------
# What must break
# ---------------------------------------------------------------------------

def _must_fail(res, *fragments: str) -> None:
    assert res.returncode != 0, (
        f"the run succeeded when it should have failed:\n{res.stdout[-2000:]}")
    blob = (res.stdout + res.stderr).lower()
    for f in fragments:
        assert f.lower() in blob, (
            f"the message does not mention {f!r}:\n{res.stdout[-2000:]}\n"
            f"{res.stderr[-2000:]}")


def test_a_set_name_without_sets_is_refused(executable, tmp_path, mpi_cmd):
    """`absorbing` on an internal mesh must stop the run.

    This is the case the whole exercise is about. Before, ParseBoundarySide
    returned -1, the resolver dropped it, and the run went ahead with no
    absorbing boundary at all -- a reflecting box, no message, a plausible
    seismogram.
    """
    work = tmp_path / "noset"
    work.mkdir(parents=True, exist_ok=True)
    block = {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
             "elements": [NX, 16]}
    res = _run(executable, block, work, "noset", ["absorbing"], [],
               mpi_cmd, 1, expect_failure=True)
    _must_fail(res, "absorbing", "named set")


def test_a_misspelt_side_is_refused(executable, tmp_path, mpi_cmd):
    """And a typo."""
    work = tmp_path / "typo"
    work.mkdir(parents=True, exist_ok=True)
    block = {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
             "elements": [NX, 16]}
    res = _run(executable, block, work, "typo", ["botom"], [],
               mpi_cmd, 1, expect_failure=True)
    _must_fail(res, "botom")


def test_an_unknown_name_on_a_named_mesh_is_refused(executable, tmp_path,
                                                    mpi_cmd):
    """A mesh with sets does not make every name legal."""
    mesh_tool = _tool(executable, "box_mesh")
    work = tmp_path / "unknown"
    mesh_file = _build(mesh_tool, work)
    block = {"type": "external", "file": str(mesh_file)}
    res = _run(executable, block, work, "unknown", ["seafloor"], [],
               mpi_cmd, 1, expect_failure=True)
    # The message lists what the mesh does carry, so the fix is visible from it.
    _must_fail(res, "seafloor", "absorbing")


def test_a_dirichlet_typo_is_refused(executable, tmp_path, mpi_cmd):
    """Dirichlet accepts integers as well as names, which is the wider door."""
    work = tmp_path / "dtypo"
    work.mkdir(parents=True, exist_ok=True)
    block = {"type": "internal", "origin": [0.0, -SZ], "size": [SX, SZ],
             "elements": [NX, 16]}
    res = _run(executable, block, work, "dtypo", [], ["tpo"],
               mpi_cmd, 1, expect_failure=True)
    _must_fail(res, "tpo")
