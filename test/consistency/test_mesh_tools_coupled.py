# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh tools on a fluid-solid mesh, and the coupled run on what they write.

A coupled run reads more off its mesh than a single-physics one: the fluid
and solid element sets it splits the mesh by, the `fluid_solid` boundary the
two sides exchange across, and `free_surface` for the water's p = 0. A tool
that kept the elements and lost a set, or split a seam into two boundaries,
would leave a mesh the coupled run refuses, or one it runs on with the
interface somewhere else. So, on a box of water over rock from box_mesh and on
a gmsh mesh named by tag_interface:

1. partition_mesh (metis and metis_coupled) -> combine_mesh, and refine_mesh's
   partitions and its one file, keep every element attribute, the boundary
   and every named set; refined, each child has its parent's attribute and
   the interface is its parent faces' halves;
2. a coupled run starts on the mesh, its parts, the recombined mesh and the
   refined one -- VerifySharedDofConsistency passing at setup -- and the first
   three record the same seafloor traces at one rank and at four;
3. on the refined flat box the run matches one on the box box_mesh builds
   with twice the elements;
4. vis.mesh of a coupled run is the parent mesh with its sets;
5. refine_mesh chooses its levels from each side's own material: the water's
   vp, the rock's slowest speed, with an anisotropic rock and with a gridded
   water.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from conftest import box_run, launcher_argv, sim_timeout  # noqa: E402
from sem_tools import mesh_summary, read_mesh, station_traces, tool_path

LX, WATER, ROCK = 2000.0, 300.0, 700.0
NX, NW, NR = 20, 3, 7               # elements across, in the water, in the rock
GMSH = (Path(__file__).resolve().parents[1]
        / "coupling/specfem_2d_fluid_solid_visco/probe.msh")

WATER_MAT = {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
             "vp": 1500.0, "rho": 1020.0}
ROCK_MAT = {"attribute": 2, "type": "isotropic_elastic", "format": "constant",
            "vp": 3000.0, "vs": 1700.0, "rho": 2500.0}


def _call(argv, cwd=None) -> subprocess.CompletedProcess:
    p = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                       cwd=cwd, timeout=sim_timeout(600))
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def _box(exe: Path, work: Path, name: str, scale: int = 1,
         geometry_order: int = 1) -> Path:
    """Water over rock, `scale` times the elements each way."""
    mesh = work / f"{name}.mesh"
    spec = {"box": {"dimension": 2, "origin": [0.0, -(WATER + ROCK)],
                    "size": [LX], "elements": [NX * scale],
                    "geometry_order": geometry_order,
                    "bands": [{"name": "water", "thickness": WATER,
                               "elements": NW * scale, "attribute": 1,
                               "fluid": True},
                              {"name": "rock", "thickness": ROCK,
                               "elements": NR * scale, "attribute": 2}]}}
    cfg = work / f"{name}.box.yaml"
    cfg.write_text(yaml.safe_dump(box_run(spec, mesh)))
    _call([tool_path(exe, "box_mesh"), "--config", cfg])
    return mesh


def _run_config(path: Path, mesh: dict, out: Path, *, fluid=None, solid=None,
                vis: Path | None = None, max_freq: float = 20.0) -> Path:
    cfg = {
        "simulation": {"dimension": 2, "order": 4, "dt": 1.0e-4, "steps": 3000,
                       "directory": str(out)},
        "mesh": {**mesh, "max_freq": max_freq, "ppw": 5.0},
        "material": {"type": "coupled", "fluid": fluid or WATER_MAT,
                     "solid": solid or ROCK_MAT},
        "boundary": {"dirichlet": ["free_surface"]},
        "device": {"type": "cpu"},
        # In the water, and stations on the seafloor.
        "sources": {"list": [{
            "type": "pressure", "location": [1000.0, -150.0],
            "wavelet": {"type": "ricker", "frequency": 10.0, "delay": 0.12,
                        "amplitude": 1.0}}]},
        "receivers": {"type": ["VEL"], "output": {"formats": ["hdf5"]},
                      "line": {"start": [800.0, -WATER], "end": [1200.0, -WATER],
                               "n_points": 3}},
    }
    if vis is not None:
        cfg["vis"] = {"mesh": {"enabled": True}, "directory": str(vis)}
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _external(mesh: Path) -> dict:
    return {"type": "external", "file": str(mesh)}


def _prepart(parts: Path, n: int) -> dict:
    return {"type": "prepart_mfem",
            "prepart_mfem": {"directory": str(parts), "n_parts": n}}


def _traces(out: Path) -> np.ndarray:
    rows = []
    for f in sorted(out.glob("*.h5")):
        rows += [v.ravel() for _, v in sorted(station_traces(f, ["VEL"]).items())]
    assert rows, f"no VEL traces under {out}"
    return np.concatenate(rows)


def _run(exe: Path, work: Path, name: str, mesh: dict, np_: int, **kw) -> np.ndarray:
    """A coupled run that starts -- VerifySharedDofConsistency aborts the
    setup of one that does not -- and its seafloor traces."""
    out = work / f"out_{name}_np{np_}"
    cfg = _run_config(work / f"{name}_np{np_}.yaml", mesh, out, **kw)
    _call([*launcher_argv(np_), exe, "--config", cfg], cwd=work)
    return _traces(out)


def _same(a: np.ndarray, b: np.ndarray, rtol: float, what: str) -> None:
    scale = np.max(np.abs(a))
    assert scale > 0, what
    err = np.max(np.abs(a - b)) / scale
    assert err <= rtol, f"{what}: max |diff| / max |trace| = {err:.3e} > {rtol:g}"


def _partition(exe, src: Path, out: Path, n: int, *extra) -> Path:
    _call([tool_path(exe, "partition_mesh"), "-n", n, *extra, src, out])
    return out


def _combine(exe, parts: Path, n: int, out: Path) -> Path:
    _call([*launcher_argv(n), tool_path(exe, "combine_mesh"), parts, out])
    return out


def _refine(exe, work: Path, src: Path, n: int, name: str, **kw) -> tuple:
    """refine_mesh at `n` ranks: its partitions, recombined, and its one file."""
    cfg = _run_config(work / f"{name}.refine.yaml", _external(src),
                      work / "unused", **kw)
    parts, one = work / f"{name}_parts", work / f"{name}_one.mesh"
    p = _call([*launcher_argv(n), tool_path(exe, "refine_mesh"), "--config", cfg,
               "--output-dir", parts, "--save-as-one", one], cwd=work)
    return parts, one, p.stdout


# --- the meshes --------------------------------------------------------------

@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("mesh_tools_coupled")


@pytest.fixture(scope="module", params=["box", "box_order2", "gmsh"])
def source(request, work, executable):
    """A fluid-solid mesh with its sets: (path, fluid attribute)."""
    if request.param == "gmsh":
        d = work / "gmsh"
        d.mkdir()
        shutil.copy(GMSH, d / "probe.msh")
        mesh = d / "probe.mesh"
        _call([tool_path(executable, "tag_interface"), "--between", "1:2",
               d / "probe.msh", mesh])
    else:
        mesh = _box(executable, work, request.param,
                    geometry_order=2 if request.param == "box_order2" else 1)
    s = mesh_summary(mesh)
    assert s["version"] == "MFEM mesh v1.3", s
    assert "fluid_solid" in s["bdr_attribute_sets"], s
    if request.param != "gmsh":
        for name in ("free_surface", "base of water"):
            assert name in s["bdr_attribute_sets"], s
        for name in ("fluid", "solid"):
            assert name in s["attribute_sets"], s
    return mesh


def _interface_faces(summary: dict) -> int:
    return sum(summary["boundary"][a]
               for a in summary["bdr_attribute_sets"]["fluid_solid"])


# --- 1. the tools keep the coupled mesh --------------------------------------

@pytest.mark.parametrize("method", [[], ["--method", "metis_coupled",
                                         "--fluid-attributes", "1"]],
                         ids=["metis", "metis_coupled"])
def test_partition_and_combine_keep_the_coupled_mesh(source, work, executable,
                                                     method):
    tag = f"{source.stem}_{'mc' if method else 'm'}"
    parts = _partition(executable, source, work / f"p4_{tag}", 4, *method)
    combined = _combine(executable, parts, 4, work / f"c_{tag}.mesh")
    assert mesh_summary(combined) == mesh_summary(source)


def _parent_of(src: dict, centre: list[float]) -> int:
    """The attribute of the source element whose box holds `centre`."""
    v = src["vertices"]
    for attr, ids in src["elements"]:
        xs = [v[i][0] for i in ids]
        ys = [v[i][1] for i in ids]
        if min(xs) <= centre[0] <= max(xs) and min(ys) <= centre[1] <= max(ys):
            return attr
    raise AssertionError(f"no source element holds {centre}")


@pytest.mark.parametrize("nranks", [1, 4])
def test_refine_keeps_the_coupled_mesh(source, work, executable, nranks):
    # 40 Hz: two levels on the box, one on the finer gmsh mesh.
    parts, one, out = _refine(executable, work, source, nranks,
                              f"r_{source.stem}_{nranks}", max_freq=40.0)
    levels = int(re.search(r"Refinement levels needed: (\d+)", out).group(1))
    assert levels >= 1, out
    src = mesh_summary(source)
    combined = _combine(executable, parts, nranks, work / f"rc_{source.stem}_{nranks}.mesh")
    for refined in (one, combined):
        got = mesh_summary(refined)
        # Every set as it was, every count 4x per level in 2D, and the
        # interface exactly its parent faces' halves.
        assert got["attribute_sets"] == src["attribute_sets"], refined
        assert got["bdr_attribute_sets"] == src["bdr_attribute_sets"], refined
        assert got["elements"] == {a: n * 4 ** levels
                                   for a, n in src["elements"].items()}, refined
        assert got["boundary"] == {a: n * 2 ** levels
                                   for a, n in src["boundary"].items()}, refined
        assert _interface_faces(got) == _interface_faces(src) * 2 ** levels
        assert got.get("nodes") == src.get("nodes"), refined

    # Each child has its parent's attribute, where the coordinates are in
    # the vertices to say which parent that is.
    src_full, fine = read_mesh(source), read_mesh(one)
    if src_full["vertices"] is None:
        return
    v = fine["vertices"]
    for attr, ids in fine["elements"]:
        centre = [sum(v[i][d] for i in ids) / len(ids) for d in range(2)]
        assert attr == _parent_of(src_full, centre), centre


# --- 2-4. the coupled run on what the tools write ----------------------------

@pytest.fixture(scope="module")
def box(work, executable):
    return _box(executable, work, "run_box")


@pytest.mark.parametrize("nranks", [1, 4])
def test_coupled_runs_on_the_tools_meshes(box, work, executable, nranks,
                                          same_answer_rtol, solver_precision):
    d = work / f"runs_{nranks}"
    # A combined mesh lists its elements rank by rank, and metis_coupled cuts
    # other parts: the sums run in another order. In double that is below
    # same_answer_rtol; in single, over this coupled run's 3000 steps, it
    # reaches about 1e-4 of the peak.
    reordered = 2e-4 if solver_precision == "single" else same_answer_rtol
    d.mkdir()
    original = _run(executable, d, "original", _external(box), nranks)

    parts = _partition(executable, box, d / "parts", nranks)
    _same(original, _run(executable, d, "prepart", _prepart(parts, nranks), nranks),
          same_answer_rtol, "partition_mesh parts")

    coupled = _partition(executable, box, d / "parts_mc", nranks,
                         "--method", "metis_coupled", "--fluid-attributes", "1")
    _same(original, _run(executable, d, "prepart_mc", _prepart(coupled, nranks),
                         nranks),
          reordered, "metis_coupled parts")

    combined = _combine(executable, _partition(executable, box, d / "p4", 4), 4,
                        d / "combined.mesh")
    _same(original, _run(executable, d, "combined", _external(combined), nranks),
          reordered, "combine_mesh")

    # The refined mesh is another mesh: it starts, its parts and its one file.
    rparts, one, _ = _refine(executable, d, box, nranks, "refined")
    _same(_run(executable, d, "refined_one", _external(one), nranks),
          _run(executable, d, "refined_parts", _prepart(rparts, nranks), nranks),
          reordered, "refine_mesh's parts against its one file")


@pytest.mark.parametrize("nranks", [1, 4])
def test_refined_box_runs_as_the_finer_box(box, work, executable, nranks,
                                           same_answer_rtol, solver_precision):
    d = work / f"finer_{nranks}"
    d.mkdir()
    _, one, out = _refine(executable, d, box, nranks, "refined")
    assert "Refinement levels needed: 1" in out, out
    finer = _box(executable, d, "finer", scale=2)
    # Two meshes of one box, not two routes to one computation: the refined
    # nodes are midpoints, the finer box's are computed afresh, and in single
    # the coordinates differ in the last place and the traces with them. In
    # double they agree to same_answer_rtol.
    rtol = 5e-4 if solver_precision == "single" else same_answer_rtol
    _same(_run(executable, d, "finer", _external(finer), nranks),
          _run(executable, d, "refined", _external(one), nranks),
          rtol, "refined box against the box built at twice the count")


def test_coupled_vis_mesh_is_the_parent_mesh(box, work, executable):
    d = work / "vis"
    d.mkdir()
    _run(executable, d, "vis", _external(box), 4, vis=d / "vis")
    assert mesh_summary(d / "vis" / "mesh.mesh") == mesh_summary(box)


# --- 5. refine_mesh's levels come from each side -----------------------------

def _report(stdout: str) -> dict[int, tuple[float, float]]:
    """Attribute -> (v_min, PPW_min) from the mesh report."""
    rows = re.findall(r"Attr (\d+): \d+ elems, v_max=\S+, v_min=(\S+), "
                      r"PPW_min=(\S+),", stdout)
    return {int(a): (float(v), float(p)) for a, v, p in rows}


GRID_WATER = {"attribute": 1, "type": "isotropic_acoustic", "format": "grid",
              "file": "water.txt"}


def _tilted(vs0: float) -> dict:
    return {"attribute": 2, "type": "anisotropic_elastic",
            "parameterization": "thomsen", "format": "constant",
            "vp0": 1.8 * vs0, "vs0": vs0, "epsilon": 0.15, "delta": 0.05,
            "tilt": 30.0, "rho": 2500.0}


@pytest.mark.parametrize("fluid,solid,slow", [
    (WATER_MAT, _tilted(3000.0), 1),     # the water decides
    (GRID_WATER, _tilted(600.0), 2),     # the tilted rock decides
    (GRID_WATER, ROCK_MAT, 1),
], ids=["constant-water_fast-tilted-rock", "grid-water_slow-tilted-rock",
        "grid-water_isotropic-rock"])
def test_refine_levels_come_from_each_side(box, work, executable, fluid, solid,
                                           slow):
    d = work / f"levels_{fluid['format']}_{solid['type']}_{slow}"
    d.mkdir()
    (d / "water.txt").write_text("columns x y vp rho\n" + "".join(
        f"{x} {y} 1500.0 1020.0\n" for x in (0.0, LX) for y in (-1000.0, 0.0)))
    want_v = {1: 1500.0, 2: solid.get("vs0", solid.get("vs"))}
    kw = {"fluid": fluid, "solid": solid, "max_freq": 40.0}
    cfg = _run_config(d / "run.yaml", _external(box), d / "out", **kw)
    tool = tool_path(executable, "refine_mesh")

    before = _call([*launcher_argv(2), tool, "--config", cfg, "--max-refinements",
                    0, "--output-dir", d / "p0"], cwd=d).stdout
    report = _report(before)
    for attr, v in want_v.items():
        assert report[attr][0] == pytest.approx(v, rel=1e-6), (attr, before)
    worst = min(report, key=lambda a: report[a][1])
    assert worst == slow, before
    want_levels = math.ceil(math.log2(5.0 / report[worst][1]))

    after = _call([*launcher_argv(2), tool, "--config", cfg, "--output-dir",
                   d / "p1"], cwd=d).stdout
    assert f"Refinement levels needed: {want_levels}" in after, after
    assert all(ppw >= 5.0 for _, ppw in _report(after).values()), after
