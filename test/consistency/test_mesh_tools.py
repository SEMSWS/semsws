# SPDX-License-Identifier: GPL-3.0-or-later
"""The mesh tools write the mesh they were given, and refuse what they cannot do.

A mesh written as one file -- combine_mesh, refine_mesh --save-as-one and its
serial default, and the solver's vis.mesh -- went out through ParMesh's
PrintAsOne: every partition's vertices on their own, the seams between
partitions as boundary elements, the named sets dropped with the v1.0 header,
and in combine_mesh each element's attribute replaced by its rank. The file
read back as a different mesh, and nothing said so. Here a two-band box with
named sets is written each of those ways and read back as the same mesh.

The rest are the tools' refusals: a write that fails, a rank count that does
not match the parts, an option that does nothing where it was given, and a
number that is not one.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

from conftest import box_run, launcher_argv, sim_timeout  # noqa: E402
from sem_tools import mesh_summary, tool_path

NX, NZ = 16, 4          # lateral elements; elements per band


def _box(work: Path, exe: Path) -> Path:
    """A 2D box of two bands with their names, at geometry order 2."""
    mesh = work / "box.mesh"
    spec = {"box": {"dimension": 2, "origin": [0.0, -2000.0], "size": [4000.0],
                    "elements": [NX],
                    "bands": [{"name": "upper", "thickness": 1000.0,
                               "elements": NZ, "attribute": 1},
                              {"name": "lower", "thickness": 1000.0,
                               "elements": NZ, "attribute": 2}]}}
    cfg = work / "box.yaml"
    cfg.write_text(yaml.safe_dump(box_run(spec, mesh)))
    _ok(subprocess.run([str(tool_path(exe, "box_mesh")), "--config", str(cfg)],
                       capture_output=True, text=True, timeout=sim_timeout(120)))
    return mesh


def _run_config(work: Path, mesh: Path, **extra) -> Path:
    cfg = {
        "simulation": {"dimension": 2, "order": 4, "dt": 2.0e-4, "steps": 10,
                       "directory": str(work / "out")},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 2.0,
                 "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": 3000.0, "vs": 1700.0, "rho": 2400.0},
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [2050.0, -1050.0],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
        **extra,
    }
    path = work / "run.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _ok(p: subprocess.CompletedProcess) -> subprocess.CompletedProcess:
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def _refused(p: subprocess.CompletedProcess, *words: str) -> str:
    out = p.stdout + p.stderr
    assert p.returncode != 0, out
    for w in words:
        assert w in out, out
    # A refusal, not a crash.
    assert "Segmentation" not in out and "MPI_ERR" not in out, out
    return out


def _mpi(n: int, *argv) -> list[str]:
    return [*launcher_argv(n), *(str(a) for a in argv)]


def _call(argv: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, cwd=cwd,
                          timeout=sim_timeout(300))


@pytest.fixture(scope="module")
def box(tmp_path_factory, executable):
    work = tmp_path_factory.mktemp("mesh_tools")
    mesh = _box(work, executable)
    want = mesh_summary(mesh)
    # The mesh has what the checks below look for.
    assert want["version"] == "MFEM mesh v1.3", want
    assert want["elements"] == {1: NX * NZ, 2: NX * NZ}, want
    assert "base of upper" in want["bdr_attribute_sets"], want
    return work, mesh, want


def _partition(executable, src: Path, out: Path, n: int, *extra) -> Path:
    _ok(_call([str(tool_path(executable, "partition_mesh")), "-n", str(n),
               *extra, str(src), str(out)]))
    return out


# --- one file, the mesh it was ----------------------------------------------

def test_combine_mesh_writes_the_mesh_that_was_partitioned(box, executable):
    work, mesh, want = box
    parts = _partition(executable, mesh, work / "p4", 4)
    combined = work / "combined.mesh"
    _ok(_call(_mpi(4, tool_path(executable, "combine_mesh"), parts, combined)))
    assert mesh_summary(combined) == want


def test_refine_mesh_writes_one_file_as_the_mesh(box, executable):
    work, mesh, want = box
    d = work / "refine_one"
    d.mkdir()
    cfg = _run_config(d, mesh)
    tool = tool_path(executable, "refine_mesh")
    _ok(_call(_mpi(2, tool, "--config", cfg, "--max-refinements", 0,
                   "--output-dir", d / "parts", "--save-as-one", d / "one.mesh")))
    assert mesh_summary(d / "one.mesh") == want
    # The serial default: refined.mesh in the working directory.
    _ok(_call(_mpi(1, tool, "--config", cfg, "--max-refinements", 0), cwd=d))
    assert mesh_summary(d / "refined.mesh") == want


def test_vis_mesh_is_the_runs_mesh(box, executable):
    work, mesh, want = box
    d = work / "vis"
    d.mkdir()
    cfg = _run_config(d, mesh, vis={"mesh": {"enabled": True}, "directory": str(d / "vis")})
    _ok(_call(_mpi(2, executable, "--check", "--config", cfg)))
    assert mesh_summary(d / "vis" / "mesh.mesh") == want


# --- the parts and the ranks ------------------------------------------------

def test_combine_mesh_refuses_another_rank_count(box, executable):
    work, mesh, _ = box
    parts = _partition(executable, mesh, work / "p3", 3)
    _refused(_call(_mpi(2, tool_path(executable, "combine_mesh"), parts,
                        work / "wrong.mesh")), "3", "2")


# --- a write that fails, fails ----------------------------------------------

def test_a_mesh_that_cannot_be_written_is_an_error(box, executable, tmp_path):
    work, mesh, _ = box
    nowhere = tmp_path / "no" / "such" / "dir"
    parts = _partition(executable, mesh, work / "p2", 2)
    _refused(_call(_mpi(2, tool_path(executable, "combine_mesh"), parts,
                        nowhere / "c.mesh")), str(nowhere))

    cfg = _run_config(tmp_path, mesh)
    refine = tool_path(executable, "refine_mesh")
    _refused(_call(_mpi(1, refine, "--config", cfg, "--max-refinements", 0,
                        "--save-as-one", nowhere / "r.mesh")), str(nowhere))

    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("a read-only directory is writable here (root?)")
        _refused(_call(_mpi(2, refine, "--config", cfg, "--max-refinements", 0,
                            "--output-dir", locked)), str(locked))
    finally:
        locked.chmod(stat.S_IRWXU)

    spec = {"box": {"dimension": 2, "size": [100.0], "elements": [2],
                    "bands": [{"name": "a", "thickness": 50.0, "elements": 1,
                               "attribute": 1}]}}
    bad = tmp_path / "bad_box.yaml"
    bad.write_text(yaml.safe_dump(box_run(spec, nowhere / "b.mesh")))
    _refused(_call([str(tool_path(executable, "box_mesh")), "--config",
                    str(bad)]), str(nowhere))

    _refused(_call([str(tool_path(executable, "tag_interface")), "--between",
                    "1:2", "--name", "base of upper", str(mesh),
                    str(nowhere / "t.mesh")]),
             str(nowhere))


def test_a_stale_plan_beside_the_parts_goes(box, executable):
    """partition_mesh --internal writes parts with no record; a plan left in
    that directory by an earlier mesh would be read as theirs."""
    work, _, _ = box
    out = work / "internal"
    out.mkdir()
    stale = out / "mesh.mesh.plan"
    stale.write_text("# semsws-GR mesh plan\nmesh_provenance 1\nmodel prem\n")
    _ok(_call([str(tool_path(executable, "partition_mesh")), "-n", "2",
               "--internal", "--dim", "2", "--size", "100,100",
               "--elements", "2,2", str(out)]))
    assert not stale.exists()


# --- refine_mesh's options --------------------------------------------------

def test_max_refinements_is_a_cap(box, executable):
    work, mesh, want = box
    d = work / "cap"
    d.mkdir()
    cfg = _run_config(d, mesh)      # needs no refinement at 2 Hz
    tool = tool_path(executable, "refine_mesh")
    p = _ok(_call(_mpi(1, tool, "--config", cfg, "--max-refinements", 2,
                       "--save-as-one", d / "capped.mesh")))
    assert "Refinement levels needed: 0" in p.stdout, p.stdout
    assert mesh_summary(d / "capped.mesh")["elements"] == want["elements"]
    _refused(_call(_mpi(1, tool, "--config", cfg, "--max-refinements", -1)),
             "--max-refinements")


# --- partition_mesh's options -----------------------------------------------

def test_partition_mesh_refuses_what_it_would_ignore(box, executable, tmp_path):
    _, mesh, _ = box
    tool = str(tool_path(executable, "partition_mesh"))
    internal = ["--internal", "--size", "100,100", "--elements", "2,2"]
    _refused(_call([tool, "-n", "2", *internal, "--dim", "7", str(tmp_path / "a")]),
             "--dim")
    for opt, val in (("--dim", "2"), ("--origin", "0,0"), ("--size", "1,1")):
        _refused(_call([tool, "-n", "2", opt, val, str(mesh), str(tmp_path / "b")]),
                 opt)
    _refused(_call([tool, "-n", "4", "--grid", "2,2", str(mesh),
                    str(tmp_path / "c")]), "--grid")
    # The grid is checked against the mesh's own dimension: 2D here, so its
    # third entry has no axis to divide.
    _refused(_call([tool, "-n", "8", "--method", "cartesian", "--grid", "2,2,2",
                    str(mesh), str(tmp_path / "d")]), "--grid")
    _ok(_call([tool, "-n", "4", "--method", "cartesian", "--grid", "2,2",
               str(mesh), str(tmp_path / "e")]))
    assert sorted(p.name for p in (tmp_path / "e").glob("mesh.mesh.*")
                  if not p.name.endswith(".plan")) == [
        f"mesh.mesh.{r:06d}" for r in range(4)]


# --- tag_interface and box_mesh: numbers that are numbers -------------------

def test_tag_interface_refuses_a_bad_attribute(box, executable, tmp_path):
    _, mesh, _ = box
    tool = str(tool_path(executable, "tag_interface"))
    out = str(tmp_path / "t.mesh")
    _refused(_call([tool, "--between", "1:2", "--name", "seam", "--attribute",
                    "0", str(mesh), out]), "--attribute")
    # 2^32 + 1 is not attribute 1.
    _refused(_call([tool, "--between", "4294967297:2", "--name", "seam",
                    str(mesh), out]), "--between")


def test_box_mesh_refuses_a_number_with_a_tail(executable, tmp_path):
    spec = {"box": {"dimension": 2, "size": [100.0], "elements": [2],
                    "bands": [{"name": "a", "thickness": 50.0, "elements": 1,
                               "attribute": 1}]}}
    cfg = tmp_path / "b.yaml"
    cfg.write_text(yaml.safe_dump(box_run(spec, tmp_path / "b.mesh")))
    _refused(_call([str(tool_path(executable, "box_mesh")), "--config", str(cfg),
                    "--surface-samples", "3x"]), "--surface-samples")
