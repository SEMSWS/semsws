# SPDX-License-Identifier: GPL-3.0-or-later
"""Freezing a region must not freeze the ones nobody named.

`mask` once took a positive list: it zeroed every DOF outside the attributes
given. An FWI driver has the other list -- `frozen_attributes`, the regions to
hold still -- and turning one into the other needs the mesh's attribute set,
which the driver does not have. Guessing it is not a smaller answer: every attribute
above the guess is zeroed for the whole inversion, those regions keep their
starting model, the misfit still falls because the rest of the model updates,
and the only trace is a DOF count on a stdout the caller discards.

So the tool takes that list, `--freeze-attr`, and the complement is taken
here, where the mesh is. The test is a mesh with five attributes and one
frozen: what survives has to be the other four, whole, and nothing of the
frozen one.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402

NX, LX, LY = 5, 1000.0, 1000.0
VP, RHO = 3000.0, 2500.0


def _write_mesh(path: Path) -> Path:
    """One row of five quads, attributes 1..5 left to right."""
    elements = [f"{e + 1} 3 {e} {e + 1} {e + NX + 2} {e + NX + 1}"
                for e in range(NX)]
    bdr = ([f"1 1 {i} {i + 1}" for i in range(NX)]
           + [f"3 1 {NX + 1 + i} {NX + 2 + i}" for i in range(NX)]
           + [f"4 1 0 {NX + 1}", f"2 1 {NX} {2 * NX + 1}"])
    vertices = ([f"{i * LX:.12g} 0" for i in range(NX + 1)]
                + [f"{i * LX:.12g} {LY:.12g}" for i in range(NX + 1)])
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", str(NX), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "2", *vertices, "",
    ]))
    return path


def _config(path: Path, mesh: Path) -> Path:
    cfg = {
        "name": "mask freeze-attr",
        "simulation": {"dimension": 2, "order": 3, "steps": 1, "dt": 1.0e-4,
                       "mode": "forward", "directory": str(path.parent),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": VP, "rho": RHO,
                     "attenuation": {"enabled": False}},
        # No absorbing sides, so the sponge is inactive and the attribute mask
        # is the only thing acting.
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "pressure", "location": [2500.0, 500.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> str:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res.stdout


@pytest.fixture
def field(tmp_path, executable, mpi_cmd, np_procs):
    """A constant vp on a five-attribute mesh, and the config beside it."""
    mesh = _write_mesh(tmp_path / "row.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh)
    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
    return bp / "vp.bp", cfg


def _dot(executable, mpi_cmd, nprocs, cfg, a, b, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, nprocs)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


def test_freezing_one_attribute_keeps_all_the_others(
    tmp_path, executable, mpi_cmd, np_procs, field, same_answer_rtol):
    """Five attributes, one frozen: four fifths of the energy must survive.

    A caller that guessed the attribute set as `1..max(frozen)+8` would keep
    everything here by luck; a caller that guessed low -- and any guess is low
    on some mesh -- would zero the rest. Naming what is frozen cannot be wrong
    in either direction, because the tool reads the set off the mesh.
    """
    vp, cfg = field
    whole = _dot(executable, mpi_cmd, np_procs, cfg, vp, vp,
                 tmp_path / "whole.txt")

    out = tmp_path / "frozen.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(cfg), "--input", str(vp), "--output", str(out),
             "--no-sponge", "--freeze-attr", "1"], mpi_cmd, np_procs)
    kept = _dot(executable, mpi_cmd, np_procs, cfg, out, out,
                tmp_path / "kept.txt")

    # The field is constant and the five elements are identical, so the energy
    # left is exactly the fraction of elements kept. Freezing is per element:
    # the frozen element is zero at every one of its values, its edge with
    # attribute 2 included, and attribute 2 keeps its own values on that edge.
    assert kept / whole == pytest.approx(4.0 / 5.0, rel=max(1e-9, same_answer_rtol)), (
        f"kept {kept / whole:.6f} of the field, expected {4 / 5}"
    )


def test_freezing_the_far_attribute_is_not_a_no_op(
    tmp_path, executable, mpi_cmd, np_procs, field, same_answer_rtol):
    """Attribute 5 is the one a guessed upper bound gets wrong first."""
    vp, cfg = field
    whole = _dot(executable, mpi_cmd, np_procs, cfg, vp, vp,
                 tmp_path / "whole.txt")

    out = tmp_path / "frozen5.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(cfg), "--input", str(vp), "--output", str(out),
             "--no-sponge", "--freeze-attr", "5"], mpi_cmd, np_procs)
    kept = _dot(executable, mpi_cmd, np_procs, cfg, out, out,
                tmp_path / "kept5.txt")

    # The other end of the row, so the same count by symmetry.
    assert kept / whole == pytest.approx(4.0 / 5.0, rel=max(1e-9, same_answer_rtol))


def test_freezing_an_attribute_in_the_middle_leaves_its_neighbours_whole(
    tmp_path, executable, mpi_cmd, np_procs, field, same_answer_rtol):
    """Two unfrozen neighbours, each keeping its values on the shared edge.

    Per element, not per node: the frozen element loses its edges and the
    neighbours keep theirs. A node-wise mask either kept the frozen element's
    edge values (72/80) or zeroed the neighbours' (56/80); only 64/80 is both.
    """
    vp, cfg = field
    whole = _dot(executable, mpi_cmd, np_procs, cfg, vp, vp,
                 tmp_path / "whole.txt")

    out = tmp_path / "frozen3.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(cfg), "--input", str(vp), "--output", str(out),
             "--no-sponge", "--freeze-attr", "3"], mpi_cmd, np_procs)
    kept = _dot(executable, mpi_cmd, np_procs, cfg, out, out,
                tmp_path / "kept3.txt")

    assert kept / whole == pytest.approx(4.0 / 5.0, rel=max(1e-9, same_answer_rtol))


def test_freezing_everything_is_refused(tmp_path, executable, mpi_cmd,
                                        np_procs, field, same_answer_rtol):
    vp, cfg = field
    res = subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, "mask")), "--config", str(cfg),
         "--input", str(vp), "--output", str(tmp_path / "none.bp"),
         "--no-sponge", "--freeze-attr", "1,2,3,4,5"],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0
    assert "freeze-attr" in res.stderr


def test_the_sponge_taper_is_the_runs_sponge(
    tmp_path, executable, mpi_cmd, np_procs, field):
    """`--taper` follows the sponge the run applies, node by node.

    The tool now asks the operator's own SpongeRegion where the sponge is, so
    a spherical chunk or a side named through the mesh's sets is masked where
    the run damps. On a box it has to keep giving the cosine taper of the
    distance to the absorbing faces: checked at every node against that
    formula, with the left and bottom sides absorbing.
    """
    import struct

    import numpy as np

    vp, cfg = field
    c = yaml.safe_load(cfg.read_text())
    thickness = 300.0
    c["boundary"]["absorbing"].update({"sides": ["left", "bottom"],
                                       "thickness": thickness})
    sponge_cfg = tmp_path / "sponge.yaml"
    sponge_cfg.write_text(yaml.safe_dump(c, sort_keys=False))

    out = tmp_path / "tapered.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(sponge_cfg), "--input", str(vp), "--output", str(out),
             "--taper"], mpi_cmd, np_procs)
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(f"dump {tmp_path / 'v.raw'} {out}\ncoords {tmp_path / 'x.raw'}\n")
    _launch(_tool(executable, "field_raw"),
            ["--config", str(sponge_cfg), "--batch", str(jobs)], mpi_cmd, np_procs)

    def raw(path):
        b = path.read_bytes()
        nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
        return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof)

    v, x = raw(tmp_path / "v.raw")[0], raw(tmp_path / "x.raw")
    d = np.minimum(x[0], x[1])            # distance to the left and bottom faces
    w = np.where(d < thickness, 0.5 * (1.0 - np.cos(np.pi * np.clip(d, 0, None) / thickness)), 1.0)
    assert (d < thickness).any() and (d >= thickness).any()
    np.testing.assert_allclose(v, VP * w, rtol=1e-6, atol=1e-6 * VP)
