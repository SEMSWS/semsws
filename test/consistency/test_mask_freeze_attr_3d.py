# SPDX-License-Identifier: GPL-3.0-or-later
"""The same masking, in three dimensions, where the layout is not the same.

`MaterialField` is the 2D element-local shape and `MaterialField3D` the 3D one,
and their conversions to and from a grid function are not interchangeable: an
order-3 3D element holds 64 values and the 2D pair reads and writes 16. The
tools that mask by attribute used the 2D pair unconditionally, so on a 3D mesh
`mask` aborted inside `ToParGridFunction` with a DOF count and `clip_field`
read four fifths of its marker past the end of the allocation.

Which meant the attribute options did not work in 3D at all, and no test
passed one to any tool. The FWI driver passes one of them
on every iteration whenever a region is frozen, and 3D is what the global
solver is for.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

NX, L = 3, 1000.0
ORDER = 3
NGLL = ORDER + 1
VP, RHO = 3000.0, 2500.0


def _write_mesh(path: Path) -> Path:
    """A row of `NX` cubes, attribute `e + 1` on element `e`."""
    nv_plane = 2 * (NX + 1)

    def bottom(i: int) -> int:      # (x_i, y=0, z=0)
        return i

    def back(i: int) -> int:        # (x_i, y=L, z=0)
        return NX + 1 + i

    def up(v: int) -> int:          # the same vertex at z=L
        return v + nv_plane

    elements = [
        f"{e + 1} 5 {bottom(e)} {bottom(e + 1)} {back(e + 1)} {back(e)} "
        f"{up(bottom(e))} {up(bottom(e + 1))} {up(back(e + 1))} {up(back(e))}"
        for e in range(NX)
    ]

    bdr = []
    for e in range(NX):
        b0, b1, k0, k1 = bottom(e), bottom(e + 1), back(e), back(e + 1)
        bdr += [
            f"1 3 {b0} {b1} {k1} {k0}",                              # z = 0
            f"2 3 {up(b0)} {up(b1)} {up(k1)} {up(k0)}",              # z = L
            f"3 3 {b0} {b1} {up(b1)} {up(b0)}",                      # y = 0
            f"4 3 {k0} {k1} {up(k1)} {up(k0)}",                      # y = L
        ]
    bdr += [
        f"5 3 {bottom(0)} {back(0)} {up(back(0))} {up(bottom(0))}",   # x = 0
        f"6 3 {bottom(NX)} {back(NX)} {up(back(NX))} {up(bottom(NX))}",
    ]

    vertices = []
    for z in (0.0, L):
        for y in (0.0, L):
            for i in range(NX + 1):
                vertices.append(f"{i * L:.12g} {y:.12g} {z:.12g}")

    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "3", "",
        "elements", str(NX), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "3", *vertices, "",
    ]))
    return path


def _config(path: Path, mesh: Path) -> Path:
    cfg = {
        "name": "mask freeze-attr 3d",
        "simulation": {"dimension": 3, "order": ORDER, "steps": 1,
                       "dt": 1.0e-4, "mode": "forward",
                       "directory": str(path.parent), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": VP, "rho": RHO,
                     "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "pressure", "location": [1500.0, 500.0, 500.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


def _dot(executable, mpi_cmd, nprocs, cfg, a, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(a),
             "--output", str(out)], mpi_cmd, nprocs)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


def _write_varying_model(path: Path) -> Path:
    """`columns x y z vp vs rho`, with vp different at every lattice point.

    A constant field cannot tell a correct element-local layout from a permuted
    one: every value is the same, so any reordering has the same sum of
    squares. The identity check below needs a field where it does not.
    """
    rows = ["columns x y z vp vs rho"]
    n = 0
    for k in range(2):
        for j in range(2):
            for i in range(NX + 1):
                n += 1
                vp = 2000.0 + 137.0 * n
                rows.append(f"{i * L:.12g} {j * L:.12g} {k * L:.12g} "
                            f"{vp:.12g} {vp / 2.0:.12g} {RHO:.12g}")
    path.write_text("\n".join(rows) + "\n")
    return path


def _varying_config(path: Path, mesh: Path, model: Path) -> Path:
    cfg = yaml.safe_load(_config(path.parent / "_base.yaml", mesh).read_text())
    cfg["material"] = {"type": "isotropic_elastic", "format": "grid",
                       "file": str(model), "attenuation": {"enabled": False}}
    cfg["sources"]["list"][0] = {
        "type": "force", "location": [1500.0, 500.0, 500.0],
        "direction": [0.0, 0.0, 1.0],
        "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                    "amplitude": 1.0},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


@pytest.fixture
def varying(tmp_path, executable, mpi_cmd, np_procs):
    """A 3D field whose every element carries different numbers."""
    mesh = _write_mesh(tmp_path / "row3d.mesh")
    cfg = _varying_config(tmp_path / "vary.yaml", mesh,
                          _write_varying_model(tmp_path / "model.txt"))
    bp = tmp_path / "bp_vary"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
    return bp / "vp.bp", cfg


@pytest.fixture
def field(tmp_path, executable, mpi_cmd, np_procs):
    mesh = _write_mesh(tmp_path / "row3d.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh)
    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
    return bp / "vp.bp", cfg


def _frozen_fraction(tmp_path, executable, mpi_cmd, np_procs, field,
                     attr: str, tag: str) -> float:
    vp, cfg = field
    whole = _dot(executable, mpi_cmd, np_procs, cfg, vp,
                 tmp_path / f"whole_{tag}.txt")
    out = tmp_path / f"frozen_{tag}.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(cfg), "--input", str(vp), "--output", str(out),
             "--no-sponge", "--freeze-attr", attr], mpi_cmd, np_procs)
    kept = _dot(executable, mpi_cmd, np_procs, cfg, out,
                tmp_path / f"kept_{tag}.txt")
    return kept / whole


def test_freezing_an_end_cube(tmp_path, executable, mpi_cmd, np_procs, field, same_answer_rtol):
    """Three cubes, order 3: 64 element-local DOFs each, 192 in all.

    Freezing is per element: the frozen cube is zero at all 64 of its values,
    the face it shares with its neighbour included, and the neighbour keeps its
    own -- 128 of 192. A node-wise mask kept the frozen cube's 16 face values
    (144); the 2D layout would have made it 4 of 16 an element and the
    arithmetic would not land on either.
    """
    got = _frozen_fraction(tmp_path, executable, mpi_cmd, np_procs, field,
                           "1", "end")
    assert got == pytest.approx(128.0 / 192.0, rel=max(1e-9, same_answer_rtol))


def test_freezing_the_middle_cube(tmp_path, executable, mpi_cmd, np_procs,
                                  field, same_answer_rtol):
    """Both neighbours whole, the middle cube gone: 128 of 192 again."""
    got = _frozen_fraction(tmp_path, executable, mpi_cmd, np_procs, field,
                           "2", "mid")
    assert got == pytest.approx(128.0 / 192.0, rel=max(1e-9, same_answer_rtol))


def _cross_dot(executable, mpi_cmd, nprocs, cfg, a, b, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, nprocs)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


def test_freezing_nothing_the_mesh_has_is_the_identity(tmp_path, executable,
                                                       mpi_cmd, np_procs, varying,
                                                       same_answer_rtol):
    """The round trip through a grid function has to put every value back.

    Attribute 9 is not on the mesh, so freezing it keeps every DOF and the
    output must be the input -- through the same kept-only gather a real
    freeze takes. That is what distinguishes a correct element-local layout from a
    permuted one, and it needs a field whose values differ -- which is why this
    case uses the varying model and the counting cases do not.

    `<a,b> == <a,a>` for a and b of the same norm means a == b: the equality
    case of Cauchy-Schwarz, so one cross product settles it.
    """
    vp, cfg = varying
    out = tmp_path / "kept_all.bp"
    _launch(_tool(executable, "mask"),
            ["--config", str(cfg), "--input", str(vp), "--output", str(out),
             "--no-sponge", "--freeze-attr", "9"], mpi_cmd, np_procs)

    self_dot = _dot(executable, mpi_cmd, np_procs, cfg, vp,
                    tmp_path / "vary_self.txt")
    out_dot = _dot(executable, mpi_cmd, np_procs, cfg, out,
                   tmp_path / "out_self.txt")
    cross = _cross_dot(executable, mpi_cmd, np_procs, cfg, vp, out,
                       tmp_path / "cross.txt")

    assert out_dot == pytest.approx(self_dot, rel=max(1e-12, same_answer_rtol))
    assert cross == pytest.approx(self_dot, rel=max(1e-12, same_answer_rtol))
