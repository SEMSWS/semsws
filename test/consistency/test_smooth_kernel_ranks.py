# SPDX-License-Identifier: GPL-3.0-or-later
"""A smooth with a frozen region must not depend on how many ranks ran it.

`smooth_kernel --freeze-attr` assembles the Helmholtz operator only on the
attributes not frozen and leaves the frozen ones at zero. Which DOFs are
"inside" was decided from each rank's own elements, so a DOF sitting on both the
attribute boundary and a partition boundary was inside on the rank holding the
restricted element and outside on the other. The solve then left it free on one
rank and pinned it on the other, and the post-solve restore reverted it on one
and kept it on the other -- so the field written out depended on the partition,
with the solve converging and the tool returning 0.

Comparing one rank against four is the whole statement: at one rank there are no
seams, so any difference is the seam handling. The tolerance is for the solver,
not for the defect -- CG stops at 1e-12 relative and AMG's coarsening differs by
partition, while an unsmoothed interface DOF differs from a smoothed one by a
fraction of the field itself.

The comparison is through `field_dot` and not by differencing the files: a `.bp`
records the rank count it was written with and refuses to load under another, so
there is no way to read both outputs into one process. `DOT` is a global sum over
element-local storage, and elements are not shared between ranks, so the set of
terms is the same at every partition and only the summation order differs. Two
independent products, against the field itself and against the input, so that
agreeing by coincidence takes two coincidences.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

NX, LX, LY = 8, 1000.0, 1000.0
RHO = 2500.0


def _write_mesh(path: Path) -> Path:
    """A row of eight quads: attribute 1 for the left half, 2 for the right.

    One attribute boundary, in the middle, where METIS is most likely to cut.
    """
    attrs = [1 if e < NX // 2 else 2 for e in range(NX)]
    elements = [f"{attrs[e]} 3 {e} {e + 1} {e + NX + 2} {e + NX + 1}"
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


def _write_model(path: Path) -> Path:
    """`columns x y vp vs rho`, different at every lattice point.

    A constant field smooths to itself, so it cannot tell a smoothed DOF from an
    unsmoothed one. This one has structure at the element scale, which is what
    a Helmholtz smoother acts on.
    """
    rows = ["columns x y vp vs rho"]
    n = 0
    for j in range(2):
        for i in range(NX + 1):
            n += 1
            vp = 2500.0 + 350.0 * ((n * 7) % 5)
            rows.append(f"{i * LX:.12g} {j * LY:.12g} {vp:.12g} "
                        f"{vp / 2.0:.12g} {RHO:.12g}")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path, device: str) -> Path:
    cfg = {
        "name": "smooth_kernel ranks",
        "simulation": {"dimension": 2, "order": 3, "steps": 1, "dt": 1.0e-4,
                       "mode": "forward", "directory": str(path.parent),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [4000.0, 500.0],
            "direction": [0.0, 1.0],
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
        pytest.fail(f"{exe.name} at np={np_} failed:\n"
                    f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}")


def _dot(executable, mpi_cmd, np_: int, cfg: Path, a: Path, b: Path,
         out: Path) -> float:
    """`<a, b>`, read at the rank count the files were written with."""
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, np_)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


def _smoothed_invariants(tmp_path, executable, mpi_cmd, cfg: Path,
                         extra: list[str], tag: str) -> dict[int, tuple]:
    """Smooth at one rank and at four, each reading its own export."""
    got = {}
    for np_ in (1, 4):
        bp = tmp_path / f"bp_{tag}_{np_}"
        _launch(_tool(executable, "semsws_export_model"),
                ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_)
        field = bp / "vp.bp"
        out = tmp_path / f"{tag}_np{np_}.bp"
        _launch(_tool(executable, "smooth_kernel"),
                ["--config", str(cfg), "--input", str(field),
                 "--output", str(out), "--constant", "--alpha", "800", *extra],
                mpi_cmd, np_)
        got[np_] = (
            _dot(executable, mpi_cmd, np_, cfg, out, out,
                 tmp_path / f"{tag}_self_{np_}.txt"),
            _dot(executable, mpi_cmd, np_, cfg, out, field,
                 tmp_path / f"{tag}_cross_{np_}.txt"),
        )
    return got


def test_a_restricted_smooth_is_the_same_at_one_rank_and_four(
    tmp_path, executable, mpi_cmd, device_type, same_answer_rtol):
    mesh = _write_mesh(tmp_path / "row.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh,
                  _write_model(tmp_path / "m.txt"), device_type)

    got = _smoothed_invariants(tmp_path, executable, mpi_cmd, cfg,
                               ["--freeze-attr", "2"], "restricted")
    for k, name in ((0, "<s,s>"), (1, "<s,input>")):
        one, four = got[1][k], got[4][k]
        rel = abs(four - one) / abs(one)
        print(f"restricted {name}: np1 {one:.12e}  np4 {four:.12e}  "
              f"rel {rel:.3e}")
        assert rel < same_answer_rtol, (
            f"{name} differs by {rel:.3e} between one rank and four. Every DOF "
            f"is local at np=1, so this is the restricted set being decided "
            f"per rank on the attribute boundary"
        )


def test_an_unrestricted_smooth_is_also_the_same(
    tmp_path, executable, mpi_cmd, device_type, same_answer_rtol):
    """The control: without `--freeze-attr` there is no set to disagree about.

    If this drifted too, the difference above would be the solver rather than
    the restriction, and the test above would prove nothing.
    """
    mesh = _write_mesh(tmp_path / "row.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh,
                  _write_model(tmp_path / "m.txt"), device_type)

    got = _smoothed_invariants(tmp_path, executable, mpi_cmd, cfg, [], "plain")
    for k, name in ((0, "<s,s>"), (1, "<s,input>")):
        one, four = got[1][k], got[4][k]
        rel = abs(four - one) / abs(one)
        print(f"plain {name}: rel {rel:.3e}")
        assert rel < same_answer_rtol
