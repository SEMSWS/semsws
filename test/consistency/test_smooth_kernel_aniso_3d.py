# SPDX-License-Identifier: GPL-3.0-or-later
"""Anisotropic smoothing has three axes in three dimensions.

`smooth_kernel` selects anisotropic smoothing on `--alpha-x` and `--alpha-y`
with no dimension test and no third option, and the coefficients it reaches --
`AnisoConstantCoefficient` and `AnisoVpSquaredCoefficient` -- were built as
`MatrixCoefficient(2)` with `K.SetSize(2, 2)` whatever the mesh was. MFEM's
`DiffusionIntegrator::AssembleElementMatrix` verifies
`MQ->GetWidth() == spaceDim`, so a 3D run did not smooth anisotropically along
two axes and leave the third alone: it aborted inside MFEM with a message about
a MatrixCoefficient's width. There was no way to express the (horizontal,
horizontal, vertical) anisotropy the option exists for, which in 3D is the only
anisotropy anyone wants.

The tensor is sized from the space dimension now and the tool takes
`--alpha-z`. Three statements here, in order of what they would catch:

  * without `--alpha-z`, a 3D run is refused by the tool, naming the option --
    not by MFEM, naming a matrix;
  * with all three widths equal, the answer is the isotropic one. That is the
    identity a 2x2 tensor cannot satisfy in 3D at all, and it also catches an
    axis read into the wrong slot;
  * with the vertical width alone changed, the answer moves. Otherwise the
    third axis could be parsed, printed and discarded.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

N, L = 3, 1000.0          # 3 x 3 x 3 cubes, so every axis has room
ORDER = 3
RHO = 2500.0


def _write_mesh(path: Path) -> Path:
    """`N`^3 cubes on a regular lattice, one attribute throughout."""
    side = N + 1

    def v(i: int, j: int, k: int) -> int:
        return (k * side + j) * side + i

    elements = [
        f"1 5 {v(i, j, k)} {v(i + 1, j, k)} {v(i + 1, j + 1, k)} {v(i, j + 1, k)} "
        f"{v(i, j, k + 1)} {v(i + 1, j, k + 1)} {v(i + 1, j + 1, k + 1)} "
        f"{v(i, j + 1, k + 1)}"
        for k in range(N) for j in range(N) for i in range(N)
    ]

    bdr = []
    for b in range(N):
        for a in range(N):
            bdr += [
                f"1 3 {v(a, b, 0)} {v(a + 1, b, 0)} {v(a + 1, b + 1, 0)} "
                f"{v(a, b + 1, 0)}",
                f"2 3 {v(a, b, N)} {v(a + 1, b, N)} {v(a + 1, b + 1, N)} "
                f"{v(a, b + 1, N)}",
                f"3 3 {v(a, 0, b)} {v(a + 1, 0, b)} {v(a + 1, 0, b + 1)} "
                f"{v(a, 0, b + 1)}",
                f"4 3 {v(a, N, b)} {v(a + 1, N, b)} {v(a + 1, N, b + 1)} "
                f"{v(a, N, b + 1)}",
                f"5 3 {v(0, a, b)} {v(0, a + 1, b)} {v(0, a + 1, b + 1)} "
                f"{v(0, a, b + 1)}",
                f"6 3 {v(N, a, b)} {v(N, a + 1, b)} {v(N, a + 1, b + 1)} "
                f"{v(N, a, b + 1)}",
            ]

    vertices = [f"{i * L:.12g} {j * L:.12g} {k * L:.12g}"
                for k in range(side) for j in range(side) for i in range(side)]

    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "3", "",
        "elements", str(len(elements)), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "3", *vertices, "",
    ]))
    return path


def _write_model(path: Path) -> Path:
    """`columns x y z vp vs rho`, structured differently along each axis.

    A field that is constant, or that varies along one axis only, cannot tell
    the three widths apart -- smoothing along an axis the field does not vary
    in does nothing. This one has a different period in x, y and z.
    """
    rows = ["columns x y z vp vs rho"]
    for k in range(N + 1):
        for j in range(N + 1):
            for i in range(N + 1):
                vp = 2500.0 + 300.0 * (i % 2) + 500.0 * (j % 3) \
                     + 700.0 * (k % 2)
                rows.append(f"{i * L:.12g} {j * L:.12g} {k * L:.12g} "
                            f"{vp:.12g} {vp / 2.0:.12g} {RHO:.12g}")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path, device: str) -> Path:
    cfg = {
        "name": "smooth_kernel aniso 3d",
        "simulation": {"dimension": 3, "order": ORDER, "steps": 1,
                       "dt": 1.0e-4, "mode": "forward",
                       "directory": str(path.parent), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [1500.0, 1500.0, 1500.0],
            "direction": [0.0, 0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _run(exe: Path, args: list[str], mpi_cmd: str, np_: int):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_)] + [str(exe)] + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))


def _launch(exe: Path, args: list[str], mpi_cmd: str, np_: int) -> None:
    res = _run(exe, args, mpi_cmd, np_)
    if res.returncode != 0:
        pytest.fail(f"{exe.name} failed:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")


def _dot(executable, mpi_cmd, np_, cfg, a, b, out) -> float:
    _launch(_tool(executable, "field_dot"),
            ["--config", str(cfg), "--a", str(a), "--b", str(b),
             "--output", str(out)], mpi_cmd, np_)
    for line in out.read_text().splitlines():
        if line.startswith("DOT="):
            return float(line.split("=", 1)[1])
    raise AssertionError(f"no DOT in {out.read_text()!r}")


@pytest.fixture
def setup(tmp_path, executable, mpi_cmd, np_procs, device_type):
    mesh = _write_mesh(tmp_path / "cube.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh,
                  _write_model(tmp_path / "m.txt"), device_type)
    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
    return cfg, bp / "vp.bp"


def _smooth(tmp_path, executable, mpi_cmd, np_procs, cfg, field, extra, tag):
    out = tmp_path / f"{tag}.bp"
    _launch(_tool(executable, "smooth_kernel"),
            ["--config", str(cfg), "--input", str(field), "--output", str(out),
             "--constant", *extra], mpi_cmd, np_procs)
    return out


def test_two_widths_in_three_dimensions_is_refused(
    tmp_path, executable, mpi_cmd, np_procs, setup, same_answer_rtol):
    """And refused by the tool, which knows what the options mean."""
    cfg, field = setup
    res = _run(_tool(executable, "smooth_kernel"),
               ["--config", str(cfg), "--input", str(field),
                "--output", str(tmp_path / "never.bp"),
                "--constant", "--alpha-x", "400", "--alpha-y", "400"],
               mpi_cmd, np_procs)
    text = res.stdout + res.stderr
    print(text[-1500:])
    assert res.returncode != 0, "a two-axis tensor was accepted on a 3D mesh"
    assert "--alpha-z" in text, (
        "the refusal has to name the missing option; MFEM's own abort talks "
        "about a MatrixCoefficient's width instead"
    )


def test_three_equal_widths_are_the_isotropic_answer(
    tmp_path, executable, mpi_cmd, np_procs, setup, same_answer_rtol):
    """diag(s, s, s) is s times the identity, so the two solves are one solve.

    This is the statement a 2x2 tensor in 3D cannot make at all, and it also
    fails if an axis is read into the wrong slot -- the model varies with a
    different period along each of the three.
    """
    cfg, field = setup
    a = _smooth(tmp_path, executable, mpi_cmd, np_procs, cfg, field,
                ["--alpha", "400"], "iso")
    b = _smooth(tmp_path, executable, mpi_cmd, np_procs, cfg, field,
                ["--alpha-x", "400", "--alpha-y", "400", "--alpha-z", "400"],
                "aniso_equal")

    aa = _dot(executable, mpi_cmd, np_procs, cfg, a, a, tmp_path / "aa.txt")
    bb = _dot(executable, mpi_cmd, np_procs, cfg, b, b, tmp_path / "bb.txt")
    ab = _dot(executable, mpi_cmd, np_procs, cfg, a, b, tmp_path / "ab.txt")
    print(f"iso <a,a>={aa:.12e}  aniso <b,b>={bb:.12e}  <a,b>={ab:.12e}")

    assert aa > 0.0
    # <a,b> == <a,a> == <b,b> for two vectors of the same norm means a == b.
    # The tolerance is the two CG solves, not the statement.
    assert abs(bb - aa) / aa < same_answer_rtol, f"norms differ by {abs(bb-aa)/aa:.3e}"
    assert abs(ab - aa) / aa < same_answer_rtol, f"cross differs by {abs(ab-aa)/aa:.3e}"


def test_the_vertical_width_reaches_the_answer(
    tmp_path, executable, mpi_cmd, np_procs, setup, same_answer_rtol):
    """Change only `--alpha-z` and the field has to move.

    Otherwise the option could be parsed, printed in the banner and dropped,
    which is a shorter distance from where this started than it looks.
    """
    cfg, field = setup
    a = _smooth(tmp_path, executable, mpi_cmd, np_procs, cfg, field,
                ["--alpha-x", "400", "--alpha-y", "400", "--alpha-z", "400"],
                "flat")
    b = _smooth(tmp_path, executable, mpi_cmd, np_procs, cfg, field,
                ["--alpha-x", "400", "--alpha-y", "400", "--alpha-z", "2000"],
                "tall")

    # What the smooth took out, not what it left. A velocity model is mostly
    # its mean -- 2500 m/s under a variation of at most 1500 -- and the mean is
    # what smoothing does not touch, so `<s,s>` moves by a fraction of a per
    # cent however hard the field is smoothed. `||s - input||` is the part that
    # answers the question.
    def removed(s_file, tag):
        ss = _dot(executable, mpi_cmd, np_procs, cfg, s_file, s_file,
                  tmp_path / f"{tag}_ss.txt")
        si = _dot(executable, mpi_cmd, np_procs, cfg, s_file, field,
                  tmp_path / f"{tag}_si.txt")
        ii = _dot(executable, mpi_cmd, np_procs, cfg, field, field,
                  tmp_path / f"{tag}_ii.txt")
        return ss - 2.0 * si + ii

    ra = removed(a, "flat")
    rb = removed(b, "tall")
    print(f"removed: sigma_z 400 -> {ra:.6e}, sigma_z 2000 -> {rb:.6e}, "
          f"ratio {rb / ra:.3f}")

    # Smoothing five times as far along z takes more out of a field that varies
    # along z. A ratio of one means the width was parsed and never used.
    assert ra > 0.0, "smoothing at 400 m removed nothing; the case is vacuous"
    assert rb > 1.5 * ra, (
        f"the vertical width did not reach the solve: it removed {rb:.6e} "
        f"against {ra:.6e}, a ratio of {rb / ra:.3f}"
    )
