# SPDX-License-Identifier: GPL-3.0-or-later
"""The L-BFGS direction must not depend on how many ranks summed it.

`lbfgs_direction` reduces four inner products per pair -- `y . s`, `y . y`,
`s . q`, `y . d` -- and every scalar in the two-loop recursion is built from
them: `rho = 1/(y . s)`, `gamma = (y . s)/(y . y)`, and the `alpha[j] - beta`
that the backward loop adds. `y` is a difference of two gradients and `s` a
difference of two models, so the terms carry mixed signs and `y . s` is a
curvature -- the cancellation is what the number means, not an accident.

Summed in single precision a cancelling series loses digits in proportion to
sum|term| / |sum term|, and the loss lands in the search direction with
nothing reporting it: the curvature test still passes and the line search
still accepts. The sums are therefore accumulated in double.

One rank against four is the whole statement. The set of terms is the same at
every partition -- kernels are stored element-locally and elements are not
shared -- so only the order they are visited in changes, and a sum that
depends on its order is a sum that has lost its digits. In double this check
is a no-op by design; its bite is on the build where the defect lives.

The comparison goes through `field_dot` rather than by differencing the two
outputs: a `.bp` records the rank count it was written with and refuses to
load under another, so there is no way to read both into one process. Two
independent products, against the direction itself and against the gradient
it came from, so agreeing by coincidence takes two coincidences. The printed
`y * s` is compared directly as well, because that is the number the defect
is in.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import sim_timeout  # noqa: E402

# 24 x 8 elements at order 4 is 192 elements and 4800 GLL points. The size
# matters: a sum of a hundred terms loses nothing worth measuring even in
# single, and the defect is in the accumulation.
NX, NZ = 24, 8
ORDER = 4
X1, Z0 = 2400.0, -800.0
RHO = 2500.0

# The part of `y` that does **not** cancel against `s`, so that `y . s` is a
# small number that is genuinely there rather than a cancellation down to
# rounding. Without it the construction below cancels to 1e-16 of the sum of
# the term magnitudes -- past what double resolves either, which would leave
# this comparing one build's noise against another's.
#
# It sets the ratio sum|term| / |sum term|, which is the factor the
# accumulator's unit in the last place is multiplied by. At 0.2 the ratio is
# about 3e3 over 4800 terms, which puts a float32 accumulation 7e-5 apart
# between one rank and four -- seven times the single-precision tolerance --
# while double stays at 6e-11, seventeen times inside its own. Measured in
# double: bit-identical, so the headroom on that side is the whole margin.
RESIDUAL = 0.2


def _lattice(path: Path, kind: str) -> Path:
    """`columns x y vp vs rho` on the element corners of the internal mesh.

    Four fields are needed and they have to differ in the right way: `s` and
    `y` are differences, so a constant offset between two of them makes `s`
    constant and cancels nothing. The perturbations below alternate sign at
    the lattice scale and flip again in blocks of three columns, which leaves
    `y . s` a sum of mixed-sign terms an order of magnitude smaller than the
    sum of their magnitudes -- the regime the accumulator has to survive.
    """
    rows = ["columns x y vp vs rho"]
    for j in range(NZ + 1):
        for i in range(NX + 1):
            base = 300.0 * (((i * 7 + j * 3) % 5) - 2)
            alt = -1.0 if (i + j) % 2 else 1.0
            block = -1.0 if (i // 3) % 2 else 1.0
            if kind == "m0":
                vp = 2500.0 + base
            elif kind == "m1":
                vp = 2500.0 + base + 50.0 * alt
            elif kind == "g0":
                vp = 2000.0 + 0.8 * base
            elif kind == "g1":
                vp = (2000.0 + 0.8 * base - 80.0 * alt * block
                      + RESIDUAL * alt)
            else:
                raise AssertionError(kind)
            rows.append(f"{i * X1 / NX:.12g} {Z0 + j * -Z0 / NZ:.12g} "
                        f"{vp:.12g} {vp / 2.0:.12g} {RHO:.12g}")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, model: Path, device: str) -> Path:
    cfg = {
        "name": "lbfgs_direction ranks",
        "simulation": {"dimension": 2, "order": ORDER, "steps": 1,
                       "dt": 1.0e-4, "mode": "forward",
                       "directory": str(path.parent), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0, Z0],
                 "size": [X1, -Z0], "elements": [NX, NZ],
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": device},
        "sources": {"list": [{
            "type": "force", "location": [1200.0, -400.0],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _launch(exe: Path, args: list[str], mpi_cmd: str,
            np_: int) -> subprocess.CompletedProcess:
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_), str(exe)] + args
    res = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{exe.name} at np={np_} failed:\n"
                    f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    return res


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


def _one_rank_count(tmp_path, executable, mpi_cmd, device_type,
                    np_: int) -> tuple[float, float, float]:
    """Iteration 1 then iteration 2, and what the second one produced.

    The sequence is the one that broke: the k=0 call writes the history and
    returns the gradient unchanged, and the k=1 call is the first to form a
    secant pair and run the recursion.
    """
    work = tmp_path / f"np{np_}"
    work.mkdir()

    fields = {}
    for kind in ("m0", "m1", "g0", "g1"):
        cfg = _config(work / f"cfg_{kind}.yaml",
                      _lattice(work / f"{kind}.txt", kind), device_type)
        bp = work / f"bp_{kind}"
        _launch(_tool(executable, "semsws_export_model"),
                ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_)
        fields[kind] = bp / "vp.bp"
    cfg = work / "cfg_m1.yaml"

    lbfgs = _tool(executable, "lbfgs_direction")
    hist0 = work / "hist0.bp"
    _launch(lbfgs, ["--config", str(cfg), "--gradient", str(fields["g0"]),
                    "--output", str(work / "d0.bp"),
                    "--output-history", str(hist0)], mpi_cmd, np_)

    direction = work / "d1.bp"
    res = _launch(lbfgs, [
        "--config", str(cfg),
        "--gradient", str(fields["g1"]),
        "--prev-gradient", str(fields["g0"]),
        "--prev-model", str(fields["m0"]),
        "--current-model", str(fields["m1"]),
        "--history", str(hist0),
        "--output", str(direction),
        "--output-history", str(work / "hist1.bp"),
        "--memory", "5"], mpi_cmd, np_)

    assert "Added pair to history" in res.stdout, (
        "the secant pair was rejected, so the recursion never ran and this "
        "check tests nothing. y * s has to be positive for the pair to be "
        "kept -- adjust the sign of the `g1` perturbation in `_lattice`:\n"
        + res.stdout[-2000:])

    m = re.search(r"y \* s = ([-\d.eE+]+)", res.stdout)
    assert m, f"no 'y * s' line in:\n{res.stdout[-2000:]}"
    ys = float(m.group(1))

    return (
        ys,
        _dot(executable, mpi_cmd, np_, cfg, direction, direction,
             work / "self.txt"),
        _dot(executable, mpi_cmd, np_, cfg, direction, fields["g1"],
             work / "cross.txt"),
    )


def test_the_direction_is_the_same_at_one_rank_and_four(
    tmp_path, executable, mpi_cmd, device_type, same_answer_rtol):
    one = _one_rank_count(tmp_path, executable, mpi_cmd, device_type, 1)
    four = _one_rank_count(tmp_path, executable, mpi_cmd, device_type, 4)

    for k, name in ((0, "y * s"), (1, "<d,d>"), (2, "<d,gradient>")):
        a, b = one[k], four[k]
        rel = abs(b - a) / abs(a)
        print(f"{name}: np1 {a:.12e}  np4 {b:.12e}  rel {rel:.3e}")
        assert rel < same_answer_rtol, (
            f"{name} differs by {rel:.3e} between one rank and four. The set "
            f"of terms is the same at both, so this is the summation order -- "
            f"an inner product that was accumulated at working precision "
            f"through a cancellation"
        )
