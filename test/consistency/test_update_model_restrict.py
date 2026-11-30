# SPDX-License-Identifier: GPL-3.0-or-later
"""`--lr` is the largest model change, whether or not `--freeze-attr` is on.

That is what the tool's own usage line says -- "max absolute model change" --
and it is the only reason the normalisation `d / max|d|` is there. It is also
what the Python driver's line search relies on: `alpha` is a fraction of the
field's cap, so a step of `alpha * cap` has to move the model by `alpha * cap`
for backtracking to mean anything.

A field whose `quantity` attribute says "qinv" is stepped in 1/m instead,
which is what an attenuation field needs: the .bp holds 1/Q, so stepping the
reciprocal steps Q and `--lr` reads as the amount Q moves. There is no flag --
the tool reads the tag off the file. The tests below pin that at two Q values
an order of magnitude apart, because a cap on 1/Q could not hold both -- the Q
it buys goes as Q^2.

With `--freeze-attr` the frozen elements were once excluded from the update but not
from the scan that sets `max|d|`, so the divisor comes from a region the step
never touches. A frozen water layer is exactly where an FWI gradient spikes --
the free-surface and the solid contrast are both there and neither is being
inverted -- so the live region moves by `lr * (max|d| inside / max|d| outside)`
instead of by `lr`. Nothing errors. The inversion just takes shorter steps than
it was told to, the line search reads the smaller decrease as a worse search
direction, and the run converges slowly for a reason that is not in any log.

The mesh below is four elements in a row, attributes 1, 1, 2, 2, with the
gradient rising to four times its live value only in the last element -- not
the one against the interface, so the reading does not turn on how the
interface itself is treated. So the largest gradient
anywhere is 4x the largest gradient on any kept DOF, and the two readings of
`--lr` are a clean factor of four apart.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import launcher_argv, sim_timeout  # noqa: E402

# One row of four 1000 m squares, 1000 m tall.
NX, LX, LY = 4, 1000.0, 1000.0
G_LIVE, G_SPIKE = 1500.0, 6000.0
# The model the step is applied to is uniform, so every updated DOF comes out
# of a correct step at exactly `M0 + LR`, and out of a step whose divisor came
# from the frozen spike at `M0 + LR / 4`.
LR = 40.0
M0 = 1000.0

# The 1/Q step is exercised at two Q values 10x apart. A cap of 3 on Q is a
# cap of 3/34^2 = 0.0026 on 1/Q at the first and 3/349^2 = 0.000025 at the
# second, so nothing that caps 1/Q directly can produce both.
RECIP_LR = 3.0
RECIP_Q = (34.0, 349.0)

# A step bigger than Q itself. The 2026-10-13 Nankai run stopped here: Q had
# reached 14 on 30 DOFs and the cap was 20 in Q, so the step asked for Q = -6.
# The bounds below are that run's, written on 1/Q as the tool takes them --
# so --max 0.2 is the FLOOR Q = 5 and --min 0.001 the CEILING Q = 1000.
OVERSHOOT_Q, OVERSHOOT_LR = 14.0, 20.0
QINV_MIN, QINV_MAX = 0.001, 0.2

# The field is piecewise constant on the kept elements and the tools carry it
# as doubles, so this is interpolation and float noise only. The defect is a
# factor of four.
RTOL = 1e-9


def _write_mesh(path: Path) -> Path:
    """Four quads in a row: elements 0,1 attribute 1, elements 2,3 attribute 2."""
    attrs = (1, 1, 2, 2)
    elements = [f"{attrs[e]} 3 {e} {e + 1} {e + NX + 2} {e + NX + 1}"
                for e in range(NX)]
    bdr = ([f"1 1 {i} {i + 1}" for i in range(NX)]                       # bottom
           + [f"3 1 {NX + 1 + i} {NX + 2 + i}" for i in range(NX)]       # top
           + [f"4 1 0 {NX + 1}", f"2 1 {NX} {2 * NX + 1}"])              # sides
    vertices = ([f"{i * LX:.12g} 0" for i in range(NX + 1)]
                + [f"{i * LX:.12g} {LY:.12g}" for i in range(NX + 1)])
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", str(NX), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "2", *vertices, "",
    ]))
    return path


def _write_gradient_model(path: Path, spike: float = G_SPIKE,
                          base: float = G_LIVE) -> Path:
    """A `columns x y vp vs rho` table that is flat except in the last element.

    The rise starts at x = 3 * LX, so every point of elements 0 to 2 -- and
    therefore every kept DOF, interface included -- sits at exactly `G_LIVE`.
    Pass `spike=base=M0` for the uniform field the step is applied to.
    """
    rows = ["columns x y vp vs rho"]
    for j in range(2):
        for i in range(NX + 1):
            x = i * LX
            vp = spike if i == NX else base
            rows.append(f"{x:.12g} {j * LY:.12g} {vp:.12g} "
                        f"{vp / 2.0:.12g} 1000.0")
    path.write_text("\n".join(rows) + "\n")
    return path


def _config(path: Path, mesh: Path, model: Path) -> Path:
    cfg = {
        "name": "update_model restrict",
        "simulation": {
            "dimension": 2, "order": 3, "steps": 1, "dt": 1.0e-4,
            "mode": "forward", "directory": str(path.parent),
            "log_interval": 100000,
        },
        "mesh": {"type": "external", "file": str(mesh),
                 "max_freq": 1.0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "grid",
                     "file": str(model), "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        # The tools validate the whole config; nothing is propagated here.
        "sources": {"list": [{
            "type": "force", "location": [500.0, 500.0],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0},
        }]},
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


def _max_abs(executable, mpi_cmd, nprocs, field: Path, out: Path) -> float:
    _launch(_tool(executable, "max_abs"),
            ["--field", str(field), "--output", str(out)], mpi_cmd, nprocs)
    return float(out.read_text().split("=", 1)[1])


@pytest.fixture
def stepped(tmp_path, executable, mpi_cmd, np_procs):
    """A uniform model, a direction with a spike outside attribute 1, a stepper.

    Both fields are exported off the same mesh and order, so they share a space
    by construction. The direction is negated so the step is upward: an updated
    DOF then ends above `M0` and a frozen one stays at it, which is what lets
    `max_abs` read the step off the output without also seeing the frozen part
    of the model.
    """
    mesh = _write_mesh(tmp_path / "row.mesh")
    cfg = _config(tmp_path / "cfg.yaml", mesh,
                  _write_gradient_model(tmp_path / "gradient.txt"))
    flat_cfg = _config(tmp_path / "flat_cfg.yaml", mesh,
                       _write_gradient_model(tmp_path / "flat.txt",
                                             spike=M0, base=M0))

    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(bp)], mpi_cmd, np_procs)
    flat_bp = tmp_path / "flat_bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(flat_cfg), "--output-dir", str(flat_bp)],
            mpi_cmd, np_procs)

    model = flat_bp / "vp.bp"
    direction = tmp_path / "direction.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(bp / "vp.bp"), "--output", str(direction),
             "--scale", "-1"], mpi_cmd, np_procs)

    # The scan that sets max|d| has to see the spike for this to test anything.
    assert _max_abs(executable, mpi_cmd, np_procs, direction,
                    tmp_path / "g.txt") == pytest.approx(G_SPIKE, rel=1e-6)
    assert _max_abs(executable, mpi_cmd, np_procs, model,
                    tmp_path / "m0.txt") == pytest.approx(M0, rel=1e-6)

    def step(*extra: str) -> float:
        out = tmp_path / f"stepped_{len(extra)}.bp"
        _launch(_tool(executable, "update_model"),
                ["--model", str(model), "--gradient", str(direction),
                 "--output", str(out), "--lr", str(LR), *extra],
                mpi_cmd, np_procs)
        return _max_abs(executable, mpi_cmd, np_procs, out,
                        tmp_path / f"m_{len(extra)}.txt")

    return step, str(cfg), model


def test_lr_is_the_largest_change_over_the_whole_model(stepped):
    step, _, _ = stepped
    assert step() == pytest.approx(M0 + LR, rel=RTOL)


def test_a_bound_of_zero_is_a_bound(stepped):
    """A bound of nought is a number a user writes down, not the absence of one.

    `vmin` is 1/Q_max on an attenuation target, so nought is the ordinary way
    to say "no upper bound on Q". Encoding "unset" as a non-positive value made
    that request indistinguishable from silence: the model then left the range
    the config declared and nothing said so. Exercised here as a ceiling, the
    step below being upward; the flag being tested is the same one.
    """
    step, _, _ = stepped
    assert step("--max", "0") == pytest.approx(0.0, abs=1e-12)


def test_a_model_holding_zero_is_stepped(tmp_path, executable, mpi_cmd,
                                         np_procs, stepped):
    """Nought is an ordinary value for an additive step, and it has to stay one.

    A 1/Q field cannot take it, because 1/m is what that field steps, and the
    tool says so. A velocity model has no such requirement: refusing nought
    here would
    reject a field the material layer really does produce -- `ReciprocalQ`
    writes it for a point the model never specified -- for a reason that does
    not apply.
    """
    _, _, model = stepped
    zero = tmp_path / "zero.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(model), "--output", str(zero), "--scale", "0"],
            mpi_cmd, np_procs)

    out = tmp_path / "from_zero.bp"
    _launch(_tool(executable, "update_model"),
            ["--model", str(zero), "--gradient", str(tmp_path / "direction.bp"),
             "--output", str(out), "--lr", str(LR)], mpi_cmd, np_procs)
    assert _max_abs(executable, mpi_cmd, np_procs, out,
                    tmp_path / "from_zero.txt") == pytest.approx(LR, rel=RTOL)


def _uniform(executable, mpi_cmd, np_procs, base: Path, out: Path,
             value: float, as_quantity: str | None = None) -> Path:
    """A uniform field at `value`, scaled off the uniform `M0` model.

    `as_quantity` relabels the output's `quantity` attribute. The reciprocal
    step is chosen from that tag, so a 1/Q field has to say "qinv" for the
    tool to step it in Q -- scaling a velocity model carries "vp" across
    otherwise, and the step would stay additive.
    """
    args = ["--input", str(base), "--output", str(out),
            "--scale", f"{value / M0:.17g}"]
    if as_quantity is not None:
        args += ["--as", as_quantity]
    _launch(_tool(executable, "scale_field"), args, mpi_cmd, np_procs)
    return out


@pytest.mark.parametrize("q", RECIP_Q, ids=[f"Q{int(q)}" for q in RECIP_Q])
def test_reciprocal_moves_the_reciprocal_by_lr(tmp_path, executable, mpi_cmd,
                                               np_procs, stepped, q):
    """Q moves by `--lr` at both ends of the field, which is the whole point.

    The model here is 1/Q and the direction is a uniform 1, so `d / max|d|` is
    1 everywhere and every DOF takes the full step. `1/Q = 0.029412` comes out
    at `0.032258` and `1/Q = 0.0028653` at `0.0028901` -- different numbers on
    the field being stored, the same 3 on the quantity being reasoned about.

    An absolute cap on 1/Q cannot do this. The one that moves Q by 3 at Q = 34
    moves it by 317 at Q = 349, which is what sent Q to the bound in two
    iterations the last time the attenuation was stepped that way.
    """
    _, _, model = stepped
    qinv = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / f"qinv_{int(q)}.bp", 1.0 / q, as_quantity="qinv")
    ones = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "ones.bp", 1.0)

    out = tmp_path / f"recip_{int(q)}.bp"
    _launch(_tool(executable, "update_model"),
            ["--model", str(qinv), "--gradient", str(ones),
             "--output", str(out), "--lr", str(RECIP_LR)],
            mpi_cmd, np_procs)

    stepped_qinv = _max_abs(executable, mpi_cmd, np_procs, out,
                            tmp_path / f"recip_{int(q)}.txt")
    assert 1.0 / stepped_qinv == pytest.approx(q - RECIP_LR, rel=1e-6)


def test_reciprocal_refuses_a_step_through_zero(tmp_path, executable, mpi_cmd,
                                                np_procs, stepped):
    """Without a floor to clamp to, a step larger than 1/m itself is refused.

    `--max` is the floor on 1/m's reciprocal and the step is clamped there
    (the two tests above). None is given here, so there is nothing to land on:
    1/m would come out negative and m with it. The tool stops rather than
    write a Q the caller never bounded.
    """
    _, _, model = stepped
    qinv = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "qinv_far.bp", 1.0 / RECIP_Q[0],
                    as_quantity="qinv")
    ones = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "ones_far.bp", 1.0)

    out = tmp_path / "through_zero.bp"
    res = subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, "update_model")),
         "--model", str(qinv), "--gradient", str(ones),
         "--output", str(out), "--lr", str(RECIP_Q[0] + 1.0)],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0
    assert "through zero" in res.stderr
    assert not out.exists()


def test_reciprocal_overshooting_lands_on_the_floor(tmp_path, executable,
                                                   mpi_cmd, np_procs, stepped):
    """A step past nought is clamped to the bound it was heading for.

    The direction asks for less Q than the field has, and `--lr` is larger
    than Q itself: Q = 14 stepped by 20 wants -6. Subtracting in 1/m and
    clamping there puts it on `--max`, Q = 5 (not on `--min`, the far end).

    The two bounds are an order of magnitude apart in opposite directions, so
    reading them the wrong way round cannot pass this.
    """
    _, _, model = stepped
    qinv = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "qinv_overshoot.bp", 1.0 / OVERSHOOT_Q,
                    as_quantity="qinv")
    ones = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "ones_overshoot.bp", 1.0)

    out = tmp_path / "overshoot_floor.bp"
    _launch(_tool(executable, "update_model"),
            ["--model", str(qinv), "--gradient", str(ones),
             "--output", str(out), "--lr", str(OVERSHOOT_LR),
             "--min", str(QINV_MIN), "--max", str(QINV_MAX)],
            mpi_cmd, np_procs)

    got = _max_abs(executable, mpi_cmd, np_procs, out,
                   tmp_path / "overshoot_floor.txt")
    assert got == pytest.approx(QINV_MAX, rel=1e-6)          # Q = 5


def test_reciprocal_overshooting_upward_lands_on_the_ceiling(
        tmp_path, executable, mpi_cmd, np_procs, stepped):
    """The other end, which is the half that catches a swapped pair of bounds.

    The direction is negative, so Q rises; `--lr` carries it past the ceiling
    `1 / --min`. Nothing goes through nought on this side -- the clamp is the
    only thing being read -- so a floor and a ceiling exchanged would show up
    here and nowhere else.
    """
    _, _, model = stepped
    qinv = _uniform(executable, mpi_cmd, np_procs, model,
                    tmp_path / "qinv_up.bp", 1.0 / OVERSHOOT_Q,
                    as_quantity="qinv")
    minus = _uniform(executable, mpi_cmd, np_procs, model,
                     tmp_path / "minus_ones.bp", -1.0)

    out = tmp_path / "overshoot_ceiling.bp"
    _launch(_tool(executable, "update_model"),
            ["--model", str(qinv), "--gradient", str(minus),
             "--output", str(out), "--lr", str(2.0 / QINV_MIN),
             "--min", str(QINV_MIN), "--max", str(QINV_MAX)],
            mpi_cmd, np_procs)

    got = _max_abs(executable, mpi_cmd, np_procs, out,
                   tmp_path / "overshoot_ceiling.txt")
    assert got == pytest.approx(QINV_MIN, rel=1e-6)          # Q = 1000


def test_reciprocal_refuses_a_model_holding_zero(tmp_path, executable, mpi_cmd,
                                                 np_procs, stepped):
    """1/m is what this mode steps, and nought does not have one."""
    _, _, model = stepped
    zero = tmp_path / "zero_recip.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(model), "--output", str(zero), "--scale", "0",
             "--as", "qinv"], mpi_cmd, np_procs)

    out = tmp_path / "recip_from_zero.bp"
    res = subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, "update_model")),
         "--model", str(zero), "--gradient", str(tmp_path / "direction.bp"),
         "--output", str(out), "--lr", str(RECIP_LR)],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0
    assert "1/Q field" in res.stderr
    assert not out.exists()


def test_an_empty_bound_interval_is_refused(tmp_path, executable, mpi_cmd,
                                            np_procs, stepped):
    """`--min` above `--max` clamps every value to one end and then the other.

    Run directly rather than through the fixture's stepper, which fails the
    test on a non-zero exit: here the non-zero exit is the assertion.
    """
    _, _, model = stepped
    res = subprocess.run(
        launcher_argv(np_procs) + [str(_tool(executable, "update_model")),
         "--model", str(model),
         "--gradient", str(tmp_path / "bp" / "vp.bp"),
         "--output", str(tmp_path / "reversed.bp"),
         "--lr", str(LR), "--min", "100", "--max", "10"],
        capture_output=True, text=True, timeout=sim_timeout(900))
    assert res.returncode != 0
    assert "--min" in res.stderr and "--max" in res.stderr
    assert not (tmp_path / "reversed.bp").exists()


def test_lr_is_the_largest_change_over_the_region_being_updated(stepped):
    """`--freeze-attr 2` freezes the spike; it must not set the step either.

    Fails at `M0 + LR / 4` while the scan runs over every DOF instead of the
    kept ones: the live region carries `G_LIVE` and the divisor comes from
    `G_SPIKE`, which sits in an element the update never writes to.
    """
    step, cfg, _ = stepped
    assert step("--config", cfg, "--freeze-attr", "2") == pytest.approx(
        M0 + LR, rel=RTOL)


def test_a_frozen_region_is_not_clamped(stepped):
    """The bounds clamp runs on every DOF the tool is given, by design.

    Guarding it on a non-zero direction made the same model come out clamped or
    not depending on whether the restriction was passed, so it is unguarded --
    which means a frozen region whose values sit outside the bounds is pulled to
    them although its direction is zero and it never moved. Masking the gradient
    does not save it. Only naming the attribute does.

    `--max` here is below the uniform model, so an unprotected run flattens
    everything to it and a protected one leaves the frozen half standing.
    """
    step, cfg, _ = stepped
    ceiling = M0 / 2.0
    assert step("--max", str(ceiling)) == pytest.approx(ceiling, rel=RTOL)
    assert step("--config", cfg, "--freeze-attr", "2",
                "--max", str(ceiling)) == pytest.approx(M0, rel=RTOL)


# ---------------------------------------------------------------------------
# A DOF pinned on a bound and pushed further out is dropped from max|d|.
#
# It is clamped straight back and never moves, so letting its (large) direction
# set the divisor would shrink every free DOF's step for nothing -- the same
# defect `--freeze-attr` fixes for frozen DOFs. These tests read the divisor
# the tool reports ("max |direction|"), which is exactly the quantity the
# exclusion changes, rather than the post-clamp field where the clamped bound
# can mask the reading.
#
# The pinned region sits just *below* the bound rather than exactly on it: that
# is the state a band transition leaves (a model outside the new band's range),
# and a value the tool clamps sits bit-exactly on the bound next iteration, so
# `m <= bmin` is exact in the loop. A grid interpolated to "1500" lands at
# 1500 +/- an ulp, so a test that put the region exactly on the bound would
# turn on rounding, not on the logic.
# ---------------------------------------------------------------------------

PIN_LO = 1400.0   # the pinned region sits here, below --min
BOUND = 1500.0    # ...and --min / --max is here
FREE = 3000.0     # the free region rises to here


def _write_columns(path: Path, cols) -> Path:
    """A `columns x y vp vs rho` grid, `vp` given per vertex column (NX+1)."""
    rows = ["columns x y vp vs rho"]
    for j in range(2):
        for i in range(NX + 1):
            vp = cols[i]
            rows.append(f"{i * LX:.12g} {j * LY:.12g} {vp:.12g} "
                        f"{vp / 2.0:.12g} 1000.0")
    path.write_text("\n".join(rows) + "\n")
    return path


def _grid_bp(tmp_path, executable, mpi_cmd, np_procs, tag, cols,
             scale=None, as_quantity=None, negate=False) -> Path:
    """Export a per-column `vp` grid to `<tag>.bp`, optionally rescaled/relabelled.

    `negate` flips the sign after export -- export_model will not write a
    negative velocity, so a negative direction is built as `stepped` builds
    one, by scaling a positive field by -1.
    """
    mesh = _write_mesh(tmp_path / f"{tag}.mesh")
    grid = _write_columns(tmp_path / f"{tag}.txt", cols)
    cfg = _config(tmp_path / f"{tag}_cfg.yaml", mesh, grid)
    raw = tmp_path / f"{tag}_raw"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg), "--output-dir", str(raw)], mpi_cmd, np_procs)
    bp = raw / "vp.bp"
    if scale is None and as_quantity is None and not negate:
        return bp
    out = tmp_path / f"{tag}.bp"
    factor = (scale if scale is not None else 1.0) * (-1.0 if negate else 1.0)
    args = ["--input", str(bp), "--output", str(out), "--scale", f"{factor:.17g}"]
    if as_quantity is not None:
        args += ["--as", as_quantity]
    _launch(_tool(executable, "scale_field"), args, mpi_cmd, np_procs)
    return out


def _reported_maxd(executable, mpi_cmd, np_procs, model, direction,
                   *bound_args) -> float:
    """The `max |direction|` update_model prints -- the divisor after exclusion."""
    exe = _tool(executable, "update_model")
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    cmd = [mpi_cmd, "-np", str(np_procs)] + [
        str(exe), "--model", str(model), "--gradient", str(direction),
        "--output", str(Path(model).parent / "scan_out.bp"),
        "--lr", str(LR), *bound_args]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"update_model failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    for line in res.stdout.splitlines():
        if "max |direction|" in line:
            return float(line.split("=", 1)[1])
    pytest.fail(f"no 'max |direction|' line:\n{res.stdout}")


def test_a_pinned_outward_dof_is_dropped_from_the_scan(tmp_path, executable,
                                                       mpi_cmd, np_procs):
    """Additive: a DOF at/below --min pushed further down is out of max|d|.

    Elements 0-2 sit below --min with a G_SPIKE direction; the additive step
    moves m by -scale*d, so d > 0 there pushes further under the floor and
    those DOFs are pinned. Element 3 rises past the floor with a uniform G_LIVE.
    Excluded, the divisor is G_LIVE; counted, it would be G_SPIKE -- and every
    free DOF's step would shrink by G_LIVE/G_SPIKE for a region that cannot move.
    """
    model = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "m",
                     [PIN_LO, PIN_LO, PIN_LO, PIN_LO, FREE])
    direction = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "d",
                         [G_SPIKE, G_SPIKE, G_LIVE, G_LIVE, G_LIVE])
    assert _reported_maxd(executable, mpi_cmd, np_procs, model, direction,
                          "--min", str(BOUND)) == pytest.approx(G_LIVE, rel=RTOL)


def test_reciprocal_pins_the_opposite_direction_sign(tmp_path, executable,
                                                     mpi_cmd, np_procs):
    """The reciprocal step pins the other sign: d < 0 is outward on --min.

    1/m moves by -scale*d, so m moves the other way -- at the 1/Q floor a
    negative direction lowers 1/Q further out and pins the DOF, where the
    additive step pins a positive one. So the same G_SPIKE region drops out of
    the divisor only when its direction is negative:

      d < 0 (outward): the spike is dropped, divisor is G_LIVE.
      d > 0 (inward):  the spike stays, divisor is G_SPIKE.

    The model is the additive one scaled into 1/Q and tagged "qinv"; the pinned
    region lands below the 1/Q floor, the free region above it.
    """
    RSCALE = 1.0e-5                       # PIN_LO -> 0.014, FREE -> 0.030
    RMIN = 0.02
    model = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "mq",
                     [PIN_LO, PIN_LO, PIN_LO, PIN_LO, FREE],
                     scale=RSCALE, as_quantity="qinv")
    neg = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "dneg",
                   [G_SPIKE, G_SPIKE, G_LIVE, G_LIVE, G_LIVE], negate=True)
    pos = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "dpos",
                   [G_SPIKE, G_SPIKE, G_LIVE, G_LIVE, G_LIVE])

    # d < 0 is outward here, so the spike is dropped -- opposite to additive.
    assert _reported_maxd(executable, mpi_cmd, np_procs, model, neg,
                          "--min", str(RMIN)) == pytest.approx(G_LIVE, rel=RTOL)
    # d > 0 is inward, so the spike stays in the divisor.
    assert _reported_maxd(executable, mpi_cmd, np_procs, model, pos,
                          "--min", str(RMIN)) == pytest.approx(G_SPIKE, rel=RTOL)


def test_an_interior_dof_still_sets_the_scan(tmp_path, executable, mpi_cmd,
                                             np_procs):
    """Bounds present is not the same as being on one.

    A uniform model between loose bounds it never reaches has no pinned DOF, so
    the spike sets the divisor exactly as with no bounds. Excluding on the mere
    presence of bounds would freeze the model.
    """
    model = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "mi",
                     [FREE, FREE, FREE, FREE, FREE])
    direction = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "di",
                         [G_SPIKE, G_SPIKE, G_LIVE, G_LIVE, G_LIVE])
    assert _reported_maxd(executable, mpi_cmd, np_procs, model, direction,
                          "--min", "0", "--max", "100000") == pytest.approx(
        G_SPIKE, rel=RTOL)


def test_an_inward_dof_on_a_bound_still_sets_the_scan(tmp_path, executable,
                                                      mpi_cmd, np_procs):
    """On --max but pointing inward: a real move, still in the divisor.

    A uniform model on --max with a positive (additive-inward) direction steps
    down, into range, so it is not pinned. Dropping it would freeze the field
    on the bound it was told to move off.
    """
    model = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "mw",
                     [FREE, FREE, FREE, FREE, FREE])
    direction = _grid_bp(tmp_path, executable, mpi_cmd, np_procs, "dw",
                         [G_SPIKE, G_SPIKE, G_LIVE, G_LIVE, G_LIVE])
    assert _reported_maxd(executable, mpi_cmd, np_procs, model, direction,
                          "--max", str(FREE)) == pytest.approx(G_SPIKE, rel=RTOL)


def test_a_frozen_side_of_a_jump_is_left_exactly(tmp_path, executable, mpi_cmd,
                                                 np_procs):
    """A model that jumps where the frozen region ends keeps its frozen side.

    Here attribute 1 holds 500, below `--min`,
    and attribute 2 holds 3000; with attribute 1 frozen, nothing but the step
    on attribute 2 may change, so the largest change anywhere is `--lr`.
    """
    mesh = _write_mesh(tmp_path / "row.mesh")
    table = tmp_path / "by_attr.txt"
    table.write_text("# attribute vp vs rho\n1 500.0 250.0 1000.0\n"
                     "2 3000.0 1500.0 1000.0\n")
    cfg = yaml.safe_load(_config(tmp_path / "cfg.yaml", mesh, table).read_text())
    cfg["material"] = {"type": "isotropic_elastic", "format": "by_attribute",
                       "file": str(table), "attenuation": {"enabled": False}}
    cfg_path = tmp_path / "cfg_attr.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    bp = tmp_path / "bp"
    _launch(_tool(executable, "semsws_export_model"),
            ["--config", str(cfg_path), "--output-dir", str(bp)], mpi_cmd, np_procs)
    model = bp / "vp.bp"
    direction = tmp_path / "direction.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(model), "--output", str(direction), "--scale", "-1"],
            mpi_cmd, np_procs)
    out = tmp_path / "stepped.bp"
    lr = 7.5
    _launch(_tool(executable, "update_model"),
            ["--model", str(model), "--gradient", str(direction),
             "--output", str(out), "--lr", str(lr), "--min", "1000",
             "--config", str(cfg_path), "--freeze-attr", "1"],
            mpi_cmd, np_procs)
    neg = tmp_path / "neg.bp"
    _launch(_tool(executable, "scale_field"),
            ["--input", str(model), "--output", str(neg), "--scale", "-1"],
            mpi_cmd, np_procs)
    diff = tmp_path / "diff.bp"
    _launch(_tool(executable, "sum_kernels"),
            ["--config", str(cfg_path), "--inputs", f"{out},{neg}",
             "--output", str(diff)], mpi_cmd, np_procs)
    assert _max_abs(executable, mpi_cmd, np_procs, diff,
                    tmp_path / "d.txt") == pytest.approx(lr, rel=RTOL)
