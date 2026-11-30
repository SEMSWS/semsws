# SPDX-License-Identifier: GPL-3.0-or-later
"""`mask` and `smooth_kernel` take an element-local field as it is.

A field the FWI pipeline carries holds one value per GLL point per element,
and a kernel is not continuous between elements: a coupled run's jumps across
the fluid-solid interface, and any kernel differs a little from one side of a
face to the other. A continuous grid function holds one value per node, so
neither tool passes through one.

`mask` scales each value by the sponge depth of its own GLL point, and
`smooth_kernel` assembles the right-hand side M u from each element's own
values. The checks:

  - outside the sponge, `mask` leaves every value exactly as it was, inside
    it zeroes, or tapers by 0.5 (1 - cos(pi d / L));
  - at one rank and at three, `mask` writes the same values bit for bit and
    `smooth_kernel` the same to the solver's tolerance;
  - on a coupled parent mesh (fluid band over solid band), the same, and a
    frozen fluid stays exactly zero, nothing in it leaks into the solid, and
    `update_model --freeze-attr` leaves it bit-identical;
  - the FWI driver's own command lines, on that coupled mesh, all run.

Fields are compared through `field_raw`: a `.bp` records the rank count it
was written with, and the flat dump is put in one order -- by element
centroid, then point -- before two partitions are compared.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from sem_tools import tool_path as _tool
from conftest import box_run, launcher_argv, sim_timeout  # noqa: E402
from test_update_model_restrict import _write_gradient_model, _write_mesh  # noqa: E402

ORDER = 3
SPLIT = 3          # the rank count compared against one
SPONGE = 1500.0    # row mesh: the left 1.5 of four 1000 m elements


def _run(exe, name, np_, *args):
    res = subprocess.run(
        launcher_argv(np_) + [str(_tool(exe, name)), *map(str, args)],
        capture_output=True, text=True, timeout=sim_timeout(900))
    if res.returncode != 0:
        pytest.fail(f"{name} at np={np_} failed:\n{res.stdout[-3000:]}\n"
                    f"{res.stderr[-3000:]}")
    return res


def _read_raw(path: Path):
    b = path.read_bytes()
    nprocs, ncomp, ndof, dim = struct.unpack("<4q", b[8:40])
    counts = np.frombuffer(b[40:40 + 8 * nprocs], "<i8")
    data = np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof)
    return data, counts, dim


def _write_raw(path: Path, values, counts, dim) -> None:
    v = np.asarray(values, "<f8").reshape(1, -1)
    path.write_bytes(b"SEMRAW1\0" + struct.pack("<4q", len(counts), 1, v.shape[1], dim)
                     + np.asarray(counts, "<i8").tobytes() + v.tobytes())


class Space:
    """One config at one rank count: where every value sits, and its fields."""

    def __init__(self, exe, cfg: Path, np_: int, work: Path):
        self.exe, self.cfg, self.np, self.work = exe, cfg, np_, work
        work.mkdir(parents=True, exist_ok=True)
        _run(exe, "semsws_export_model", np_, "--config", cfg,
             "--output-dir", work / "model")
        self.like = work / "model" / "vp.bp"
        jobs = work / "layout.jobs"
        jobs.write_text(f"coords {work / 'x.raw'}\nnodes {work / 'n.raw'}\n")
        _run(exe, "field_raw", np_, "--config", cfg, "--batch", jobs)
        self.x, self.counts, self.dim = _read_raw(work / "x.raw")
        self.attr = _read_raw(work / "n.raw")[0][1].astype(int)
        nq = (ORDER + 1) ** self.dim
        cent = self.x.reshape(self.dim, -1, nq).mean(axis=2).repeat(nq, axis=1)
        # One order for every partition: by element centroid, then point.
        keys = [np.round(c, 6) for c in (*self.x[::-1], *cent[::-1])]
        self.order = np.lexsort(keys)

    def field(self, values, tag: str) -> Path:
        raw = self.work / f"{tag}.raw"
        _write_raw(raw, values, self.counts, self.dim)
        out = self.work / f"{tag}.bp"
        _run(self.exe, "field_raw", self.np, "--config", self.cfg, "--load", raw,
             "--like", self.like, "--output", out)
        return out

    def values(self, bp: Path) -> np.ndarray:
        raw = self.work / (bp.stem + ".dump.raw")
        _run(self.exe, "field_raw", self.np, "--config", self.cfg, "--dump", bp,
             "--output", raw)
        return _read_raw(raw)[0][0]

    def tool(self, name, *args):
        return _run(self.exe, name, self.np, *args)

    def canonical(self, v: np.ndarray) -> np.ndarray:
        return v[self.order]


def _stored(v: np.ndarray, precision: str) -> np.ndarray:
    """`v` as a .bp of this build holds it: real_t, read back as float64."""
    return v.astype(np.float32 if precision == "single" else np.float64).astype(np.float64)


def _eps(precision: str) -> float:
    """Rounding of one product in this build's real_t."""
    return 4e-7 if precision == "single" else 1e-12


def _solve_tol(precision: str) -> float:
    """How close two partitions' CG solves come, relative to the field: the
    solver's own tolerance in double, the last places in single."""
    return 1e-5 if precision == "single" else 1e-8


def _jumpy(space: Space) -> np.ndarray:
    """Different in every element, and different between elements at a node."""
    nq = (ORDER + 1) ** space.dim
    cent = space.x.reshape(space.dim, -1, nq).mean(axis=2).repeat(nq, axis=1)
    return (1000.0 + 0.37 * cent[0] - 0.21 * cent[-1]
            + 50.0 * np.sin(space.x[0] / 300.0) + 20.0 * space.x[-1] / 1000.0
            + 100.0 * space.attr)


# ------------------------------------------------------------------ row mesh


def _row_config(work: Path, sides) -> Path:
    from test_update_model_restrict import _config
    mesh = _write_mesh(work / "row.mesh")
    cfg = _config(work / "row.yaml", mesh, _write_gradient_model(work / "g.txt"))
    c = yaml.safe_load(cfg.read_text())
    c["boundary"]["absorbing"].update({"sides": sides, "thickness": SPONGE})
    cfg.write_text(yaml.safe_dump(c, sort_keys=False))
    return cfg


@pytest.fixture(scope="module")
def row(tmp_path_factory, executable):
    work = tmp_path_factory.mktemp("row")
    cfg = _row_config(work, ["left"])
    return {n: Space(executable, cfg, n, work / f"np{n}") for n in (1, SPLIT)}


@pytest.mark.parametrize("taper", [False, True])
def test_mask_changes_nothing_outside_the_sponge(row, taper, solver_precision):
    s = row[SPLIT]
    v = _stored(_jumpy(s), solver_precision)
    out = s.work / f"masked_{taper}.bp"
    s.tool("mask", "--config", s.cfg, "--input", s.field(v, "jumpy"),
           "--output", out, *(["--taper"] if taper else []))
    got = s.values(out)
    d = s.x[0]                       # distance to the left face
    outside = d >= SPONGE
    assert outside.any() and (~outside).any()
    np.testing.assert_array_equal(got[outside], v[outside])
    w = 0.5 * (1.0 - np.cos(np.pi * d / SPONGE)) if taper else 0.0 * d
    np.testing.assert_allclose(got[~outside], (v * w)[~outside],
                               rtol=_eps(solver_precision), atol=1e-9)


def test_mask_is_the_same_at_one_rank_and_three(row):
    got = {}
    for n, s in row.items():
        out = s.work / "masked_frozen.bp"
        s.tool("mask", "--config", s.cfg, "--input", s.field(_jumpy(s), "jumpy"),
               "--output", out, "--taper", "--freeze-attr", "2")
        got[n] = s.canonical(s.values(out))
    np.testing.assert_array_equal(got[1], got[SPLIT])


@pytest.mark.parametrize("freeze", [[], ["--freeze-attr", "2"]])
def test_smooth_is_the_same_at_one_rank_and_three(row, freeze, solver_precision):
    got = {}
    for n, s in row.items():
        out = s.work / f"smooth_{len(freeze)}.bp"
        s.tool("smooth_kernel", "--config", s.cfg, "--input",
               s.field(_jumpy(s), "jumpy"), "--output", out, "--constant",
               "--alpha", "300", *freeze)
        got[n] = s.canonical(s.values(out))
    scale = np.abs(got[1]).max()
    np.testing.assert_allclose(got[SPLIT], got[1], rtol=0,
                               atol=_solve_tol(solver_precision) * scale)


# -------------------------------------------------------------- coupled mesh

FLUID, SOLID = 1, 2
LXC, HF, HS, NXC = 3000.0, 1000.0, 2000.0, 6
CSPONGE = 600.0


def _coupled_config(exe, work: Path) -> Path:
    """A fluid band over a solid band, from box_mesh, with a sponge on the
    sides and the bottom."""
    work.mkdir(parents=True, exist_ok=True)
    mesh = work / "fs.mesh"
    spec = {"box": {"dimension": 2, "origin": [0.0, 0.0], "size": [LXC],
                    "elements": [NXC], "geometry_order": 1, "bands": [
                        {"name": "fluid", "thickness": HF, "elements": 2,
                         "attribute": FLUID, "fluid": True},
                        {"name": "solid", "thickness": HS, "elements": 4,
                         "attribute": SOLID}]}}
    spec_path = work / "fs.box.yaml"
    spec_path.write_text(yaml.safe_dump(box_run(spec, mesh), sort_keys=False))
    res = subprocess.run([str(_tool(exe, "box_mesh")), "--config", str(spec_path)],
                         capture_output=True, text=True, timeout=sim_timeout(120))
    assert res.returncode == 0, res.stderr
    cfg = {
        "simulation": {"dimension": 2, "order": ORDER, "steps": 1, "dt": 1.0e-4,
                       "mode": "forward", "directory": str(work / "out"),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 1.0,
                 "ppw": 3.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": FLUID, "type": "isotropic_acoustic",
                               "format": "constant", "vp": 1500.0, "rho": 1000.0},
                     "solid": {"attribute": SOLID, "type": "isotropic_elastic",
                               "format": "constant", "vp": 3000.0, "vs": 1700.0,
                               "rho": 2500.0}},
        "boundary": {"absorbing": {"sides": ["left", "right", "bottom"],
                                   "thickness": CSPONGE, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [LXC / 2, HS / 2],
            "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0,
                        "amplitude": 1.0}}]},
    }
    path = work / "fs.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


@pytest.fixture(scope="module")
def coupled(tmp_path_factory, executable):
    work = tmp_path_factory.mktemp("coupled")
    cfg = _coupled_config(executable, work)
    spaces = {n: Space(executable, cfg, n, work / f"np{n}") for n in (1, SPLIT)}
    s = spaces[1]
    # The box is the layout this file assumes: fluid on top.
    assert set(np.unique(s.attr)) == {FLUID, SOLID}
    assert s.x[1][s.attr == FLUID].min() >= s.x[1][s.attr == SOLID].max() - 1e-6
    return spaces


def _sponge_depth(x) -> np.ndarray:
    """Distance into the sponge of the left, right and bottom faces."""
    return np.minimum.reduce([x[0], LXC - x[0], x[1]])


def test_coupled_mask_and_smooth_are_partition_independent(coupled, solver_precision):
    got = {}
    for n, s in coupled.items():
        k = s.field(_jumpy(s), "kernel")
        mk = s.work / "kernel_masked.bp"
        s.tool("mask", "--config", s.cfg, "--input", k, "--output", mk,
               "--taper", "--freeze-attr", str(FLUID))
        sm = s.work / "kernel_smooth.bp"
        s.tool("smooth_kernel", "--config", s.cfg, "--input", mk, "--output", sm,
               "--constant", "--alpha-x", "300", "--alpha-y", "200",
               "--freeze-attr", str(FLUID))
        got[n] = {"mask": s.canonical(s.values(mk)),
                  "smooth": s.canonical(s.values(sm)),
                  "fluid": s.canonical(s.attr) == FLUID}
    np.testing.assert_array_equal(got[1]["mask"], got[SPLIT]["mask"])
    scale = np.abs(got[1]["smooth"]).max()
    np.testing.assert_allclose(got[SPLIT]["smooth"], got[1]["smooth"],
                               rtol=0, atol=_solve_tol(solver_precision) * scale)
    for n in got:
        fluid = got[n]["fluid"]
        assert np.all(got[n]["mask"][fluid] == 0.0)
        assert np.all(got[n]["smooth"][fluid] == 0.0)


def test_coupled_mask_leaves_values_outside_the_sponge(coupled, solver_precision):
    s = coupled[SPLIT]
    v = _stored(_jumpy(s), solver_precision)
    out = s.work / "kernel_masked_zero.bp"
    s.tool("mask", "--config", s.cfg, "--input", s.field(v, "kernel_z"),
           "--output", out)
    got = s.values(out)
    outside = _sponge_depth(s.x) >= CSPONGE
    assert outside.any() and (~outside).any()
    np.testing.assert_array_equal(got[outside], v[outside])
    assert np.all(got[~outside] == 0.0)


def test_coupled_frozen_fluid_does_not_leak(coupled, solver_precision):
    """A field only in the frozen fluid smooths to nothing at all, and one in
    the solid alone keeps a constant constant: the operator covers the solid
    and nothing crosses the interface."""
    s = coupled[SPLIT]
    fluid = s.attr == FLUID
    for tag, v, want in (("in_fluid", np.where(fluid, 7.0, 0.0), 0.0),
                         ("solid_one", np.where(fluid, 0.0, 1.0), 1.0)):
        out = s.work / f"{tag}_smooth.bp"
        s.tool("smooth_kernel", "--config", s.cfg, "--input", s.field(v, tag),
               "--output", out, "--constant", "--alpha", "400",
               "--freeze-attr", str(FLUID))
        got = s.values(out)
        assert np.all(got[fluid] == 0.0), tag
        np.testing.assert_allclose(got[~fluid], want, rtol=0,
                                   atol=max(1e-8, 100 * _eps(solver_precision)))


def test_coupled_update_model_keeps_frozen_fluid_bit_identical(coupled):
    s = coupled[SPLIT]
    model = s.work / "model" / "vp.bp"
    m = s.values(model)
    d = s.field(_jumpy(s), "direction")
    out = s.work / "vp_new.bp"
    s.tool("update_model", "--model", model, "--gradient", d, "--output", out,
           "--lr", "40", "--min", "1400", "--max", "5000",
           "--config", s.cfg, "--freeze-attr", str(FLUID), "--device", "cpu")
    got = s.values(out)
    fluid = s.attr == FLUID
    np.testing.assert_array_equal(got[fluid], m[fluid])
    assert np.abs(got[~fluid] - m[~fluid]).max() == pytest.approx(40.0, rel=1e-9)


def test_coupled_driver_command_lines_run(coupled):
    """The argv semsws_fwi.tools.cpp_tools builds, one per tool, with the
    water frozen as a coupled inversion freezes it."""
    s = coupled[SPLIT]
    w = s.work / "driver"
    w.mkdir(exist_ok=True)
    cfg, fz, dev = s.cfg, ["--freeze-attr", str(FLUID)], ["--device", "cpu"]
    g = [s.field(_jumpy(s) * (k + 1), f"g{k}") for k in range(2)]
    h = s.field(np.abs(_jumpy(s)) ** 2, "hessian")
    model = s.work / "model" / "vs.bp"
    s.tool("sum_kernels", "--config", cfg, "--inputs", f"{g[0]},{g[1]}",
           "--output", w / "sum.bp", *dev)
    s.tool("mask", "--config", cfg, "--input", w / "sum.bp", "--output",
           w / "masked.bp", "--taper", *fz, *dev)
    s.tool("mask", "--config", cfg, "--input", w / "masked.bp", "--overwrite",
           "--no-sponge", *fz, *dev)
    s.tool("smooth_kernel", "--config", cfg, "--input", w / "masked.bp",
           "--output", w / "smooth.bp", "--constant", "--alpha-x", "300",
           "--alpha-y", "200", "--niter", "2", *fz, *dev)
    s.tool("smooth_kernel", "--config", cfg, "--input", w / "masked.bp",
           "--output", w / "smooth_var.bp", "--var", "--vref",
           s.work / "model" / "vp.bp", "--freq", "2.0", "--alpha", "0.5", *fz, *dev)
    s.tool("precondition_gradient", "--gradient", w / "smooth.bp", "--hessian", h,
           "--output", w / "pre.bp", "--delta", "0.01", "--reference",
           "percentile", "--percentile", "50.0", "--config", cfg, *fz, *dev)
    s.tool("precondition_gradient", "--gradient", w / "smooth.bp", "--hessian", h,
           "--output", w / "pre_max.bp", "--delta", "0.01", *dev)
    s.tool("clip_field", "--input", w / "pre.bp", "--output", w / "clip.bp",
           "--mode", "percentile", "--percentile", "99.0", "--config", cfg,
           *fz, *dev)
    s.tool("clip_field", "--input", w / "pre.bp", "--output", w / "clip_abs.bp",
           "--mode", "absolute", "--value", "1.0", *dev)
    s.tool("scale_field", "--input", w / "clip.bp", "--output", w / "dir0.bp",
           "--scale", "1.0", *dev)
    hist = w / "vs_history.bp"
    s.tool("lbfgs_direction", "--gradient", g[0], "--output", w / "d0.bp",
           "--output-history", hist, "--memory", "10", "--config", cfg, *fz, *dev)
    s.tool("update_model", "--model", model, "--gradient", w / "d0.bp",
           "--output", w / "vs1.bp", "--lr", "40.0", "--min", "0.0",
           "--config", cfg, *fz, *dev)
    s.tool("lbfgs_direction", "--gradient", g[1], "--output", w / "d1.bp",
           "--output-history", hist, "--memory", "10", "--history", hist,
           "--prev-gradient", g[0], "--prev-model", model,
           "--current-model", w / "vs1.bp", "--config", cfg, *fz, *dev)
    s.tool("max_abs", "--field", w / "d1.bp", "--output", w / "d1.txt", *dev)
