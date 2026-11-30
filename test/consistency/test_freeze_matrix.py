# SPDX-License-Identifier: GPL-3.0-or-later
"""Every freeze pattern, through every tool of the gradient pipeline.

`--freeze-attr` means one thing in every per-parameter tool: the frozen
elements are zero in the output, take no part in any statistic, are not crossed
by smoothing and are never updated. This runs the tools the FWI driver chains
-- mask, precondition_gradient, clip_field, smooth_kernel, mask,
lbfgs_direction, update_model -- on real sensitivity kernels, for each pattern
of per-parameter freezes a coupled survey uses, and checks each property after
the stage that owns it:

  zero      frozen entries exactly 0 after every gradient stage, and the
            unfrozen ones not all zero
  stat      the statistic each tool takes is taken over unfrozen entries only:
            the frozen ones are spiked to 1e6 times the field before the call,
            and the output has to be what the unfrozen entries alone give --
            max|H| or the median of |H| (precondition, with
            `--reference max` and `percentile`), the clip percentile (clip_field),
            max|d| (update_model)
  nocross   smoothing does not cross the frozen boundary: a field that is 1 on
            the unfrozen side and 1e6 on the frozen one smooths to exactly 1
            on the unfrozen side, seafloor included (a Neumann Helmholtz smooth
            keeps a constant), and to 0 on the frozen side
  lbfgs     the frozen entries add nothing to the two-loop recursion: spiked
            inputs give the direction that the same inputs zeroed there give
  model     frozen entries bit-identical after update_model, the unfrozen ones
            moved by exactly `--lr` at their largest
  clamp     `--min` is not applied to frozen elements: bit-identical, while
            every unfrozen entry sits on the bound

Model: the 2D water-over-rock box of test_coupled_kernel_fd.py, attribute 1 the
water (y < 1000), attribute 2 the rock. Plus one pure acoustic and one pure
elastic run on the same mesh, where the attributes are just two halves.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from sem_tools import tool_path as _tool  # noqa: E402
from conftest import sim_timeout  # noqa: E402

import test_coupled_kernel_fd as fd  # noqa: E402

WATER_ATTR, ROCK_ATTR = 1, 2
SPIKE = 1.0e6
LR = 10.0

# pattern -> {field: frozen attributes, as the user writes them}. A field left
# out is a disabled target: the driver never runs it through a tool, and its
# model is not touched.
#
# Separately from any freeze, a parameter has a domain: in a coupled model Vs
# exists in the solid only. The driver hands each tool the attributes outside
# the domain together with the frozen ones, so the tools see one list; DOMAIN
# below is the same rule, and every pattern checks that the water's Vs comes
# out exactly as it went in (zero) although nobody froze it.
PATTERNS = {
    "a_none":          {"vp": [], "vs": [], "rho": []},
    "b_water_global":  {"vp": [1], "vs": [1], "rho": [1]},
    # Vs lives in the rock alone, so freezing the rock leaves it nothing (the
    # driver refuses that); a run that freezes the rock disables its Vs.
    "c_rock_global":   {"vp": [2], "rho": [2]},
    "d_rho_water":     {"vp": [], "vs": [], "rho": [1]},
    "e_vs_water":      {"vp": [], "vs": [1], "rho": []},
    "f_vp_water":      {"vp": [1], "vs": [], "rho": []},
    "g_vs_disabled":   {"vp": [1], "rho": [2]},
}
NP2_PATTERN = "b_water_global"
PURE = {
    "acoustic": {"vp": [1], "rho": []},
    "elastic":  {"vp": [2], "vs": [1], "rho": []},
}

# Attributes outside each parameter's domain, per physics.
DOMAIN_OUTSIDE = {"coupled": {"vs": [WATER_ATTR]}}

_RESULTS: dict[str, dict[str, str]] = {}


# ---------------------------------------------------------------------------
# field_raw: the only way to look at a .bp from Python here
# ---------------------------------------------------------------------------

def _read_raw(path: Path):
    b = path.read_bytes()
    assert b[:8] == b"SEMRAW1\0", path
    nprocs, ncomp, ndof, dim = struct.unpack("<4q", b[8:40])
    counts = struct.unpack(f"<{nprocs}q", b[40:40 + 8 * nprocs])
    data = np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof)
    return data, counts


def _write_raw(path: Path, values: np.ndarray, counts) -> None:
    head = struct.pack("<4q", len(counts), 1, values.size, 2)
    head += struct.pack(f"<{len(counts)}q", *counts)
    path.write_bytes(b"SEMRAW1\0" + head + values.astype("<f8").tobytes())


class Case:
    """One adjoint run: its config, kernels, model and per-value attribute."""

    def __init__(self, work: Path, exe: Path, mpi_cmd: str, np_: int,
                 physics: str = "coupled"):
        self.work, self.exe, self.mpi_cmd, self.np = work, exe, mpi_cmd, np_
        self.physics = physics
        self.cfg = None
        self.kdir = None
        self.model_dir = None
        self.attr = None
        self.counts = None
        self._n = 0

    def run(self, tool: str, args, check=True) -> subprocess.CompletedProcess:
        exe = self.exe if tool == "semsws" else _tool(self.exe, tool)
        r = subprocess.run([self.mpi_cmd, "-np", str(self.np), str(exe),
                            *map(str, args)],
                           capture_output=True, text=True,
                           timeout=sim_timeout(1800))
        if check and r.returncode != 0:
            pytest.fail(f"{tool} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        return r

    def path(self, stem: str) -> Path:
        self._n += 1
        return self.work / f"{self._n:04d}_{stem}"

    def dump(self, bp: Path) -> np.ndarray:
        raw = self.path(bp.stem + ".raw")
        self.run("field_raw", ["--config", self.cfg, "--dump", bp, "--out", raw])
        data, counts = _read_raw(raw)
        self.counts = counts
        return data[0].copy()

    def load(self, values: np.ndarray, like: Path, stem: str) -> Path:
        raw = self.path(stem + ".raw")
        _write_raw(raw, values, self.counts)
        out = self.path(stem + ".bp")
        self.run("field_raw", ["--config", self.cfg, "--load", raw,
                               "--like", like, "--out", out])
        return out

    def frozen(self, attrs) -> np.ndarray:
        return np.isin(self.attr, list(attrs))


def _bundle(path: Path, channels) -> None:
    fd._bundle(path, channels)


def _make_case(work: Path, exe, mpi_cmd, np_, physics: str) -> Case:
    work.mkdir(parents=True, exist_ok=True)
    case = Case(work, exe, mpi_cmd, np_, physics)
    mesh = fd._mesh(exe, work)
    water, rock = fd._models(work, "base", "vp", 0.0, 1.0)
    kdir = work / "kernels"
    kdir.mkdir()
    channels = {"coupled": ["PS", "DISP"], "acoustic": ["PS"],
                "elastic": ["DISP"]}[physics]
    bundle = work / "obs.h5"
    _bundle(bundle, channels)
    if physics == "elastic":   # which takes no pressure: the vertical force
        with h5py.File(bundle, "r+") as h:
            src = h["shots/0/sources/1"]
            src.attrs["type"] = "force"
            src.create_dataset("f", data=np.array([0.0, 1.0]))
    cfg_path = fd._config(work, "base", mesh, bundle, "inversion", water, rock,
                          kdir)
    if physics != "coupled":
        cfg = yaml.safe_load(cfg_path.read_text())
        if physics == "acoustic":
            cfg["material"] = {"type": "isotropic_acoustic", "format": "constant",
                               "vp": fd.WATER["vp"], "rho": fd.WATER["rho"],
                               "attenuation": {"enabled": False}}
        else:
            cfg["material"] = {"type": "isotropic_elastic", "format": "constant",
                               **fd.ROCK, "attenuation": {"enabled": False}}
        cfg["inversion"].pop("data_weighting", None)
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    case.cfg, case.kdir = cfg_path, kdir
    case.run("semsws", ["--config", cfg_path])
    case.model_dir = work / "model"
    case.run("semsws_export_model", ["--config", cfg_path,
                                     "--output-dir", case.model_dir])

    raw = work / "xy.raw"
    case.run("field_raw", ["--config", cfg_path, "--coords", "--out", raw])
    xy, counts = _read_raw(raw)
    case.counts = counts
    per = 16                                       # order 3, 2D
    water = np.repeat(xy[1].reshape(-1, per).mean(axis=1) < fd.LZ / 2, per)
    case.attr = np.where(water, WATER_ATTR, ROCK_ATTR)
    if physics == "coupled":
        # The attribute read off the coordinates, checked against the physics:
        # the water carries no shear.
        kvs = case.dump(kdir / "kernel_vs_src000.bp")
        assert np.all(kvs[water] == 0.0) and np.any(kvs[~water] != 0.0)
    return case


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------

def _zero(case, out: Path, fz) -> tuple[bool, np.ndarray]:
    v = case.dump(out)
    ok = bool(np.all(v[fz] == 0.0)) and bool(np.any(v[~fz] != 0.0))
    return ok, v


def _freeze_args(frozen):
    return ["--freeze-attr", ",".join(map(str, frozen))] if frozen else []


def _chain(case: Case, field: str, frozen: list[int]) -> dict[str, bool | None]:
    """Run one field through the pipeline with its frozen list. Returns
    {check: pass} (None: not applicable to an empty freeze)."""
    cfg = case.cfg
    fz = case.frozen(frozen)
    has = bool(frozen)
    fa = _freeze_args(frozen)
    res: dict[str, bool | None] = {}

    kernel = case.kdir / f"kernel_{field}_src000.bp"
    k = case.dump(kernel)

    # (1) mask
    masked = case.path(f"{field}_masked.bp")
    case.run("mask", ["--config", cfg, "--input", kernel, "--output", masked,
                      "--no-sponge", *fa])
    ok, g = _zero(case, masked, fz)
    res["zero:mask"] = ok

    # (2) precondition, against a Hessian (K^2) spiked in the frozen region
    h = k * k
    h_sp = np.where(fz, SPIKE * h.max(), h)
    hess = case.load(h_sp, kernel, f"{field}_hess")
    pre = case.path(f"{field}_pre.bp")
    case.run("precondition_gradient", ["--config", cfg, "--gradient", masked,
                                       "--hessian", hess, "--output", pre,
                                       "--delta", "0.01", *fa])
    ok, p = _zero(case, pre, fz)
    res["zero:precondition"] = ok
    hmax = np.abs(h_sp[~fz]).max()
    expect = g / (np.abs(h_sp) / hmax + 0.01)
    res["stat:precondition"] = (bool(np.allclose(p[~fz], expect[~fz],
                                                 rtol=_RTOL, atol=0.0))
                                if has else None)

    # (2b) the same with the water level measured from a percentile of |H|
    # instead of its maximum: the percentile, too, is over the unfrozen
    # values only, and the output is g / (|H| / H_90 + delta). The 90th, not
    # the median: two thirds of this short record's Hessian is below 1e-38
    # (its median 8e-54 in double), which a float build stores as 0, and
    # precondition_gradient rightly refuses a zero reference.
    pre_q = case.path(f"{field}_preq.bp")
    case.run("precondition_gradient", ["--config", cfg, "--gradient", masked,
                                       "--hessian", hess, "--output", pre_q,
                                       "--delta", "0.01", "--reference", "percentile",
                                       "--percentile", "90", *fa])
    ok, pq = _zero(case, pre_q, fz)
    res["zero:precondition-percentile"] = ok
    live = np.sort(np.abs(h_sp[~fz]))
    h90 = live[int(np.floor(0.9 * (live.size - 1) + 0.5))]
    expect_q = g / (np.abs(h_sp) / h90 + 0.01)
    res["stat:precondition-percentile"] = bool(np.allclose(pq[~fz], expect_q[~fz],
                                                          rtol=_RTOL, atol=0.0))

    # (3) clip, the frozen entries spiked
    x = np.where(fz, SPIKE * np.abs(p).max(), p)
    xin = case.load(x, kernel, f"{field}_clipin")
    clipped = case.path(f"{field}_clip.bp")
    case.run("clip_field", ["--input", xin, "--output", clipped,
                            "--mode", "percentile", "--percentile", "95",
                            *(["--config", cfg] if has else []), *fa])
    ok, c = _zero(case, clipped, fz)
    res["zero:clip"] = ok
    if has:
        live = np.sort(np.abs(x[~fz]))
        thr = live[int(np.floor(0.95 * (live.size - 1) + 0.5))]
        res["stat:clip"] = bool(np.array_equal(c[~fz], np.clip(x[~fz], -thr, thr)))
    else:
        res["stat:clip"] = None

    # (4) smooth: the real field, then the constant that must survive
    x = np.where(fz, SPIKE * np.abs(c).max(), c)
    sin = case.load(x, kernel, f"{field}_smoothin")
    smooth = case.path(f"{field}_smooth.bp")
    case.run("smooth_kernel", ["--config", cfg, "--input", sin, "--output", smooth,
                               "--constant", "--alpha", "100", *fa])
    ok, s = _zero(case, smooth, fz)
    res["zero:smooth"] = ok
    if has:
        one = case.load(np.where(fz, SPIKE, 1.0), kernel, f"{field}_one")
        sone = case.path(f"{field}_one_smooth.bp")
        case.run("smooth_kernel", ["--config", cfg, "--input", one,
                                   "--output", sone, "--constant", "--alpha",
                                   "100", *fa])
        so = case.dump(sone)
        res["nocross:smooth"] = (bool(np.all(so[fz] == 0.0))
                                 and bool(np.allclose(so[~fz], 1.0, rtol=0,
                                                      atol=max(_RTOL, 1e-8))))
    else:
        res["nocross:smooth"] = None

    # (5) mask again
    masked2 = case.path(f"{field}_masked2.bp")
    case.run("mask", ["--config", cfg, "--input", smooth, "--output", masked2,
                      "--no-sponge", *fa])
    ok, g2 = _zero(case, masked2, fz)
    res["zero:mask2"] = ok

    # (6) L-BFGS with a secant pair; spiked against zeroed in the frozen part
    model = case.model_dir / f"{field}.bp"
    m = case.dump(model)
    ramp = np.linspace(0.5, 1.5, m.size)
    m_cur = m + 1e-3 * (np.abs(m).max() + 1.0) * ramp

    def lbfgs(tag, spike_frozen, flags):
        def put(v, name):
            if spike_frozen:
                v = np.where(fz, SPIKE * (np.abs(v).max() + 1.0), v)
            elif has:
                v = np.where(fz, 0.0, v)
            return case.load(v, kernel, f"{field}_{tag}_{name}")
        gk = put(g2, "g")
        gp = put(0.6 * g2 + 0.1 * np.abs(g2).max() * ramp * (~fz), "gp")
        mp = put(m, "mp")
        mc = put(np.where(fz, m, m_cur), "mc")
        out = case.path(f"{field}_{tag}_dir.bp")
        hist = case.path(f"{field}_{tag}_hist.bp")
        case.run("lbfgs_direction", ["--gradient", gk, "--prev-gradient", gp,
                                     "--prev-model", mp, "--current-model", mc,
                                     "--output", out, "--output-history", hist,
                                     "--config", cfg, *flags])
        return out

    direction = lbfgs("frz", True, fa)
    ok, d = _zero(case, direction, fz)
    res["zero:lbfgs"] = ok
    if has:
        ref = case.dump(lbfgs("ref", False, []))
        res["stat:lbfgs"] = bool(np.allclose(d[~fz], ref[~fz], rtol=_RTOL,
                                             atol=1e-300))
    else:
        res["stat:lbfgs"] = None

    # (7) update_model: the step, then the clamp
    dsp = np.where(fz, SPIKE * np.abs(d).max(), d)
    dbp = case.load(dsp, kernel, f"{field}_dirsp")
    new = case.path(f"{field}_new.bp")
    case.run("update_model", ["--model", model, "--gradient", dbp, "--output", new,
                              "--lr", LR, *(["--config", cfg] if has else []), *fa])
    mn = case.dump(new)
    moved = np.abs(mn[~fz] - m[~fz]).max()
    res["model:frozen-bit-identical"] = bool(np.array_equal(mn[fz], m[fz]))
    res["model:unfrozen-moves-by-lr"] = bool(abs(moved - LR) <= 1e-9 * LR)

    floor = 2.0 * np.abs(m).max() + 1.0
    clamped = case.path(f"{field}_clamped.bp")
    case.run("update_model", ["--model", model, "--gradient", dbp,
                              "--output", clamped, "--lr", LR, "--min", floor,
                              *(["--config", cfg] if has else []), *fa])
    mc = case.dump(clamped)
    res["clamp:frozen-not-clamped"] = (bool(np.array_equal(mc[fz], m[fz]))
                                       if has else None)
    res["clamp:unfrozen-on-bound"] = bool(np.all(mc[~fz] == floor))
    return res


def _run_pattern(case: Case, name: str, pattern: dict) -> None:
    rows: dict[str, dict] = {}
    outside = DOMAIN_OUTSIDE.get(case.physics, {})
    for field, frozen in pattern.items():
        inactive = sorted(set(frozen) | set(outside.get(field, [])))
        rows[field] = _chain(case, field, inactive)
        if field in outside:
            # Not frozen by anyone: outside the parameter's domain.
            m0 = case.dump(case.model_dir / f"{field}.bp")
            out = case.frozen(outside[field])
            assert np.all(m0[out] == 0.0)
            rows[field]["domain:water-vs-stays-0"] = (
                rows[field]["model:frozen-bit-identical"]
                and rows[field]["clamp:frozen-not-clamped"] is not False)
    for r in rows.values():
        r.setdefault("domain:water-vs-stays-0", None)
    _record(name, rows)
    bad = {f: [k for k, v in r.items() if v is False] for f, r in rows.items()}
    bad = {f: v for f, v in bad.items() if v}
    assert not bad, f"{name}: failed checks {bad}"


def _record(name: str, rows: dict) -> None:
    summary: dict[str, str] = {}
    for check in next(iter(rows.values())):
        vals = [r[check] for r in rows.values()]
        if any(v is False for v in vals):
            summary[check] = "FAIL"
        elif all(v is None for v in vals):
            summary[check] = "n/a"
        else:
            summary[check] = "pass"
    _RESULTS[name] = summary
    print(f"\n{name}: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    out = os.environ.get("SEMSWS_FREEZE_MATRIX_JSON")
    if out:
        Path(out).write_text(json.dumps(_RESULTS, indent=1))


# ---------------------------------------------------------------------------
# fixtures and tests
# ---------------------------------------------------------------------------

_RTOL = 1e-12


@pytest.fixture(autouse=True)
def _rtol_for_the_build(precision_rtol):
    """The statistics are exact to rounding in double; a float carries 1e-5."""
    global _RTOL
    _RTOL = precision_rtol(1e-12)


@pytest.fixture(scope="module")
def _cases(tmp_path_factory, executable, mpi_cmd, device_type):
    if device_type != "cpu":
        pytest.skip("the coupled inversion runs on the CPU only so far")
    exe = executable
    root = tmp_path_factory.mktemp("freeze_matrix")
    made: dict[tuple, Case] = {}

    def get(physics: str, np_: int) -> Case:
        key = (physics, np_)
        if key not in made:
            made[key] = _make_case(root / f"{physics}_np{np_}", exe, mpi_cmd,
                                   np_, physics)
        return made[key]
    return get


@pytest.mark.parametrize("name", list(PATTERNS))
def test_coupled_freeze_pattern(_cases, name):
    _run_pattern(_cases("coupled", 1), name, PATTERNS[name])


def test_coupled_freeze_pattern_on_two_ranks(_cases):
    _run_pattern(_cases("coupled", 2), f"h_{NP2_PATTERN}_np2",
                 PATTERNS[NP2_PATTERN])


@pytest.mark.parametrize("physics", list(PURE))
def test_pure_physics_freeze(_cases, physics):
    _run_pattern(_cases(physics, 1), f"pure_{physics}", PURE[physics])
