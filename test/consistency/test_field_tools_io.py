# SPDX-License-Identifier: GPL-3.0-or-later
"""The field and model I/O tools: what they draw, measure, refuse and write.

* A field is drawn on the points it holds values at. A material is one value
  per element point, discontinuous across an element face, so it is not drawn
  through a continuous space. `sem_viz` and the run's own `vis.material` are
  checked against a model of two constant layers.
* The tools measure with the solver's geometry: a mesh keeps its own nodes,
  and only a mesh without any gets straight sides.
* A tool refuses what it cannot do instead of doing something else: an output
  that cannot be written, a NaN in a field, an option it would ignore.
"""

from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import launcher_argv, sim_timeout  # noqa: E402
from sem_tools import tool_path

NX, LX, LY = 4, 1000.0, 1000.0
VS = {1: 1200.0, 2: 2300.0}
GMT_NX = 398      # no grid column on an element face: 4000 / 397 steps


def _row_mesh(path: Path) -> Path:
    """Four quads in a row: elements 0,1 attribute 1, elements 2,3 attribute 2."""
    attrs = (1, 1, 2, 2)
    elements = [f"{attrs[e]} 3 {e} {e + 1} {e + NX + 2} {e + NX + 1}" for e in range(NX)]
    bdr = ([f"1 1 {i} {i + 1}" for i in range(NX)]
           + [f"3 1 {NX + 1 + i} {NX + 2 + i}" for i in range(NX)]
           + [f"4 1 0 {NX + 1}", f"2 1 {NX} {2 * NX + 1}"])
    vertices = ([f"{i * LX:.12g} 0" for i in range(NX + 1)]
                + [f"{i * LX:.12g} {LY:.12g}" for i in range(NX + 1)])
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", str(NX), *elements, "",
        "boundary", str(len(bdr)), *bdr, "",
        "vertices", str(len(vertices)), "2", *vertices, ""]))
    return path


def _config(path: Path, mesh: Path, order: int, material: dict) -> Path:
    cfg = {
        "simulation": {"dimension": 2, "order": order, "steps": 1, "dt": 1.0e-4,
                       "directory": str(path.parent / "out"), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 1.0, "ppw": 3.0},
        "material": material,
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "force", "location": [500.0, 500.0], "direction": [0.0, 1.0],
            "wavelet": {"type": "ricker", "frequency": 1.0, "delay": 1.0, "amplitude": 1.0}}]},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _layers(work: Path) -> dict:
    attr = work / "layers.txt"
    attr.write_text("# attribute vp vs rho\n"
                    f"1 2500.0 {VS[1]} 2200.0\n2 4000.0 {VS[2]} 2600.0\n")
    return {"type": "isotropic_elastic", "format": "by_attribute", "file": str(attr)}


def _run(nprocs: int, tool: Path, args, limit: float = 0.0) -> subprocess.CompletedProcess:
    return subprocess.run(launcher_argv(nprocs) + [str(tool)] + [str(a) for a in args],
                          capture_output=True, text=True, timeout=limit or sim_timeout(300))


def _ok(res: subprocess.CompletedProcess) -> None:
    assert res.returncode == 0, f"{res.stdout[-3000:]}\n{res.stderr[-3000:]}"


def _raw(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:8] == b"SEMRAW1\0"
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
    return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof).copy()


def _write_raw_like(template: Path, values: np.ndarray, out: Path) -> Path:
    """`template`'s header and per-rank counts, `values` as the data."""
    b = template.read_bytes()
    nprocs = struct.unpack("<q", b[8:16])[0]
    out.write_bytes(b[:40 + 8 * nprocs] + values.astype("<f8").tobytes())
    return out


class Layers:
    """The two-layer row, exported at a given rank count."""

    def __init__(self, work: Path, executable: Path, nprocs: int):
        self.work, self.exe, self.np = work, executable, nprocs
        work.mkdir(parents=True, exist_ok=True)
        self.cfg = _config(work / "run.yaml", _row_mesh(work / "row.mesh"), 4, _layers(work))
        self.model = work / "model"
        _ok(_run(nprocs, tool_path(executable, "semsws_export_model"),
                 ["--config", self.cfg, "--output-dir", self.model]))

    def tool(self, name: str) -> Path:
        return tool_path(self.exe, name)

    def run(self, name: str, args, nprocs: int | None = None, limit: float = 0.0):
        return _run(self.np if nprocs is None else nprocs, self.tool(name), args, limit)


@pytest.fixture(scope="module")
def layers(tmp_path_factory, executable, np_procs):
    cache: dict[int, Layers] = {}

    def at(nprocs: int) -> Layers:
        if nprocs not in cache:
            cache[nprocs] = Layers(tmp_path_factory.mktemp(f"layers_np{nprocs}"),
                                   executable, nprocs)
        return cache[nprocs]
    return at


def _gmt_values(path: Path) -> np.ndarray:
    grid = np.loadtxt(path)
    values = grid[:, 2]
    return values[np.isfinite(values)]


def _only_model_values(values: np.ndarray) -> None:
    assert values.size > 0
    near = np.minimum(np.abs(values - VS[1]), np.abs(values - VS[2]))
    worst = values[np.argmax(near)]
    assert near.max() <= 1e-5 * VS[2], (
        f"the drawing shows vs = {worst}, and the model holds only {sorted(VS.values())}")


# ---------------------------------------------------------------------------
# What is drawn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ranks", ["one", "np"])
def test_sem_viz_draws_only_values_the_model_has(layers, np_procs, ranks, tmp_path):
    f = layers(1 if ranks == "one" else max(2, np_procs))
    out = tmp_path / "viz"
    _ok(f.run("sem_viz", ["--config", f.cfg, "--input", f"vs={f.model / 'vs.bp'}",
                          "--output-dir", out, "--format", "gmt",
                          "--resolution", f"{GMT_NX},5"]))
    _only_model_values(_gmt_values(out / "gmt" / "vs.xyz"))


def test_sem_viz_draws_each_value_where_it_was_sampled(layers, np_procs, tmp_path):
    """A field equal to x, drawn: a value put at the wrong point of its element
    shows as a wrong x."""
    f = layers(max(2, np_procs))
    _ok(f.run("field_raw", ["--config", f.cfg, "--coords", "--output", tmp_path / "xz.raw"]))
    _ok(f.run("field_raw", ["--config", f.cfg, "--dump", f.model / "vs.bp",
                            "--output", tmp_path / "vs.raw"]))
    _write_raw_like(tmp_path / "vs.raw", _raw(tmp_path / "xz.raw")[0], tmp_path / "x.raw")
    _ok(f.run("field_raw", ["--config", f.cfg, "--load", tmp_path / "x.raw",
                            "--like", f.model / "vs.bp", "--output", tmp_path / "x.bp"]))
    out = tmp_path / "viz"
    _ok(f.run("sem_viz", ["--config", f.cfg, "--input", f"x={tmp_path / 'x.bp'}",
                          "--output-dir", out, "--format", "gmt", "--resolution", "57,7"]))
    grid = np.loadtxt(out / "gmt" / "x.xyz")
    assert np.all(np.isfinite(grid[:, 2]))
    assert np.allclose(grid[:, 2], grid[:, 0], rtol=1e-5, atol=1e-6 * NX * LX)


def test_sem_viz_writes_every_format(layers, np_procs, tmp_path):
    f = layers(max(2, np_procs))
    out = tmp_path / "viz"
    _ok(f.run("sem_viz", ["--config", f.cfg, "--input", f.model / "vs.bp",
                          "--input", f"density={f.model / 'rho.bp'}",
                          "--output-dir", out, "--format", "all"]))
    assert list((out / "paraview").rglob("*.vtu")), "no ParaView output"
    assert (out / "paraview.pvd").exists() or list(out.rglob("*.pvd"))
    assert list((out / "glvis").glob("vs.gf*")) and list((out / "glvis").glob("density.gf*"))
    assert list((out / "glvis").glob("mesh*"))
    _only_model_values(_gmt_values(out / "gmt" / "vs.xyz"))


@pytest.mark.parametrize("ranks", ["one", "np"])
def test_the_runs_material_output_draws_only_values_the_model_has(layers, np_procs, ranks,
                                                                   executable):
    f = layers(1 if ranks == "one" else max(2, np_procs))
    cfg = yaml.safe_load(f.cfg.read_text())
    cfg["simulation"]["directory"] = str(f.work / "vis_run")
    cfg["vis"] = {"material": {"enabled": True, "fields": ["vs"],
                               "formats": [{"type": "gmt", "resolution": [GMT_NX, 5]},
                                           {"type": "paraview"}, {"type": "glvis"}]}}
    run_cfg = f.work / "vis_run.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    _ok(_run(f.np, executable, ["--config", run_cfg], limit=sim_timeout(600)))
    found = list((f.work / "vis_run").rglob("gmt/vs.xyz"))
    assert found, "no material GMT output"
    _only_model_values(_gmt_values(found[0]))
    assert list((f.work / "vis_run").rglob("*.vtu"))
    assert list((f.work / "vis_run").rglob("vs.gf*"))


# ---------------------------------------------------------------------------
# The solver's geometry
# ---------------------------------------------------------------------------

#: One quad whose top edge has its mid-node at x = 700: straight sides, curved
#: parametrisation, so detJ differs from corner to corner.
CURVED_X = np.array([[0.0, 500.0, 1000.0], [0.0, 500.0, 1000.0], [0.0, 700.0, 1000.0]])


def _curved_mesh(path: Path) -> Path:
    path.write_text("\n".join([
        "MFEM mesh v1.0", "", "dimension", "2", "",
        "elements", "1", "1 3 0 1 2 3", "",
        "boundary", "4", "1 1 0 1", "2 1 1 2", "3 1 2 3", "4 1 3 0", "",
        "vertices", "4", "",
        "nodes", "FiniteElementSpace", "FiniteElementCollection: H1_2D_P2",
        "VDim: 2", "Ordering: 1", "",
        "0 0", "1000 0", "1000 1000", "0 1000",
        "500 0", "1000 500", "700 1000", "0 500", "500 500", ""]))
    return path


def _gll(order: int) -> tuple[np.ndarray, np.ndarray]:
    """GLL points and weights on [0, 1]."""
    if order == 1:
        return np.array([0.0, 1.0]), np.array([0.5, 0.5])
    p = np.polynomial.legendre.Legendre.basis(order).deriv()
    x = np.concatenate([[-1.0], np.sort(p.roots().real), [1.0]])
    w = 2.0 / (order * (order + 1) * np.polynomial.legendre.Legendre.basis(order)(x) ** 2)
    return (x + 1.0) / 2.0, w / 2.0


def _quadratic(t: float) -> tuple[np.ndarray, np.ndarray]:
    """The 1D quadratic Lagrange basis on 0, 1/2, 1 and its derivative."""
    return (np.array([2 * (t - 0.5) * (t - 1), -4 * t * (t - 1), 2 * t * (t - 0.5)]),
            np.array([4 * t - 3, -8 * t + 4, 4 * t - 1]))


def _curved_points(order: int) -> tuple[np.ndarray, np.ndarray]:
    """The curved quad's GLL points and w detJ, x fastest, from its own map."""
    t, w = _gll(order)
    xs, ys, ms = [], [], []
    for j, eta in enumerate(t):
        for i, xi in enumerate(t):
            bx, dbx = _quadratic(xi)
            by, dby = _quadratic(eta)
            xs.append(by @ CURVED_X @ bx)
            ys.append(1000.0 * eta)
            # y = 1000 eta, so detJ = x_xi * y_eta - x_eta * 0
            ms.append(w[i] * w[j] * (by @ CURVED_X @ dbx) * 1000.0)
    return np.array([xs, ys]), np.array(ms)


@pytest.mark.parametrize("order", [1, 3])
def test_a_tool_measures_a_curved_mesh_with_its_own_geometry(executable, tmp_path, order):
    cfg = _config(tmp_path / "run.yaml", _curved_mesh(tmp_path / "curved.mesh"), order,
                  {"type": "isotropic_elastic", "format": "constant",
                   "vp": 2000.0, "vs": 1000.0, "rho": 2000.0})
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(f"measure {tmp_path / 'w.raw'}\ncoords {tmp_path / 'x.raw'}\n")
    _ok(_run(1, tool_path(executable, "field_raw"), ["--config", cfg, "--batch", jobs]))
    want_x, want_w = _curved_points(order)
    got_w = _raw(tmp_path / "w.raw")[0]
    got_x = _raw(tmp_path / "x.raw")
    assert np.allclose(got_x, want_x, rtol=1e-6, atol=1e-6), (got_x, want_x)
    assert np.allclose(got_w, want_w, rtol=1e-6), (
        f"w detJ {got_w}, the mesh's own geometry gives {want_w}")


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def test_a_batch_output_that_cannot_be_written_stops_every_rank(layers, np_procs, tmp_path):
    f = layers(max(2, np_procs))
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(f"measure {tmp_path / 'no_such_dir' / 'w.raw'}\n"
                    f"dump {tmp_path / 'vs.raw'} {f.model / 'vs.bp'}\n")
    try:
        res = f.run("field_raw", ["--config", f.cfg, "--batch", jobs], limit=sim_timeout(60))
    except subprocess.TimeoutExpired:
        pytest.fail("field_raw --batch hung after an output it could not write")
    assert res.returncode != 0
    assert "no_such_dir" in res.stdout + res.stderr


def test_max_abs_refuses_a_field_with_a_nan(layers, np_procs, tmp_path):
    f = layers(max(2, np_procs))
    _ok(f.run("field_raw", ["--config", f.cfg, "--dump", f.model / "vs.bp",
                            "--output", tmp_path / "vs.raw"]))
    values = _raw(tmp_path / "vs.raw")[0]
    values[len(values) // 3] = np.nan
    _write_raw_like(tmp_path / "vs.raw", values, tmp_path / "nan.raw")
    nan_bp = tmp_path / "with_nan.bp"
    _ok(f.run("field_raw", ["--config", f.cfg, "--load", tmp_path / "nan.raw",
                            "--like", f.model / "vs.bp", "--output", nan_bp]))
    res = f.run("max_abs", ["--field", nan_bp, "--output", tmp_path / "max.txt"])
    assert res.returncode != 0, (tmp_path / "max.txt").read_text()
    assert "with_nan.bp" in res.stdout + res.stderr
    # and a finite field still gives its maximum
    _ok(f.run("max_abs", ["--field", f.model / "vs.bp", "--output", tmp_path / "ok.txt"]))
    assert (tmp_path / "ok.txt").read_text().strip() == f"MAX_ABS={VS[2]:g}"


def test_a_field_read_at_another_rank_count_says_how_to_rerun(layers, tmp_path):
    f = layers(2)
    res = f.run("field_raw", ["--config", f.cfg, "--dump", f.model / "vs.bp",
                              "--output", tmp_path / "vs.raw"], nprocs=1)
    assert res.returncode != 0
    assert "mpirun -np 2" in res.stdout + res.stderr


def _viz_refusals(f: Layers, tmp: Path):
    vs, rho = f.model / "vs.bp", f.model / "rho.bp"
    common = ["--config", f.cfg, "--output-dir", tmp / "viz"]
    return {
        "misspelt format": ["--input", vs, "--format", "paravew"],
        "empty format list": ["--input", vs, "--format", ",,"],
        "compression above 9": ["--input", vs, "--compression", "12"],
        "unknown data format": ["--input", vs, "--data-format", "foo"],
        "refinement 0": ["--input", vs, "--refinement", "0"],
        "cross-sections in 2D": ["--input", vs, "--cross-sections", "xz=500"],
        "one name twice": ["--input", f"m={vs}", "--input", f"m={rho}"],
        "a name from the stem twice": ["--input", vs, "--input", f"vs={rho}"],
        "--variable is gone": ["--input", vs, "--variable", "data"],
    }, common


@pytest.mark.parametrize("case", [
    "misspelt format", "empty format list", "compression above 9", "unknown data format",
    "refinement 0", "cross-sections in 2D", "one name twice", "a name from the stem twice",
    "--variable is gone"])
def test_sem_viz_refuses_what_it_would_not_do(layers, np_procs, tmp_path, case):
    f = layers(max(2, np_procs))
    cases, common = _viz_refusals(f, tmp_path)
    res = f.run("sem_viz", common + cases[case])
    assert res.returncode != 0, f"sem_viz accepted {case}:\n{res.stdout[-2000:]}"
    assert "Usage" in res.stderr, res.stderr[-2000:]


@pytest.mark.parametrize("extra", [["--dump", "{vs}", "--like", "{vs}"],
                                   ["--measure", "--as", "vs"],
                                   ["--coords", "--like", "{vs}"],
                                   ["--load", "{raw}"]])
def test_field_raw_refuses_options_its_mode_ignores(layers, np_procs, tmp_path, extra):
    f = layers(max(2, np_procs))
    args = [a.format(vs=f.model / "vs.bp", raw=tmp_path / "x.raw") for a in extra]
    res = f.run("field_raw", ["--config", f.cfg, "--output", tmp_path / "o.raw", *args])
    assert res.returncode != 0
    assert "Usage" in res.stderr, res.stderr[-2000:]


def test_field_dot_has_no_variable_option(layers, np_procs, tmp_path):
    f = layers(max(2, np_procs))
    vs = f.model / "vs.bp"
    res = f.run("field_dot", ["--config", f.cfg, "--a", vs, "--b", vs,
                              "--output", tmp_path / "dot.txt", "--variable", "data"])
    assert res.returncode != 0
    assert "unknown option '--variable'" in res.stderr


def test_export_refuses_a_mesh_built_for_another_run(executable, tmp_path):
    mesh = _row_mesh(tmp_path / "row.mesh")
    Path(f"{mesh}.plan").write_text("# semsws-GR mesh plan\n# how this mesh was built\n"
                                    f"built_crust1 {tmp_path / 'some_crust'}\n")
    cfg = _config(tmp_path / "run.yaml", mesh, 4, _layers(tmp_path))
    res = _run(1, tool_path(executable, "semsws_export_model"),
               ["--config", cfg, "--output-dir", tmp_path / "model"])
    assert res.returncode != 0, res.stdout[-2000:]
    assert "was not built for this run" in res.stdout + res.stderr
