# SPDX-License-Identifier: GPL-3.0-or-later
"""The field and model I/O tools on a fluid-solid coupled run.

A coupled run splits its parent mesh into a fluid and a solid submesh, each
with its own material and its own `vis.material` output, and its model is
exported on the parent mesh. What the tools do there has to stay what the run
does:

1. `field_raw --coords / --measure` on the parent mesh are the GLL points and
   `w detJ` of the box, whatever the geometry order the mesh was written at;
2. `semsws_export_model` lays each side's constants on the parent mesh, vs
   zero in the water, and a run reading those files back on each side records
   exactly the traces the constant model records;
3. `vis.material` draws on each side only the side's own values, the same at
   any rank count.
"""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "consistency"))
from conftest import launcher_argv, sim_timeout  # noqa: E402
from mesher_probe import fluid_over_solid  # noqa: E402
from sem_tools import tool_path  # noqa: E402

LX, LZ, NX, NZ_HALF, ORDER = 1200.0, 800.0, 12, 4, 3
WATER = {"vp": 1500.0, "rho": 1000.0}
ROCK = {"vp": 3000.0, "vs": 1732.0, "rho": 2500.0}
GMT = [25, 16]   # no grid row on the seam at z = 400: 800 / 15 steps


def _constant_material() -> dict:
    return {"type": "coupled",
            "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
                      **WATER},
            "solid": {"attribute": 2, "type": "isotropic_elastic", "format": "constant",
                      **ROCK}}


def _config(path: Path, mesh: Path, material: dict, out: Path, vis: dict | None = None) -> Path:
    cfg = {
        "simulation": {"dimension": 2, "order": ORDER, "dt": 2.0e-4, "steps": 60,
                       "cfl_factor": 0.3, "directory": str(out), "log_interval": 10000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 20.0, "ppw": 5.0},
        "material": material,
        "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                     "dirichlet": ["outer"]},
        "sources": {"list": [{"type": "force", "location": [600.0, 700.0],
                              "direction": [0.0, -1.0],
                              "wavelet": {"type": "ricker", "frequency": 10.0,
                                          "delay": 0.1, "amplitude": 1.0e9}}]},
        "receivers": {"output": {"formats": ["ascii"], "filename": "rcv"},
                      "type": ["VEL", "PS"],
                      "list": [{"name": "W01", "location": [500.0, 200.0]},
                               {"name": "R01", "location": [700.0, 600.0]}]},
        "device": {"type": "cpu"},
    }
    if vis:
        cfg["vis"] = vis
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _run(nprocs: int, exe: Path, args, cwd: Path) -> None:
    res = subprocess.run(launcher_argv(nprocs) + [str(exe)] + [str(a) for a in args],
                         capture_output=True, text=True, cwd=cwd,
                         timeout=sim_timeout(600))
    assert res.returncode == 0, f"{exe.name}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}"


def _raw(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:8] == b"SEMRAW1\0"
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
    return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof).copy()


def _traces(out: Path) -> dict[str, np.ndarray]:
    found = {p.name: np.loadtxt(p) for p in sorted(out.iterdir())
             if p.is_file() and p.name.startswith(("W01", "R01"))}
    assert found, f"no traces under {out}"
    return found


@pytest.fixture(scope="module")
def box(tmp_path_factory, build_dir):
    def make(geometry_order: int) -> Path:
        work = tmp_path_factory.mktemp(f"coupled_box_g{geometry_order}")
        return fluid_over_solid(build_dir, work, "box", lx=LX, ly=None, lz=LZ, nx=NX,
                                ny=None, nz_half=NZ_HALF, geometry_order=geometry_order)
    return make


def _gll(order: int) -> tuple[np.ndarray, np.ndarray]:
    p = np.polynomial.legendre.Legendre.basis(order)
    x = np.concatenate([[-1.0], np.sort(p.deriv().roots().real), [1.0]])
    w = 2.0 / (order * (order + 1) * p(x) ** 2)
    return (x + 1.0) / 2.0, w / 2.0


@pytest.mark.parametrize("geometry_order", [1, 2])
def test_field_raw_measures_the_parent_mesh_as_the_box_it_is(box, executable, tmp_path,
                                                            np_procs, geometry_order,
                                                            solver_precision):
    mesh = box(geometry_order)
    cfg = _config(tmp_path / "run.yaml", mesh, _constant_material(), tmp_path / "out")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(f"coords {tmp_path / 'x.raw'}\nmeasure {tmp_path / 'w.raw'}\n")
    _run(max(2, np_procs), tool_path(executable, "field_raw"),
         ["--config", cfg, "--batch", jobs], tmp_path)

    t, w = _gll(ORDER)
    hx, hz = LX / NX, LZ / (2 * NZ_HALF)
    nq = (ORDER + 1) ** 2
    xz = _raw(tmp_path / "x.raw").reshape(2, -1, nq)
    measure = _raw(tmp_path / "w.raw")[0].reshape(-1, nq)
    assert measure.shape[0] == NX * 2 * NZ_HALF
    want_w = np.outer(w, w).ravel() * hx * hz
    single = solver_precision == "single"
    assert np.allclose(measure, want_w, rtol=1e-5 if single else 1e-10), \
        np.abs(measure / want_w - 1).max()
    # every element's points: its corner plus the GLL offsets, x fastest
    x0 = xz[0].min(axis=1, keepdims=True)
    z0 = xz[1].min(axis=1, keepdims=True)
    rel = 1e-6 if single else 1e-8
    assert np.allclose(xz[0] - x0, np.tile(t * hx, ORDER + 1), atol=rel * LX)
    assert np.allclose(xz[1] - z0, np.repeat(t * hz, ORDER + 1), atol=rel * LZ)


def _export(executable, nprocs: int, mesh: Path, work: Path) -> Path:
    cfg = _config(work / "export.yaml", mesh, _constant_material(), work / "out_export")
    _run(nprocs, tool_path(executable, "semsws_export_model"),
         ["--config", cfg, "--output-dir", work / "model"], work)
    return work / "model"


@pytest.mark.parametrize("ranks", ["one", "np"])
def test_export_lays_each_side_on_the_parent_mesh(box, executable, tmp_path, np_procs, ranks,
                                                  solver_precision):
    nprocs = 1 if ranks == "one" else max(2, np_procs)
    mesh = box(1)
    model = _export(executable, nprocs, mesh, tmp_path)
    cfg = _config(tmp_path / "run.yaml", mesh, _constant_material(), tmp_path / "out")
    jobs = tmp_path / "jobs.txt"
    jobs.write_text(f"nodes {tmp_path / 'nodes.raw'}\n" + "".join(
        f"dump {tmp_path / name}.raw {model / name}.bp\n" for name in ("vp", "vs", "rho")))
    _run(nprocs, tool_path(executable, "field_raw"), ["--config", cfg, "--batch", jobs],
         tmp_path)
    attribute = _raw(tmp_path / "nodes.raw")[1]
    water, rock = attribute == 1, attribute == 2
    assert water.any() and rock.any() and (water | rock).all()
    for name in ("vp", "vs", "rho"):
        values = _raw(tmp_path / f"{name}.raw")[0]
        # Exact in double; in single the export's unit round trip leaves the
        # last place.
        rtol = 1e-6 if solver_precision == "single" else 0.0
        np.testing.assert_allclose(values[water], WATER.get(name, 0.0), rtol=rtol, atol=0,
                                   err_msg=name)
        np.testing.assert_allclose(values[rock], ROCK[name], rtol=rtol, atol=0, err_msg=name)


def test_a_run_on_the_exported_model_records_what_the_constant_one_does(
        box, executable, tmp_path, np_procs):
    nprocs = max(2, np_procs)
    mesh = box(1)
    model = _export(executable, nprocs, mesh, tmp_path)
    _run(nprocs, executable, ["--config", _config(
        tmp_path / "constant.yaml", mesh, _constant_material(), tmp_path / "out_constant")],
        tmp_path)
    from_files = {
        "type": "coupled",
        "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "adios2",
                  "vp_file": str(model / "vp.bp"), "rho_file": str(model / "rho.bp")},
        "solid": {"attribute": 2, "type": "isotropic_elastic", "format": "adios2",
                  "vp_file": str(model / "vp.bp"), "vs_file": str(model / "vs.bp"),
                  "rho_file": str(model / "rho.bp")}}
    _run(nprocs, executable, ["--config", _config(
        tmp_path / "files.yaml", mesh, from_files, tmp_path / "out_files")], tmp_path)
    constant, files = _traces(tmp_path / "out_constant"), _traces(tmp_path / "out_files")
    assert constant.keys() == files.keys()
    for name in constant:
        assert np.abs(constant[name][:, 1:]).max() > 0.0, name
        assert np.array_equal(constant[name], files[name]), name


def _side_values(out: Path, side: str, field: str) -> np.ndarray:
    found = list((out / "vis" / side).rglob(f"gmt/{field}.xyz"))
    assert found, f"no {side} {field} under {out / 'vis' / side}"
    return np.loadtxt(found[0])


@pytest.mark.parametrize("geometry_order", [1, 2])
def test_vis_material_draws_each_side_alone_at_any_rank_count(box, executable, tmp_path,
                                                              np_procs, geometry_order):
    mesh = box(geometry_order)
    vis = {"material": {"enabled": True, "fields": ["vp", "vs", "rho"],
                        "formats": [{"type": "gmt", "resolution": GMT}, {"type": "glvis"},
                                    {"type": "paraview"}]}}
    drawn = {}
    for nprocs in sorted({1, max(2, np_procs)}):
        out = tmp_path / f"out_np{nprocs}"
        _run(nprocs, executable, ["--config", _config(
            tmp_path / f"np{nprocs}.yaml", mesh, _constant_material(), out, vis)], tmp_path)
        for side, model in (("fluid", WATER), ("solid", ROCK)):
            assert list((out / "vis" / side).rglob("*.vtu")), side
            for field in model:
                grid = _side_values(out, side, field)
                values = grid[np.isfinite(grid[:, 2]), 2]
                assert values.size > 0, (side, field)
                assert np.allclose(values, model[field], rtol=1e-6), (
                    f"{side} {field}: {values.min()} .. {values.max()}, "
                    f"the model holds {model[field]}")
                drawn[(nprocs, side, field)] = grid
    for (nprocs, side, field), grid in drawn.items():
        one = drawn[(1, side, field)]
        assert np.array_equal(np.isfinite(grid[:, 2]), np.isfinite(one[:, 2])), (side, field)
        assert np.allclose(grid, one, rtol=1e-6, equal_nan=True), (nprocs, side, field)
