# SPDX-License-Identifier: GPL-3.0-or-later
"""A DAS fibre laid on a surface with relief follows it.

The fibre is given as a path of horizontal positions, `relative_to: surface`
at offset 0, and the run places it: drawn with chords no further from the
surface than a hundredth of the gauge, every point dropped onto the surface,
and the gauge's points between them moved onto it across the fibre. What it reports is read back
from its own HDF5 output (`@position`, `@direction`, `@arc_length`, the gauge's
points), and held against the surface as the same run places stations on it --
a row of stations every 10 m, which is the surface as the run sees it. (The
mesh's surface is the asked-for ridge low-passed to its geometry order, so the
ridge's formula is not the reference; see test_relative_to_acquisition.py.)

    on the surface    every gauge point and channel is on it
    short gauges      the chords are refined until a 2 m gauge points along
                      the ground as well as a long one does
    not in the air    a fibre written above the surface, or one whose gauge
                      leaves the mesh, stops the run with where
    the slope         each channel's direction is the surface's tangent there
    arc length        channels are channel_spacing apart *along the ground*,
                      and the fibre's length is the surface's arc length,
                      longer than its horizontal extent by the relief
    form 2 = form 1   the channels read back from the file (receivers.das[].
                      file) record the same traces, and a fibre given by its
                      channels' positions puts each where the path's is, on
                      the slope
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from sem_tools import tool_path as _tool  # noqa: E402
from conftest import box_run, sim_timeout, solver_argv  # noqa: E402

SX, SZ = 6000.0, 3000.0
VP, VS, RHO = 3000.0, 1732.0, 2500.0
F0 = 6.0
NX, ORDER = 48, 3
NT, DT = 300, 4.0e-4
RELIEF = 300.0
SRC = (3000.0, -900.0)

FIBRE_X = (900.0, 5100.0)
SPACING, GAUGE = 150.0, 60.0
SURFACE_X = np.arange(800.0, 5200.0 + 1.0, 10.0)


def _grid(path: Path) -> None:
    n, dx = 241, SX / 240
    rows = [RELIEF * math.sin(2.0 * math.pi * (i * dx) / SX) for i in range(n)]
    path.write_text(f"{n}\n{dx}\n0.0\n" + "\n".join(f"{v:.9g}" for v in rows) + "\n")


def _box(grid: Path) -> dict:
    return {"box": {
        "dimension": 2, "origin": [0.0, -SZ], "size": [SX], "elements": [NX],
        "geometry_order": 2, "topography_nodes": 5.0,
        "bands": [{"name": "crust", "thickness": SZ, "elements": 24, "attribute": 1}],
        "surfaces": [{"name": "surface", "at": "top", "file": str(grid),
                      "taper_depth": 1200.0}],
    }}


def _config(mesh_file: Path, out_dir: Path, das: list[dict]) -> dict:
    return {
        "name": "das topography",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": VP, "vs": VS, "rho": RHO},
        "boundary": {},
        "device": {"type": "cpu"},
        "sources": {"list": [{
            "type": "moment_tensor", "location": list(SRC),
            "moment_tensor": {"Mxx": 1.0e12, "Myy": 1.0e12, "Mxy": 0.0},
            "wavelet": {"type": "ricker", "frequency": F0, "delay": 0.2,
                        "amplitude": 1.0}}]},
        "receivers": {
            "relative_to": "surface",
            "output": {"formats": ["hdf5"], "filename": "seis"},
            "type": ["DISP"],
            "list": [{"name": f"S{i:04d}", "location": [float(x), 0.0]}
                     for i, x in enumerate(SURFACE_X)],
            "das": das,
        },
    }


def _run(exe: Path, mesh_file: Path, work: Path, tag: str, das: list[dict]) -> dict:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = work / f"{tag}.yaml"
    cfg.write_text(yaml.safe_dump(_config(mesh_file, out_dir, das), sort_keys=False))
    res = subprocess.run(solver_argv(exe, "--config", cfg), capture_output=True,
                         text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"semsws failed for {tag}:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    (h5,) = sorted(out_dir.rglob("seis*.h5"))
    from semsws_driver.io.observation import read_records
    rec = read_records(h5)
    out = {"file": h5, "stations": {}, "channels": {}}
    for i, (name, c) in enumerate(zip(rec.names, rec.channels)):
        if not c:
            out["stations"][name] = rec.positions[i]
            continue
        (trace,) = [v for (n, k, _), v in rec.data.items() if n == name and k == c]
        g = rec.gauges[i]
        out["channels"][f"{name}_{int(c):04d}"] = {
            "position": rec.positions[i], "trace": np.asarray(trace, dtype=float),
            **{k: np.asarray(g[k]).ravel() if k.startswith("gauge_p") or k.startswith("gauge_w")
               else np.asarray(g[k]) for k in
               ("direction", "arc_length", "gauge_length", "gauge_length_nominal",
                "gauge_points", "gauge_weights")}}
    return out


@pytest.fixture(scope="module")
def ridge(executable, tmp_path_factory):
    work = tmp_path_factory.mktemp("das_topography")
    grid = work / "ridge.grid"
    _grid(grid)
    box_yaml = work / "box.yaml"
    mesh_file = work / "ridge.mesh"
    box_yaml.write_text(yaml.safe_dump(box_run(_box(grid), mesh_file), sort_keys=False))
    res = subprocess.run([str(_tool(executable, "box_mesh")), "--config", str(box_yaml)],
                         capture_output=True, text=True, timeout=sim_timeout(600))
    if res.returncode != 0:
        pytest.fail(f"box_mesh failed:\n{res.stdout}\n{res.stderr}")
    return mesh_file, work


@pytest.fixture(scope="module")
def laid(executable, ridge):
    mesh_file, work = ridge
    das = [{"name": "F", "path": [[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]],
            "channel_spacing": SPACING, "gauge_length": GAUGE}]
    return _run(executable, mesh_file, work, "path", das)


def _surface(run: dict):
    xz = np.array([run["stations"][k] for k in sorted(run["stations"])])
    order = np.argsort(xz[:, 0])
    return xz[order, 0], xz[order, 1]


def test_the_ground_has_relief(laid):
    x, z = _surface(laid)
    assert len(x) == len(SURFACE_X)
    assert z.max() - z.min() > RELIEF, "the mesh's surface is flat; nothing is tested"


def test_gauge_points_lie_on_the_ground(laid, solver_precision):
    x, z = _surface(laid)
    worst = 0.0
    for ch in laid["channels"].values():
        p = np.vstack([ch["gauge_points"].reshape(-1, 2), ch["position"][None, :2]])
        worst = max(worst, np.abs(p[:, 1] - np.interp(p[:, 0], x, z)).max())
    # Every gauge point and the channel itself is moved onto the ground, a
    # chord's end by its placement and a point between two across the fibre.
    # What is left is the reference: the stations are 10 m apart, and the
    # ridge sags between them by 10^2 * curvature / 8 = 4 mm. Precision: in
    # single the placement stops at a step of SX * eps (the projector works in
    # reference coordinates; see surface_projector_test), for the fibre's
    # points and the stations' alike, and each coordinate is stored to
    # |x| * eps: four times SX * eps between the two, 3 mm, where double's is
    # 3e-12 m. Before the gauge points were moved, a chord's sagitta left
    # them 4.9 cm off.
    eps = np.finfo(np.float32 if solver_precision == "single" else np.float64).eps
    limit = 0.01 + 4.0 * SX * eps
    assert worst < limit, f"a gauge point is {worst:.4f} m off the ground (limit {limit:.4f})"


def _gauge_direction(ch, x, z):
    """The ground's direction over a channel's gauge: the unit chord from the
    gauge's first point to its last, which is the length-weighted mean of the
    tangents along it -- what the channel averages its strain along."""
    p = ch["gauge_points"].reshape(-1, 2)
    x0, x1 = p[:, 0].min(), p[:, 0].max()
    v = np.array([x1 - x0, np.interp(x1, x, z) - np.interp(x0, x, z)])
    return v / np.linalg.norm(v)


def test_directions_are_the_slope(laid):
    x, z = _surface(laid)
    for name, ch in laid["channels"].items():
        px = ch["position"][0]
        want = _gauge_direction(ch, x, z)
        assert np.allclose(ch["direction"], want, atol=5e-3), (
            f"{name} at x = {px:.0f}: direction {ch['direction']}, the ground's "
            f"over the gauge {want}")
    assert max(abs(ch["direction"][1]) for ch in laid["channels"].values()) > 0.1, (
        "no channel is on a slope; the directions were not tested")


def test_spacing_and_length_are_along_the_ground(laid):
    x, z = _surface(laid)
    chans = [laid["channels"][k] for k in sorted(laid["channels"])]
    s = np.array([float(c["arc_length"]) for c in chans])
    assert np.allclose(np.diff(s), SPACING, rtol=0, atol=1e-6)
    # The surface's arc length from the fibre's start to its last channel.
    keep = (x >= FIBRE_X[0]) & (x <= FIBRE_X[1])
    seg = np.hypot(np.diff(x[keep]), np.diff(z[keep]))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    for c, sc in zip(chans, s):
        want = np.interp(c["position"][0], x[keep], arc)
        assert abs(want - sc) < 1e-3 * SPACING + 0.05, (
            f"channel at x = {c['position'][0]:.1f}: arc length {sc:.3f}, "
            f"the ground's {want:.3f}")
    horizontal = chans[-1]["position"][0] - chans[0]["position"][0]
    assert s[-1] - s[0] > horizontal + 1.0, "the arc length leaves out the slope"
    # The full gauges are as long as asked; the end ones say they are shorter.
    lengths = np.array([float(c["gauge_length"]) for c in chans])
    assert np.allclose(lengths[1:-1], GAUGE)
    assert lengths[0] < GAUGE and lengths[-1] <= GAUGE * (1 + 1e-12)


def test_the_file_records_the_same_channels(executable, ridge, laid):
    """Form 2 is what form 1 writes: read back, the channels record the same."""
    mesh_file, work = ridge
    again = _run(executable, mesh_file, work, "file",
                 [{"name": "F", "file": str(laid["file"])}])
    assert sorted(again["channels"]) == sorted(laid["channels"])
    peak = max(np.abs(c["trace"]).max() for c in laid["channels"].values())
    assert peak > 0.0
    for name, ch in laid["channels"].items():
        assert np.array_equal(again["channels"][name]["gauge_points"], ch["gauge_points"])
        assert np.array_equal(again["channels"][name]["trace"], ch["trace"]), name


def test_channels_given_by_position_lie_along_the_ground(executable, ridge, laid):
    """A fibre given by its channels' horizontal positions runs through them
    on the ground: each channel is where the path's is, with its direction
    and arc length, slope included -- with every other channel left out, so
    the positions are not the path's own spacing."""
    mesh_file, work = ridge
    picked = [laid["channels"][k] for k in sorted(laid["channels"])][::2]
    das = [{"name": "E", "gauge_length": GAUGE,
            "channels": [[float(c["position"][0]), 0.0] for c in picked]}]
    run = _run(executable, mesh_file, work, "explicit", das)
    got = [run["channels"][k] for k in sorted(run["channels"])]
    assert len(got) == len(picked)
    assert max(abs(c["direction"][1]) for c in picked) > 0.1, "no channel on a slope"
    x, z = _surface(laid)
    for i, (g, c) in enumerate(zip(got, picked)):
        # The direction is the ground's over the gauge, as the path's
        # channels' are (test_directions_are_the_slope); each from its own
        # chords.
        want = _gauge_direction(g, x, z)
        assert np.allclose(g["direction"], want, atol=5e-3), (
            f"channel {i}: {g['direction']}, the ground's over the gauge {want}")
        # The same x; in z each sits on its own chords, and a chord sags up
        # to 5 cm below the ground (test_gauge_points_lie_on_the_ground).
        assert g["position"][0] == pytest.approx(float(c["position"][0]), abs=1e-6), i
        assert g["position"][1] == pytest.approx(float(c["position"][1]), abs=0.1), i
        assert g["arc_length"] == pytest.approx(float(c["arc_length"]), abs=0.05), i

def test_a_short_gauge_points_along_the_ground(executable, ridge):
    """The chords are refined until none is further from the ground than a
    hundredth of the gauge, so a 2 m gauge -- inside one chord -- points
    along the ground there. Drawn at the mesh's own spacing the chord is
    tens of metres long, and its direction is off the ground's by half its
    turn, up to 7e-3 on this ridge."""
    mesh_file, work = ridge
    das = [{"name": "G", "path": [[FIBRE_X[0], 0.0], [FIBRE_X[1], 0.0]],
            "channel_spacing": 50.0, "gauge_length": 2.0}]
    run = _run(executable, mesh_file, work, "short", das)
    x, z = _surface(run)
    worst = 0.0
    for name, ch in run["channels"].items():
        want = _gauge_direction(ch, x, z)
        worst = max(worst, float(np.abs(ch["direction"] - want).max()))
    assert worst < 5e-3, f"a 2 m gauge points {worst:.2e} off the ground"


def _refused(executable, mesh_file: Path, work: Path, tag: str, das: list[dict],
             absolute: bool = False) -> str:
    out_dir = work / f"{tag}_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config(mesh_file, out_dir, das)
    if absolute:
        del cfg["receivers"]["relative_to"]
        del cfg["receivers"]["list"]
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(executable, "--config", path), capture_output=True,
                         text=True, timeout=sim_timeout(1800))
    text = res.stdout + res.stderr
    assert res.returncode != 0, f"{tag}: the run went ahead\n{text[-2000:]}"
    return text


def test_a_fibre_above_the_ground_is_refused(executable, ridge):
    """A height above the surface is in the air, where there is no strain to
    record: refused when the fibre is placed, before any channel is made."""
    mesh_file, work = ridge
    das = [{"name": "A", "path": [[FIBRE_X[0], 5.0], [FIBRE_X[1], 5.0]],
            "channel_spacing": SPACING, "gauge_length": GAUGE}]
    text = _refused(executable, mesh_file, work, "above", das)
    assert "fibre 'A'" in text and "above" in text, text[-2000:]


def test_a_gauge_out_of_the_mesh_stops_the_run(executable, ridge):
    """A fibre given in absolute coordinates that climbs out of the ground:
    the run stops, naming the channel and the point."""
    mesh_file, work = ridge
    das = [{"name": "B", "path": [[900.0, -200.0], [2000.0, 600.0]],
            "channel_spacing": SPACING, "gauge_length": GAUGE}]
    text = _refused(executable, mesh_file, work, "air", das, absolute=True)
    assert "B_" in text and "outside the mesh" in text, text[-2000:]
