# SPDX-License-Identifier: GPL-3.0-or-later
"""Observed data in up/north/east gives the gradient that x/y/z data gives.

The misfit and the adjoint sources live in the solver's Cartesian frame, and a
seismogram on a globe is naturally Z/N/E. `@frame = "zne"` on a vector channel
says which, and the observed-data reader turns such a trace back to x/y/z with
the station's own frame before anything uses it.

So the same observed data, once as the solver writes it with
`receivers.output.frame: cartesian` and once with `frame: zne`, has to give the
same misfit and the same kernel. Both bundles come from forward runs, so the
writer's rotation and the reader's inverse are checked together, and both are
then distorted the same way -- scaled and delayed, which commutes with any
rotation -- so that the misfit is not zero.

A weight that differs between Z, N and E (the vertical alone, say) is not a
per-component weight in x/y/z. The misfit then rotates the residual into the
station's Z/N/E, weights it there and rotates back: J = 1/2 sum r^T W r dt with
W = R^T diag(w) R, and the adjoint source W r. Two checks pin that down without
a reference solver:

  l2_waveform  with a Z-only weight of exactly 1, W is the projector onto up, so
               the same misfit and adjoint source come from a cartesian bundle
               whose data is syn + up up^T (obs - syn) and whose weight is 1:
               the misfit and every kernel must agree;
  normalized_correlation  with the same Z-only weight, J is a sum over stations
               of 1 - <s_Z, d_Z> / (|s_Z| |d_Z|), computed here from the traces.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import binary_in, solver_argv, sim_timeout  # noqa: E402

MESH = {
    "name": "a chunk for zne observed data",
    "simulation": {"order": 4},
    "mesh": {
        "type": "cubed_sphere",
        "model": "prem",
        "ellipticity": False,
        "file": "chunk.mesh",
        "max_freq": 0.05,
        "ppw": 5.0,
        "cubed_sphere": {
            "domain": "chunk",
            "latitude": 38.0,
            "longitude": 141.0,
            "azimuth": 0.0,
            "width_along": 20.0,
            "width_across": 20.0,
            "depth": 400000.0,
            "n_along": 8,
            "geometry_order": 2,
        },
    },
}

#: Spread in azimuth so that north and east differ from x/y/z differently at
#: each station.
STATIONS = [
    ("A00", 34.0, 138.0),
    ("A01", 41.0, 141.5),
    ("A02", 42.0, 144.0),
    ("A03", 36.0, 144.0),
    ("A04", 38.0, 137.0),
]

STEPS = 1200
SHIFT = 7          # samples the observed traces are delayed by
SCALE = 0.7        # and scaled by


def _mesh(build_dir: Path, work: Path) -> Path:
    spec = work / "chunk.mesh.yaml"
    block = dict(MESH)
    block["mesh"] = dict(MESH["mesh"], file=str(work / "chunk.mesh"))
    spec.write_text(yaml.safe_dump(block, sort_keys=False))
    res = subprocess.run(solver_argv(binary_in(build_dir, "sphere_mesh"),
                                     "--config", spec),
                         capture_output=True, text=True,
                         timeout=sim_timeout(900), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"sphere_mesh failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return work / "chunk.mesh"


def _config(mesh_file: Path, out_dir: Path) -> dict:
    return {
        "name": "zne observed data",
        "simulation": {"dimension": 3, "order": 4, "dt": 0.05, "steps": STEPS,
                       "cfl_factor": 0.3, "directory": str(out_dir),
                       "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh_file),
                 "model": "prem", "ellipticity": False,
                 "max_freq": 0.05, "ppw": 5.0},
        "material": {"type": "isotropic_elastic", "format": "radial_1d",
                     "model": "prem", "ellipticity": False},
        "boundary": {},
        "device": {"type": "cpu"},
        # Off the chunk centre: with n_along even the centre is an element
        # corner, and on a mesh this coarse a source there radiates a
        # different wavefield from each side of the corner, so which element
        # the point finder lands in -- a rounding decision -- moves every
        # trace by its own size.
        "sources": {"list": [{
            "type": "moment_tensor",
            "latitude": 38.3, "longitude": 141.3, "depth": 30000.0,
            "moment_tensor": {"Mrr": 0.3e18, "Mtt": -0.5e18, "Mpp": 0.2e18,
                              "Mrt": 0.4e18, "Mrp": -0.6e18, "Mtp": 0.7e18},
            "wavelet": {"type": "ricker", "frequency": 0.03, "delay": 35.0,
                        "amplitude": 1.0}}]},
    }


def _run(exe: Path, cfg: dict, work: Path, tag: str) -> subprocess.CompletedProcess:
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return subprocess.run(solver_argv(exe, "--config", path),
                          capture_output=True, text=True,
                          timeout=sim_timeout(1800), cwd=work)


def _forward(exe: Path, mesh_file: Path, work: Path, frame: str) -> Path:
    out_dir = work / f"fwd_{frame}"
    out_dir.mkdir()
    cfg = _config(mesh_file, out_dir)
    cfg["receivers"] = {
        "output": {"formats": ["hdf5"], "filename": "seis", "frame": frame},
        "type": ["VEL"],
        "list": [{"name": n, "latitude": la, "longitude": lo, "depth": 0.0,
                  "geocentric_latitude": True} for n, la, lo in STATIONS],
    }
    res = _run(exe, cfg, work, f"fwd_{frame}")
    if res.returncode != 0:
        pytest.fail(f"forward ({frame}) failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    return hits[-1]


def _copy(src: Path, dst: Path) -> Path:
    dst.write_bytes(src.read_bytes())
    return dst


def _traces(bundle: Path) -> dict:
    """name -> (VEL rows as written, placed position)."""
    with h5py.File(bundle, "r") as f:
        pos = f["receivers/position"][...]
        g = f["shots/0/data/VEL"]
        names = [n.decode() for n in g["name"][...]]
        return {n: (np.asarray(g["data"][i], dtype=np.float64), pos[g["row"][i]])
                for i, n in enumerate(names)}


def _set_weights(bundle: Path, rows, taper: bool) -> None:
    with h5py.File(bundle, "r+") as f:
        w = f["shots/0/data/VEL/weight"]
        nt = w.shape[2]
        t = (np.sin(np.linspace(0, np.pi, nt)) ** 2 if taper else np.ones(nt)).astype(np.float32)
        w[...] = np.broadcast_to(np.stack([r * t for r in rows]), w.shape)


def _distort(bundle: Path, weight_rows=None) -> None:
    """Scale and delay every trace, and give it a weight.

    Both commute with a rotation, so the x/y/z and z/n/e files stay the same
    data. `weight_rows` sets the three rows' weights; by default they share a
    taper, which survives the rotation.
    """
    with h5py.File(bundle, "r+") as f:
        g = f["shots/0/data/VEL"]
        v = np.asarray(g["data"], dtype=np.float32)
        g["data"][...] = SCALE * np.roll(v, SHIFT, axis=2)
        nt = v.shape[2]
        taper = np.sin(np.linspace(0, np.pi, nt)).astype(np.float32) ** 2
        rows = weight_rows if weight_rows is not None else (1.0, 1.0, 1.0)
        g["weight"][...] = np.broadcast_to(np.stack([r * taper for r in rows]), v.shape)


def _inversion(exe: Path, mesh_file: Path, bundle: Path, work: Path, tag: str,
               misfit: str = "l2_waveform"):
    out_dir = work / f"{tag}_out"
    out_dir.mkdir()
    kdir = work / f"{tag}_kernels"
    kdir.mkdir()
    cfg = _config(mesh_file, out_dir)
    cfg["simulation"]["mode"] = "inversion"
    cfg["simulation"].pop("steps")            # the observation file sets the window
    cfg["sources"] = {"file": str(bundle), "shot_id": 0}
    cfg["inversion"] = {"misfit_type": misfit, "kernel_directory": str(kdir),
                        "checkpoints": {"n_checkpoints": 4, "storage": "memory"}}
    cfg_path = work / f"{tag}.yaml"
    return _run(exe, cfg, work, tag), kdir, cfg_path


def _misfit(kdir: Path) -> float:
    return float((kdir / "misfit_shot0000.txt").read_text().strip())


def _dot(build_dir: Path, cfg: Path, a: Path, b: Path, work: Path) -> float:
    out = work / "dot.txt"
    res = subprocess.run(solver_argv(binary_in(build_dir, "field_dot"),
                                     "--config", cfg, "--a", a, "--b", b,
                                     "--output", out),
                         capture_output=True, text=True,
                         timeout=sim_timeout(600), cwd=work)
    if res.returncode != 0:
        pytest.fail(f"field_dot failed:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    vals = {k.strip(): float(v) for k, v in
            (l.split("=", 1) for l in out.read_text().splitlines() if "=" in l)}
    return vals["DOT"]


@pytest.fixture(scope="module")
def bundles(executable, build_dir, tmp_path_factory):
    work = tmp_path_factory.mktemp("zne_observed")
    mesh_file = _mesh(build_dir, work)
    xyz = _forward(executable, mesh_file, work, "cartesian")
    zne = _forward(executable, mesh_file, work, "zne")
    return work, mesh_file, xyz, zne


def test_the_writer_says_which_frame_it_wrote(bundles):
    _, _, xyz, zne = bundles
    for path, rotated in ((xyz, False), (zne, True)):
        with h5py.File(path, "r") as f:
            g = f["shots/0/data/VEL"]
            flags = g["zne"][...] if "zne" in g else np.zeros(len(g["name"]), np.int8)
            assert np.all(flags == int(rotated)), f"{path.name}: zne {flags}"


def _kernel_gap(build_dir, cfg, ka, kb, work):
    aa = _dot(build_dir, cfg, ka, ka, work)
    bb = _dot(build_dir, cfg, kb, kb, work)
    ab = _dot(build_dir, cfg, ka, kb, work)
    assert aa > 0.0
    return max(aa + bb - 2.0 * ab, 0.0) ** 0.5 / aa ** 0.5


def test_zne_observed_data_gives_the_cartesian_misfit_and_kernel(
        bundles, executable, build_dir):
    work, mesh_file, xyz0, zne0 = bundles
    xyz = _copy(xyz0, work / "eq_xyz.h5")
    zne = _copy(zne0, work / "eq_zne.h5")
    _distort(xyz)
    _distort(zne)

    runs = {}
    for tag, bundle in (("inv_xyz", xyz), ("inv_zne", zne)):
        res, kdir, cfg = _inversion(executable, mesh_file, bundle, work, tag)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        runs[tag] = (kdir, cfg)

    m_xyz = _misfit(runs["inv_xyz"][0])
    m_zne = _misfit(runs["inv_zne"][0])
    print(f"\nmisfit cartesian {m_xyz:.9e}  zne {m_zne:.9e}")
    assert m_xyz > 0.0, "the distortion left nothing to measure"
    # The observed traces are float32, rotated once on write and once on read.
    assert m_zne == pytest.approx(m_xyz, rel=1.0e-5)

    for param in ("vp", "vs", "rho"):
        ka = runs["inv_xyz"][0] / f"kernel_{param}_src000.bp"
        kb = runs["inv_zne"][0] / f"kernel_{param}_src000.bp"
        assert ka.exists() and kb.exists(), f"no {param} kernel"
        rel = _kernel_gap(build_dir, runs["inv_xyz"][1], ka, kb, work)
        print(f"kernel_{param}: |Ka - Kb| / |Ka| = {rel:.3e}")
        assert rel < 1.0e-4, f"kernel_{param} differs by {rel:.3e}"


def _axes(position) -> np.ndarray:
    """Rows up, north, east at a position: Geo::FrameAt."""
    p = np.asarray(position, dtype=np.float64)
    th = np.arccos(p[2] / np.linalg.norm(p))
    ph = np.arctan2(p[1], p[0])
    st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
    return np.array([[st * cp, st * sp, ct], [-ct * cp, -ct * sp, st], [-sp, cp, 0.0]])


@pytest.fixture(scope="module")
def z_only(bundles):
    """The distorted data twice: zne with a Z-only weight of 1, and the
    synthetics (the undistorted forward run) to build references from."""
    work, mesh_file, xyz0, zne0 = bundles
    zne = _copy(zne0, work / "zonly_zne.h5")
    _distort(zne)
    _set_weights(zne, (1.0, 0.0, 0.0), taper=False)
    obs_xyz = _copy(xyz0, work / "zonly_obs_xyz.h5")
    _distort(obs_xyz)
    return work, mesh_file, zne, _traces(xyz0), _traces(obs_xyz)


def test_a_z_only_weight_is_the_projection_onto_up(z_only, executable, build_dir):
    work, mesh_file, zne, syn, obs = z_only
    # cartesian bundle with data syn + up up^T (obs - syn) and weight 1
    proj = _copy(zne, work / "zonly_proj.h5")
    with h5py.File(proj, "r+") as f:
        g = f["shots/0/data/VEL"]
        for i, name in enumerate(n.decode() for n in g["name"][...]):
            s, pos = syn[name]
            d, _ = obs[name]
            up = _axes(pos)[0]
            g["data"][i] = (s + np.outer(up, up @ (d - s))).astype(np.float32)
        del g["zne"]                       # x/y/z rows now
    _set_weights(proj, (1.0, 1.0, 1.0), taper=False)

    runs = {}
    for tag, bundle in (("zonly_zne", zne), ("zonly_proj", proj)):
        res, kdir, cfg = _inversion(executable, mesh_file, bundle, work, tag)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        runs[tag] = (kdir, cfg)
    m_zne, m_proj = _misfit(runs["zonly_zne"][0]), _misfit(runs["zonly_proj"][0])
    print(f"\nZ-only misfit: zne {m_zne:.9e}  projected cartesian {m_proj:.9e}")
    assert m_proj > 0.0
    assert m_zne == pytest.approx(m_proj, rel=1.0e-5)
    for param in ("vp", "vs", "rho"):
        rel = _kernel_gap(build_dir, runs["zonly_proj"][1],
                          runs["zonly_proj"][0] / f"kernel_{param}_src000.bp",
                          runs["zonly_zne"][0] / f"kernel_{param}_src000.bp", work)
        print(f"kernel_{param}: |K_proj - K_zne| / |K_proj| = {rel:.3e}")
        assert rel < 1.0e-4, f"kernel_{param} differs by {rel:.3e}"


def test_normalized_correlation_with_a_z_only_weight(z_only, executable):
    work, mesh_file, zne, syn, obs = z_only
    res, kdir, _ = _inversion(executable, mesh_file, zne, work, "zonly_ncc",
                              misfit="normalized_correlation")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    # AdjointSource::TaperWindow: the default 5 % cosine taper at both ends is
    # part of the weight, so the reference has it too
    nt = next(iter(syn.values()))[0].shape[1]
    L = max(1, min(nt // 2, int(0.05 * nt)))
    w = np.ones(nt)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(L) / L))
    w[:L] *= ramp
    w[nt - 1 - np.arange(L)] *= ramp
    expected = 0.0
    for name, (s, pos) in syn.items():
        d, _ = obs[name]
        up = _axes(pos)[0]
        sz, dz = up @ s, up @ d
        expected += 1.0 - (sz * w @ dz) / np.sqrt((sz * w @ sz) * (dz * w @ dz))
    got = _misfit(kdir)
    print(f"\nZ-only NCC: solver {got:.9e}  reference {expected:.9e}")
    assert expected > 0.0
    assert got == pytest.approx(expected, rel=1.0e-4)


def _vanrossum(d: np.ndarray, s: np.ndarray, w: np.ndarray, dt: float, tau: float) -> float:
    """VanRossumMisfit, observed-normalised with the polarity split
    (srcrecv/VanRossumMisfit.hpp), one trace."""
    dd = float(np.sum(w * d * d) * dt)
    if not dd > 0.0:
        return 0.0
    a = np.exp(-dt / tau)
    sw, dw = np.sqrt(w) * s, np.sqrt(w) * d
    total = 0.0
    for sign in (1.0, -1.0):
        x = (np.maximum(sign * sw, 0.0) - np.maximum(sign * dw, 0.0)) / np.sqrt(dd)
        y, acc = np.empty_like(x), 0.0
        for n, v in enumerate(x):
            acc = (1.0 - a) * v + a * acc
            y[n] = acc
        total += 0.5 * float(np.sum(y * y) * dt)
    return total


def test_vanrossum_with_a_z_only_weight(z_only, executable):
    """vanrossum acts per component, in the frame the weights are written in:
    a Z-only weight is the van Rossum distance of the Z traces alone."""
    work, mesh_file, zne, syn, obs = z_only
    res, kdir, _ = _inversion(executable, mesh_file, zne, work, "zonly_vr",
                              misfit="vanrossum")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    nt = next(iter(syn.values()))[0].shape[1]
    L = max(1, min(nt // 2, int(0.05 * nt)))
    w = np.ones(nt)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(L) / L))
    w[:L] *= ramp
    w[nt - 1 - np.arange(L)] *= ramp
    dt = 0.05
    # inversion.energy_floor_rel defaults to 1e-4 for vanrossum: a Z trace
    # whose observed energy is below that fraction of the strongest is left
    # out of J (YamlConfig::GetEnergyFloorRel).
    z = {name: (_axes(pos)[0] @ obs[name][0], _axes(pos)[0] @ s)
         for name, (s, pos) in syn.items()}
    energy = {name: float(np.sum(w * dz * dz) * dt) for name, (dz, _) in z.items()}
    floor = 1.0e-4 * max(energy.values())
    expected = sum(_vanrossum(dz, sz, w, dt, tau=1.0)
                   for name, (dz, sz) in z.items() if energy[name] >= floor)
    got = _misfit(kdir)
    print(f"\nZ-only vanrossum: solver {got:.9e}  reference {expected:.9e}")
    assert expected > 0.0
    assert got == pytest.approx(expected, rel=1.0e-4)
