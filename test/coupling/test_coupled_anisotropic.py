# SPDX-License-Identifier: GPL-3.0-or-later
"""A coupled run with an anisotropic solid: water over a tilted VTI rock.

The rock is given in Thomsen's parameters as a grid, the water as before.
The checks:

1. Without anisotropy (eps = delta = 0) the anisotropic rock reproduces the
   isotropic one's coupled run, pressure in the water and motion in the rock.
2. The coupled kernels are the derivatives of the misfit: a bump on one
   parameter on its own side -- the rock's epsilon, tilt, vs0 and rho, the
   water's vp -- against the kernel contracted with the same bump, the
   harness of test_coupled_kernel_fd (the coupled export read back, the bump
   kept 100 m off the interface, the source and the stations).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from conftest import write_observation, binary_in, box_run, sim_timeout  # noqa: E402

#: The device the generated configs run on (--device), set once per module.
DEVICE = "cpu"


@pytest.fixture(scope="module", autouse=True)
def _device(device_type):
    global DEVICE
    DEVICE = device_type


NT, DT = 6000, 5.0e-5
LX, LZ, NX, NZ_HALF = 2000.0, 2000.0, 32, 16
GRID_N, GRID_D = 81, 25.0
SRC = (700.0, 900.0)                       # in the water (the layout of test_coupled_kernel_fd)
PS_STATIONS = {"P1": (900.0, 900.0), "P2": (1300.0, 900.0)}
MOTION_STATIONS = {"U1": (900.0, 1100.0), "U2": (1300.0, 1100.0)}
BUMP_CENTRE = {"solid": (1100.0, 1250.0), "fluid": (1100.0, 750.0)}
BUMP_SIGMA = 150.0
BUMP_REL = 1e-3   # the bump's peak, relative to the value, times a scale below
# The bump scales the difference is taken at. One in double. In single the
# difference sits near the traces' rounding, so four steps, 400x down to 100x,
# and g from D(h) = (J+ - J-)/2 = g h + c h^3 by least squares, which averages
# the rounding over the steps and still removes the truncation.
BUMP_SCALES = {"double": (1.0,), "single": (400.0, 300.0, 200.0, 100.0)}
WATER = dict(vp=1500.0, rho=1000.0)
ROCK = dict(vp0=3000.0, vs0=1700.0, epsilon=0.15, delta=0.05, tilt=30.0, rho=2500.0)
OBSERVED_ROCK = dict(vp0=3050.0, vs0=1680.0, epsilon=0.10, delta=0.03, tilt=20.0,
                     rho=2450.0)
RTOL = 1e-2



def _tool(executable: Path, name: str) -> Path:
    """A companion tool of the solver: the build (or install) tree is the
    one the solver sits in, `src/` or `bin/` below it."""
    return binary_in(Path(executable).parent.parent, name)

def _run(exe, args, mpi_cmd, np_):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    r = subprocess.run([mpi_cmd, "-np", str(np_), str(exe), *map(str, args)],
                       capture_output=True, text=True, timeout=sim_timeout(900))
    if r.returncode != 0:
        pytest.fail(f"{Path(exe).name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def _ricker(f0=20.0, t0=0.06):
    t = np.arange(NT) * DT - t0
    a = (np.pi * f0 * t) ** 2
    return (1.0 - 2.0 * a) * np.exp(-a)


def _mesh(exe, work: Path) -> Path:
    spec = {"box": {
        "dimension": 2, "origin": [0.0, 0.0], "size": [LX], "elements": [NX],
        "geometry_order": 1,
        "bands": [
            {"name": "solid", "thickness": LZ / 2, "elements": NZ_HALF, "attribute": 2},
            {"name": "fluid", "thickness": LZ / 2, "elements": NZ_HALF, "attribute": 1,
             "fluid": True},
        ]}}
    (work / "box.yaml").write_text(
        yaml.safe_dump(box_run(spec, work / "box.mesh"), sort_keys=False))
    r = subprocess.run([str(_tool(exe, "box_mesh")), "--config", str(work / "box.yaml")],
                       capture_output=True, text=True, timeout=sim_timeout(300))
    assert r.returncode == 0, r.stderr
    return work / "box.mesh"


def _bundle(path: Path, channels, observed: dict | None = None) -> None:
    wave = np.sin(np.arange(NT) * DT * 2.0 * np.pi * 15.0)
    amp = {"PS": 1e3, "DISP": 1e-6}
    stations, data = {}, {}
    for ch in channels:
        for name, pos in (PS_STATIONS if ch == "PS" else MOTION_STATIONS).items():
            trace = amp[ch] * wave
            stations[f"{name}{ch}"] = pos
            data[f"{name}{ch}"] = {ch: (trace if ch == "PS" else np.tile(trace, (2, 1)))
                                   if observed is None else observed[f"{name}{ch}"]}
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "pressure", "position": SRC, "stf": 1e9 * _ricker()}],
                      stations=stations, data=data)


def _coords():
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    return gx.reshape(-1), gy.reshape(-1)


def _smoothstep(r, r0, w):
    t = np.clip((r - r0) / w, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _shape(side):
    gx, gy = _coords()
    cx, cy = BUMP_CENTRE[side]
    d = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2.0 * BUMP_SIGMA ** 2))
    d *= _smoothstep(np.abs(gy - LZ / 2), 100.0, 100.0)
    for px, py in [SRC, *PS_STATIONS.values(), *MOTION_STATIONS.values()]:
        d *= _smoothstep(np.hypot(gx - px, gy - py), 100.0, 100.0)
    return d


def _write(path, cols, arrays):
    gx, gy = _coords()
    rows = ["columns x y " + " ".join(cols)]
    rows += [" ".join([f"{gx[i]:.12g}", f"{gy[i]:.12g}",
                       *(f"{a[i]:.12g}" for a in arrays)]) for i in range(gx.size)]
    path.write_text("\n".join(rows) + "\n")


def _models(work: Path, tag: str, param: str | None, sign: float, scale: float, rock=ROCK):
    gx, _ = _coords()
    n = gx.size
    f = {k: np.full(n, v) for k, v in WATER.items()}
    s = {k: np.full(n, v) for k, v in rock.items()}
    if param and sign:
        side, key = ("fluid", param[1:]) if param.startswith("f") else ("solid", param)
        target = f if side == "fluid" else s
        target[key] = target[key] * (1.0 + sign * scale * BUMP_REL * _shape(side))
    fw, sw = (work / f"{p}_{tag}.txt" for p in ("water", "rock"))
    _write(fw, ["vp", "rho"], [f["vp"], f["rho"]])
    _write(sw, list(rock), [s[k] for k in rock])
    return fw, sw


def _config(work, tag, mesh, bundle, mode, water, rock, kdir, solid=None, device=None):
    solid = solid or {"attribute": 2, "type": "anisotropic_elastic",
                      "parameterization": "thomsen", "format": "grid", "file": str(rock)}
    cfg = {
        "name": "coupled anisotropic",
        "simulation": {"dimension": 2, "order": 3, "dt": DT, "mode": mode,
                       "directory": str(work / f"out_{tag}"), "log_interval": 100000},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                               "format": "grid", "file": str(water)},
                     "solid": solid},
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": device or DEVICE},
        "sources": {"file": str(bundle), "shot_id": 0},
    }
    if mode == "forward":
        cfg["receivers"] = {"type": ["PS", "DISP"],
                            "output": {"formats": ["hdf5"], "filename": "seis"}}
        # The adjoint modes phi-integrate the water's pressure source, so the
        # observed run must too: against records of the plain source the
        # residual is the source's difference, not the model's.
        cfg["sources"] = {"file": str(bundle), "shot_id": 0, "phi_integrate": True}
    else:
        cfg["inversion"] = {"misfit_type": "l2_waveform", "kernel_directory": str(kdir),
                            "data_weighting": "observed_energy",
                            "checkpoints": {"n_checkpoints": 8, "storage": "memory"}}
    path = work / f"coupled_{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _observed(work: Path, executable: Path, mpi_cmd: str, mesh: Path) -> dict:
    """The data the misfit is taken against: the records of a nearby rock
    (OBSERVED_ROCK), so that the residual is the model difference.

    Against an arbitrary trace the misfit is ~1e4 and an epsilon probe moves
    it by 5e-7 of that, below what single precision resolves."""
    sine = work / "sine.h5"
    _bundle(sine, ["PS", "DISP"])
    water, rock = _models(work, "observed", None, 0.0, 1.0, rock=OBSERVED_ROCK)
    cfg = _config(work, "observed", mesh, sine, "forward", water, rock, None)
    _run(executable, ["--config", cfg], mpi_cmd, 1)
    from semsws_driver.io.observation import read_records
    out = {}
    for f in sorted((work / "out_observed").rglob("*.h5")):
        for (k, c, ch), v in read_records(f).data.items():
            if ch in ("PS", "DISP"):
                out[k] = np.asarray(v)
    return out


def _traces(out: Path) -> np.ndarray:
    from semsws_driver.io.observation import read_records
    rec = read_records(next(out.glob("*.h5")))
    return np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1)
                           for (k, c, ch), v in sorted(rec.data.items()) if ch in ("PS", "DISP")])


def test_isotropic_rock_reproduces_the_isotropic_run(tmp_path, executable, mpi_cmd,
                                                     solver_precision):
    mesh = _mesh(executable, tmp_path)
    bundle = tmp_path / "obs.h5"
    _bundle(bundle, ["PS", "DISP"])
    iso = dict(ROCK, epsilon=0.0, delta=0.0)
    water, rock = _models(tmp_path, "iso", None, 0.0, 0.0, iso)
    runs = {}
    for tag, solid in (("aniso", None),
                       ("iso", {"attribute": 2, "type": "isotropic_elastic",
                                "format": "constant", "vp": ROCK["vp0"],
                                "vs": ROCK["vs0"], "rho": ROCK["rho"]})):
        cfg = _config(tmp_path, tag, mesh, bundle, "forward", water, rock, None, solid)
        _run(executable, ["--config", cfg], mpi_cmd, 2)
        runs[tag] = _traces(tmp_path / f"out_{tag}")
    rel = np.abs(runs["aniso"] - runs["iso"]).max() / np.abs(runs["iso"]).max()
    print(f"\ncoupled, isotropic tensor vs isotropic rock: {rel:.2e}")
    assert rel < (1e-4 if solver_precision == "single" else 1e-9), rel


@pytest.mark.parametrize("param", ["epsilon", "tilt", "vs0", "rho", "fvp"])
def test_coupled_anisotropic_kernel_matches_finite_difference(
        tmp_path, executable, mpi_cmd, solver_precision, fd_rtol_floor, param):
    work = tmp_path
    mesh = _mesh(executable, work)
    bundle = work / "obs.h5"
    _bundle(bundle, ["PS", "DISP"], _observed(work, executable, mpi_cmd, mesh))
    kname = {"fvp": "vp"}.get(param, param)
    scales = BUMP_SCALES[solver_precision]
    misfit, configs = {}, {}
    runs = [("base", 0.0, "inversion", 0.0)]
    runs += [(f"{t}_{sc:g}", sign, "misfit_only", sc) for sc in scales
             for t, sign in (("plus", 1.0), ("minus", -1.0))]
    for tag, sign, mode, sc in runs:
        water, rock = _models(work, tag, param, sign, sc)
        kdir = work / f"kernels_{tag}"
        kdir.mkdir()
        # The finite differences on the CPU, whatever --device: a GPU gathers
        # the stiffness by atomic additions, ordered afresh each run, so J
        # moves by ~1e-5 from run to run, and J+ - J- of a weak parameter
        # (tilt) with it. The kernel is still the device's.
        configs[tag] = _config(work, tag, mesh, bundle, mode, water, rock, kdir,
                               device="cpu" if mode == "misfit_only" else None)
        _run(executable, ["--config", configs[tag]], mpi_cmd, 1)
        misfit[tag] = float((kdir / "misfit_shot0000.txt").read_text().split()[0])
        if tag in ("base", f"plus_{scales[0]:g}"):
            _run(_tool(executable, "semsws_export_model"),
                 ["--config", configs[tag], "--output-dir", work / f"model_{tag}"], mpi_cmd, 1)
    # Per unit of the largest bump: the bump is linear in its scale, so the
    # difference at sc / 2 is twice a half-size step.
    d = {sc: 0.5 * (misfit[f"plus_{sc:g}"] - misfit[f"minus_{sc:g}"]) * scales[0] / sc
         for sc in scales}
    if len(scales) == 1:
        fd = d[scales[0]]
    else:
        # D(h) = (J+ - J-) / 2 = g h + c h^3: g by least squares over the steps,
        # h measured in units of the largest one.
        h = np.array(scales) / scales[0]
        a = np.stack([h, h ** 3], axis=1)
        dd = np.array([d[sc] * sc / scales[0] for sc in scales])
        fd = float(np.linalg.lstsq(a, dd, rcond=None)[0][0])
    neg = work / "neg.bp"
    _run(_tool(executable, "scale_field"), ["--input", work / "model_base" / f"{kname}.bp",
                                            "--output", neg, "--scale", "-1"], mpi_cmd, 1)
    dm = work / "dm.bp"
    _run(_tool(executable, "sum_kernels"), ["--config", configs["base"], "--inputs",
                                            f"{work / f'model_plus_{scales[0]:g}' / f'{kname}.bp'},{neg}",
                                            "--output", dm], mpi_cmd, 1)
    dot_file = work / "dot.txt"
    _run(_tool(executable, "field_dot"), ["--config", configs["base"], "--a",
                                          work / "kernels_base" / f"kernel_{kname}_src000.bp",
                                          "--b", dm, "--output", dot_file], mpi_cmd, 1)
    dots = {k.strip(): float(v) for k, v in
            (l.split("=", 1) for l in dot_file.read_text().splitlines() if "=" in l)}
    dot = dots["DOT_WEIGHTED"]
    print(f"\ncoupled anisotropic {param}: FD={fd:+.6e} kernel={dot:+.6e} ratio={fd / dot:.6f}")
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor
