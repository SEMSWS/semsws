# SPDX-License-Identifier: GPL-3.0-or-later
"""The coupled fluid-solid kernels against finite differences.

A 2D box, water over a solid, an airgun-like pressure source in the water, and
every kind of data a marine survey records: hydrophone pressure (`PS`) in the
water, and displacement and velocity (`DISP`, `VEL`) just under the seafloor,
weighted per data type by their observed energy (`inversion.data_weighting:
observed_energy`). Each parameter -- solid Vp, Vs and rho, water Vp and rho --
is perturbed by a bump on its own side, and the change in J is compared with
the kernel contracted against the same perturbation.

What this pins is the formulation in CoupledAdjointSimulation: the adjoint of
the pressure formulation run on the forward's own φ-u_s step (Cao et al. 2022,
GJI 229, eq. 14), a pressure residual taken into the adjoint as it is, the
fluid kernels contracted with the adjoint acceleration, and the fluid density
kernel moved from fixed κ to fixed Vp so that one kernel_rho means the same on
both sides. Measured ratios are 1 to five digits.

Two things in the harness are load-bearing, and both were found the hard way:

- The perturbation is read back from `semsws_export_model` on the coupled
  config itself, which builds each side's material on its own submesh. An
  earlier version exported one elastic model over the whole parent mesh
  instead; its grid interpolation mixed water and rock values in the fluid
  elements next to the seafloor, and that spurious delta-m, contracted with
  the fluid kernels, read as a 350-fold error in the density kernel. The
  bumps also keep 100 m clear of the interface, the source and the stations.
- The end taper is on (the default). Until the backward sweep injected the
  record's last samples (test_adjoint_record_end.py) it was what made the
  kernel of a differentiated channel (VEL, ACC) exact there; off, VEL read
  0.53 and ACC 0.44 for Vp.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

h5py = pytest.importorskip("h5py")

from sem_tools import tool_path as _tool  # noqa: E402
from conftest import write_observation, box_run, sim_timeout  # noqa: E402

NT, DT = 7680, 3.9e-5
LX, LZ, NX, NZ_HALF = 2000.0, 2000.0, 32, 16
GRID_N, GRID_D = 81, 25.0
SRC = (700.0, 900.0)                       # in the water, which is z < 1000
PS_STATIONS = {"P1": (900.0, 900.0), "P2": (1300.0, 900.0)}
MOTION_STATIONS = {"U1": (900.0, 1100.0), "U2": (1300.0, 1100.0)}
BUMP_CENTRE = {"solid": (1100.0, 1250.0), "fluid": (1100.0, 750.0)}
BUMP_SIGMA, BUMP_AMP = 150.0, 3.0
WATER = dict(vp=1500.0, rho=1000.0)
ROCK = dict(vp=3000.0, vs=1700.0, rho=2500.0)
# Non-zero observed traces, so each data type has an energy to be weighted by.
OBS_AMP = {"PS": 1e3, "DISP": 1e-6, "VEL": 1e-4, "ACC": 1e-2}

# Measured at 1e-5 or better in double; the margin is for other builds.
RTOL = 1e-3
# vanrossum time constant for this record (seconds): a few periods, as tau =
# 1 s is a few periods of the 3-6 Hz field data.
VR_TAU = 0.05


def _run(exe, args, mpi_cmd, np_):
    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    r = subprocess.run([mpi_cmd, "-np", str(np_), str(exe), *map(str, args)],
                       capture_output=True, text=True, timeout=sim_timeout(900))
    if r.returncode != 0:
        pytest.fail(f"{Path(exe).name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")


def _pressure_wavelet(f0=20.0, t0=0.06):
    """The pressure wavelet whose phi source is a 20 Hz Ricker.

    An inversion phi-integrates a water pressure source, phi = \\int\\int (-stf),
    so the Ricker the solve is meant to inject is given as minus its second
    derivative. The Ricker itself as the STF put a source 1/omega^2 weaker
    than the observed traces were sized for: J was then the observed energy
    and a probe moved it by 1e-7 to 3e-9 of itself, below single precision."""
    t = np.arange(NT) * DT - t0
    a = (np.pi * f0 * t) ** 2
    return -(np.pi * f0) ** 2 * (-6.0 + 24.0 * a - 8.0 * a ** 2) * np.exp(-a)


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


def _two_windows() -> np.ndarray:
    """Two windows, the first and second halves of the record with a gap and
    tapered edges: what a per-window normalisation has to tell apart."""
    t = np.arange(NT) / NT
    w = np.zeros(NT)
    for a, b in ((0.05, 0.45), (0.55, 0.95)):
        e = np.clip(np.minimum((t - a) / 0.05, (b - t) / 0.05), 0.0, 1.0)
        w = np.maximum(w, 0.5 - 0.5 * np.cos(np.pi * e))
    return w


def _bundle(path: Path, channels, windows: bool = False) -> None:
    wave = np.sin(np.arange(NT) * DT * 2.0 * np.pi * 15.0)
    stations, data, weights = {}, {}, {}
    for ch in channels:
        for name, pos in (PS_STATIONS if ch == "PS" else MOTION_STATIONS).items():
            trace = OBS_AMP[ch] * wave
            stations[f"{name}{ch}"] = pos
            data[f"{name}{ch}"] = {ch: trace if ch == "PS" else np.tile(trace, (2, 1))}
            if windows:
                weights[f"{name}{ch}"] = {ch: _two_windows() if ch == "PS"
                                          else np.tile(_two_windows(), (2, 1))}
    write_observation(path, dt=DT, nt=NT, dim=2,
                      sources=[{"type": "pressure", "position": SRC,
                                "stf": 1e9 * _pressure_wavelet()}],
                      stations=stations, data=data, weights=weights)


def _coords():
    ax = np.arange(GRID_N) * GRID_D
    gx, gy = np.meshgrid(ax, ax, indexing="xy")
    return gx.reshape(-1), gy.reshape(-1)


def _smoothstep(r, r0, w):
    t = np.clip((r - r0) / w, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bump(side, scale):
    gx, gy = _coords()
    cx, cy = BUMP_CENTRE[side]
    d = scale * BUMP_AMP * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2)
                                  / (2.0 * BUMP_SIGMA ** 2))
    # Zero within 100 m of the interface: see the module docstring.
    d *= _smoothstep(np.abs(gy - LZ / 2), 100.0, 100.0)
    for px, py in [SRC, *PS_STATIONS.values(), *MOTION_STATIONS.values()]:
        d *= _smoothstep(np.hypot(gx - px, gy - py), 100.0, 100.0)
    return d


def _models(work: Path, tag: str, param: str, sign: float, scale: float):
    """Water and rock grid files, the probed parameter bumped on its side."""
    gx, gy = _coords()
    n = gx.size
    f = {k: np.full(n, v) for k, v in WATER.items()}
    s = {k: np.full(n, v) for k, v in ROCK.items()}
    if sign:
        side, key = ("fluid", param[1:]) if param.startswith("f") else ("solid", param)
        target = f if side == "fluid" else s
        target[key] = target[key] + sign * _bump(side, scale)

    def write(path, cols, arrays):
        rows = ["columns x y " + " ".join(cols)]
        rows += [" ".join([f"{gx[i]:.12g}", f"{gy[i]:.12g}",
                           *(f"{a[i]:.12g}" for a in arrays)]) for i in range(n)]
        path.write_text("\n".join(rows) + "\n")

    fw, sw = (work / f"{p}_{tag}.txt" for p in ("water", "rock"))
    write(fw, ["vp", "rho"], [f["vp"], f["rho"]])
    write(sw, ["vp", "vs", "rho"], [s["vp"], s["vs"], s["rho"]])
    return fw, sw


def _config(work, tag, mesh, bundle, mode, water, rock, kdir, misfit="l2_waveform",
            taper=None, extra=None):
    cfg = {
        "name": "coupled kernel fd",
        "simulation": {"dimension": 2, "order": 3, "dt": DT, "mode": mode,
                       "directory": str(work / f"out_{tag}"), "log_interval": 100000,
                       "scaling": "off"},
        "mesh": {"type": "external", "file": str(mesh), "max_freq": 25.0, "ppw": 3.0},
        "material": {"type": "coupled",
                     "fluid": {"attribute": 1, "type": "isotropic_acoustic",
                               "format": "grid", "file": str(water)},
                     "solid": {"attribute": 2, "type": "isotropic_elastic",
                               "format": "grid", "file": str(rock)}},
        "boundary": {"absorbing": {"sides": [], "thickness": 300.0, "alpha": 0.007},
                     "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": {"file": str(bundle), "shot_id": 0},
        "inversion": {"misfit_type": misfit, "kernel_directory": str(kdir),
                      "checkpoints": {"n_checkpoints": 8, "storage": "memory"}},
    }
    if misfit == "l2_waveform":
        cfg["inversion"]["data_weighting"] = "observed_energy"
    elif misfit == "normalized_correlation":
        pass        # scale-free per trace: a type scale has nothing to act on
    elif misfit == "vanrossum":
        # Normalised by the observed energy per trace.
        cfg["inversion"]["vanrossum_tau"] = VR_TAU
    if taper is not None:
        cfg["inversion"]["adjoint_taper"] = {"enabled": True, "fraction": taper}
    cfg["inversion"].update(extra or {})
    path = work / f"coupled_{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _probe(work: Path, exe, mpi_cmd, np_, param, channels, scale=1.0,
           misfit_type="l2_waveform", taper=None, extra=None, windows=False):
    work.mkdir(parents=True, exist_ok=True)
    mesh = _mesh(exe, work)
    bundle = work / "obs.h5"
    _bundle(bundle, channels, windows)
    kname = {"vp": "vp", "vs": "vs", "rho": "rho", "fvp": "vp", "frho": "rho"}[param]

    misfit = {}
    configs = {}
    for tag, sign, mode in (("base", 0.0, "inversion"), ("plus", 1.0, "misfit_only"),
                            ("minus", -1.0, "misfit_only")):
        water, rock = _models(work, tag, param, sign, scale)
        kdir = work / f"kernels_{tag}"
        kdir.mkdir()
        configs[tag] = _config(work, tag, mesh, bundle, mode, water, rock, kdir, misfit_type,
                               taper, extra)
        _run(exe, ["--config", configs[tag]], mpi_cmd, np_)
        misfit[tag] = float((kdir / "misfit_shot0000.txt").read_text())
        # The model the solver read, on the parent mesh: the coupled export.
        _run(_tool(exe, "semsws_export_model"),
             ["--config", configs[tag], "--output-dir", work / f"model_{tag}"], mpi_cmd, np_)

    fd = 0.5 * (misfit["plus"] - misfit["minus"])
    neg = work / "neg.bp"
    _run(_tool(exe, "scale_field"), ["--input", work / "model_base" / f"{kname}.bp",
                                     "--output", neg, "--scale", "-1"], mpi_cmd, np_)
    dm = work / "dm.bp"
    _run(_tool(exe, "sum_kernels"), ["--config", configs["base"], "--inputs",
                                     f"{work / 'model_plus' / f'{kname}.bp'},{neg}",
                                     "--output", dm], mpi_cmd, np_)
    dot_file = work / "dot.txt"
    _run(_tool(exe, "field_dot"), ["--config", configs["base"], "--a",
                                   work / "kernels_base" / f"kernel_{kname}_src000.bp",
                                   "--b", dm, "--output", dot_file], mpi_cmd, np_)
    dots = {k.strip(): float(v) for k, v in
            (l.split("=", 1) for l in dot_file.read_text().splitlines() if "=" in l)}
    dot = dots["DOT_WEIGHTED"]
    print(f"\ncoupled {misfit_type} {param} {channels} np={np_}: FD={fd:+.6e} kernel={dot:+.6e} "
          f"ratio={fd / dot:.6f}")
    return fd, dot


@pytest.fixture
def cpu_only(device_type):
    if device_type != "cpu":
        pytest.skip("the coupled inversion runs on the CPU only so far")


@pytest.mark.parametrize("param", ["vp", "vs", "rho", "fvp", "frho"])
def test_coupled_kernel_matches_finite_difference(tmp_path, executable, mpi_cmd,
                                                  cpu_only, fd_bump_scale,
                                                  fd_rtol_floor, param):
    """Pressure, displacement and velocity together, each type weighted by
    its observed energy."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, param, ["PS", "DISP", "VEL"],
                     fd_bump_scale)
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


def test_acceleration_data(tmp_path, executable, mpi_cmd, cpu_only, fd_bump_scale,
                           fd_rtol_floor):
    """ACC carries a second time-derivative into the adjoint source; measured
    within 0.5%, so it gets its own, looser bound."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, "vs", ["ACC"], fd_bump_scale)
    assert abs(fd / dot - 1.0) < 1e-2 + fd_rtol_floor


@pytest.mark.parametrize("param", ["vp", "vs", "fvp"])
@pytest.mark.parametrize("split", [True, False])
def test_vanrossum_kernel(tmp_path, executable, mpi_cmd, cpu_only, fd_bump_scale,
                          fd_rtol_floor, param, split):
    """misfit_type vanrossum: the adjoint source is the gradient of the van
    Rossum distance (srcrecv/VanRossumMisfit.hpp), split by polarity or not,
    through the same pipeline."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, param, ["PS", "DISP"],
                     fd_bump_scale, misfit_type="vanrossum",
                     extra={"vanrossum_polarity_split": split})
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


_VR_PATTERNS = []
for _norm in ("observed", "self"):
    for _unit in ("trace", "window"):
        for _split in (True, False):
            for _lam in ((0.0, 0.3) if _norm == "self" else (0.0,)):
                _VR_PATTERNS.append(pytest.param(
                    _norm, _unit, _split, _lam,
                    id=f"{_norm}-{_unit}-{'split' if _split else 'nosplit'}-lam{_lam:g}"))


@pytest.mark.parametrize("norm,unit,split,lam", _VR_PATTERNS)
def test_vanrossum_every_option(tmp_path, executable, mpi_cmd, cpu_only, fd_bump_scale,
                                fd_rtol_floor, norm, unit, split, lam):
    """vanrossum with every combination of `vanrossum_normalization`
    (observed, self), `vanrossum_normalize_unit` (trace, window), the polarity
    split and the amplitude weight (self only), through the same pipeline,
    vp, on observed data weighted by two windows (first and second halves of
    the record) so that the per-window unit has two to normalise.

    The self-normalised misfit is more nonlinear in the model, and the default
    bump leaves a truncation error of 1.7e-3 on it here (5e-6 at a quarter of
    the bump, 1.3e-5 at half), so its probe uses a quarter of the bump."""
    extra = {"vanrossum_normalization": norm, "vanrossum_normalize_unit": unit,
             "vanrossum_polarity_split": split}
    if lam:
        extra["vanrossum_amplitude_weight"] = lam
    scale = fd_bump_scale * (0.25 if norm == "self" else 1.0)
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, "vp", ["PS", "DISP"], scale,
                     misfit_type="vanrossum", extra=extra, windows=True)
    print(f"vanrossum coupled vp {norm}/{unit}/split={split}/lam={lam}: ratio {fd / dot:.6f}")
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


@pytest.mark.parametrize("param", ["vp", "vs", "fvp"])
def test_normalized_correlation_kernel(tmp_path, executable, mpi_cmd, cpu_only,
                                       fd_bump_scale, fd_rtol_floor, param):
    """misfit_type normalized_correlation in the coupled inversion: each
    trace's W-normalised residual, the same adjoint source AdjointSimulation
    uses, through the pressure-identity pipeline.

    The water's vp under the widened single-precision step moves 6% (90 m/s
    on 1500), far enough for the normalisation to bend the central
    difference: 0.915 in double at that step, 0.9999 at the unwidened one. A
    quarter of it, as vanrossum's self-normalised case takes."""
    scale = fd_bump_scale * (0.25 if param == "fvp" else 1.0)
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, param, ["PS", "DISP"],
                     scale, misfit_type="normalized_correlation")
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


def test_vanrossum_velocity(tmp_path, executable, mpi_cmd, cpu_only, fd_bump_scale,
                            fd_rtol_floor):
    """vanrossum on a velocity channel, with a 20% end taper.

    Velocity is the channel the record ends matter for: its adjoint source goes
    through -d/dt, and the backward sweep did not inject the last samples of the
    record (test_adjoint_record_end.py). The energy-normalised forcing
    does not fall off toward the end of this short record the way an L2
    residual against a quiet observed trace can, and the taper keeps it there.
    On field records the taper spans tens of periods."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 1, "vp", ["VEL"], fd_bump_scale,
                     misfit_type="vanrossum", taper=0.2)
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


def test_two_ranks(tmp_path, executable, mpi_cmd, cpu_only, fd_bump_scale,
                   fd_rtol_floor):
    """The interface exchange and the parent-mesh kernel map across ranks."""
    fd, dot = _probe(tmp_path, executable, mpi_cmd, 2, "frho", ["PS", "VEL"],
                     fd_bump_scale)
    assert abs(fd / dot - 1.0) < RTOL + fd_rtol_floor


def test_exported_model_reads_back(tmp_path, executable, mpi_cmd, cpu_only):
    """An inversion steps the model it exported, on the parent mesh, and the
    next iteration reads it back: each side takes its own elements out of the
    parent-mesh files. The misfit has to come back bit for bit."""
    mesh = _mesh(executable, tmp_path)
    bundle = tmp_path / "obs.h5"
    _bundle(bundle, ["PS", "DISP"])
    water, rock = _models(tmp_path, "grid", "vs", 0.0, 1.0)
    kdir = tmp_path / "kernels_grid"
    kdir.mkdir()
    cfg = _config(tmp_path, "grid", mesh, bundle, "misfit_only", water, rock, kdir)
    _run(executable, ["--config", cfg], mpi_cmd, 2)
    model = tmp_path / "model"
    _run(_tool(executable, "semsws_export_model"),
         ["--config", cfg, "--output-dir", model], mpi_cmd, 2)

    c = yaml.safe_load(cfg.read_text())
    c["material"]["fluid"] = {"attribute": 1, "type": "isotropic_acoustic",
                              "format": "adios2", "vp_file": str(model / "vp.bp"),
                              "rho_file": str(model / "rho.bp")}
    c["material"]["solid"] = {"attribute": 2, "type": "isotropic_elastic",
                              "format": "adios2", "vp_file": str(model / "vp.bp"),
                              "vs_file": str(model / "vs.bp"),
                              "rho_file": str(model / "rho.bp")}
    kback = tmp_path / "kernels_back"
    kback.mkdir()
    c["inversion"]["kernel_directory"] = str(kback)
    c["simulation"]["directory"] = str(tmp_path / "out_back")
    back = tmp_path / "back.yaml"
    back.write_text(yaml.safe_dump(c, sort_keys=False))
    _run(executable, ["--config", back], mpi_cmd, 2)
    assert (kback / "misfit_shot0000.txt").read_text() == \
        (kdir / "misfit_shot0000.txt").read_text()


def _raw(path: Path) -> np.ndarray:
    import struct
    b = path.read_bytes()
    nprocs, ncomp, ndof, _ = struct.unpack("<4q", b[8:40])
    return np.frombuffer(b[40 + 8 * nprocs:], "<f8").reshape(ncomp, ndof)


def test_pseudo_hessians_are_written_and_leave_the_kernels_alone(
        tmp_path, executable, mpi_cmd, cpu_only):
    """`inversion.pseudo_hessian` writes hessian_vp/vs/rho on the parent mesh.

    `source` is the forward field's illumination; `source_receiver` that times
    the adjoint field's. Both are non-negative, zero for vs in the fluid, and
    differ from each other. Accumulating the receiver side must not touch the
    kernels: they come back bit for bit."""
    mesh = _mesh(executable, tmp_path)
    bundle = tmp_path / "obs.h5"
    _bundle(bundle, ["PS", "VEL"])
    water, rock = _models(tmp_path, "h", "vs", 0.0, 1.0)
    dumps = {}
    for mode in ("source", "source_receiver"):
        kdir = tmp_path / f"k_{mode}"
        kdir.mkdir()
        cfg = _config(tmp_path, mode, mesh, bundle, "inversion", water, rock, kdir)
        c = yaml.safe_load(cfg.read_text())
        c["inversion"]["pseudo_hessian"] = mode
        cfg.write_text(yaml.safe_dump(c, sort_keys=False))
        _run(executable, ["--config", cfg], mpi_cmd, 1)
        for f in ("vp", "vs", "rho"):
            for kind in ("kernel", "hessian"):
                bp = kdir / f"{kind}_{f}_src000.bp"
                assert bp.exists(), bp
                raw = tmp_path / f"{mode}_{kind}_{f}.raw"
                _run(_tool(executable, "field_raw"),
                     ["--config", cfg, "--dump", bp, "--out", raw], mpi_cmd, 1)
                dumps[(mode, kind, f)] = _raw(raw)[0]
    xy = tmp_path / "xy.raw"
    _run(_tool(executable, "field_raw"),
         ["--config", cfg, "--coords", "--out", xy], mpi_cmd, 1)
    y = _raw(xy)[1]
    water_el = np.repeat(y.reshape(-1, 16).mean(axis=1) < LZ / 2, 16)
    for f in ("vp", "vs", "rho"):
        assert np.array_equal(dumps[("source", "kernel", f)],
                              dumps[("source_receiver", "kernel", f)]), f
        for mode in ("source", "source_receiver"):
            h = dumps[(mode, "hessian", f)]
            assert np.all(h >= 0.0), (mode, f)
            assert np.any(h[~water_el] > 0.0), (mode, f)
        assert not np.allclose(dumps[("source", "hessian", f)],
                               dumps[("source_receiver", "hessian", f)]), f
    for mode in ("source", "source_receiver"):
        assert np.all(dumps[(mode, "hessian", "vs")][water_el] == 0.0)


def test_a_coupled_inversion_writes_its_summary(tmp_path, executable, mpi_cmd, cpu_only):
    """Every run writes summary.txt in its output directory; a coupled
    inversion wrote none, so its timing and checkpoints were nowhere to
    read. It writes the coupled summary now, with the inversion's mode, misfit
    and checkpoints appended, and the misfit there is the one the kernel
    directory holds."""
    mesh = _mesh(executable, tmp_path)
    bundle = tmp_path / "obs.h5"
    _bundle(bundle, ["PS", "VEL"])
    water, rock = _models(tmp_path, "s", "vs", 0.0, 1.0)
    kdir = tmp_path / "k"
    kdir.mkdir()
    cfg = _config(tmp_path, "sum", mesh, bundle, "inversion", water, rock, kdir)
    _run(executable, ["--config", cfg], mpi_cmd, 1)
    summary = (tmp_path / "out_sum" / "summary.txt").read_text()
    assert "Run time" in summary, summary[:800]
    assert "Inversion:" in summary and "Mode: inversion" in summary, summary[-800:]
    assert "Checkpoints: 8" in summary, summary[-800:]
    misfit = float(summary.split("Misfit:")[1].split()[0])
    on_disk = float(next(kdir.glob("misfit_*.txt")).read_text().split()[0])
    assert misfit == pytest.approx(on_disk, rel=1e-10)
