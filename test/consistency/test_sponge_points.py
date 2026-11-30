# SPDX-License-Identifier: GPL-3.0-or-later
"""A source or receiver inside the absorbing sponge stops the run.

The Cerjan taper multiplies the whole state every step wherever it is below
one. A station there records a field the taper has already reduced and a
source there radiates into a damped medium; nothing reports it, the traces
look like seismograms, and an inversion blames the difference on the model.
So setup refuses it, naming the point, its coordinates and the thickness.

Checked here, each with a few time steps only (setup is what is under test):

    inside       a receiver, or a source, in the sponge stops the run
    on the edge  a receiver just short of the sponge's inner edge runs
    allowed      `allow_points_inside: true` runs, with a warning
    3D           the same in a box
    coupled      a station in the fluid's sponge is named on the fluid side
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coupling"))
from mesher_probe import fluid_over_solid  # noqa: E402
from conftest import sim_timeout  # noqa: E402

SPONGE = 200.0
EPS = 1.0
NT = 5


def _wavelet() -> dict:
    return {"type": "ricker", "frequency": 10.0, "delay": 0.1, "amplitude": 1.0e9}


def _config(dim: int, *, receivers: list, source: list, allow: bool | None = None,
            coupled: bool = False) -> dict:
    sides = ["left", "right", "bottom"] + (["front", "back"] if dim == 3 else [])
    absorbing = {"sides": sides, "thickness": SPONGE, "alpha": 6.0}
    if allow is not None:
        absorbing["allow_points_inside"] = allow
    if coupled:
        mesh = {"type": "external", "file": "probe.mesh", "max_freq": 10.0, "ppw": 3.0}
        material = {
            "type": "coupled",
            "fluid": {"attribute": 1, "type": "isotropic_acoustic", "format": "constant",
                      "vp": 1500.0, "rho": 1000.0},
            "solid": {"attribute": 2, "type": "isotropic_elastic", "format": "constant",
                      "vp": 3000.0, "vs": 1732.0, "rho": 2500.0},
        }
        rtype = ["PS"]
        src = {"type": "force", "location": source, "direction": [0.0] * (dim - 1) + [-1.0],
               "wavelet": _wavelet()}
    else:
        size = [2000.0, 1000.0] if dim == 2 else [2000.0, 2000.0, 1000.0]
        elems = [20, 10] if dim == 2 else [10, 10, 5]
        mesh = {"type": "internal", "origin": [0.0] * dim, "size": size, "elements": elems,
                "max_freq": 10.0, "ppw": 3.0}
        material = {"type": "isotropic_acoustic", "format": "constant",
                    "vp": 3000.0, "rho": 2500.0} if dim == 3 else \
                   {"type": "isotropic_elastic", "format": "constant",
                    "vp": 3000.0, "vs": 1732.0, "rho": 2500.0}
        rtype = ["PS"] if dim == 3 else ["DISP"]
        src = ({"type": "pressure", "location": source, "wavelet": _wavelet()} if dim == 3 else
               {"type": "force", "location": source, "direction": [0.0, -1.0],
                "wavelet": _wavelet()})
    return {
        "name": "sponge points",
        "simulation": {"dimension": dim, "order": 2 if dim == 3 else 3, "dt": 1.0e-3,
                       "steps": NT, "cfl_factor": 0.3, "directory": "./out",
                       "log_interval": 100000},
        "mesh": mesh,
        "material": material,
        "boundary": {"absorbing": absorbing, "dirichlet": []},
        "sources": {"list": [src]},
        "receivers": {"output": {"formats": ["ascii"], "filename": "rcv"}, "type": rtype,
                      "list": [{"name": f"R{i:02d}", "location": xy}
                               for i, xy in enumerate(receivers)]},
        "device": {"type": "cpu"},
    }


@pytest.fixture
def run(executable, np_procs, mpi_cmd, tmp_path):
    if not executable.exists():
        pytest.skip(f"no solver at {executable}")

    def go(cfg: dict, name: str, mesh: Path | None = None) -> subprocess.CompletedProcess:
        work = tmp_path / name
        (work / "out").mkdir(parents=True)
        if mesh is not None:
            (work / "probe.mesh").symlink_to(mesh)
        (work / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
        return subprocess.run([*launch, str(np_procs), str(executable), "--config",
                               "config.yaml"], capture_output=True, text=True,
                              timeout=sim_timeout(300), cwd=work)
    return go


def _refused(proc, *needles) -> None:
    text = proc.stdout + proc.stderr
    assert proc.returncode != 0, f"ran although a point is in the sponge:\n{text}"
    assert "inside the absorbing sponge" in text, text
    for n in needles:
        assert n in text, f"{n!r} not in the message:\n{text}"


def _ran(proc) -> str:
    text = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"exited {proc.returncode}:\n{text}"
    return text


def test_2d_receiver_inside_is_refused(run):
    proc = run(_config(2, receivers=[[1000.0, 500.0], [150.0, 500.0]], source=[1000.0, 600.0]),
               "rec_inside")
    _refused(proc, "receiver R01", "(150, 500)", "50 m into the sponge", "thickness 200 m")


def test_2d_receiver_under_the_floor_is_refused(run):
    proc = run(_config(2, receivers=[[1000.0, 120.0]], source=[1000.0, 600.0]), "rec_floor")
    _refused(proc, "receiver R00", "80 m into the sponge")


def test_2d_source_inside_is_refused(run):
    proc = run(_config(2, receivers=[[1000.0, 500.0]], source=[1900.0, 600.0]), "src_inside")
    _refused(proc, "source", "(1900, 600)")


def test_2d_points_just_short_of_the_edge_run(run):
    _ran(run(_config(2, receivers=[[SPONGE + EPS, 500.0], [2000.0 - SPONGE - EPS, 500.0],
                                   [1000.0, SPONGE + EPS]],
                     source=[SPONGE + EPS, 600.0]), "edge"))


def test_2d_allow_points_inside_runs_with_a_warning(run):
    text = _ran(run(_config(2, receivers=[[150.0, 500.0]], source=[1000.0, 600.0], allow=True),
                    "allowed"))
    assert "inside the absorbing sponge" in text and "allow_points_inside" in text, text


def test_3d_receiver_inside_is_refused_and_the_edge_runs(run):
    inside = _config(3, receivers=[[1000.0, 100.0, 500.0]], source=[1000.0, 1000.0, 500.0])
    _refused(run(inside, "3d_inside"), "receiver R00", "100 m into the sponge")
    edge = _config(3, receivers=[[1000.0, SPONGE + EPS, 500.0]],
                   source=[1000.0, 1000.0, 500.0])
    _ran(run(edge, "3d_edge"))


def test_coupled_fluid_station_inside_is_refused(run, build_dir, tmp_path):
    lx, lz = 2000.0, 1000.0
    mesh = fluid_over_solid(build_dir, tmp_path / "mesh", "sponge_points", lx=lx, ly=None,
                            lz=lz, nx=20, ny=None, nz_half=5)
    # Fluid below (y < 500), solid above; the source is in the solid.
    inside = _config(2, coupled=True, receivers=[[100.0, 300.0]], source=[1000.0, 800.0])
    _refused(run(inside, "coupled_inside", mesh), "fluid side", "receiver R00",
             "100 m into the sponge")
    edge = _config(2, coupled=True, receivers=[[SPONGE + EPS, 300.0]], source=[1000.0, 800.0])
    _ran(run(edge, "coupled_edge", mesh))


def _inversion(tmp_path, weights) -> dict:
    """misfit_only of a 2D solid, its stations' observed weights `weights`;
    the second station is in the sponge."""
    import numpy as np
    from conftest import write_observation
    nt = 20
    stations = {"R0001": (1000.0, 500.0), "R0002": (150.0, 500.0)}
    bundle = tmp_path / f"bundle_{len(list(tmp_path.glob('bundle_*')))}.h5"
    write_observation(bundle, dt=1.0e-3, nt=nt, dim=2,
                      sources=[{"type": "force", "position": (1000.0, 600.0), "f": (0.0, -1.0),
                                "stf": np.sin(np.arange(nt) * 0.3)}],
                      stations=stations, data={n: {"DISP": np.zeros((2, nt))} for n in stations},
                      weights={n: {"DISP": w} for n, w in zip(stations, weights)})
    cfg = _config(2, receivers=[[1000.0, 500.0]], source=[1000.0, 600.0])
    cfg.pop("receivers")
    cfg["simulation"].pop("steps", None)
    cfg["simulation"].update(mode="misfit_only")
    cfg["sources"] = {"file": str(bundle), "shot_id": 0}
    cfg["inversion"] = {"misfit_type": "l2_waveform", "kernel_directory": "k"}
    return cfg


def test_an_inversion_station_weighted_to_zero_may_be_inside(run, tmp_path):
    """Its trace takes no part in J, so the sponge's damping of it changes
    nothing. The weights are the observed data's."""
    _ran(run(_inversion(tmp_path, [1.0, 0.0]), "zero_weight"))
    _refused(run(_inversion(tmp_path, [1.0, 1.0]), "weighted"), "receiver R0002",
             "50 m into the sponge")


def _cc_inversion(tmp_path, weight) -> dict:
    """misfit_only of a 2D solid with `misfit_type: cc_pair`: R0002, in the
    sponge, is correlated with R0001 under weight_CC `weight`; R0001 and R0003,
    outside, under one."""
    import numpy as np
    from conftest import write_observation
    nt = 20
    stations = {"R0001": (1000.0, 500.0), "R0002": (150.0, 500.0),
                "R0003": (1400.0, 500.0)}
    names = list(stations)
    pairs, weights = [(0, 2), (0, 1)], [1.0, weight]
    bundle = tmp_path / f"cc_{len(list(tmp_path.glob('cc_*')))}.h5"
    write_observation(bundle, dt=1.0e-3, nt=nt, dim=2,
                      sources=[{"type": "force", "position": (1000.0, 600.0), "f": (0.0, -1.0),
                                "stf": np.sin(np.arange(nt) * 0.3)}],
                      stations=stations,
                      cc=([((names[a], "VEL", "x"), (names[b], "VEL", "x")) for a, b in pairs],
                          np.zeros((2, 2 * nt - 1)), -(nt - 1) * 1.0e-3, weights))
    cfg = _config(2, receivers=[[1000.0, 500.0]], source=[1000.0, 600.0])
    cfg.pop("receivers")
    cfg["simulation"].pop("steps", None)
    cfg["simulation"].update(mode="misfit_only")
    cfg["sources"] = {"file": str(bundle), "shot_id": 0}
    cfg["inversion"] = {"misfit_type": "cc_pair", "kernel_directory": "k"}
    return cfg


def test_a_cc_pair_station_weighted_to_zero_may_be_inside(run, tmp_path):
    """The same for cc_pair, whose weights are the pairs': a station all of
    whose pairs weigh zero takes no part in J."""
    _ran(run(_cc_inversion(tmp_path, 0.0), "cc_zero_weight"))
    _refused(run(_cc_inversion(tmp_path, 1.0), "cc_weighted"), "receiver R0002",
             "50 m into the sponge")
