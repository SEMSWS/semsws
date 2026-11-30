# SPDX-License-Identifier: GPL-3.0-or-later
"""The energy floor of a station weighted differently in Z, N and E.

`inversion.energy_floor_rel` leaves out of an energy-normalised misfit what
holds less observed energy than that share of the shot's largest, component by
component in the frame the weights were written in. For a `zne` channel whose
weights differ the energies were taken with the Z/N/E weights against the x/y/z
data, so the shot's largest, and with it the floor, came from the wrong pairs.

On the equator at longitude 0 up, north and east are x, z and y, so one set of
observed traces can be written both ways: x/y/z with weights per component,
and Z/N/E with the same weights on the rows they correspond to. The two must
give one misfit. The data are chosen so that a mixed-up pairing moves the
floor across the north component (energies 1, 0.01, 1 in Z, N, E; paired
wrongly, 1, 100, 1e-4).
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

R = 6.371e6
NT, DT = 200, 2.0e-3
STATIONS = {"S1": (R + 150.0, 120.0, -90.0), "S2": (R - 210.0, -160.0, 140.0)}
AMP = {"x": 1.0, "y": 10.0, "z": 0.1}          # data per component
WEIGHT = {"up": 1.0, "north": 1.0, "east": 1.0e-2}


def _frame(p):
    x, y, z = p
    theta = np.arccos(z / np.linalg.norm(p))
    phi = np.arctan2(y, x)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    return np.array([[st * cp, st * sp, ct], [-ct * cp, -ct * sp, st], [-sp, cp, 0.0]])


def _bundle(path, frame):
    from semsws_driver.io.observation import Observation, Source, Station
    t = np.arange(NT) * DT
    obs = Observation(dt=DT, n_samples=NT, space_dim=3)
    a = (np.pi * 8.0 * (t - 0.1)) ** 2
    shot = obs.add_shot(0, [Source.force((R + 20.0, 30.0, -40.0), f=(1.0, 0.3, 0.2),
                                         stf=1e12 * (1 - 2 * a) * np.exp(-a))])
    for i, (name, p) in enumerate(STATIONS.items()):
        obs.add_station(Station(name, tuple(p)))
        xyz = np.stack([AMP[c] * np.sin(2 * np.pi * (6.0 + i + k) * t + k)
                        for k, c in enumerate("xyz")])
        rows = _frame(p)
        w = np.array([WEIGHT["up"], WEIGHT["north"], WEIGHT["east"]])
        if frame == "zne":
            data, weight = rows @ xyz, w
        else:
            # Up, north and east are x, z and y here, to 3e-5.
            data, weight = xyz, np.array([w[0], w[2], w[1]])
        shot.add_data(name, "DISP", data, weight=weight, zne=frame == "zne")
    obs.write(path)


@pytest.mark.parametrize("misfit", ["normalized_correlation", "vanrossum"])
def test_both_frames_floor_the_same_components(tmp_path, executable, mpi_cmd, misfit):
    J = {}
    for frame in ("cartesian", "zne"):
        d = tmp_path / frame
        (d / "k").mkdir(parents=True)
        _bundle(d / "b.h5", frame)
        cfg = {"name": "zne floor",
               "simulation": {"dimension": 3, "order": 2, "dt": DT,
                              "cfl_factor": 0.3, "directory": str(d / "o"),
                              "log_interval": 100000, "mode": "misfit_only"},
               "mesh": {"type": "internal", "origin": [R - 600.0, -600.0, -600.0],
                        "size": [1200.0] * 3, "elements": [3, 3, 3], "max_freq": 5.0,
                        "ppw": 0.5},
               "material": {"type": "isotropic_elastic", "format": "constant",
                            "vp": 3000.0, "vs": 1732.0, "rho": 2500.0},
               "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                            "dirichlet": []},
               "sources": {"file": str(d / "b.h5"), "shot_id": 0}, "device": {"type": "cpu"},
               "inversion": {"misfit_type": misfit, "kernel_directory": str(d / "k"),
                             "energy_floor_rel": 5.0e-3, "vanrossum_tau": 0.02}}
        (d / "c.yaml").write_text(yaml.safe_dump(cfg))
        p = subprocess.run([mpi_cmd, "-np", "1", str(executable), "--config",
                            str(d / "c.yaml")], capture_output=True, text=True,
                           timeout=sim_timeout(300))
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        J[frame] = float((d / "k" / "misfit_shot0000.txt").read_text())
        print(f"\n{misfit} {frame}: J {J[frame]:.9e}", [l for l in p.stdout.splitlines()
                                                        if "floor" in l])
    assert J["zne"] == pytest.approx(J["cartesian"], rel=1e-3)
