# SPDX-License-Identifier: GPL-3.0-or-later
"""`inversion.data_weighting: observed_energy` in a single medium.

Each data type is divided by the energy of its own observed traces, 1/2 sum
taper d^2 dt over its channels, under the same end taper as J. With the
observed data half the synthetics, each type's L2 misfit is then exactly that
energy, so J is the number of types: 2 for DISP and VEL in a solid, 1 for PS in
a fluid, whatever the amplitudes, with the taper on or off.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import yaml

from conftest import write_observation, sim_timeout  # noqa: E402

NT, DT = 600, 4.0e-4


def _stf(n):
    t = np.arange(n) * DT - 0.07
    a = (np.pi * 12.0 * t) ** 2
    return 1.0e9 * (1.0 - 2.0 * a) * np.exp(-a)


def _bundle(path, acoustic, data=None):
    types = ("PS",) if acoustic else ("DISP", "VEL")
    shape = (NT,) if acoustic else (2, NT)
    names = ["R0001", "R0002"]
    src = ({"type": "pressure", "position": (433.0, 430.0), "stf": _stf(NT)} if acoustic else
           {"type": "force", "position": (433.0, 430.0), "f": (0.3, -1.0), "stf": _stf(NT)})
    write_observation(path, dt=DT, nt=NT, dim=2, sources=[src],
                      stations=dict(zip(names, [(711.0, 640.0), (283.0, 731.0)])),
                      data={n: {t: np.zeros(shape) if data is None else data[i][t] for t in types}
                            for i, n in enumerate(names)})


@pytest.mark.parametrize("taper", [False, True], ids=["untapered", "tapered"])
@pytest.mark.parametrize("acoustic", [False, True], ids=["elastic", "acoustic"])
def test_each_type_weighs_one(tmp_path, executable, mpi_cmd, np_procs, acoustic, taper):
    medium = ({"type": "isotropic_acoustic", "vp": 3000.0, "rho": 2500.0} if acoustic else
              {"type": "isotropic_elastic", "vp": 3000.0, "vs": 1732.0, "rho": 2500.0})

    def run(name, weighting, data=None):
        d = tmp_path / name
        (d / "k").mkdir(parents=True)
        _bundle(d / "b.h5", acoustic, data)
        cfg = {"name": "w", "simulation": {"dimension": 2, "order": 4, "dt": DT,
                                          "cfl_factor": 0.3, "directory": str(d / "o"),
                                          "log_interval": 100000, "mode": "misfit_only"},
               "mesh": {"type": "internal", "origin": [0.0, 0.0], "size": [1000.0, 1000.0],
                        "elements": [14, 14], "max_freq": 20.0, "ppw": 0.5},
               "material": dict(medium, format="constant"),
               "boundary": {"absorbing": {"sides": [], "thickness": 0.0, "alpha": 0.0},
                            "dirichlet": []},
               "sources": {"file": str(d / "b.h5"), "shot_id": 0}, "device": {"type": "cpu"},
               "inversion": {"misfit_type": "l2_waveform", "kernel_directory": str(d / "k"),
                             "data_weighting": weighting,
                             "adjoint_taper": {"enabled": taper, "fraction": 0.2}}}
        (d / "c.yaml").write_text(yaml.safe_dump(cfg))
        p = subprocess.run([mpi_cmd, "-np", str(np_procs), str(executable), "--config",
                            str(d / "c.yaml")], capture_output=True, text=True,
                           timeout=sim_timeout(300))
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        return d / "k"

    k = run("syn", "none")
    from semsws_driver.io.observation import read_records
    syn = read_records(k / "synthetic0000.h5")
    half = [{t: 0.5 * np.asarray(v, dtype=np.float64) for (n, c, t), v in syn.data.items()
             if n == r} for r in ("R0001", "R0002")]
    J = {w: float((run(w, w, half) / "misfit_shot0000.txt").read_text())
         for w in ("none", "observed_energy")}
    print(f"\nJ unweighted {J['none']:.6e}, by observed energy {J['observed_energy']:.12f}")
    assert J["observed_energy"] == pytest.approx(1.0 if acoustic else 2.0, rel=1e-6)
