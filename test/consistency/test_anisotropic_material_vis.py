# SPDX-License-Identifier: GPL-3.0-or-later
"""vis.material of an anisotropic medium: its moduli, in SI.

`fields` took vp, vs, rho and Q only, none of which an anisotropic medium's
writer made beyond rho, so the block wrote nothing. Left out, the fields are
all the moduli and rho; named, the ones named. Each is a scalar field: a solid's
was written on the displacement's space, its second component zero.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/visualization/2D/acoustic/config.yaml"
MEDIUM = {"c11": 2.0e10, "c13": 1.0e10, "c15": 1.0e9, "c33": 1.8e10, "c35": 5.0e8,
          "c55": 6.0e9, "rho": 2200.0}


@pytest.mark.parametrize("fields", [None, ["c15", "rho"]])
def test_the_moduli_are_written(executable, tmp_path, mpi_cmd, fields):
    cfg = yaml.safe_load(EXAMPLE.read_text())
    cfg["simulation"]["steps"] = 1
    cfg["simulation"]["directory"] = str(tmp_path / "out")
    cfg["material"] = {"type": "anisotropic_elastic", "format": "constant", **MEDIUM}
    cfg["boundary"]["dirichlet"] = []   # p = 0 is a fluid's; a solid's side stays free
    cfg["sources"] = {"list": [{"type": "force", "direction": [0, 1],
                                "location": cfg["sources"]["list"][0]["location"],
                                "wavelet": {"type": "ricker", "frequency": 5,
                                            "amplitude": 1.0}}]}
    cfg["receivers"] = {"type": ["DISP"], "output": {"formats": ["ascii"]}, "list": []}
    cfg["vis"] = {"material": {"enabled": True, "formats": ["glvis"]}}
    if fields:
        cfg["vis"]["material"]["fields"] = fields
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg))
    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, "1", str(executable), "--config", str(tmp_path / "run.yaml")],
                       capture_output=True, text=True, timeout=sim_timeout(300), cwd=tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]

    written = {f.name.split(".gf")[0]: f for f in (tmp_path / "out").rglob("*.gf.*")}
    assert set(written) == set(fields or MEDIUM)
    for name, f in written.items():
        values = np.array(f.read_text().split("Ordering:")[1].split()[1:], dtype=float)
        np.testing.assert_allclose(values, MEDIUM[name], rtol=1e-5)
