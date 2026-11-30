# SPDX-License-Identifier: GPL-3.0-or-later
"""An error raised as an exception during a run ends it with one clear line.

A model reader or coefficient that refuses its input throws, and nothing
above the setup caught it: the rank died in std::terminate with whatever the
runtime chose to print, and the others waited in a collective for the
launcher to notice. main() now catches it, names the rank and the reason,
and aborts the whole job. Checked with a Cartesian grid that lacks a column
the material needs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import yaml

from conftest import sim_timeout  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/visualization/2D/acoustic/config.yaml"


def test_a_refused_model_names_rank_and_reason(executable, tmp_path, mpi_cmd):
    cfg = yaml.safe_load(EXAMPLE.read_text())
    cfg["simulation"]["steps"] = 10
    cfg["simulation"]["directory"] = str(tmp_path / "out")
    cfg.pop("vis", None)
    cfg["material"] = {"type": "isotropic_acoustic", "format": "grid",
                       "file": str(tmp_path / "grid.txt")}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg))
    rows = [f"{x} {y} 1500" for x in (0, 500, 1000) for y in (0, 250, 500)]
    (tmp_path / "grid.txt").write_text("columns x y vp\n" + "\n".join(rows) + "\n")

    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, "2", str(executable), "--config",
                        str(tmp_path / "run.yaml")], capture_output=True, text=True,
                       timeout=sim_timeout(120), cwd=tmp_path)
    said = p.stdout + p.stderr
    assert p.returncode != 0, said[-2000:]
    assert "Error on rank 0:" in said and "no `rho` column" in said, said[-2000:]
