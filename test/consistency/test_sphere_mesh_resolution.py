# SPDX-License-Identifier: GPL-3.0-or-later
"""A mesh sphere_mesh calls resolved is resolved by the run's own measure.

sphere_mesh chose its lateral counts by the cell's nominal arc, r * width / n,
on the layering it planned against, and then re-counted the radial elements
to make them cubic. The run measures an element by the largest singular value
of its Jacobian and the slowest velocity at its GLL points
(SimulationFacade::CheckWavelengthSampling). On the regional example the two
disagreed: the plan was resolved and the run warned of 4.995 points per
wavelength against 5. The mesher now checks its counts by the run's measure.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import sim_timeout

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "regional"


def test_the_regional_example_is_resolved_as_the_run_measures_it(
        tmp_path, build_dir, find_binary, mpi_cmd):
    mesher = find_binary(build_dir, "sphere_mesh")
    semsws = find_binary(build_dir, "semsws")
    for name in ("1_chunk.mesh.yaml", "1_chunk.yaml"):
        shutil.copy(EXAMPLE / name, tmp_path / name)
    run = (tmp_path / "1_chunk.yaml").read_text()
    (tmp_path / "1_chunk.yaml").write_text(run.replace("steps: 20000", "steps: 2"))

    built = subprocess.run([str(mesher), "--config", "1_chunk.mesh.yaml"], cwd=tmp_path,
                           capture_output=True, text=True, timeout=sim_timeout(300))
    assert built.returncode == 0, built.stdout + built.stderr
    assert "NOT resolved" not in built.stdout, built.stdout[-3000:]

    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    ran = subprocess.run([*launch, "2", str(semsws), "--config", "1_chunk.yaml"],
                         cwd=tmp_path, capture_output=True, text=True,
                         timeout=sim_timeout(300))
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "Wavelength sampling insufficient" not in ran.stdout + ran.stderr, (
        ran.stdout[-3000:])
