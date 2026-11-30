# SPDX-License-Identifier: GPL-3.0-or-later
"""GLVis output is written in MFEM's parallel format, one file per rank.

Each rank writes its own piece, suffixed with its rank, which is
what `glvis -np <ranks> -m mesh -g p_NNNNNN.gf` reads. Checked on the 2D
visualization example, shortened, at three ranks: every rank's mesh and
field files are there, and each field file is an MFEM grid function.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/visualization/2D/acoustic/config.yaml"
NP = 3


def test_one_file_per_rank(executable, tmp_path, mpi_cmd):
    cfg = yaml.safe_load(EXAMPLE.read_text())
    cfg["simulation"]["steps"] = 200
    cfg["simulation"]["directory"] = str(tmp_path / "out")
    wf = cfg["vis"]["wavefield"]
    wf["interval"] = 100
    wf["formats"] = ["glvis"]
    for key in ("material", "mesh"):
        cfg["vis"][key]["enabled"] = False
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(cfg))

    launch = ["srun", "-n"] if mpi_cmd == "srun" else [mpi_cmd, "-np"]
    p = subprocess.run([*launch, str(NP), str(executable), "--config",
                        str(tmp_path / "run.yaml")], capture_output=True, text=True,
                       timeout=sim_timeout(300), cwd=tmp_path)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]

    glvis = tmp_path / "out" / "vis" / "wavefield" / "glvis"
    for r in range(NP):
        assert (glvis / f"mesh.{r:06d}").stat().st_size > 0
        for step in (100, 200):
            # <field>_<shot>_<step>.gf.<rank>: the run carries a shot id, and
            # asks for PS alone.
            files = list(glvis.glob(f"*_{step:06d}.gf.{r:06d}"))
            assert len(files) == 1, sorted(p.name for p in glvis.iterdir())
            assert files[0].name.startswith("p_"), files[0]
            assert files[0].read_text().startswith("FiniteElementSpace"), files[0]
    # Nothing in a single-file layout.
    assert not (glvis / "mesh.mesh").exists()
    assert not list(glvis.glob("*.gf"))
