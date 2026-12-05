# SPDX-License-Identifier: GPL-3.0-or-later
"""semsws-driver doctor on this machine."""

from __future__ import annotations

import os
import shutil

import pytest
import yaml

from semsws_driver.cli.main import main


def _config(tmp_path, **run):
    p = tmp_path / "run.yaml"
    p.write_text(yaml.safe_dump({"run": {"binary": "/bin/true", "scheduler": "local",
                                         "ranks_per_shot": 2, "shots_per_job": 2, **run}}))
    return p


def test_report_names_the_launch_without_running_anything(tmp_path, capsys):
    rc = main(["doctor", "--config", str(_config(tmp_path)), "--workdir", str(tmp_path / "w")])
    out = capsys.readouterr().out
    assert rc == 0
    for line in ("scheduler", "launcher", "site env", "slots", "shot 0", "a tool"):
        assert line in out
    assert "/bin/true -config" in out


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="no MPI on PATH")
# The probe checks where this machine puts each rank, not the code: on a
# shared hosted runner the CPU layout changes from one VM to the next, and
# 12-05 it put one rank of each slot off its CPUs where 11-30 had not.
@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true",
                    reason="placement is the machine's; run doctor --probe on the one in use")
def test_probe_passes_on_this_machine(tmp_path, capsys):
    rc = main(["doctor", "--config", str(_config(tmp_path)), "--workdir", str(tmp_path / "w"),
               "--probe"])
    out = capsys.readouterr().out
    assert "PROBE PASS" in out, out
    assert rc == 0
