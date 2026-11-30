# SPDX-License-Identifier: GPL-3.0-or-later
"""A gn_hvp run writes the Gauss-Newton product and its misfit, nothing more.

A truncated Gauss-Newton step takes one such run per shot and CG iteration and
reads its kernels alone; the pseudo-Hessian it also accumulated (the
background's, which the gradient's own run has) and the background and Born
traces were deleted unread. `inversion.gn_hvp_diagnostics: true` writes them
for a check. Product and misfit are the same either way: exactly on the CPU.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_gn_hvp_elastic_2d as E  # noqa: E402
from conftest import sim_timeout  # noqa: E402


@pytest.mark.parametrize("misfit", ["l2_waveform", "cc_pair"])
def test_the_product_does_not_depend_on_the_diagnostics(
        tmp_path, monkeypatch, build_dir, find_binary, mpi_cmd, misfit):
    # Long enough for the direct wave to pass the nearer stations.
    monkeypatch.setattr(E, "NT", 2400)

    def run(tool, *args, cwd):
        p = subprocess.run([mpi_cmd, "-np", "2", str(find_binary(build_dir, tool)),
                            *map(str, args)], capture_output=True, text=True,
                           timeout=sim_timeout(300), cwd=cwd)
        assert p.returncode == 0, f"{tool} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"

    def case(name, **kw):
        d = tmp_path / name
        (d / "out").mkdir(parents=True)
        E._bundle(d / "bundle.h5", None, misfit)
        E._yaml(d / "run.yaml", kernel_dir=d / "k", misfit=misfit, **kw)
        return d

    pert = case("pert", mode="forward", scale=E.PERT)
    run("semsws_export_model", "-config", pert / "run.yaml", "-out", pert / "bp", cwd=pert)
    dirs = {}
    for diagnostics in (False, True):
        d = case(f"hvp_{diagnostics}", mode="gn_hvp", scale=1.0,
                 born=(pert / "bp" / "vp.bp", pert / "bp" / "vs.bp"))
        cfg = yaml.safe_load((d / "run.yaml").read_text())
        cfg["inversion"]["gn_hvp_diagnostics"] = diagnostics
        (d / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        run("semsws", "--config", d / "run.yaml", cwd=d)
        dirs[diagnostics] = d / "k"

    def names(k, pattern):
        return sorted(p.name for p in k.glob(pattern))

    for pattern in ("hessian_*.bp", "synthetic*.h5", "born*.h5"):
        assert names(dirs[True], pattern), f"the diagnostics wrote no {pattern}"
        assert not names(dirs[False], pattern)
    kernels = names(dirs[True], "kernel_*.bp")
    assert kernels and names(dirs[False], "kernel_*.bp") == kernels
    for name in kernels:
        a, b = (sorted((dirs[x] / name).glob("data.*")) for x in (False, True))
        assert a and [p.read_bytes() for p in a] == [p.read_bytes() for p in b], name
    for f in ("misfit_shot0000.txt", "misfit_l2_shot0000.txt"):
        assert (dirs[False] / f).read_bytes() == (dirs[True] / f).read_bytes()
        assert float((dirs[False] / "misfit_shot0000.txt").read_text()) > 0.0
