# SPDX-License-Identifier: GPL-3.0-or-later
"""A source on an element face ends up inside one element, the same one on
every rank count.

The chunk of test_zne_observed.py has an even number of elements along each
side, so its centre is an element corner, and its elements are curved and
turned away from x, y, z.

Inside an element is not enough. All four elements at the corner contain the
point, the finder returns one of them, and which depends on the partition; on
a coarse mesh the sides' point sources radiate traces per cents apart. Such a
source is looked up a small step off the corner along a fixed direction, which
lies in one element only.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_zne_observed as Z  # noqa: E402

# PointSourceCollection::Setup: what counts as on a face.
BOUNDARY_TOL = {"double": 1e-6, "single": 1e-4}


def _corner_config(mesh_file: Path, out: Path, steps: int) -> dict:
    cfg = Z._config(mesh_file, out)
    cfg["simulation"]["steps"] = steps
    src = cfg["sources"]["list"][0]
    src["latitude"], src["longitude"] = (Z.MESH["mesh"]["cubed_sphere"]["latitude"],
                                         Z.MESH["mesh"]["cubed_sphere"]["longitude"])
    cfg["receivers"] = {"output": {"formats": ["hdf5"], "filename": "seis"},
                        "type": ["VEL"], "list": [
        {"name": n, "latitude": la, "longitude": lo, "depth": 0.0}
        for n, la, lo in Z.STATIONS]}
    return cfg


def test_a_source_at_an_element_corner_ends_inside_its_element(
        tmp_path, executable, build_dir, solver_precision):
    mesh_file = Z._mesh(build_dir, tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    cfg = _corner_config(mesh_file, out, 2)
    res = Z._run(executable, cfg, tmp_path, "corner")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    m = re.search(r"Source \d+: owner_rank=\d+, elem=\d+, ref=\(([^)]*)\)", res.stdout)
    assert m, f"no source placement in the log:\n{res.stdout[-3000:]}"
    ref = [float(x) for x in m.group(1).split(",")]
    print(f"\nsource reference position {ref}")
    tol = BOUNDARY_TOL[solver_precision]
    for r in ref:
        assert tol <= r <= 1.0 - tol, f"the source is on a face of its element: ref {ref}"


def test_a_source_at_an_element_corner_does_not_depend_on_the_rank_count(
        tmp_path, executable, build_dir, mpi_cmd, same_answer_rtol):
    mesh_file = Z._mesh(build_dir, tmp_path)
    traces = {}
    for n in (1, 4):
        out = tmp_path / f"out{n}"
        out.mkdir()
        cfg = tmp_path / f"np{n}.yaml"
        cfg.write_text(yaml.safe_dump(_corner_config(mesh_file, out, 400), sort_keys=False))
        res = subprocess.run([mpi_cmd, "-np", str(n), str(executable), "--config", str(cfg)],
                             capture_output=True, text=True, timeout=sim_timeout(1800),
                             cwd=tmp_path)
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        traces[n] = Z._traces(sorted(out.rglob("seis*.h5"))[-1])
    peak = max(float(np.abs(t).max()) for t, _ in traces[1].values())
    worst = max(float(np.abs(traces[1][k][0] - traces[4][k][0]).max()) for k in traces[1])
    print(f"\n1 rank against 4: {worst / peak:.3e} of the peak")
    # The same element on both. What is left: the sums run in another order,
    # and in single the surface the depth is measured from is found 0.5 m
    # apart (a float's resolution at the Earth's radius), which moves the
    # source with it -- 1.7e-4 of the peak, against 0.94 for the other element.
    assert worst <= 100.0 * same_answer_rtol * peak
