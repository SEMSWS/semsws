# SPDX-License-Identifier: GPL-3.0-or-later
"""The gradient of a misfit whose stations sit on element faces.

A free-surface or sea-floor station is on an element face. The receiver
interpolates there, and its adjoint source is injected at the same point, so
the kernel is the gradient of this recording's misfit.
test/unit/adjoint_transpose_mpi_test.cpp holds the identity itself; this is
what it is for. The harness is test_visco_kernel_fd.py's elastic control with
the stations on the free surface, at element corners on it, and on faces inside
the mesh.

Observed data of zero make the misfit the synthetics' energy, which a travel
time does not change: the gradient is the small amplitude part alone, and shows
a misplaced station more than a data misfit does (see the numbers below).

The kernel is compared with a fourth-order difference (misfits at +-1 and +-1/2
of the bump). Measured off by:

    free surface, vs     4e-9
    free surface, vp     5e-6
    surface corner, vp   8e-6
    interior face, vs    3e-4
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_visco_kernel_fd as V  # noqa: E402
from sem_tools import tool_path as _tool  # noqa: E402

TOP = V.MESH_SIZE[1]
STATIONS = {
    "surface": {"R0001": (910.0, TOP), "R0002": (1290.0, TOP)},
    "corner": {"R0001": (937.5, TOP), "R0002": (1312.5, TOP)},
    "face": {"R0001": (910.0, 1750.0), "R0002": (1290.0, 1750.0)},
}
CASES = [("surface", "vs", (1000.0, 1800.0)), ("surface", "vp", (850.0, 1750.0)),
         ("corner", "vp", (850.0, 1750.0)), ("face", "vs", (800.0, 1500.0))]
# What the interior face case leaves of the difference's own fourth order.
RTOL = 5e-4


@pytest.mark.parametrize("where,param,centre", CASES,
                         ids=[f"{w}-{p}" for w, p, _ in CASES])
def test_kernel_matches_the_difference(tmp_path, monkeypatch, executable, mpi_cmd,
                                       device_type, fd_rtol_floor, where, param, centre):
    monkeypatch.setattr(V, "STATIONS", STATIONS[where])
    monkeypatch.setattr(V, "SRC_POS", (710.0, 1290.0))   # inside an element
    monkeypatch.setattr(V, "BUMP_CENTRE", centre)
    # Ten times the harness's: the response here is small (above), and the
    # fourth order takes the truncation out.
    monkeypatch.setattr(V, "BUMP_AMP", 30.0)
    bundle = tmp_path / "bundle.h5"
    V._write_bundle(bundle)

    def config(tag, delta, mode):
        model, kdir, odir = (tmp_path / f"{n}_{tag}" for n in ("m", "k", "o"))
        V._write_grid_model(model, delta, param=param)
        kdir.mkdir()
        odir.mkdir()
        path = V._config(tmp_path / f"c_{tag}.yaml", bundle, model, odir, kdir, mode,
                         False, device_type)
        cfg = yaml.safe_load(path.read_text())
        # A data weight here, so J and the kernel agree on it (test_acoustic_kernel_fd.py).
        cfg["inversion"]["adjoint_taper"] = {"enabled": True, "fraction": 0.05}
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        return path, kdir

    def run(tool, *args):
        V._launch(_tool(executable, tool), [str(a) for a in args], mpi_cmd, 1)

    cfg0, kdir = config("0", None, "inversion")
    run("semsws", "--config", cfg0)
    run("semsws_export_model", "--config", cfg0, "--output-dir", tmp_path / "e0")
    run("scale_field", "--input", tmp_path / "e0" / f"{param}.bp",
        "--output", tmp_path / "neg.bp", "--scale", -1)
    J = {}
    for s in (1.0, -1.0, 0.5, -0.5):
        cfg, k = config(f"{s:g}", s * V._bump(), "misfit_only")
        run("semsws", "--config", cfg)
        J[s] = V._misfit(k)
        if s == 1.0:
            run("semsws_export_model", "--config", cfg, "--output-dir", tmp_path / "ep")
    d1, d2 = 0.5 * (J[1.0] - J[-1.0]), J[0.5] - J[-0.5]
    fd = (4.0 * d2 - d1) / 3.0
    run("sum_kernels", "--config", cfg0, "--inputs",
        f"{tmp_path / 'ep' / (param + '.bp')},{tmp_path / 'neg.bp'}",
        "--output", tmp_path / "dm.bp")
    run("field_dot", "--config", cfg0, "--a", kdir / f"kernel_{param}_src000.bp",
        "--b", tmp_path / "dm.bp", "--output", tmp_path / "dot.txt")
    dot = V._dots(tmp_path / "dot.txt")["DOT_WEIGHTED"]
    print(f"\n{where} {param}: FD {fd:.6e} kernel {dot:.6e} off by {dot / fd - 1:+.2e}")
    assert abs(dot / fd - 1.0) < RTOL + fd_rtol_floor
