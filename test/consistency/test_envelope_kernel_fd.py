# SPDX-License-Identifier: GPL-3.0-or-later
"""envelope kernels against finite differences on the single-physics
inversion, acoustic (vp, PS) and elastic (vs, DISP), plain and normalised.

The harness is test_vanrossum_kernel_fd.py's: the 2D models and bumps of
test_acoustic_kernel_fd.py and test_visco_kernel_fd.py, observed data that
are the starting model's own synthetic delayed by 6 ms and scaled by 0.8 (so
the envelopes differ in time and size), two tapered windows of weight, and
`energy_floor_rel: 1e-4`, which keeps the elastic stations' round-off
horizontal components out of J. The normalised misfit cancels the 0.8 and
sees the delay alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_acoustic_kernel_fd as A  # noqa: E402
import test_visco_kernel_fd as V  # noqa: E402
import test_vanrossum_kernel_fd as VR  # noqa: E402


@pytest.mark.parametrize("kind", ["acoustic", "elastic"])
@pytest.mark.parametrize("normalize", [False, True], ids=["plain", "normalized"])
def test_envelope_kernel(tmp_path, executable, mpi_cmd, device_type, fd_bump_scale,
                         fd_rtol_floor, kind, normalize):
    VR.EXE[0], VR.MPI[0] = executable, mpi_cmd
    mod, param = (A, "vp") if kind == "acoustic" else (V, "vs")
    inversion = {"misfit_type": "envelope", "envelope_normalize": normalize,
                 "energy_floor_rel": 1.0e-4}
    scale = min(fd_bump_scale, VR.ELASTIC_BUMP_CAP) if kind == "elastic" else fd_bump_scale
    fd, dot, j0 = VR._probe(mod, kind, param, tmp_path, device_type, inversion, scale)
    ratio = fd / dot
    print(f"\nenvelope {kind} {param} normalize={normalize}: "
          f"FD={fd:+.6e} kernel={dot:+.6e} ratio={ratio:.6f} J0={j0:.6e}")
    assert j0 > 0.0
    assert abs(fd) > 1e-9 * j0, "perturbation too small to measure"
    assert abs(ratio - 1.0) < mod.RTOL + fd_rtol_floor
