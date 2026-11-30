# SPDX-License-Identifier: GPL-3.0-or-later
"""The absorbing boundary has to absorb -- on whatever device the run uses.

The sponge is a per-step multiply by a taper the operator builds once, and
nothing in the run reports whether that taper holds the values it was given.
A taper of 1.0 everywhere is a sponge that costs a multiply a step and damps
nothing: the run finishes, the waveform looks like a waveform, and the energy
simply never leaves the box.

That is what a GPU run did. `SetupCerjanTaper` allocated a ParGridFunction --
which MFEM constructs with UseDevice on -- set it to 1.0 (landing on the
device), wrote the taper values through `operator()` (a raw host pointer the
memory manager never hears about), and then called `KeepMinOnSharedDofs`,
whose first act is `HostReadWrite()`: the device's 1.0s copied back over the
values just written. On the CPU every one of those accesses is the same
buffer, so the whole thing is invisible there.

Measured on the ES benchmark before the fix, over the last quarter of an
8000-sample record: the CPU decayed from 6.1e-7 at the peak to 7.9e-9, and
the GPU sat at 1.0e-5, flat to the end. Observed data generated on the device
carried reflections no model update could remove, and the inversions built on
it did not converge.

So the property is asserted directly, in the only terms that do not depend on
the implementation: run long enough for the wave to reach the boundary and
leave, and require that what is left is small against what passed through.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

SX, SZ = 4000.0, 2000.0
VP, RHO = 3000.0, 2500.0
F0 = 10.0
ORDER = 4
NX, NZ = 40, 20
DT = 2.0e-4
# 2.4 s. The box's longest path is about 4.5 km, so 1.5 s covers the direct
# arrival and every first reflection; the tail is what the sponge is judged on.
NT = 12000

SRC = (2000.0, -400.0)
RECV = (2600.0, -400.0)
SPONGE = 400.0


def _config(out_dir: Path, device: str) -> dict:
    return {
        "name": "sponge absorbs",
        "simulation": {"dimension": 2, "order": ORDER, "steps": NT, "dt": DT,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": {"type": "internal",
                 "origin": [0.0, -SZ], "size": [SX, SZ],
                 "elements": [NX, NZ],
                 "max_freq": 1.5 * F0, "ppw": 3.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": VP, "rho": RHO},
        # Absorbing on three sides, Dirichlet on the free surface: the only way
        # out of the box is through the sponge.
        "boundary": {
            "absorbing": {"sides": ["left", "right", "bottom"],
                          "thickness": SPONGE, "alpha": 9},
            "dirichlet": ["top"],
        },
        "device": {"type": device},
        "sources": {"list": [{
            "type": "pressure",
            "location": list(SRC),
            "wavelet": {"type": "ricker", "frequency": F0,
                        "delay": 0.15, "amplitude": 1.0},
        }]},
        "receivers": {
            "output": {"formats": ["ascii"], "filename": "seismograms"},
            "type": ["PS"],
            "list": [{"name": "R01", "location": list(RECV)}],
        },
    }


def _trace(out_dir: Path) -> list[float]:
    hits = sorted(out_dir.rglob("*R01*"))
    if not hits:
        pytest.fail(f"no receiver output under {out_dir}")
    rows = []
    for line in hits[-1].read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(float(line.split()[-1]))
    assert rows, f"{hits[-1]} held no samples"
    return rows


def test_the_sponge_empties_the_box(executable, tmp_path, device_type,
                                    mpi_cmd, np_procs):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cfg = tmp_path / "sponge.yaml"
    cfg.write_text(yaml.safe_dump(_config(out_dir, device_type),
                                  sort_keys=False))

    res = subprocess.run(
        [mpi_cmd, "-np", str(np_procs), str(executable), "--config", str(cfg)],
        capture_output=True, text=True, timeout=sim_timeout(1800))
    if res.returncode != 0:
        pytest.fail(f"solver failed:\n{res.stdout[-4000:]}\n{res.stderr[-4000:]}")

    tr = _trace(out_dir)
    n = len(tr)
    peak = max(abs(v) for v in tr)
    assert peak > 0.0, "the record is all zero; the source never fired"
    tail = max(abs(v) for v in tr[3 * n // 4:])

    # A working sponge leaves the last quarter two orders of magnitude below
    # the peak -- the CPU measured 1.3e-2 of it. A taper stuck at 1.0 leaves
    # the box full and the ratio near 1; the GPU measured 1.1 before the fix.
    # 0.1 sits an order of magnitude clear of both.
    assert tail / peak < 0.1, (
        f"the last quarter of the record holds {tail / peak:.3f} of the peak "
        f"on device={device_type}: the wave is still in the box, so the "
        f"absorbing boundary is not absorbing")
