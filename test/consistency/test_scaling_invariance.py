# SPDX-License-Identifier: GPL-3.0-or-later
"""A run solved in scaled units records what an unscaled run records.

`simulation.scaling: auto` divides the mass, the moduli, the time step and the
sources by units taken from the run and multiplies the receivers back. Every
unit is a power of two, so each of those multiplications is exact, and a
conversion that was missed -- a receiver type left in scaled units, a source
divided twice, a time derivative given the wrong power of T -- shows up as a
factor of some power of two, not as noise.

It is not bit for bit over a whole run. Ahead of the front the field leaks one
element per step and falls by orders of magnitude per element, so long before
the wave arrives part of the mesh is below the smallest normal number (1e-308
in double, 1e-38 in single), where rounding is no longer relative and a scaled
value rounds differently from its unscaled twin. Flush-to-zero or not, that
reaches the receivers as a few units in the last place. So the comparison is
against the peak of each trace, at a
tolerance far below any power of two and far above that rounding.

In single precision that rounding is the run's own: on these cases the scaled
and the unscaled single-precision traces differ from a double-precision run by
the same 1e-4 to 1e-3 of the peak (worst on accelerations), and from each other
by up to 1.2e-3. Scaling neither helps nor hurts there -- rounding is relative
-- so the single tolerance is set just above that, still far below a factor of
two.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from conftest import sim_timeout  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coupling"))
from interface_tagging import name_the_interface  # noqa: E402

TEST = Path(__file__).resolve().parent.parent

# (case directory under test/, its config, receiver types to record, steps).
# The steps keep each run past the arrival at every station of the case. The
# coupled cases put stations on both sides, so the fluid's potential and the
# interface terms are checked along with the solid.
SOLID = ["DISP", "VEL", "ACC"]
CASES = [
    ("waveform/2D/elastic", "config.yaml", SOLID, 10000),
    ("waveform/2D/elastic_visco", "config.yaml", SOLID, 10000),
    ("waveform/2D/acoustic", "config.yaml", ["PS"], 10000),
    ("waveform/2D/acoustic_visco", "config.yaml", ["PS"], 10000),
    ("waveform/3D/elastic", "config.yaml", SOLID, 1500),
    ("coupling/specfem_2d_fluid_solid_oposite", "coupled.yaml", ["PS"] + SOLID, 4000),
    ("coupling/specfem_2d_fluid_solid_visco", "coupled.yaml", ["PS"] + SOLID, 4000),
]

RTOL = {"double": 1.0e-10, "single": 5.0e-3}


def _run(case: str, config: str, types: list[str], steps: int, scaling: str,
         workdir: Path, executable: Path, build_dir: Path, mpi_cmd: str,
         np_procs: int) -> Path:
    shutil.copytree(TEST / case, workdir, ignore=shutil.ignore_patterns("ref"))
    cfg_path = workdir / config
    if case.startswith("coupling/"):
        # The bundled benchmark meshes predate named interfaces.
        name_the_interface(workdir, build_dir, config)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["simulation"]["scaling"] = scaling
    cfg["simulation"]["steps"] = steps
    cfg["simulation"]["directory"] = str(workdir / "out")
    cfg["receivers"]["type"] = types
    cfg["receivers"].setdefault("output", {})["formats"] = ["ascii"]
    cfg.pop("vis", None)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    if shutil.which(mpi_cmd) is None:
        pytest.skip(f"{mpi_cmd!r} not on PATH")
    res = subprocess.run([mpi_cmd, "-np", str(np_procs), str(executable),
                          "--config", str(cfg_path)],
                         cwd=workdir, capture_output=True, text=True,
                         timeout=sim_timeout(1800))
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    return workdir / "out"


@pytest.mark.parametrize("case,config,types,steps", CASES,
                         ids=[c[0].split("/", 1)[1].replace("/", "_") for c in CASES])
def test_scaled_run_records_the_unscaled_traces(
        tmp_path, executable, build_dir, mpi_cmd, np_procs, solver_precision,
        case, config, types, steps):
    off = _run(case, config, types, steps, "off", tmp_path / "off",
               executable, build_dir, mpi_cmd, np_procs)
    auto = _run(case, config, types, steps, "auto", tmp_path / "auto",
                executable, build_dir, mpi_cmd, np_procs)

    # The coupled facade writes its summary beside the config.
    summary = next(p for p in (auto / "summary.txt", auto.parent / "summary.txt")
                   if p.exists()).read_text()
    assert "Scaling: auto" in summary, "the scaled run did not report its units"

    traces = sorted(p.name for p in off.iterdir()
                    if p.is_file() and p.suffix in (".d", ".v", ".a", ".p"))
    assert traces, f"no traces written in {off}"
    rtol = RTOL[solver_precision]
    for name in traces:
        a = np.loadtxt(off / name)
        b = np.loadtxt(auto / name)
        assert np.array_equal(a[:, 0], b[:, 0]), f"{name}: time axis differs"
        peak = np.abs(a[:, 1]).max()
        assert peak > 0.0, f"{name}: nothing arrived; the run is too short"
        err = np.abs(a[:, 1] - b[:, 1]).max() / peak
        assert err <= rtol, f"{name}: scaled differs by {err:.3e} of the peak"
