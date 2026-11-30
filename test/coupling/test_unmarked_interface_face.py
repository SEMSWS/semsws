# SPDX-License-Identifier: GPL-3.0-or-later
"""A seam the mesh marks only part of has to be refused, not half-coupled.

`DetectInterfaceAttributes` asks the mesh which boundary the interface is and
refuses a mesh that does not say -- but only that the attributes it *does* name
are carried through the cut by both submeshes. Whether they cover the seam was
never asked. Every walk over interface faces is gated on the boundary attribute
being one of the named ones, so a parent face with a fluid element on one side
and a solid element on the other and no `fluid_solid` boundary element is
dropped by all three: the local exchange, the remote-fluid walk and the
remote-solid walk.

Nothing then couples across it. The fluid sees a free surface where it should
see the solid pushing back, the solid sees a traction-free face, and the run
completes and writes seismograms -- the failure mode this repository keeps
producing, where the answer is wrong and the exit status is zero.

A mesher-built mesh marks its whole seam, so the case has to be constructed:
this takes one, deletes a single boundary element from the marked run, and
asserts the solver refuses. Deleting one of six is deliberate -- the mesh still
names `fluid_solid`, the attribute is still on both sides of the cut, and every
check that existed before still passes.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import pytest

from mesher_probe import fluid_over_solid
from conftest import solver_argv, sim_timeout  # noqa: E402

FLUID_ATTR, SOLID_ATTR = 1, 2


def _read_sections(text: str) -> tuple[list[str], int, int]:
    """The mesh as lines, plus the bounds of its `boundary` element list."""
    lines = text.splitlines()
    start = lines.index("boundary")
    count = int(lines[start + 1])
    return lines, start, count


def _interface_attribute(text: str) -> int:
    """The single attribute the mesh names `fluid_solid`."""
    lines = text.splitlines()
    at = lines.index('"fluid_solid"')
    n = int(lines[at + 1])
    assert n == 1, f"expected one fluid_solid attribute, the mesh names {n}"
    return int(lines[at + 2].split()[0])


def _drop_one_interface_face(mesh: Path, out: Path) -> tuple[int, int]:
    """Copy `mesh` to `out` with one interface boundary element removed.

    Returns (attribute, how many the mesh had), so the test can say the seam
    was really marked to begin with.
    """
    text = mesh.read_text()
    attr = _interface_attribute(text)
    lines, start, count = _read_sections(text)

    body = lines[start + 2:start + 2 + count]
    marked = [i for i, ln in enumerate(body)
              if ln.split() and int(ln.split()[0]) == attr]
    assert len(marked) >= 2, (
        f"the mesh marks {len(marked)} face(s) with attribute {attr}; dropping "
        f"one has to leave a seam that is still partly marked"
    )

    del body[marked[0]]
    lines[start + 1] = str(count - 1)
    lines[start + 2:start + 2 + count] = body
    out.write_text("\n".join(lines) + "\n")
    return attr, len(marked)


def _config(work: Path, mesh_name: str, name: str) -> Path:
    text = textwrap.dedent(f"""\
        name: "{name}"
        simulation:
          dimension: 2
          order: 2
          dt: 0.0005
          steps: 2
          cfl_factor: 0.3
          directory: "./out_{name}"
          log_interval: 100000
        mesh:
          type: external
          file: {mesh_name}
          max_freq: 10.0
          ppw: 2.0
        material:
          type: coupled
          fluid:
            attribute: {FLUID_ATTR}
            type: isotropic_acoustic
            format: constant
            vp: 1500.0
            rho: 1000.0
          solid:
            attribute: {SOLID_ATTR}
            type: isotropic_elastic
            format: constant
            vp: 3000.0
            vs: 1732.0
            rho: 2500.0
        boundary:
          absorbing:
            sides: []
            thickness: 0.0
            alpha: 0.0
          dirichlet: []
        sources:
          list:
            - id: 1
              name: "fluid-pressure"
              type: "pressure"
              location: [300.0, 50.0]
              wavelet:
                type: ricker
                frequency: 10.0
                delay: 0.1
                amplitude: 1.0
        receivers:
          output:
            formats:
              - ascii
            filename: "rcv_{name}"
          type: [PS]
          list:
            - name: "R01"
              location: [300.0, 75.0]
        device:
          type: cpu
    """)
    path = work / f"{name}.yaml"
    path.write_text(text)
    return path


def _run(executable: Path, cfg: Path) -> subprocess.CompletedProcess:
    return subprocess.run(solver_argv(executable, "--config", cfg),
                          capture_output=True, text=True, timeout=sim_timeout(300),
                          cwd=cfg.parent)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory, build_dir) -> tuple[Path, Path, Path, int, int]:
    work = tmp_path_factory.mktemp("unmarked_interface")
    whole = fluid_over_solid(build_dir, work, "whole",
                             lx=600, ly=None, lz=200, nx=6, ny=None,
                             nz_half=2)
    holed = work / "holed.mesh"
    attr, marked = _drop_one_interface_face(whole, holed)
    (work / f"out_whole").mkdir(exist_ok=True)
    (work / f"out_holed").mkdir(exist_ok=True)
    return work, whole, holed, attr, marked


def test_the_whole_seam_runs(executable: Path, meshes):
    """The control. Without it, the refusal below could be about anything."""
    work, whole, _holed, attr, marked = meshes
    cfg = _config(work, whole.name, "whole")
    res = _run(executable, cfg)
    print(f"fluid_solid is attribute {attr} on {marked} faces; "
          f"whole mesh exited {res.returncode}")
    assert res.returncode == 0, (
        f"the fully marked mesh must run:\n{res.stdout[-3000:]}\n"
        f"{res.stderr[-2000:]}"
    )


def test_one_unmarked_face_is_refused(executable: Path, meshes):
    work, _whole, holed, attr, marked = meshes
    cfg = _config(work, holed.name, "holed")
    res = _run(executable, cfg)
    text = res.stdout + res.stderr
    print(text[-2000:])

    assert res.returncode != 0, (
        f"a mesh marking {marked - 1} of {marked} interface faces ran to "
        f"completion; the unmarked one was left uncoupled and nothing said so"
    )
    # And the message has to be about the seam, not a downstream symptom.
    assert "uncoupled" in text or "interface_attributes" in text, (
        f"the refusal does not name what is wrong:\n{text[-2000:]}"
    )
