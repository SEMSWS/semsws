# SPDX-License-Identifier: GPL-3.0-or-later
"""A coupled run on a `partition_method: metis_coupled` mesh is the same run.

The method decides which rank an element is on and nothing else, so the traces
of a small box match those of the default partition, and of one rank, to
rounding -- read by the solver itself, and through partition_mesh's files. Four
ranks: the default partition of this box leaves a rank with little of one phase
and cuts the interface, metis_coupled does neither.
"""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conftest import launcher_argv, sim_timeout, solver_argv  # noqa: E402
from mesher_probe import fluid_over_solid

NP = 4


@pytest.fixture(scope="module")
def mesh(build_dir, tmp_path_factory) -> Path:
    return fluid_over_solid(build_dir, tmp_path_factory.mktemp("metis_coupled_mesh"), "box",
                            lx=600.0, ly=300.0, lz=600.0, nx=6, ny=3, nz_half=3)


def _run(exe: Path, work: Path, mesh_block: str, np_: int) -> tuple[dict, str]:
    work.mkdir()
    cfg = work / "run.yaml"
    cfg.write_text(textwrap.dedent("""\
        simulation: {dimension: 3, order: 3, dt: 4.0e-4, steps: 600, directory: ./out}
        mesh: {%s, max_freq: 8.0, ppw: 3.0}
        material:
          type: coupled
          fluid: {attribute: 1, type: isotropic_acoustic, format: constant, vp: 1500.0, rho: 1000.0}
          solid: {attribute: 2, type: isotropic_elastic, format: constant,
                  vp: 3000.0, vs: 1700.0, rho: 2400.0}
        boundary: {}
        sources:
          list:
          - {type: force, location: [290.0, 160.0, 420.0], direction: [0.2, 0.1, -1.0],
             wavelet: {type: ricker, frequency: 8.0, delay: 0.08, amplitude: 1.0e9}}
        receivers:
          type: [PS, DISP]
          output: {formats: [ascii], filename: seis}
          list:
          - {name: F, location: [330.0, 130.0, 120.0]}
          - {name: S, location: [210.0, 170.0, 480.0]}
        device: {type: cpu}
        """) % mesh_block)
    res = subprocess.run([*launcher_argv(np_), str(exe), "--config", str(cfg)],
                         capture_output=True, text=True, timeout=sim_timeout(600), cwd=work)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    traces = {p.name: np.loadtxt(p)[:, 1] for p in sorted((work / "out").rglob("[FS]_*"))
              if p.is_file()}
    assert len(traces) >= 4, sorted(traces)
    return traces, res.stdout + res.stderr


def _worst(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    for name in a:
        assert np.abs(a[name]).max() > 0.0, f"{name} is silent"
    return max(float(np.abs(a[n] - b[n]).max() / np.abs(a[n]).max()) for n in a)


def test_the_traces_do_not_depend_on_the_partition(
        executable, build_dir, find_binary, mesh, tmp_path, precision_rtol) -> None:
    external = f"type: external, file: {mesh}"
    one, _ = _run(executable, tmp_path / "one", external, 1)
    metis, _ = _run(executable, tmp_path / "metis", external, NP)
    coupled, said = _run(executable, tmp_path / "coupled",
                         external + ", partition_method: metis_coupled", NP)
    assert "was not used" not in said, said[-2000:]

    parts = tmp_path / "parts"
    res = subprocess.run(solver_argv(find_binary(build_dir, "partition_mesh"), "-n", NP,
                          "-p", "metis_coupled", "--fluid-attributes", "1",
                          mesh, parts),
                         capture_output=True, text=True, timeout=sim_timeout(120))
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert "interface faces split 0 of 18" in res.stdout, res.stdout[-2000:]
    files, _ = _run(executable, tmp_path / "files",
                    f"type: prepart_mfem, prepart_mfem: {{directory: {parts}, n_parts: {NP}}}",
                    NP)

    worst = {"metis": _worst(one, metis), "metis_coupled": _worst(one, coupled),
             "partition_mesh": _worst(one, files)}
    print("\nworst difference from one rank:", {k: f"{v:.2e}" for k, v in worst.items()})
    for name, w in worst.items():
        assert w < precision_rtol(1.0e-9), f"{name}: traces differ by {w:.2e}"
    assert all(np.array_equal(coupled[n], files[n]) for n in coupled), (
        "the solver and partition_mesh made two different partitions")


def test_a_method_and_its_attributes_go_together(build_dir, find_binary, mesh, tmp_path) -> None:
    for args, why in ((["-p", "metis_coupled"], "--fluid-attributes"),
                      (["-p", "metis", "--fluid-attributes", "1"], "--fluid-attributes"),
                      (["-p", "metis_couple"], "metis_couple")):
        res = subprocess.run(solver_argv(find_binary(build_dir, "partition_mesh"), "-n", 2, *args,
                                         mesh, tmp_path / "parts"),
                             capture_output=True, text=True, timeout=sim_timeout(60))
        assert res.returncode != 0
        assert why in res.stdout + res.stderr
