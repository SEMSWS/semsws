# SPDX-License-Identifier: GPL-3.0-or-later
"""Every written source carries its own position.

`ForwardSimulation::Run` replaces each written source's position with where the
source was actually placed, because a config's vertical coordinate can be an
offset and the file has to say where the source ended up. It pairs the two
sides by index and nothing else:

    src_entries[i].position <- sources_->GetSource(i)->Position()

That is only right while both sides register in the same order. They did not.
`BuildEntries` walks forces, then pressures, then moment tensors;
`PointSourceCollection::FromConfigAcoustic` walked pressures, then forces, then
moment tensors. So an acoustic run carrying more than one kind of source wrote
each position onto a different source.

Measured before the fix, a 2D acoustic run with a pressure at x=200 and a force
at x=800:

    S0001  type=pressure  position=[800, 300]
    S0002  type=force     position=[200, 400]

Exactly swapped. Nothing failed: the run completed, the waveforms were right --
the sources themselves were in the right places -- and only the file describing
them was wrong. A bundle written by that run puts the sources back in the wrong
positions on the next read.

An acoustic medium now takes pressures only (a force or a moment tensor is
refused), so the runs of more than one kind are elastic: a force and a moment
tensor, which keeps the walks in agreement.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import solver_argv, sim_timeout  # noqa: E402

h5py = pytest.importorskip("h5py")

#: Far enough apart that a swap cannot be read as a nudge onto an element edge.
TENSOR_AT_2D = [200.0, 400.0]
FORCE_AT_2D = [800.0, 300.0]

TENSOR_AT_3D = [200.0, 300.0, 400.0]
FORCE_AT_3D = [800.0, 700.0, 300.0]


def _wavelet() -> dict:
    return {"type": "ricker", "frequency": 20.0, "delay": 0.06, "amplitude": 1.0}


def _sources(dim: int) -> dict:
    """A moment tensor and a force, listed tensor first.

    The list order is the third order in play, and deliberately matches
    neither walk: what the file says has to follow the source, not the
    position in any of the three lists.
    """
    tensor_at = TENSOR_AT_2D if dim == 2 else TENSOR_AT_3D
    force_at = FORCE_AT_2D if dim == 2 else FORCE_AT_3D
    direction = [0.0, 1.0] if dim == 2 else [0.0, 0.0, 1.0]
    moment = {f"M{a}{b}": 1.0 + (a == b) for i, a in enumerate("xyz"[:dim])
              for b in "xyz"[i:dim]}
    return {
        "shot_id": 1,
        "list": [
            {"type": "moment_tensor", "location": tensor_at, "moment_tensor": moment,
             "wavelet": _wavelet()},
            {"type": "force", "location": force_at, "direction": direction,
             "wavelet": _wavelet()},
        ],
    }


def _config(out_dir: Path, dim: int) -> dict:
    if dim == 2:
        mesh = {"type": "internal", "origin": [0.0, 0.0], "size": [1000.0, 500.0],
                "elements": [20, 10], "max_freq": 25.0, "ppw": 3.0}
        station = [500.0, 250.0]
    else:
        mesh = {"type": "internal", "origin": [0.0, 0.0, 0.0],
                "size": [1000.0, 1000.0, 500.0], "elements": [8, 8, 4],
                "max_freq": 25.0, "ppw": 3.0}
        station = [500.0, 500.0, 250.0]

    return {
        "name": f"source write order {dim}D",
        "simulation": {"dimension": dim, "order": 3, "steps": 20, "dt": 2.0e-4,
                       "directory": str(out_dir), "log_interval": 100000},
        "mesh": mesh,
        "material": {"type": "isotropic_elastic", "format": "constant",
                     "vp": 3000.0, "vs": 1800.0, "rho": 2500.0,
                     "attenuation": {"enabled": False}},
        "boundary": {"absorbing": {"sides": [], "thickness": 100.0,
                                   "alpha": 0.007}, "dirichlet": []},
        "device": {"type": "cpu"},
        "sources": _sources(dim),
        "receivers": {"output": {"formats": ["hdf5"], "filename": "seis"},
                      "type": ["DISP"],
                      "list": [{"name": "R01", "location": station}]},
    }


def _run(exe: Path, work: Path, tag: str, cfg: dict) -> None:
    out = Path(cfg["simulation"]["directory"])
    out.mkdir(parents=True, exist_ok=True)
    path = work / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    res = subprocess.run(solver_argv(exe.resolve(), "--config", path),
                         capture_output=True, text=True, timeout=sim_timeout(900), cwd=work)
    assert res.returncode == 0, res.stdout[-2500:] + res.stderr[-2500:]


def _written_positions(out_dir: Path) -> dict[str, list[float]]:
    """{source type: position it was written with}."""
    hits = sorted(out_dir.rglob("seis*.h5"))
    assert hits, f"no HDF5 output under {out_dir}"
    with h5py.File(hits[-1], "r") as f:
        shot = f["shots"][sorted(f["shots"].keys())[0]]
        out = {}
        for name in shot["sources"]:
            s = shot["sources"][name]
            out[s.attrs["type"].decode()
                if isinstance(s.attrs["type"], bytes)
                else str(s.attrs["type"])] = [float(v) for v in s.attrs["placed_position"]]
        return out


@pytest.mark.parametrize("dim", [2, 3])
def test_each_source_is_written_with_its_own_position(
        executable, tmp_path_factory, dim):
    work = tmp_path_factory.mktemp(f"source_write_order_{dim}d")
    out = work / "run"
    _run(executable, work, "run", _config(out, dim))

    written = _written_positions(out)
    assert set(written) == {"moment_tensor", "force"}, written

    expect_tensor = TENSOR_AT_2D if dim == 2 else TENSOR_AT_3D
    expect_force = FORCE_AT_2D if dim == 2 else FORCE_AT_3D

    # Placement can nudge a source off an element boundary by up to a
    # centimetre; a swap moves it by hundreds of metres.
    for got, want, what in ((written["moment_tensor"], expect_tensor, "moment_tensor"),
                            (written["force"], expect_force, "force")):
        for d, (g, w) in enumerate(zip(got, want)):
            assert abs(g - w) < 1.0, (
                f"{what} was written at {got}, config asked for {want} "
                f"(axis {d}); the other source is at "
                f"{expect_force if what == 'moment_tensor' else expect_tensor}")
