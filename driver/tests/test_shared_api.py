# SPDX-License-Identifier: GPL-3.0-or-later
"""What semsws-fwi-driver takes from this package instead of keeping its own."""

from __future__ import annotations

import subprocess
from pathlib import Path

import h5py
import pytest
import yaml

from semsws_driver.core import preflight
from semsws_driver.core.layout import Layout
from semsws_driver.core.manifest import git_rev_for
from semsws_driver.core.run_config import RunConfig
from semsws_driver.core.template import dimension, render_shot_yaml, shot_config
from semsws_driver.io.observation import (  # noqa: F401  (imported by name there)
    Observation, Source, Station, merge_shots, read_records, shot_ids,
)
from semsws_driver.runner import binding_policy_from, placement


def _rc(**kw) -> RunConfig:
    return RunConfig.from_dict({"binary": "/x", "scheduler": "local", **kw})


def test_shot_ids_come_in_numeric_order(tmp_path: Path):
    p = tmp_path / "b.h5"
    with h5py.File(p, "w") as f:
        for k in ("7", "10000", "2"):
            f.create_group(f"shots/{k}")
    assert shot_ids(p) == [2, 7, 10000]
    with h5py.File(p, "w") as f:
        f.create_group("shots/first")
    with pytest.raises(ValueError, match="'first' is not"):
        shot_ids(p)
    with h5py.File(p, "w"):
        pass
    with pytest.raises(ValueError, match="no /shots"):
        shot_ids(p)


def test_report_affinity_comes_after_the_run_s_own_wrapper():
    rc = _rc(binding={"rank_wrapper": ["numactl", "-l"]})
    assert binding_policy_from(rc).rank_wrapper == ["numactl", "-l"]
    wrapped = binding_policy_from(rc, report_affinity=True).rank_wrapper
    assert wrapped[:2] == ["numactl", "-l"] and wrapped[2].endswith("report_affinity.sh")
    assert rc.binding.rank_wrapper == ["numactl", "-l"]      # the config's is not it
    assert len(binding_policy_from(_rc(), report_affinity=True).rank_wrapper) == 1


@pytest.mark.parametrize("mtype, extra, dim, fields, q", [
    ("isotropic_acoustic", {"vp": 1500}, 2, ["vp", "rho"], ["qinv_kappa"]),
    ("isotropic_elastic", {"vp": 1500, "vs": 800}, 3, ["vp", "vs", "rho"],
     ["qinv_kappa", "qinv_mu"]),
    ("anisotropic_elastic", {"parameterization": "thomsen", "vp0": 2, "epsilon": 0.1,
                             "vs0_file": "a.txt"}, 2,
     ["vp0", "vs0", "epsilon", "delta", "tilt", "rho"], ["qinv_kappa", "qinv_mu"]),
])
def test_material_override_names_every_file_of_the_medium(tmp_path, mtype, extra, dim,
                                                          fields, q):
    material = {"type": mtype, "format": "grid", "file": "m.txt", "rho": 1000, **extra,
                "attenuation": {"enabled": True, "n_units": 3, "qkappa": 50, "qmu": 30}}
    before = yaml.safe_dump(material)
    out = preflight.material_override(material, tmp_path, dim=dim)
    assert out["format"] == "adios2" and "file" not in out
    assert {k for k in out if k.endswith("_file")} == {f"{n}_file" for n in fields}
    assert out[f"{fields[0]}_file"] == str(tmp_path.resolve() / f"{fields[0]}.bp")
    atten = out["attenuation"]
    assert sorted(atten["files"]) == q and atten["n_units"] == 3
    assert "qkappa" not in atten and "qmu" not in atten
    assert yaml.safe_dump(material) == before


def test_prepare_mesh_partitions_when_the_ranks_need_it(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(preflight, "run_mesh_preflight",
                        lambda **kw: calls.append(kw) or {"type": "prepart_mfem"})
    layout = Layout.at(tmp_path)
    template = {"simulation": {"dimension": 3}, "mesh": {"type": "internal"}}
    assert preflight.prepare_mesh(template, _rc(), layout) is None
    assert preflight.prepare_mesh({"mesh": {"type": "prepart_mfem"}},
                                  _rc(ranks_per_shot=4), layout) is None
    assert not calls
    got = preflight.prepare_mesh(template, _rc(ranks_per_shot=4), layout)
    assert got == {"type": "prepart_mfem"} and calls[0]["dim"] == 3
    assert dimension({}) == 2


def test_shot_config_is_what_render_shot_yaml_writes(tmp_path):
    kw = dict(template={"run": {"x": 1}, "simulation": {"dt": 1.0e-3},
                        "mesh": {"type": "internal"}, "material": {"type": "a"}},
              shot_id=3, inputs_h5=tmp_path / "in.h5",
              mesh_override={"type": "prepart_mfem"}, output_directory=tmp_path)
    cfg = shot_config(**kw)
    out = render_shot_yaml(out_path=tmp_path / "d" / "c.yaml", **kw)
    assert yaml.safe_load(out.read_text()) == cfg and "run" not in cfg
    assert list(yaml.safe_load(out.read_text())) == list(cfg)


def test_git_rev_for_in_full(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t",
                        "-c", "user.email=t@t", *a], check=True, capture_output=True)
    git("init")
    git("commit", "--allow-empty", "-m", "x")
    full = git_rev_for(tmp_path / "f.py", short=False)
    assert len(full) == 40 and full.startswith(git_rev_for(tmp_path / "f.py"))


def test_placement_keeps_the_rank_as_printed():
    r, = placement.parse("[AFF] host=h rank=1 local=3 pid=9 aff=0-2,5 psr=7 gpu=-")
    assert (r.cpus, r.local, r.psr) == (frozenset({0, 1, 2, 5}), "3", "7")


def test_tools_get_a_slot_each_up_to_the_shots_at_once(tmp_path, monkeypatch):
    from semsws_driver.runner import launchers
    from semsws_driver.runner import tools
    from semsws_driver.runner.resources import Allocation
    monkeypatch.setattr(launchers, "detect_mpi", lambda *a, **k: "mpirun")
    monkeypatch.setattr(tools, "_resolve_allocation", lambda rc: Allocation(
        scheduler="local", nodes=["h0"], cpus_per_node=8, gpus_per_node=0,
        ranks_per_node=8))
    one = tools.tool_prefixes(_rc(), ranks=2, workdir=tmp_path / "t")
    assert [c.argv for c in one] == [tools.tool_prefix(_rc(), ranks=2,
                                                       workdir=tmp_path / "t").argv]
    three = tools.tool_prefixes(_rc(shots_per_job=3), ranks=2, workdir=tmp_path / "t")
    assert len(three) == 3 and three[0].argv == one[0].argv
    files = [a for c in three for a in c.argv if a.endswith("/rankfile")]
    cpus = [set(Path(f).read_text().split()) for f in files]
    assert len(set(files)) == 3 and len(set(map(frozenset, cpus))) == 3
    assert len(tools.tool_prefixes(_rc(shots_per_job=99), ranks=2,
                                   workdir=tmp_path / "t")) == 4
