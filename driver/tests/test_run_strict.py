# SPDX-License-Identifier: GPL-3.0-or-later
"""A `run:` block says what it means or is refused, and what it says reaches
every launch."""

from __future__ import annotations

import subprocess

import pytest

from semsws_driver.core import doctor, preflight
from semsws_driver.core.layout import Layout
from semsws_driver.core.run_config import RunConfig
from semsws_driver.runner import binding_policy_from, tools
from semsws_driver.runner.launchers import OpenMPILauncher, SlurmLauncher
from semsws_driver.runner.resources import Slot

SLOT = Slot(index=0, nodes=["n01"], cpu_ids=[0, 1], gpu_ids=[], env_overrides={})


def _rc(**kw) -> RunConfig:
    return RunConfig.from_dict({"binary": "/x", "scheduler": "local",
                                "launcher": "mpirun", **kw})


@pytest.mark.parametrize("block, says", [
    ({"shots_per_jobs": 4}, r"run.shots_per_jobs is not a key; did you mean shots_per_job\?"),
    ({"numa_awere": True}, "did you mean numa_aware"),
    ({"binding": {"extra_launcher_arg": {}}},
     r"run.binding.extra_launcher_arg is not a key; did you mean extra_launcher_args\?"),
    ({"binding": {"extra_launcher_args": {"mpiexc": ["-x"]}}}, "did you mean mpiexec"),
    # by launcher, not by scheduler
    ({"binding": {"extra_launcher_args": {"pbs": ["-x"]}}}, "extra_launcher_args.pbs is not"),
    ({"xyzzy": 1}, r"run.xyzzy is not a key \(keys: binary, scheduler"),
])
def test_an_unknown_key_is_refused_with_the_nearest(block, says):
    with pytest.raises(ValueError, match=says):
        _rc(**block)


@pytest.mark.parametrize("block, says", [
    ({"numa_aware": "false"}, "run.numa_aware must be true or false"),
    ({"numa_aware": 1}, "run.numa_aware must be true or false"),
    ({"ranks_per_shot": 2.5}, "run.ranks_per_shot must be a whole number"),
    ({"ranks_per_shot": True}, "run.ranks_per_shot must be a whole number"),
    ({"ranks_per_shot": "two"}, "run.ranks_per_shot must be a whole number"),
    ({"shots_per_job": "0"}, "run.shots_per_job must be >= 1"),
    ({"env": ["A=1"]}, "run.env must be a mapping"),
    ({"env": {"OMP_PROC_BIND": True}}, "run.env.OMP_PROC_BIND must be text.*quote"),
    ({"env": {"A": None}}, "run.env.A must be text"),
    ({"binding": []}, "run.binding must be a mapping"),
    ({"binding": {"rank_wrapper": "./w.sh"}}, "run.binding.rank_wrapper must be a list"),
    ({"binding": {"extra_launcher_args": {"mpirun": "--x"}}}, "mpirun must be a list"),
    ({"binding": {"extra_launcher_args": {"srun": ["a"], "slurm": ["b"]}}}, "keep srun"),
    ({"bind": "core"}, "run.bind must be one of cores|none"),
    ({"scheduler": "pjm", "launcher": None, "bind": "none"}, "bind: none has no effect"),
    ({"scheduler": "pjm", "launcher": "auto", "bind": "none"}, "bind: none has no effect"),
    ({"launcher": "pjm", "bind": "none"}, "bind: none has no effect"),
])
def test_a_value_of_another_kind_is_refused(block, says):
    with pytest.raises(ValueError, match=says):
        _rc(**block)


def test_what_is_written_plainly_is_read():
    rc = _rc(ranks_per_shot="4", shots_per_job=3, numa_aware=True, binding=None,
             env={"OMP_NUM_THREADS": 1, "F": 0.5, "S": "x"}, cpus_per_rank=None)
    # a number an environment variable filled in arrives as text
    assert (rc.ranks_per_shot, rc.shots_per_job, rc.cpus_per_rank) == (4, 3, 1)
    assert rc.numa_aware is True
    assert rc.env == {"OMP_NUM_THREADS": "1", "F": "0.5", "S": "x"}


@pytest.mark.parametrize("key", ["srun", "slurm"])
def test_srun_reads_its_arguments_under_either_name(tmp_path, key):
    rc = _rc(scheduler="slurm", launcher="srun",
             binding={"extra_launcher_args": {key: ["--hint=nomultithread"]}})
    cmd = SlurmLauncher().prefix(slot=SLOT, policy=binding_policy_from(rc),
                                 cpus_per_rank=1, workdir=tmp_path)
    assert "--hint=nomultithread" in cmd.argv


@pytest.mark.parametrize("name, key", [("local", "mpirun"), ("mpirun", "local"),
                                       ("mpirun", "mpirun"), ("local", "local")])
def test_the_open_mpi_launcher_is_one_by_either_name(tmp_path, name, key):
    rc = _rc(launcher=name, binding={"extra_launcher_args": {key: ["--tag-output"]}})
    cmd = OpenMPILauncher(name).prefix(slot=SLOT, policy=binding_policy_from(rc),
                                       cpus_per_rank=1, workdir=tmp_path)
    assert cmd.argv.count("--tag-output") == 1


def test_srun_honours_bind_none(tmp_path):
    def argv(**kw):
        rc = _rc(scheduler="slurm", launcher="srun", **kw)
        return SlurmLauncher().prefix(slot=SLOT, policy=binding_policy_from(rc),
                                      cpus_per_rank=1, workdir=tmp_path).argv
    assert "--cpu-bind=none" in argv(bind="none")
    assert not any("cpu-bind" in a for a in argv())


# ---------------------------------------------------------------------------
# run.env
# ---------------------------------------------------------------------------


def test_a_tool_is_started_in_the_runs_environment(tmp_path):
    rc = _rc(ranks_per_shot=2, env={"UCX_TLS": "self,sm", "SEM_TEST": "1 2"})
    cmd = tools.tool_prefix(rc, ranks=1, workdir=tmp_path)
    assert cmd.argv[:3] == ["env", "SEM_TEST=1 2", "UCX_TLS=self,sm"]
    assert cmd.env["UCX_TLS"] == "self,sm"
    assert tools.tool_prefix(_rc(ranks_per_shot=2), ranks=1,
                             workdir=tmp_path).argv == cmd.argv[3:]
    # what the prefix starts sees it, whoever starts the prefix
    said = subprocess.run([*cmd.argv[:3], "sh", "-c", "echo $SEM_TEST:$UCX_TLS"],
                          capture_output=True, text=True)
    assert said.stdout == "1 2:self,sm\n"


def test_the_preflights_are_started_in_the_runs_environment(tmp_path, monkeypatch):
    seen = []

    def fake(cmd, **kw):
        seen.append(kw["env"])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake)
    monkeypatch.setattr(preflight, "_write_preflight_yaml", lambda **k: tmp_path / "p.yaml")
    for name in ("semsws", "partition_mesh", "semsws_export_model"):
        (tmp_path / name).touch()
    rc = _rc(binary=str(tmp_path / "semsws"), ranks_per_shot=2, env={"A": "run", "B": "run"},
             binding={"extra_env": {"A": "extra", "C": "extra"}})
    L = Layout.at(tmp_path / "w")
    L.shared_model_dir.mkdir(parents=True)
    preflight.prepare_mesh({"mesh": {"type": "external", "file": "m"}}, rc, L)
    preflight.run_material_preflight(
        template={"material": {"type": "isotropic_acoustic", "format": "grid"}}, rc=rc,
        layout=L, inputs_h5=tmp_path / "x.h5")
    assert len(seen) == 2
    for env in seen:      # run.env over extra_env, as a shot's process has them
        assert (env["A"], env["B"], env["C"]) == ("run", "run", "extra")


def test_doctor_launches_in_the_runs_environment(tmp_path, monkeypatch, capsys):
    envs, cmds = [], []

    async def fake(argvs, env):
        cmds.extend(argvs)
        envs.append(env)
        return [(0, "") for _ in argvs]

    monkeypatch.setattr(doctor, "_launch_all", fake)
    rc = _rc(ranks_per_shot=1, env={"SEM_TEST": "7"})
    pool = doctor.report(rc, tmp_path)
    assert "SEM_TEST=7" in capsys.readouterr().out
    doctor.probe(rc, pool, tmp_path)
    doctor.bench(rc, pool, tmp_path)
    assert len(envs) >= 3 and all(e["SEM_TEST"] == "7" for e in envs)
