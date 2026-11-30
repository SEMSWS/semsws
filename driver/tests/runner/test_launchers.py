# SPDX-License-Identifier: GPL-3.0-or-later
"""Launcher command-construction snapshot tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from semsws_driver.runner.binding import BindingPolicy
from semsws_driver.runner.launchers import (
    MpiexecLauncher,
    OpenMPILauncher,
    PjmLauncher,
    SlurmLauncher,
    launcher_for,
)
from semsws_driver.runner.resources import Slot


def _mpirun(argv: str) -> str:
    """The command line from `mpirun` on: a rankfile launch starts with an
    `env -u` of the site mapping policies (RANKFILE_CONFLICTS)."""
    return argv[argv.index("mpirun "):]


@pytest.fixture
def slot():
    return Slot(
        index=0, nodes=["n01"],
        cpu_ids=[0, 1, 2, 3], gpu_ids=[0, 1],
        env_overrides={"ROCR_VISIBLE_DEVICES": "0,1"},
    )


@pytest.fixture
def policy():
    return BindingPolicy(
        extra_launcher_args={
            "slurm": ["--cpu-bind=cores", "--mem-bind=local"],
            "mpirun": [],
            "mpiexec": [],
            "pjm": [],
            "local": [],
        },
        rank_wrapper=["numactl", "--localalloc"],
        extra_env={"OMP_NUM_THREADS": "1", "OMP_PROC_BIND": "close"},
    )


def test_slurm_launcher(slot, policy):
    cmd = SlurmLauncher().build(
        slot=slot, policy=policy, binary="./semsws",
        config_path="/tmp/shot.yaml", cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    assert "srun --exact" in argv
    assert "--ntasks=4" in argv
    assert "--nodelist=n01" in argv
    assert "--cpu-bind=cores" in argv
    assert "--mem-bind=local" in argv
    assert "numactl --localalloc" in argv
    assert "./semsws -config /tmp/shot.yaml" in argv
    assert any(a.startswith("--export=ALL,") for a in cmd.argv)
    assert "ROCR_VISIBLE_DEVICES=0,1" in argv


def test_mpirun_launcher_writes_rankfile(slot, policy, tmp_path):
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    cmd = OpenMPILauncher("mpirun").build(
        slot=slot, policy=policy, binary="./semsws",
        config_path=str(cfg), cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    rankfile = tmp_path / "rankfile"
    assert rankfile.exists()
    body = rankfile.read_text().splitlines()
    assert body == [
        "rank 0=n01 slot=0",
        "rank 1=n01 slot=1",
        "rank 2=n01 slot=2",
        "rank 3=n01 slot=3",
    ]
    assert _mpirun(argv).startswith(
        f"mpirun -n 4 --use-hwthread-cpus --mca btl ^sm --rankfile {rankfile}")
    assert "-x OMP_NUM_THREADS=1" in argv
    assert "-x ROCR_VISIBLE_DEVICES=0,1" in argv
    assert f"numactl --localalloc ./semsws -config {cfg}" in argv


def test_shared_memory_btl_drops_the_sm_exclusion(slot, policy, tmp_path):
    """`run.shared_memory_btl: true` launches without `--mca btl ^sm`."""
    import dataclasses
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    keep = dataclasses.replace(policy, shared_memory_btl=True)
    argv = " ".join(OpenMPILauncher("local").build(
        slot=slot, policy=keep, binary="./semsws",
        config_path=str(cfg), cpus_per_rank=1).argv)
    assert "--mca btl ^sm" not in argv
    assert "--rankfile" in argv


def test_local_launcher_writes_rankfile(slot, policy, tmp_path):
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    cmd = OpenMPILauncher("local").build(
        slot=slot, policy=policy, binary="./semsws",
        config_path=str(cfg), cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    rankfile = tmp_path / "rankfile"
    assert rankfile.exists()
    assert _mpirun(argv).startswith(
        f"mpirun -n 4 --use-hwthread-cpus --mca btl ^sm --rankfile {rankfile}")
    # No --cpu-set, no --bind-to in our output.
    assert "--cpu-set" not in argv
    assert "--bind-to" not in argv


def test_mpiexec_launcher_intel_pin_env(slot, policy):
    cmd = MpiexecLauncher().build(
        slot=slot, policy=policy, binary="./semsws",
        config_path="/tmp/shot.yaml", cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    # A site's I_MPI_PIN_DOMAIN would outrank the processor list
    assert argv.startswith("env -u I_MPI_PIN_DOMAIN mpiexec -n 4 -ppn 4 -hosts n01")
    assert "-genv I_MPI_PIN_PROCESSOR_LIST 0,1,2,3" in argv
    assert "-genv OMP_NUM_THREADS 1" in argv


def test_pjm_launcher_writes_vcoordfile(slot, policy, tmp_path):
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    cmd = PjmLauncher().build(
        slot=slot, policy=policy, binary="./semsws",
        config_path=str(cfg), cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    vcoord = tmp_path / "vcoord.txt"
    assert vcoord.exists()
    body = vcoord.read_text().splitlines()
    assert body == [
        "(0,0)", "(0,1)", "(0,2)", "(0,3)",
    ]
    assert argv.startswith(f"mpiexec -n 4 --vcoordfile {vcoord}")
    assert f"./semsws -config {cfg}" in argv


def test_passthrough_policy_slurm(slot):
    policy = BindingPolicy()
    cmd = SlurmLauncher().build(
        slot=slot, policy=policy, binary="./semsws",
        config_path="/tmp/shot.yaml", cpus_per_rank=1,
    )
    argv = " ".join(cmd.argv)
    assert "--cpu-bind" not in argv
    assert "numactl" not in argv
    assert "ROCR_VISIBLE_DEVICES=0,1" in argv


def test_launcher_for_dispatch(monkeypatch):
    # what auto picks depends on the MPI on PATH; pin it
    from semsws_driver.runner import launchers
    monkeypatch.setattr(launchers, "detect_mpi", lambda *a, **k: "mpirun")
    assert isinstance(launcher_for("slurm"), SlurmLauncher)
    assert isinstance(launcher_for("pjm"), PjmLauncher)
    assert isinstance(launcher_for("local"), OpenMPILauncher)
    assert launcher_for("local").name == "local"
    # pbs and lsf follow the MPI on PATH (pinned to Open MPI above)
    assert isinstance(launcher_for("pbs", "mpirun"), OpenMPILauncher)
    assert isinstance(launcher_for("lsf", "mpiexec"), MpiexecLauncher)


def test_per_launcher_args_isolation(slot, tmp_path):
    """slurm-only flag should not leak into mpirun command."""
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    policy = BindingPolicy(extra_launcher_args={"slurm": ["--mem-bind=local"]})
    slurm_cmd = SlurmLauncher().build(slot=slot, policy=policy,
                                        binary="./s", config_path=str(cfg),
                                        cpus_per_rank=1)
    mpi_cmd = OpenMPILauncher("mpirun").build(slot=slot, policy=policy,
                                       binary="./s", config_path=str(cfg),
                                       cpus_per_rank=1)
    assert "--mem-bind=local" in " ".join(slurm_cmd.argv)
    assert "--mem-bind=local" not in " ".join(mpi_cmd.argv)


def test_multi_node_rankfile(tmp_path):
    """OpenMPI rankfile for a 2-node × 4-cpu/node slot (256-rank style).

    Demonstrates the multi-node generator output."""
    slot = Slot(
        index=0, nodes=["n1", "n2"],
        cpu_ids=[0, 1, 2, 3], gpu_ids=[],
    )
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    cmd = OpenMPILauncher("mpirun").build(
        slot=slot, policy=BindingPolicy(), binary="./s",
        config_path=str(cfg), cpus_per_rank=1,
    )
    body = (tmp_path / "rankfile").read_text().splitlines()
    assert body == [
        "rank 0=n1 slot=0",
        "rank 1=n1 slot=1",
        "rank 2=n1 slot=2",
        "rank 3=n1 slot=3",
        "rank 4=n2 slot=0",
        "rank 5=n2 slot=1",
        "rank 6=n2 slot=2",
        "rank 7=n2 slot=3",
    ]
    assert _mpirun(" ".join(cmd.argv)).startswith(
        "mpirun -n 8 --use-hwthread-cpus --mca btl ^sm --rankfile ")


def test_multi_node_vcoordfile(tmp_path):
    slot = Slot(
        index=0, nodes=["n1", "n2", "n3"],
        cpu_ids=[0, 1, 2, 3], gpu_ids=[],
    )
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    PjmLauncher().build(
        slot=slot, policy=BindingPolicy(), binary="./s",
        config_path=str(cfg), cpus_per_rank=1,
    )
    body = (tmp_path / "vcoord.txt").read_text().splitlines()
    assert body == [
        "(0,0)", "(0,1)", "(0,2)", "(0,3)",
        "(1,0)", "(1,1)", "(1,2)", "(1,3)",
        "(2,0)", "(2,1)", "(2,2)", "(2,3)",
    ]


def test_cpus_per_rank_4_writes_range(tmp_path):
    """cpus_per_rank=4 → each rank gets a 4-cpu range in rankfile."""
    slot = Slot(
        index=0, nodes=["n1"],
        cpu_ids=[0, 1, 2, 3, 4, 5, 6, 7], gpu_ids=[],
    )
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    OpenMPILauncher("mpirun").build(
        slot=slot, policy=BindingPolicy(), binary="./s",
        config_path=str(cfg), cpus_per_rank=4,
    )
    body = (tmp_path / "rankfile").read_text().splitlines()
    assert body == [
        "rank 0=n1 slot=0-3",
        "rank 1=n1 slot=4-7",
    ]


@pytest.mark.parametrize("launcher", [OpenMPILauncher("local"), OpenMPILauncher("mpirun")])
def test_bind_none_leaves_placement_to_the_os(slot, policy, tmp_path, launcher):
    """`run.bind: none`: no rankfile, `--bind-to none`, the same rank count."""
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    policy.bind = "none"
    cmd = launcher.build(slot=slot, policy=policy, binary="./semsws",
                         config_path=str(cfg), cpus_per_rank=1)
    argv = " ".join(cmd.argv)
    assert not (tmp_path / "rankfile").exists()
    assert "--rankfile" not in argv
    assert "--bind-to none" in argv
    assert argv.startswith("mpirun -n 4 ")


def test_a_rankfile_launch_drops_the_site_mapping_policy(slot, policy, tmp_path):
    """A PBS site may export OMPI_MCA_rmaps_base_mapping_policy for every job,
    and Open MPI 4.1 refuses a rankfile next to it. The rankfile is the whole
    placement, so the launch starts with `env -u` of the inherited policy --
    and leaves it when there is no rankfile."""
    from semsws_driver.runner.launchers.base import RANKFILE_CONFLICTS

    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    for name in ("local", "mpirun"):
        cmd = OpenMPILauncher(name).build(slot=slot, policy=policy, binary="./semsws",
                                          config_path=str(cfg), cpus_per_rank=1)
        assert "--rankfile" in cmd.argv
        head = cmd.argv[:cmd.argv.index("mpirun")]
        assert head[0] == "env"
        assert [head[k] for k in range(2, len(head), 2)] == list(RANKFILE_CONFLICTS)
        free = OpenMPILauncher(name).build(slot=slot, policy=BindingPolicy(bind="none"),
                                           binary="./semsws", config_path=str(cfg),
                                           cpus_per_rank=1)
        assert free.argv[0] == "mpirun"


def test_env_u_really_removes_the_variable(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setenv("OMPI_MCA_rmaps_base_mapping_policy", "ppr:112:node:pe=1")
    out = subprocess.run(["env", "-u", "OMPI_MCA_rmaps_base_mapping_policy", "sh", "-c",
                          "echo ${OMPI_MCA_rmaps_base_mapping_policy:-gone}"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "gone"


def test_a_tool_goes_through_the_shots_launcher(tmp_path, monkeypatch):
    """sum_kernels and the rest start like a shot: the run's launcher, a
    rankfile on the first slot, and on a GPU run its own GPUs."""
    from semsws_driver.core.run_config import RunConfig
    from semsws_driver.runner import factory, launchers
    from semsws_driver.runner.resources import Allocation
    from semsws_driver.runner.tools import tool_prefix

    monkeypatch.setattr(launchers, "detect_mpi", lambda *a, **k: "mpirun")
    monkeypatch.setattr(factory, "_resolve_allocation", lambda rc: Allocation(
        scheduler="local", nodes=["h0"], cpus_per_node=8, gpus_per_node=4,
        ranks_per_node=8))
    import semsws_driver.runner.tools as tools_mod
    monkeypatch.setattr(tools_mod, "_resolve_allocation", factory._resolve_allocation)

    rc = RunConfig.from_dict({"binary": "/x", "scheduler": "local", "device_kind": "cuda"})
    cmd = tool_prefix(rc, ranks=2, workdir=tmp_path / "t")
    argv = " ".join(cmd.argv)
    assert "mpirun -n 2" in argv and f"--rankfile {tmp_path / 't' / 'rankfile'}" in argv
    assert "-x SEMSWS_GPU_INDICES=0,1" in argv and argv.endswith("gpu_select.sh")
    cpu = tool_prefix(rc, ranks=2, workdir=tmp_path / "c", device_kind="cpu")
    assert "VISIBLE_DEVICES" not in " ".join(cpu.argv)

    monkeypatch.setattr(launchers, "detect_mpi", lambda *a, **k: "mpiexec")
    intel = tool_prefix(RunConfig.from_dict({"binary": "/x", "scheduler": "pbs"}),
                        ranks=4, workdir=tmp_path / "i")
    assert intel.argv[3:6] == ["mpiexec", "-n", "4"]


def test_the_ranks_environment_joins_a_site_env_list(slot, policy, tmp_path, monkeypatch):
    """A site's modules may set OMPI_MCA_mca_base_env_list, and Open MPI 4
    refuses -x next to it. The variables go in the list instead; without one,
    -x."""
    cfg = tmp_path / "shot.yaml"
    cfg.write_text("")
    monkeypatch.delenv("OMPI_MCA_mca_base_env_list", raising=False)
    plain = OpenMPILauncher("mpirun").build(slot=slot, policy=policy, binary="./s",
                                            config_path=str(cfg), cpus_per_rank=1)
    assert "-x" in plain.argv and "mca_base_env_list" not in plain.argv

    monkeypatch.setenv("OMPI_MCA_mca_base_env_list", "LD_LIBRARY_PATH;PATH")
    site = OpenMPILauncher("mpirun").build(slot=slot, policy=policy, binary="./s",
                                           config_path=str(cfg), cpus_per_rank=1)
    assert "-x" not in site.argv
    i = site.argv.index("mca_base_env_list")
    assert site.argv[i - 1] == "--mca"
    listed = site.argv[i + 1].split(";")
    assert listed[:2] == ["LD_LIBRARY_PATH", "PATH"]
    assert "ROCR_VISIBLE_DEVICES=0,1" in listed and "OMP_NUM_THREADS=1" in listed


def test_mpiexec_with_bind_none_leaves_the_pinning_alone(slot):
    cmd = MpiexecLauncher().build(slot=slot, policy=BindingPolicy(bind="none"),
                                  binary="./s", config_path="/tmp/shot.yaml",
                                  cpus_per_rank=1)
    assert cmd.argv[0] == "mpiexec"
    assert "I_MPI_PIN_PROCESSOR_LIST" not in " ".join(cmd.argv)



def test_gpu_select_picks_the_node_s_own_gpus(tmp_path, monkeypatch):
    """A site that lists the job's GPUs (by UUID, per node) gets its
    own entries at the slot's positions; a site that lists nothing gets the
    positions as device indices."""
    import subprocess
    from semsws_driver.runner.launchers.base import GPU_SELECT

    def run(env):
        e = {"PATH": "/usr/bin:/bin", **env}
        return subprocess.run(["sh", str(GPU_SELECT), "sh", "-c", "echo $CUDA_VISIBLE_DEVICES"],
                              env=e, capture_output=True, text=True)

    r = run({"SEMSWS_GPU_INDICES": "1", "SEMSWS_GPU_VAR": "CUDA_VISIBLE_DEVICES",
             "CUDA_VISIBLE_DEVICES": "GPU-aaa,GPU-bbb"})
    assert r.stdout.strip() == "GPU-bbb"
    r = run({"SEMSWS_GPU_INDICES": "0,1", "SEMSWS_GPU_VAR": "CUDA_VISIBLE_DEVICES"})
    assert r.stdout.strip() == "0,1"
    r = run({"SEMSWS_GPU_INDICES": "2", "SEMSWS_GPU_VAR": "CUDA_VISIBLE_DEVICES",
             "CUDA_VISIBLE_DEVICES": "GPU-aaa"})
    assert r.returncode != 0 and "only 1 GPU" in r.stderr
