# SPDX-License-Identifier: GPL-3.0-or-later
"""Launcher Protocol and shared helpers. A Launcher maps a (Slot, BindingPolicy,
binary, config) tuple to the argv and env needed to spawn one shot.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

from ..binding import BindingPolicy
from ..resources import Slot


@dataclass(frozen=True)
class LaunchCommand:
    argv: list[str]
    env: dict[str, str]
    scheduler: str

    def pretty(self) -> str:
        env_str = " ".join(f"{k}={v}" for k, v in sorted(self.env.items()))
        if env_str:
            env_str = env_str + " \\\n   "
        return env_str + " ".join(self.argv)


class Launcher(Protocol):
    """How one MPI flavour starts ranks on a slot.

    `prefix` is everything before the program: the launcher, its placement
    (written under `workdir` when it needs a file) and the environment. A
    shot and a tool go through the same prefix, so they are placed, pinned
    and shown their GPUs the same way; `build` adds a shot's rank wrapper and
    `<binary> -config <config>`.
    """
    name: str

    def prefix(
        self,
        *,
        slot: Slot,
        policy: BindingPolicy,
        cpus_per_rank: int,
        workdir: Path,
    ) -> LaunchCommand: ...

    def build(
        self,
        *,
        slot: Slot,
        policy: BindingPolicy,
        binary: str,
        config_path: str,
        cpus_per_rank: int,
    ) -> LaunchCommand: ...


class ShotFromPrefix:
    """`build` for a launcher that defines `prefix`."""

    def build(self, *, slot: Slot, policy: BindingPolicy, binary: str,
              config_path: str, cpus_per_rank: int) -> LaunchCommand:
        head = self.prefix(slot=slot, policy=policy, cpus_per_rank=cpus_per_rank,
                           workdir=Path(config_path).parent)
        argv = list(head.argv) + list(policy.rank_wrapper or [])
        argv += [binary, "-config", config_path]
        return LaunchCommand(argv=argv, env=head.env, scheduler=head.scheduler)


GPU_SELECT = Path(__file__).resolve().parents[2] / "scripts" / "gpu_select.sh"


def gpu_select(env: dict[str, str]) -> list[str]:
    """The end of a prefix whose slot holds GPUs: a wrapper that picks them
    on each rank's own node (scripts/gpu_select.sh)."""
    return ["sh", str(GPU_SELECT)] if "SEMSWS_GPU_INDICES" in env else []


def merge_env(slot: Slot, policy: BindingPolicy) -> dict[str, str]:
    """Merge slot env_overrides (driver-set GPU isolation) with user extra_env.

    User extra_env takes precedence on conflict, except for *_VISIBLE_DEVICES
    which the driver always wins (safety: prevent GPU collisions).
    """
    env = dict(policy.extra_env)
    for k, v in slot.env_overrides.items():
        env[k] = v  # driver wins
    return env


def env_to_export_list(env: dict[str, str]) -> list[str]:
    """Render env as 'K=V' tokens, sorted for stable test snapshots."""
    return [f"{k}={v}" for k, v in sorted(env.items())]


def slot_ntasks(slot: Slot, cpus_per_rank: int) -> int:
    """Ranks a slot holds: one per `cpus_per_rank` CPUs on each of its nodes,
    the count `write_openmpi_rankfile` writes lines for."""
    K = max(1, cpus_per_rank)
    per_node = sum(1 for i in range(0, len(slot.cpu_ids), K) if slot.cpu_ids[i:i + K])
    return per_node * len(slot.nodes)


#: What a rankfile cannot share the launch with. A PBS site can export a
#: mapping policy for every Open MPI job (Miyabi: OMPI_MCA_rmaps_base_mapping_
#: policy=ppr:112:node:pe=1), and Open MPI then refuses a rankfile as a second
#: policy ("Conflicting directives for mapping policy ... New policy:
#: RANK_FILE"). The rankfile is the whole
#: placement, so the launch starts with `env -u` for each of these.
RANKFILE_CONFLICTS = (
    "OMPI_MCA_rmaps_base_mapping_policy",
    "OMPI_MCA_rmaps_base_schedule_policy",
    "PRTE_MCA_rmaps_default_mapping_policy",
)


def write_openmpi_rankfile(
    rankfile: Path, slot: Slot, cpus_per_rank: int,
) -> int:
    """Write an Open MPI rankfile for the slot. Returns total ntasks.

    Format (per Open MPI scheduling docs):
        rank <N>=<host> slot=<P>
        rank <N>=<host> slot=<P>-<Q>    # range for cpus_per_rank > 1

    The `slot=<P>` value is the OS-assigned logical CPU id (same as in
    /proc/cpuinfo). Multi-node slots produce one rank-line per (node,
    cpu) pair; ranks are numbered consecutively node-by-node.
    """
    rankfile.parent.mkdir(parents=True, exist_ok=True)
    K = max(1, cpus_per_rank)
    r = 0
    with rankfile.open("w") as f:
        for node in slot.nodes:
            for i in range(0, len(slot.cpu_ids), K):
                cpus = slot.cpu_ids[i:i + K]
                if not cpus:
                    continue
                if len(cpus) == 1:
                    spec = str(cpus[0])
                elif cpus == list(range(cpus[0], cpus[-1] + 1)):
                    spec = f"{cpus[0]}-{cpus[-1]}"
                else:
                    spec = ",".join(str(c) for c in cpus)
                f.write(f"rank {r}={node} slot={spec}\n")
                r += 1
    return r


def write_fujitsu_vcoordfile(
    vcoordfile: Path, slot: Slot, cpus_per_rank: int,
) -> int:
    """Write a Fujitsu MPI vcoordfile for the slot. Returns total ntasks.

    Format per the Fujitsu MPI User's Guide: one line per rank,
        (<node_index>,<core_index>)
    where node_index is 0-based within the allocation and core_index is
    the rank's preferred core on that node. Note: the exact format
    expected by Fugaku/ES4 Fujitsu MPI should be verified against
    `mpiexec --help` on the target system.
    """
    vcoordfile.parent.mkdir(parents=True, exist_ok=True)
    K = max(1, cpus_per_rank)
    r = 0
    with vcoordfile.open("w") as f:
        for node_idx, _ in enumerate(slot.nodes):
            for i in range(0, len(slot.cpu_ids), K):
                cpus = slot.cpu_ids[i:i + K]
                if not cpus:
                    continue
                # We pin to the first cpu of the rank's cpu group; multi-cpu
                # ranks rely on OMP_NUM_THREADS / fork from that anchor.
                f.write(f"({node_idx},{cpus[0]})\n")
                r += 1
    return r
