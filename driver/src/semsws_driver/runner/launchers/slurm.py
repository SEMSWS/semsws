# SPDX-License-Identifier: GPL-3.0-or-later
"""SLURM launcher: srun --exact for source-parallel within an allocation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..binding import BindingPolicy
from ..resources import Slot
from .base import LaunchCommand, ShotFromPrefix, gpu_select, env_to_export_list, merge_env


@dataclass
class SlurmLauncher(ShotFromPrefix):
    name: str = "slurm"

    def prefix(self, *, slot: Slot, policy: BindingPolicy, cpus_per_rank: int,
               workdir: Path) -> LaunchCommand:
        ranks_per_node = len(slot.cpu_ids) // max(1, cpus_per_rank)
        ntasks = ranks_per_node * len(slot.nodes)
        argv: list[str] = [
            "srun",
            "--exact",
            "--unbuffered",
            f"--nodes={len(slot.nodes)}",
            f"--ntasks={ntasks}",
            f"--cpus-per-task={cpus_per_rank}",
            f"--nodelist={','.join(slot.nodes)}",
        ]
        if policy.bind == "none":
            argv.append("--cpu-bind=none")
        # User-supplied launcher args
        argv += policy.args_for("srun", "slurm")

        env = merge_env(slot, policy)
        if env:
            export_tokens = env_to_export_list(env)
            argv.append("--export=ALL," + ",".join(export_tokens))
        argv += gpu_select(env)
        return LaunchCommand(argv=argv, env=env, scheduler="slurm")
