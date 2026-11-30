# SPDX-License-Identifier: GPL-3.0-or-later
"""Intel MPI `mpiexec` launcher.

Inter-shot CPU isolation: per-slot `I_MPI_PIN_PROCESSOR_LIST` environment
variable carrying the slot's logical CPU ids. Intel MPI pins each rank
to one CPU in that list (round-robin).

Notes:
  * `MpiexecLauncher` here targets Intel MPI specifically. For MPICH the
    pinning syntax differs (`-bind-to user:...`) and is NOT auto-emitted;
    users on MPICH should write the equivalent into
    `run.binding.extra_launcher_args.mpiexec`.
  * For Fujitsu MPI on Fugaku/ES4, see `PjmLauncher` which uses
    `--vcoordfile` instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..binding import BindingPolicy
from ..resources import Slot
from .base import LaunchCommand, ShotFromPrefix, gpu_select, merge_env


@dataclass
class MpiexecLauncher(ShotFromPrefix):
    name: str = "mpiexec"

    def prefix(self, *, slot: Slot, policy: BindingPolicy, cpus_per_rank: int,
               workdir: Path) -> LaunchCommand:
        ranks_per_node = len(slot.cpu_ids) // max(1, cpus_per_rank)
        ntasks = ranks_per_node * len(slot.nodes)
        # A PBS site may set I_MPI_PIN_DOMAIN=auto, which outranks the
        # processor list below, and I_MPI_PERHOST, which -ppn outranks; and
        # `-hosts a,b -ppn 2` splits ranks over hosts where `-host a,b` does
        # not.
        # `bind: none` leaves pinning to Intel MPI and the site, as the other
        # launchers leave it to theirs.
        pin = policy.bind != "none"
        argv: list[str] = (["env", "-u", "I_MPI_PIN_DOMAIN"] if pin else []) + [
            "mpiexec",
            "-n", str(ntasks),
            "-ppn", str(ranks_per_node),
            "-hosts", ",".join(slot.nodes),
        ]
        argv += policy.args_for("mpiexec")

        env = merge_env(slot, policy)
        # Intel MPI pinning: drive each rank to one CPU on its node.
        if pin:
            env.setdefault(
                "I_MPI_PIN_PROCESSOR_LIST",
                ",".join(str(c) for c in slot.cpu_ids),
            )
        for k, v in sorted(env.items()):
            argv += ["-genv", k, v]
        argv += gpu_select(env)
        return LaunchCommand(argv=argv, env=env, scheduler="mpiexec")
