# SPDX-License-Identifier: GPL-3.0-or-later
"""Open MPI launcher: `mpirun` with a per-shot rankfile.

`run.launcher: mpirun` and `run.launcher: local` (a laptop with no scheduler)
are both this; they were two copies of it. Per-shot rankfile pinning keeps
concurrent shots on one node off each other's cores.

`--cpu-set` and `--bind-to <X>` are intentionally NOT used because of
OpenMPI issue #12884 (concurrent mpirun invocations with `--cpu-set`
overlap each other's CPUs). Rankfile makes each rank's CPU explicit so
no auto-binding happens.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..binding import BindingPolicy
from ..resources import Slot
from .base import (RANKFILE_CONFLICTS, LaunchCommand, ShotFromPrefix, gpu_select, merge_env,
                   slot_ntasks, write_openmpi_rankfile)


@dataclass
class OpenMPILauncher(ShotFromPrefix):
    #: The name `run.launcher` gave it ("mpirun" or "local"); it is also the key
    #: `run.binding.extra_launcher_args` is read under.
    name: str = "mpirun"

    def prefix(self, *, slot: Slot, policy: BindingPolicy, cpus_per_rank: int,
               workdir: Path) -> LaunchCommand:
        head: list[str] = []
        if policy.bind == "none":
            ntasks = slot_ntasks(slot, cpus_per_rank)
            placement = ["--bind-to", "none"]
        else:
            rankfile = Path(workdir) / "rankfile"
            ntasks = write_openmpi_rankfile(rankfile, slot, cpus_per_rank)
            placement = ["--rankfile", str(rankfile)]
            head = ["env"] + [a for k in RANKFILE_CONFLICTS for a in ("-u", k)]
        argv: list[str] = head + [
            "mpirun",
            "-n", str(ntasks),
            # --use-hwthread-cpus makes mpirun interpret slot numbers in the
            # rankfile as logical CPU ids (matching /proc/cpuinfo and
            # slot.cpu_ids), not physical cores.
            "--use-hwthread-cpus",
            # 共有メモリ BTL を外す。1 ノードで多数の mpirun を同時に起動する
            # 使い方は OpenMPI の未解決バグを踏む（issue #7642。vader/sm の
            # poll_handle_frag が不正ポインタを掴んで segfault、まれにハング）。
            # 実測（この機で 10 万試行、同時 9 ジョブ、MPI_Init+Allreduce だけの
            # 13 行のプログラム）:
            #   既定                  異常 11 件（うちハング 1）
            #   --mca btl ^sm         異常  0 件
            # 実害も出ている: 1 ショットが SetupFromConfig で 2 時間 52 分空回りし、
            # 同じ試行の別ショットが SIGSEGV で落ちて、FWI が 3 時間止まった。
            # 代償はランク間通信が TCP に落ちること。1 ショット 2 ランクで通信量が
            # 少ないので影響は小さい。1 ノード 1 起動なら run.shared_memory_btl:
            # true で共有メモリを残せる。
            *([] if policy.shared_memory_btl else ["--mca", "btl", "^sm"]),
            *placement,
        ]
        argv += policy.args_for(self.name, "mpirun", "local")

        env = merge_env(slot, policy)
        argv += forward_env(env)
        argv += gpu_select(env)
        return LaunchCommand(argv=argv, env=env, scheduler=self.name)


def forward_env(env: dict[str, str]) -> list[str]:
    """How the variables reach every rank. `-x K=V`, unless the site already
    lists variables in OMPI_MCA_mca_base_env_list (some sites' modules set
    "LD_LIBRARY_PATH;PATH"): Open MPI 4 refuses -x next to that list ("does
    not support mixing these two methods"), so the variables join the list,
    which the command line then carries in full."""
    if not env:
        return []
    site = os.environ.get("OMPI_MCA_mca_base_env_list", "")
    if not site:
        return [a for k, v in sorted(env.items()) for a in ("-x", f"{k}={v}")]
    entries = [e for e in site.split(";") if e]
    entries += [f"{k}={v}" for k, v in sorted(env.items())]
    return ["--mca", "mca_base_env_list", ";".join(entries)]
