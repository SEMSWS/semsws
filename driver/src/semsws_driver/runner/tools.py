# SPDX-License-Identifier: GPL-3.0-or-later
"""The launch prefix for a solver tool (sum_kernels, smooth_kernel, ...).

A tool runs between shots, on a slot a shot of `ranks` ranks would get (the
first, unless several run at once), through the launcher the shots use: so it is started by the site's MPI
(Intel MPI's mpiexec, Open MPI's mpirun with a rankfile, srun, pjm) and shown
its own GPUs, with no second set of rules for how a tool is launched.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..core.run_config import RunConfig
from .factory import _resolve_allocation, binding_policy_from
from .launchers import launcher_for
from .launchers.base import LaunchCommand
from .resources import ResourcePool


def tool_prefixes(rc: RunConfig, *, ranks: int, workdir: Path,
                  device_kind: str | None = None) -> list[LaunchCommand]:
    """argv before `<tool> <args>`, for `ranks` ranks on `device_kind`
    (default: the run's), one per slot: as many as the run starts shots at
    once (`run.shots_per_job`), so tools that do not wait for each other can
    run like shots do. A rankfile, when the launcher writes one, goes under
    `workdir` (the first slot's) or `workdir/slot_<k>`."""
    device = device_kind or rc.device_kind
    gpus = ranks if device in ("cuda", "hip") else 0
    pool = ResourcePool(allocation=_resolve_allocation(rc), ranks_per_shot=ranks,
                        gpus_per_shot=gpus, cpus_per_rank=rc.cpus_per_rank,
                        device_kind=device, numa_aware=rc.numa_aware)
    launcher = launcher_for(rc.scheduler, rc.effective_launcher())
    policy = binding_policy_from(rc)
    out = []
    for k, slot in enumerate(pool.slots[:max(1, rc.shots_per_job)]):
        d = Path(workdir) / f"slot_{k}" if k else Path(workdir)
        d.mkdir(parents=True, exist_ok=True)
        cmd = launcher.prefix(slot=slot, policy=policy, cpus_per_rank=rc.cpus_per_rank,
                              workdir=d)
        # `run.env` in the launch itself: whoever starts a tool has the prefix
        # and nothing else, where a shot's runner sets its process's.
        own = ["env", *(f"{k}={v}" for k, v in sorted(rc.env.items()))] if rc.env else []
        out.append(replace(cmd, argv=own + cmd.argv, env={**cmd.env, **rc.env}))
    return out


def tool_prefix(rc: RunConfig, *, ranks: int, workdir: Path,
                device_kind: str | None = None) -> LaunchCommand:
    """`tool_prefixes`' first."""
    return tool_prefixes(rc, ranks=ranks, workdir=workdir, device_kind=device_kind)[0]
