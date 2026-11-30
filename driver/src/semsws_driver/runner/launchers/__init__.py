# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import functools
import re
import shutil
import subprocess

from .base import Launcher, LaunchCommand
from .mpiexec import MpiexecLauncher
from .openmpi import OpenMPILauncher
from .pjm import PjmLauncher
from .slurm import SlurmLauncher

#: What `run.launcher` names, and `extra_launcher_args` is keyed by. `local` and
#: `mpirun` are one Open MPI launcher.
_BY_LAUNCHER = {
    "mpirun": lambda: OpenMPILauncher("mpirun"),
    "local": lambda: OpenMPILauncher("local"),
    "mpiexec": MpiexecLauncher,
    "srun": SlurmLauncher,
    "pjm": PjmLauncher,
}

LAUNCHERS = ("auto", *_BY_LAUNCHER)


@functools.lru_cache(maxsize=None)
def detect_mpi(mpirun: str = "mpirun") -> str:
    """Which launcher the `mpirun` on PATH is: "mpirun" for Open MPI,
    "mpiexec" for Intel MPI. A site whose MPI the config did not name gets
    the right flags instead of Open MPI's."""
    exe = shutil.which(mpirun)
    if exe is None:
        return "mpirun"
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "mpirun"
    text = out.stdout + out.stderr
    if re.search(r"Intel\(R\) MPI|Intel MPI", text):
        return "mpiexec"
    return "mpirun"


def resolve_launcher(scheduler: str, launcher: str | None) -> str:
    """`run.launcher` as a concrete name. `auto` (and nothing) follows the
    scheduler where it has its own launcher, and otherwise the MPI found on
    PATH."""
    if launcher and launcher != "auto":
        return launcher
    if scheduler == "slurm":
        return "srun"
    if scheduler == "pjm":
        return "pjm"
    if scheduler == "local":
        return "local" if detect_mpi() == "mpirun" else "mpiexec"
    return detect_mpi()


def launcher_for(scheduler: str, launcher: str = "") -> Launcher:
    """The launcher to build a shot's or a tool's command with."""
    name = resolve_launcher(scheduler, launcher or None)
    if name not in _BY_LAUNCHER:
        raise ValueError(
            f"unknown launcher {name!r}; expected one of {', '.join(LAUNCHERS)}")
    return _BY_LAUNCHER[name]()


__all__ = [
    "Launcher",
    "LaunchCommand",
    "LAUNCHERS",
    "SlurmLauncher",
    "OpenMPILauncher",
    "MpiexecLauncher",
    "PjmLauncher",
    "detect_mpi",
    "launcher_for",
    "resolve_launcher",
]
