# SPDX-License-Identifier: GPL-3.0-or-later
"""`run:` section of the user YAML, parsed into a typed RunConfig dataclass.

The driver reads `run:`, builds a Runner from it, and strips the `run:` key
from the per-shot YAML before passing it to SEMSWS C++.
"""

from __future__ import annotations

import difflib
import os
import shutil
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, Optional, Sequence, Union, get_args

Scheduler = Literal["local", "slurm", "pjm", "pbs", "lsf", "manual"]
Launcher = Literal["auto", "local", "mpirun", "mpiexec", "srun", "pjm"]
DeviceKind = Literal["cpu", "cuda", "hip"]

# Free-form value accepted for `run.nodes`. Resolved by
# `_resolve_nodes` in runner.resources at allocation time.
NodesSpec = Union[list[str], str, None]


@dataclass
class BindingBlock:
    """`run.binding:` sub-section."""
    #: By launcher (`local`, `mpirun`, `mpiexec`, `srun`, `pjm`), not by
    #: scheduler: a config may carry several sites', and the run's is read.
    extra_launcher_args: dict[str, list[str]] = field(default_factory=dict)
    rank_wrapper: Optional[list[str]] = None
    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class RunConfig:
    binary: Path
    scheduler: Scheduler = "local"
    launcher: Optional[Launcher] = None
    ranks_per_shot: int = 1
    cpus_per_rank: int = 1
    device_kind: DeviceKind = "cpu"
    shots_per_job: int = 1
    numa_aware: bool = False
    #: `cores` pins every rank to its slot's CPUs (rankfile, the default);
    #: `none` leaves placement to the OS -- for several drivers sharing one
    #: host without their own CPU ranges, at the cost of the isolation. Under
    #: srun it is `--cpu-bind=none`; pjm has no such launch and refuses it.
    bind: str = "cores"
    #: Open MPI only. False (default) launches with `--mca btl ^sm`: shared
    #: memory off, which avoids an Open MPI bug when many mpiruns start on one
    #: node at once (see launchers/openmpi.py) at the price of intra-node TCP.
    #: True keeps shared memory, for one launch per node.
    shared_memory_btl: bool = False
    binding: BindingBlock = field(default_factory=BindingBlock)
    #: The environment every launch is started in: shots, tools, preflights.
    env: dict[str, str] = field(default_factory=dict)
    # Allocation overrides — work uniformly across all schedulers.
    # Honored by `detect_allocation` when set; otherwise the scheduler's
    # native env vars are used. `manual` scheduler requires them.
    nodes: NodesSpec = None             # list | path | "nid[1-4]" | "a,b,c"
    ranks_per_node: Optional[int] = None
    cpus_per_node: Optional[int] = None

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        """The block as written: a key that is none, and a value of another
        type, is refused, since either would leave its setting at the default
        without a word."""
        block = _Block("run", d, [f.name for f in fields(cls)])
        if d.get("binary") is None:
            raise ValueError("run.binary is required")
        scheduler = block.one_of("scheduler", get_args(Scheduler)) or "local"
        launcher = block.one_of("launcher", get_args(Launcher))
        bind = block.one_of("bind", ("cores", "none")) or "cores"
        if bind == "none" and "pjm" == (scheduler if launcher in (None, "auto")
                                         else launcher):
            raise ValueError("run.bind: none has no effect under the pjm launcher, whose "
                             "vcoordfile is the placement; leave it out")

        nodes = block.get("nodes")
        if isinstance(nodes, list):
            # Dedupe (preserve order). Symmetric with _resolve_nodes for
            # string inputs — every node source ends up unique by the
            # time the runner sees it.
            nodes = list(dict.fromkeys(str(x) for x in nodes))
        elif nodes is not None and not isinstance(nodes, str):
            raise ValueError(
                "run.nodes must be a list, a string (path / compressed "
                "nodelist / comma list), or omitted"
            )
        ranks_per_node = block.count("ranks_per_node")
        cpus_per_node = block.count("cpus_per_node")
        if scheduler == "manual" and None in (nodes, ranks_per_node, cpus_per_node):
            raise ValueError(
                "run.scheduler=manual requires run.nodes, run.ranks_per_node, "
                "and run.cpus_per_node to be set"
            )

        b = _Block("run.binding", block.mapping("binding"),
                   [f.name for f in fields(BindingBlock)])
        return cls(
            binary=_resolve_binary(d["binary"]),
            scheduler=scheduler,
            launcher=launcher,
            ranks_per_shot=block.count("ranks_per_shot") or 1,
            cpus_per_rank=block.count("cpus_per_rank") or 1,
            device_kind=block.one_of("device_kind", get_args(DeviceKind)) or "cpu",
            shots_per_job=block.count("shots_per_job") or 1,
            numa_aware=block.switch("numa_aware"),
            bind=bind,
            shared_memory_btl=block.switch("shared_memory_btl"),
            binding=BindingBlock(
                extra_launcher_args=_launcher_args(b),
                rank_wrapper=b.strings("rank_wrapper"),
                extra_env=b.environment("extra_env"),
            ),
            env=block.environment("env"),
            nodes=nodes,
            ranks_per_node=ranks_per_node,
            cpus_per_node=cpus_per_node,
        )

    def launch_env(self) -> dict[str, str]:
        """The environment a launcher is started in: this process's, with
        `run.env` over it."""
        return {**os.environ, **self.env}

    def effective_launcher(self) -> Launcher:
        """`run.launcher` as a concrete name. Left out or `auto`, it follows
        the scheduler where that has its own launcher (srun, pjm) and
        otherwise the MPI on PATH: Open MPI's `mpirun`, Intel MPI's
        `mpiexec`."""
        from ..runner.launchers import resolve_launcher
        return resolve_launcher(self.scheduler, self.launcher)  # type: ignore[return-value]


class _Block:
    """A mapping of the config, read by key and type."""

    def __init__(self, name: str, d: object, keys: Sequence[str]) -> None:
        if not isinstance(d, dict):
            raise ValueError(f"{name} must be a mapping, got {d!r}")
        self.name, self.d = name, d
        for k in d:
            if k not in keys:
                raise ValueError(unknown_key(f"{name}.{k}", str(k), keys))

    def get(self, key: str):
        return self.d.get(key)

    def _wrong(self, key: str, must: str) -> ValueError:
        return ValueError(f"{self.name}.{key} must be {must}, got {self.get(key)!r}")

    def one_of(self, key: str, words: Sequence[str]) -> Optional[str]:
        v = self.get(key)
        if v is not None and v not in words:
            raise self._wrong(key, f"one of {'|'.join(words)}")
        return v

    def count(self, key: str) -> Optional[int]:
        """A whole number of at least 1, or one written as text: what an
        environment variable in the config leaves."""
        v = self.get(key)
        if isinstance(v, str) and v.strip().isdecimal():
            v = int(v)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int):
            raise self._wrong(key, "a whole number")
        if v < 1:
            raise self._wrong(key, ">= 1")
        return v

    def switch(self, key: str) -> bool:
        v = self.get(key)
        if v is None:
            return False
        if not isinstance(v, bool):
            raise self._wrong(key, "true or false")
        return v

    def mapping(self, key: str) -> dict:
        v = self.get(key)
        if v is not None and not isinstance(v, dict):
            raise self._wrong(key, "a mapping")
        return v or {}

    def strings(self, key: str) -> Optional[list[str]]:
        v = self.get(key)
        if v is None:
            return None
        if not isinstance(v, list) or any(isinstance(x, (bool, list, dict)) or x is None
                                          for x in v):
            raise self._wrong(key, "a list of words")
        return [str(x) for x in v]

    def environment(self, key: str) -> dict[str, str]:
        """Variables by name. A YAML true would reach the program as `True`."""
        out = {}
        for k, v in self.mapping(key).items():
            if isinstance(v, bool) or not isinstance(v, (str, int, float)):
                raise ValueError(f"{self.name}.{key}.{k} must be text or a number "
                                 f"(quote it), got {v!r}")
            out[str(k)] = str(v)
        return out


def unknown_key(name: str, key: str, keys: Sequence[str]) -> str:
    near = difflib.get_close_matches(key, keys, n=1, cutoff=0.5)
    return (f"{name} is not a key"
            + (f"; did you mean {near[0]}?" if near else "")
            + f" (keys: {', '.join(keys)})")


def _launcher_args(binding: _Block) -> dict[str, list[str]]:
    """`binding.extra_launcher_args`, by launcher. `slurm` is another name of
    `srun`, the only one it had here."""
    from ..runner.launchers import LAUNCHERS
    names = [n for n in LAUNCHERS if n != "auto"] + ["slurm"]
    block = _Block("run.binding.extra_launcher_args",
                   binding.mapping("extra_launcher_args"), names)
    if {"slurm", "srun"} <= set(block.d):
        raise ValueError("run.binding.extra_launcher_args: slurm and srun are one "
                         "launcher and both are given; keep srun")
    return {k: block.strings(k) or [] for k in block.d}


def _resolve_binary(raw: object) -> Path:
    """Resolve `run.binary` to an absolute Path.

    Priority:
      1. $SEMSWS_BIN env var (always wins; handy for self-compiled trees)
      2. absolute path → used as-is (expanding `~`),
      3. relative path with separators → resolved against CWD,
      4. bare command name (e.g. `semsws`) → resolved via `$PATH`
         (handy with `spack load semsws` / module systems).

    Bare names that are not on PATH raise FileNotFoundError so config
    typos surface immediately instead of leaking into ToolPaths discovery.
    """
    env = os.environ.get("SEMSWS_BIN")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"$SEMSWS_BIN={env} is not a file")
        return p

    s = str(raw)
    if not s:
        raise ValueError("run.binary must be a non-empty string")
    p = Path(s).expanduser()
    has_sep = ("/" in s) or ("\\" in s)
    if has_sep:
        return p if p.is_absolute() else p.resolve()
    found = shutil.which(s)
    if found is None:
        raise FileNotFoundError(
            f"run.binary={s!r} is a bare command not found on $PATH; "
            f"either load it (e.g. `spack load semsws`), set $SEMSWS_BIN, "
            f"or write an absolute / relative path in the config"
        )
    return Path(found)
