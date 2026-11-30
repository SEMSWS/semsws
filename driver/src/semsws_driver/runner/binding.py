# SPDX-License-Identifier: GPL-3.0-or-later
"""Static binding policy passed to launchers (extra launcher args, rank
wrapper, and per-rank env), translated from `RunConfig.binding`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BindingPolicy:
    extra_launcher_args: dict[str, list[str]] = field(default_factory=dict)
    rank_wrapper: Optional[list[str]] = None
    extra_env: dict[str, str] = field(default_factory=dict)
    #: `cores` (default): each rank pinned to its slot's CPUs by a rankfile.
    #: `none`: no pinning; the OS places the ranks (`run.bind: none`).
    bind: str = "cores"
    #: Open MPI's shared-memory BTL kept (`run.shared_memory_btl: true`).
    shared_memory_btl: bool = False

    def args_for(self, *launchers: str) -> list[str]:
        """The arguments given for the first of these names that has any:
        one launcher may go by several."""
        for name in launchers:
            if name in self.extra_launcher_args:
                return list(self.extra_launcher_args[name])
        return []

    def is_passthrough(self) -> bool:
        return (not self.extra_launcher_args
                and not self.rank_wrapper
                and not self.extra_env
                and self.bind == "cores"
                and not self.shared_memory_btl)
