# SPDX-License-Identifier: GPL-3.0-or-later
"""Did every rank land where its slot says, and did slots that ran together
share nothing?

The input is what `scripts/report_affinity.sh` prints per rank, one `[AFF]`
line each; the expectation is the slot the launch was built from. Used by
`semsws-driver doctor --probe`, and by anyone reading a `run
--report-affinity` workdir.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from .resources import Slot

AFF = re.compile(
    r"\[AFF\]\s+host=(?P<host>\S+)\s+rank=(?P<rank>\S+)\s+local=(?P<local>\S+)\s+"
    r"pid=\S+\s+aff=(?P<aff>\S+)\s+psr=(?P<psr>\S+)(?:\s+gpu=(?P<gpu>\S+))?")


@dataclass(frozen=True)
class Rank:
    host: str
    rank: int
    cpus: frozenset[int]
    gpus: tuple[str, ...]
    #: as printed: the rank on its node, and the CPU it was on
    local: str = ""
    psr: str = ""


@dataclass
class Verdict:
    slot: int
    ranks: list[Rank]
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def cpu_set(spec: str) -> frozenset[int]:
    out: set[int] = set()
    for part in spec.split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def parse(text: str) -> list[Rank]:
    """The [AFF] lines of one launch. A rank the MPI did not number is -1."""
    out = []
    for m in AFF.finditer(text):
        gpu = m.group("gpu")
        out.append(Rank(host=m.group("host"),
                        rank=int(m.group("rank")) if m.group("rank").isdigit() else -1,
                        cpus=cpu_set(m.group("aff")),
                        gpus=tuple(g for g in (gpu or "").split(",") if g and g != "-"),
                        local=m.group("local"), psr=m.group("psr")))
    return out


def _same_host(reported: str, expected: str) -> bool:
    """mc036 and mc036.example: the short names agree."""
    return reported.split(".")[0] == expected.split(".")[0]


def check_slot(slot: Slot, ranks: list[Rank], *, ranks_expected: int,
               pinned: bool = True) -> Verdict:
    """One slot's launch against the slot. `pinned`: ranks must sit on one CPU
    each, every one of them the slot's, and none shared (bind: cores)."""
    v = Verdict(slot=slot.index, ranks=ranks)
    numbers = sorted(r.rank for r in ranks)
    if numbers != list(range(ranks_expected)):
        v.problems.append(f"ranks reported {len(ranks)} of {ranks_expected}"
                          + ("" if all(n >= 0 for n in numbers) else
                             " (some not numbered: the MPI's rank variable is unknown)"))
    per_host = Counter(r.host for r in ranks)
    strange = [h for h in per_host if not any(_same_host(h, n) for n in slot.nodes)]
    if strange:
        v.problems.append(f"ranks on hosts outside the slot: {strange} (slot: {slot.nodes})")
    if len(slot.nodes) > 1 and len(per_host) != len(slot.nodes):
        v.problems.append(f"spread over {dict(per_host)}, the slot spans {slot.nodes}")
    if pinned:
        loose = [r for r in ranks if len(r.cpus) != 1]
        if loose:
            r = loose[0]
            v.problems.append(f"{len(loose)} rank(s) not pinned to one CPU "
                              f"(rank {r.rank} on {r.host}: {sorted(r.cpus)[:8]})")
        outside = [r for r in ranks if not r.cpus <= set(slot.cpu_ids)]
        if outside:
            r = outside[0]
            v.problems.append(f"{len(outside)} rank(s) off the slot's CPUs "
                              f"(rank {r.rank} on {r.host}: {sorted(r.cpus)[:8]})")
        shared = [k for k, n in Counter((r.host, c) for r in ranks for c in r.cpus).items()
                  if n > 1 and all(len(x.cpus) == 1 for x in ranks)]
        if shared:
            v.problems.append(f"ranks of the slot share CPUs: {shared[:4]}")
    if slot.gpu_ids:
        # what a rank sees is the node's own name for the GPU (an index, or a
        # UUID where the site lists them), so the count is what is checked;
        # that no two slots share one is `overlaps`'s
        if not any(r.gpus for r in ranks):
            v.problems.append("no GPU visible to the ranks")
        wrong = [r for r in ranks if len(r.gpus) != len(slot.gpu_ids)]
        if wrong:
            r = wrong[0]
            v.problems.append(f"{len(wrong)} rank(s) see {len(r.gpus)} GPU(s), the slot "
                              f"holds {len(slot.gpu_ids)} a node (rank {r.rank}: {r.gpus})")
        if all(g.isdigit() for r in ranks for g in r.gpus):
            want = {str(g) for g in slot.gpu_ids}
            seen = {g for r in ranks for g in r.gpus}
            if seen and not seen <= want:
                v.problems.append(f"ranks see GPUs {sorted(seen)}, the slot holds {sorted(want)}")
    return v


def overlaps(verdicts: list[Verdict]) -> list[str]:
    """Slots that ran at the same time and share a (host, CPU) or (host, GPU)."""
    use = {v.slot: ({(r.host.split(".")[0], c) for r in v.ranks for c in r.cpus},
                    {(r.host.split(".")[0], g) for r in v.ranks for g in r.gpus})
           for v in verdicts}
    out = []
    keys = sorted(use)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            c, g = use[a][0] & use[b][0], use[a][1] & use[b][1]
            if c or g:
                out.append(f"slots {a} and {b} share CPUs {sorted(c)[:4]} GPUs {sorted(g)[:4]}")
    return out
