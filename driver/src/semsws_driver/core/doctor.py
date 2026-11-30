# SPDX-License-Identifier: GPL-3.0-or-later
"""`semsws-driver doctor`: what a run would do on this machine, and whether it
does it.

Run inside a job (or on a workstation) with the run's own YAML:

* by default it only reports -- the allocation the scheduler gave, the
  launcher `auto` chose and the MPI behind it, the site's environment that
  bears on placement, the slots the run would cut, and the exact command a
  shot and a tool would start with. Nothing is launched.
* `--probe` launches every slot at once with the affinity wrapper instead of
  the solver and checks each rank's host, CPU and GPU against its slot, and
  that no two slots share a CPU or a GPU.
* `--bench` runs a built-in model, sized to the ranks, on one slot alone and
  on every concurrent slot at once, and reads the solver's own time per step
  (set-up excluded) from each run's summary.

A new site starts with one job that runs `doctor --probe --bench`; its output
says whether to look at the MPI, the scheduler or the run's numbers.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Callable

import yaml

from ..runner.factory import _resolve_allocation, binding_policy_from
from ..runner.launchers import detect_mpi, launcher_for
from ..runner.placement import check_slot, overlaps, parse
from ..runner.resources import ResourcePool
from ..runner.tools import tool_prefix
from .run_config import RunConfig

#: Environment that decides where ranks land, printed as found.
SITE_ENV = ("OMPI_MCA_", "PRTE_MCA_", "I_MPI_", "SLURM_CPU_BIND", "SLURM_JOB_NUM_NODES",
            "PBS_NUM_PPN", "PBS_NODEFILE", "PJM_", "OMP_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")


def _wrapper() -> Path:
    return Path(__file__).resolve().parents[1] / "scripts" / "report_affinity.sh"


def _pool(rc: RunConfig) -> ResourcePool:
    gpus = rc.ranks_per_shot if rc.device_kind in ("cuda", "hip") else 0
    return ResourcePool(allocation=_resolve_allocation(rc), ranks_per_shot=rc.ranks_per_shot,
                        gpus_per_shot=gpus, cpus_per_rank=rc.cpus_per_rank,
                        device_kind=rc.device_kind, numa_aware=rc.numa_aware)


def report(rc: RunConfig, workdir: Path, say: Callable[[str], None] = print) -> ResourcePool:
    alloc = _resolve_allocation(rc)
    say(f"scheduler   {alloc.scheduler}   nodes {alloc.n_nodes}: {', '.join(alloc.nodes[:8])}"
        f"{' ...' if alloc.n_nodes > 8 else ''}")
    say(f"per node    {alloc.cpus_per_node} CPUs, {alloc.gpus_per_node} GPUs, "
        f"ranks_per_node {alloc.ranks_per_node}")
    launcher = rc.effective_launcher()
    mpirun = shutil.which("mpirun") or "(none on PATH)"
    say(f"launcher    {launcher} (run.launcher: {rc.launcher or 'auto'}; "
        f"mpirun {mpirun} looks like {'Intel MPI' if detect_mpi() == 'mpiexec' else 'Open MPI'})")
    found = sorted((k, v) for k, v in os.environ.items() if k.startswith(SITE_ENV))
    say("site env    " + ("none that bears on placement" if not found else ""))
    for k, v in found:
        say(f"            {k}={v}")
    if rc.env:
        say("run.env     " + " ".join(f"{k}={v}" for k, v in sorted(rc.env.items())))
    pool = _pool(rc)
    say(f"slots       {pool.n_slots}, each {rc.ranks_per_shot} rank(s)"
        f"{', one GPU each' if rc.device_kind != 'cpu' else ''}; "
        f"{min(rc.shots_per_job, pool.n_slots)} shot(s) at a time (shots_per_job "
        f"{rc.shots_per_job})")
    for s in pool.slots[:6]:
        say(f"  slot {s.index}: nodes {s.nodes} cpus {_span(s.cpu_ids)} gpus {s.gpu_ids or '-'}")
    if pool.n_slots > 6:
        say(f"  ... {pool.n_slots - 6} more")
    workdir.mkdir(parents=True, exist_ok=True)
    shot = launcher_for(rc.scheduler, launcher).build(
        slot=pool.slots[0], policy=binding_policy_from(rc), binary=str(rc.binary),
        config_path=str(workdir / "shot0.yaml"), cpus_per_rank=rc.cpus_per_rank)
    say("shot 0      " + " ".join(shot.argv))
    tool = tool_prefix(rc, ranks=rc.ranks_per_shot, workdir=workdir / "tool")
    say("a tool      " + " ".join(tool.argv) + " <tool> <args>")
    return pool


def _span(ids: list[int]) -> str:
    if not ids:
        return "-"
    if ids == list(range(ids[0], ids[-1] + 1)):
        return f"{ids[0]}-{ids[-1]}" if len(ids) > 1 else str(ids[0])
    return ",".join(map(str, ids[:8])) + (" ..." if len(ids) > 8 else "")


async def _launch_all(cmds: list[list[str]], env: dict[str, str]) -> list[tuple[int, str]]:
    async def one(argv):
        p = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env)
        out, _ = await p.communicate()
        return p.returncode, out.decode(errors="replace")
    return list(await asyncio.gather(*(one(a) for a in cmds)))


def probe(rc: RunConfig, pool: ResourcePool, workdir: Path,
          say: Callable[[str], None] = print) -> bool:
    """Every slot at once, the affinity wrapper as the program."""
    launcher = launcher_for(rc.scheduler, rc.effective_launcher())
    policy = binding_policy_from(rc)
    slots = pool.slots[:max(1, min(rc.shots_per_job, pool.n_slots))]
    cmds, envs = [], rc.launch_env()
    for s in slots:
        head = launcher.prefix(slot=s, policy=policy, cpus_per_rank=rc.cpus_per_rank,
                               workdir=workdir / f"probe_slot{s.index}")
        cmds.append(list(head.argv) + ["bash", str(_wrapper())])
    outs = [o for _, o in asyncio.run(_launch_all(cmds, envs))]
    verdicts = [check_slot(s, parse(o), ranks_expected=rc.ranks_per_shot,
                           pinned=rc.bind != "none") for s, o in zip(slots, outs)]
    ok = True
    for s, v, o in zip(slots, verdicts, outs):
        hosts = sorted({r.host for r in v.ranks})
        say(f"probe slot {s.index}: {len(v.ranks)} rank(s) on {hosts} "
            f"{'PASS' if v.ok else 'FAIL'}")
        for p in v.problems:
            say(f"    {p}")
        if not v.ranks:
            say("    launch output: " + o.strip()[-600:])
        ok &= v.ok
    for msg in overlaps(verdicts):
        say(f"probe FAIL {msg}")
        ok = False
    tool = tool_prefix(rc, ranks=rc.ranks_per_shot, workdir=workdir / "probe_tool")
    out = asyncio.run(_launch_all([list(tool.argv) + ["bash", str(_wrapper())]], envs))[0][1]
    tv = check_slot(pool.slots[0], parse(out), ranks_expected=rc.ranks_per_shot,
                    pinned=rc.bind != "none")
    say(f"probe tool: {len(tv.ranks)} rank(s) {'PASS' if tv.ok else 'FAIL'}")
    for p in tv.problems:
        say(f"    {p}")
    ok &= tv.ok
    say("PROBE PASS" if ok else "PROBE FAIL")
    return ok


def _bench_yaml(rc: RunConfig, out: Path, steps: int, elements: int) -> dict:
    size = 50.0 * elements
    return {
        "name": "doctor bench",
        "simulation": {"dimension": 3, "order": 4, "mode": "forward", "steps": steps,
                       "dt": 2.5e-4, "directory": str(out), "log_interval": 100000},
        "mesh": {"type": "internal", "origin": [0.0] * 3, "size": [size] * 3,
                 "elements": [elements] * 3, "max_freq": 20.0, "ppw": 5.0},
        "material": {"type": "isotropic_acoustic", "format": "constant",
                     "vp": 1500.0, "rho": 1000.0},
        "device": {"type": rc.device_kind}, "boundary": {},
        "sources": {"list": [{"type": "pressure", "location": [size / 2] * 3,
                              "wavelet": {"type": "ricker", "frequency": 10.0,
                                          "delay": 0.1, "amplitude": 1.0}}]},
        "receivers": {"type": ["PS"], "output": {"formats": ["ascii"], "filename": "seis"},
                      "list": [{"name": "R1", "location": [size / 4, size / 2, size / 2]}]},
    }


#: Elements a rank gets in the bench model: enough that a step is a few ms
#: of work, not launch latency, at any rank count. A GPU needs far more.
BENCH_ELEMENTS_PER_RANK = {"cpu": 2000, "cuda": 64000, "hip": 64000}


def _time_per_step(summary: Path) -> float | None:
    """The solver's own seconds per step, from its summary (set-up excluded)."""
    import re
    if not summary.is_file():
        return None
    m = re.search(r"Time/step:\s+([0-9.eE+-]+)\s*ms", summary.read_text(errors="replace"))
    return float(m.group(1)) * 1e-3 if m else None


def bench(rc: RunConfig, pool: ResourcePool, workdir: Path, *, steps: int = 300,
          say: Callable[[str], None] = print) -> list[tuple[str, float]]:
    """The solver's seconds per step on one slot alone and on every concurrent
    slot at once; the ratio is what the shots cost each other."""
    launcher = launcher_for(rc.scheduler, rc.effective_launcher())
    policy = binding_policy_from(rc)
    concurrent = pool.slots[:max(1, min(rc.shots_per_job, pool.n_slots))]
    elements = max(16, round((BENCH_ELEMENTS_PER_RANK[rc.device_kind]
                                * rc.ranks_per_shot) ** (1 / 3)))
    rows = []
    for label, slots in (("one slot", pool.slots[:1]),
                         (f"{len(concurrent)} slots at once", concurrent)):
        cmds, summaries = [], []
        for s in slots:
            d = workdir / f"bench_{len(slots)}_slot{s.index}"
            d.mkdir(parents=True, exist_ok=True)
            cfg = d / "config.yaml"
            cfg.write_text(yaml.safe_dump(_bench_yaml(rc, d / "out", steps, elements),
                                          sort_keys=False))
            summaries.append(d / "out" / "summary.txt")
            cmds.append(launcher.build(slot=s, policy=policy, binary=str(rc.binary),
                                       config_path=str(cfg),
                                       cpus_per_rank=rc.cpus_per_rank).argv)
        outs = asyncio.run(_launch_all(cmds, rc.launch_env()))
        bad = [o for code, o in outs if code != 0]
        if bad:
            say(f"bench {label}: a run failed:\n{bad[0][-1500:]}")
            return rows
        per = [t for t in (_time_per_step(p) for p in summaries) if t is not None]
        if not per:
            say(f"bench {label}: no Time/step in {summaries[0]}")
            return rows
        mean = sum(per) / len(per)
        rows.append((label, mean))
        say(f"bench {label}: {mean * 1e3:.2f} ms/step"
            + (f" (slowest slot {max(per) * 1e3:.2f})" if len(per) > 1 else "")
            + f"  [{elements}^3 elements, order 4, {rc.ranks_per_shot} rank(s) per slot]")
    if len(rows) == 2 and rows[0][1] > 0:
        say(f"bench slowdown with {len(concurrent)} slots at once: "
            f"{rows[1][1] / rows[0][1]:.2f}x (1.00 = no contention)")
    return rows


def doctor(config: Path, workdir: Path, *, do_probe: bool, do_bench: bool,
           say: Callable[[str], None] = print) -> int:
    doc = yaml.safe_load(Path(config).read_text())
    if "run" not in doc:
        raise ValueError(f"{config}: no `run:` section")
    rc = RunConfig.from_dict(doc["run"])
    workdir = Path(workdir)
    pool = report(rc, workdir, say)
    ok = True
    if do_probe:
        ok &= probe(rc, pool, workdir, say)
    if do_bench:
        bench(rc, pool, workdir, say=say)
    return 0 if ok else 1
