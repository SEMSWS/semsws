# SPDX-License-Identifier: GPL-3.0-or-later
"""Top-level `run()` entry point for the semsws-driver."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from ..io.observation import is_placed, merge_shots, shot_ids as read_shot_ids
from ..runner import binding_policy_from, make_runner
from ..runner.base import ShotResult, ShotTask
from .layout import Layout
from .manifest import Manifest, ShotEntry, recorded_shots
from .preflight import (material_needs_export, prepare_mesh, run_material_preflight,
                        run_placement)
from .template import (
    extract_run_config, load_template, render_all_shots,
)

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    workdir: Path
    layout: Layout
    shot_outcomes: list[ShotResult] = field(default_factory=list)
    merged_path: Optional[Path] = None
    manifest_path: Optional[Path] = None


def _link_or_copy(src: Path, dst: Path) -> None:
    """Symlink the input HDF5 into <workdir>/inputs/, falling back to copy
    if the FS does not support symlinks (rare but possible)."""
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def mergeable_shots(
    layout: Layout,
    shot_ids: list[int],
    outcomes: Sequence[ShotResult | ShotEntry],
) -> tuple[list[int], list[Path], list[int]]:
    """Which shots may go into the merged bundle, each with its own id.

    Returns (ids, files, left_out) with `ids[i]` the shot `files[i]` came from.

    The pairing is the whole point. Filtering the files by `exists()` while
    truncating the ids with `shot_ids[:len(files)]` is only the same thing when
    the shots that produced nothing are the last ones. Lose shot 1 of
    [0, 1, 2, 3] and shot 2's traces are written under id 1 and shot 3's under
    id 2, `merge_shot_outputs` stamps `@shot_id` to match, and every reader
    afterwards joins those traces to another shot's sources and receivers. The
    file is internally consistent and carries no trace of the shift.

    A shot that exited non-zero is left out even when a file is there: a run
    that died part-way leaves a truncated HDF5 behind, and the merge cannot
    tell it from a complete one.
    """
    failed = {
        int(str(o.shot_id).split("_", 1)[-1])
        for o in outcomes
        if o.return_code != 0
    }
    ids: list[int] = []
    files: list[Path] = []
    left_out: list[int] = []
    for sid in shot_ids:
        path = layout.shot_seismograms(sid)
        if sid in failed or not path.exists():
            left_out.append(sid)
            continue
        ids.append(sid)
        files.append(path)
    return ids, files, left_out


def run(
    *,
    config: str | Path,
    inputs: str | Path,
    workdir: str | Path,
    merge: bool = False,
    only_shots: Optional[list[int]] = None,
    dry_run: bool = False,
    report_affinity: bool = False,
) -> RunResult:
    """End-to-end orchestration.

    Parameters
    ----------
    config
        Path to the user-authored YAML template.
    inputs
        Path to the v3.0 multi-shot HDF5 (sources + receivers + observed).
    workdir
        Output directory. Will be created (skeleton: inputs/, shots/, results/).
    merge
        When True, run `merge_shot_outputs` after all shots succeed and
        write `<workdir>/results/merged.h5`.
    only_shots
        Optional subset of shot ids to run. Defaults to all shots in the
        input HDF5.
    dry_run
        Generate per-shot YAMLs and the manifest skeleton but do not invoke
        Runner. Returns a RunResult with empty shot_outcomes.
    """
    cfg_path = Path(config).resolve()
    inputs_path = Path(inputs).resolve()
    L = Layout.at(workdir)
    L.make_skeleton()

    # 1. Load template + extract RunConfig.
    template = load_template(cfg_path)
    rc = extract_run_config(template)

    # 2. Place a copy of the template in <workdir>/config.yaml.
    shutil.copy2(cfg_path, L.config_copy_path)

    # The observation file sets each shot's window: a campaign states only dt.
    sim = template.get("simulation") or {}
    stated = [k for k in ("steps", "t0") if k in sim]
    if stated:
        raise ValueError(f"{cfg_path}: simulation.{'/'.join(stated)} -- the observation file "
                         f"{inputs_path} sets the window each shot computes; give only dt")

    # 3. Stage the input HDF5 under inputs/observations.h5.
    _link_or_copy(inputs_path, L.inputs_h5)

    # 4. Enumerate shot ids.
    shot_ids = read_shot_ids(L.inputs_h5)
    if only_shots is not None:
        wanted = set(int(s) for s in only_shots)
        unknown = wanted - set(shot_ids)
        if unknown:
            raise ValueError(
                f"only_shots references missing shot ids: {sorted(unknown)}"
            )
        shot_ids = [s for s in shot_ids if s in wanted]
    if not shot_ids:
        raise ValueError(f"{inputs_path}: no shots to run")

    # 5. Preflight.
    launcher = rc.effective_launcher()
    mesh_override = prepare_mesh(template, rc, L)
    # A description not yet placed is placed once, on the campaign's mesh,
    # for every shot (make_observation, beside the solver).
    if not is_placed(L.inputs_h5):
        placed = L.inputs_dir / "observations.placed.h5"
        log.info("Placing %s on the mesh (make_observation)", inputs_path)
        run_placement(template=template, rc=rc, layout=L, inputs_h5=L.inputs_h5,
                      out=placed, launcher=launcher, mesh_override=mesh_override)
        L.inputs_h5.unlink()
        _link_or_copy(placed, L.inputs_h5)

    material_override: Optional[dict] = None
    if material_needs_export(template.get("material", {})):
        log.info("Running material preflight (semsws_export_model)")
        material_override = run_material_preflight(
            template=template, rc=rc, layout=L,
            inputs_h5=L.inputs_h5, launcher=launcher, mesh_override=mesh_override,
        )

    # 6. Render per-shot YAMLs.
    render_all_shots(
        template=template,
        shot_ids=shot_ids,
        layout=L,
        inputs_h5=L.inputs_h5,
        mesh_override=mesh_override,
        material_override=material_override,
    )

    if dry_run:
        return RunResult(workdir=L.workdir, layout=L)

    # 7. Build tasks + submit.
    tasks: list[ShotTask] = []
    for sid in shot_ids:
        L.shot_dir(sid).mkdir(parents=True, exist_ok=True)
        tasks.append(ShotTask(
            shot_id=L.shot_key(sid),
            config_path=L.shot_config(sid),
            workdir=L.shot_dir(sid),
            extra_env=dict(rc.env),
        ))

    runner = make_runner(rc)
    binding = binding_policy_from(rc, report_affinity=report_affinity)
    if report_affinity:
        log.info("Affinity reporting enabled via %s", binding.rank_wrapper[-1])
    log.info("Submitting %d shots via %s/%s",
             len(tasks), rc.scheduler, launcher)
    outcomes = runner.submit(tasks, binding=binding)

    # 8. Optional merge.
    merged: Optional[Path] = None
    if merge:
        merge_ids, per_shot_files, left_out = mergeable_shots(
            L, shot_ids, list(outcomes))
        if left_out:
            log.warning(
                "merging %d of %d shots; %s produced no usable output and "
                "are absent from %s",
                len(merge_ids), len(shot_ids),
                ", ".join(str(s) for s in left_out), L.merged_path,
            )
        if per_shot_files:
            merged = merge_shots(
                sources=per_shot_files,
                output=L.merged_path,
                output_shot_ids=merge_ids,
            )

    # 9. Manifest. A shot this run did not run (`only_shots`) keeps its entry:
    # its output is still there, and so is how it ended.
    manifest = Manifest.begin(semsws_binary=rc.binary)
    manifest.shots += [e for sid, e in sorted(recorded_shots(L.manifest_path).items())
                       if sid not in shot_ids and L.shot_dir(sid).is_dir()]
    for outcome in outcomes:
        manifest.shots.append(ShotEntry(
            shot_id=outcome.shot_id.split("_", 1)[-1],
            started_at_utc=outcome.start_utc,
            elapsed_seconds=outcome.elapsed_seconds,
            return_code=outcome.return_code,
            launch_argv=list(outcome.extra.get("command", [])),
        ))
    manifest.finalize()
    manifest.write(L.manifest_path)

    return RunResult(
        workdir=L.workdir, layout=L,
        shot_outcomes=list(outcomes),
        merged_path=merged,
        manifest_path=L.manifest_path,
    )
