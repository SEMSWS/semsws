# SPDX-License-Identifier: GPL-3.0-or-later
"""Which shot a merged trace belongs to.

`run(merge=True)` filtered the per-shot files by whether they existed and then
took the ids by truncating the shot list to the same length. Those are the same
list only when the shots that produced nothing are the last ones. Lose one in
the middle and every surviving file after it is written under the previous
shot's id, `merge_shot_outputs` stamps `@shot_id` to agree, and the bundle is
internally consistent and wrong: every reader afterwards joins those traces to
another shot's sources and receivers.

`run(merge=True)` was exercised nowhere in the suite.
"""

from __future__ import annotations

from pathlib import Path

from semsws_driver.core.layout import Layout
from semsws_driver.core.run import mergeable_shots
from semsws_driver.runner.base import ShotResult


def _outcome(sid: int, rc: int = 0) -> ShotResult:
    key = f"shot_{sid:04d}"
    return ShotResult(
        shot_id=key,
        return_code=rc,
        start_utc="2026-08-18T00:00:00Z",
        elapsed_seconds=1.0,
        workdir=Path(key),
        stdout_log=Path(key) / "stdout.log",
        stderr_log=Path(key) / "stderr.log",
        config_path=Path(key) / "config.yaml",
    )


def _layout(tmp_path: Path) -> Layout:
    return Layout.at(tmp_path)


def _write_output(layout: Layout, sid: int) -> Path:
    p = layout.shot_seismograms(sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x89HDF\r\n\x1a\n")
    return p


def test_a_gap_in_the_middle_does_not_shift_the_ids(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    for sid in (0, 2, 3):
        _write_output(layout, sid)
    outcomes = [_outcome(0), _outcome(1, rc=139), _outcome(2), _outcome(3)]

    ids, files, left_out = mergeable_shots(layout, [0, 1, 2, 3], outcomes)

    assert ids == [0, 2, 3]
    assert left_out == [1]
    assert [f.parent.name for f in files] == [
        layout.shot_key(s) for s in (0, 2, 3)
    ]


def test_a_shot_that_exited_non_zero_is_left_out_even_with_a_file(
    tmp_path: Path,
) -> None:
    """A run that died part-way leaves a truncated HDF5 that looks complete."""
    layout = _layout(tmp_path)
    for sid in (0, 1):
        _write_output(layout, sid)
    outcomes = [_outcome(0), _outcome(1, rc=1)]

    ids, files, left_out = mergeable_shots(layout, [0, 1], outcomes)

    assert ids == [0]
    assert len(files) == 1
    assert left_out == [1]


def test_a_healthy_run_merges_every_shot(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    for sid in (0, 1, 2):
        _write_output(layout, sid)
    outcomes = [_outcome(s) for s in (0, 1, 2)]

    ids, files, left_out = mergeable_shots(layout, [0, 1, 2], outcomes)

    assert ids == [0, 1, 2]
    assert len(files) == 3
    assert left_out == []


def test_losing_the_last_shot_still_works(tmp_path: Path) -> None:
    """The one arrangement truncation got right; it must keep working."""
    layout = _layout(tmp_path)
    for sid in (0, 1):
        _write_output(layout, sid)
    outcomes = [_outcome(0), _outcome(1), _outcome(2, rc=1)]

    ids, _files, left_out = mergeable_shots(layout, [0, 1, 2], outcomes)

    assert ids == [0, 1]
    assert left_out == [2]


def test_nothing_usable_leaves_nothing_to_merge(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    outcomes = [_outcome(0, rc=1), _outcome(1, rc=1)]

    ids, files, left_out = mergeable_shots(layout, [0, 1], outcomes)

    assert ids == []
    assert files == []
    assert left_out == [0, 1]
