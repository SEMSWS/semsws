# SPDX-License-Identifier: GPL-3.0-or-later
"""The placement check doctor --probe relies on."""

from __future__ import annotations

from semsws_driver.runner.placement import check_slot, overlaps, parse
from semsws_driver.runner.resources import Slot


def _aff(host, rank, aff, gpu="-"):
    return f"[AFF] host={host} rank={rank} local={rank} pid=1 aff={aff} psr=0 gpu={gpu}\n"


SLOT = Slot(index=0, nodes=["n1"], cpu_ids=[4, 5, 6, 7], gpu_ids=[])


def test_a_correct_launch_passes():
    text = "".join(_aff("n1", r, 4 + r) for r in range(4))
    v = check_slot(SLOT, parse(text), ranks_expected=4)
    assert v.ok, v.problems


def test_what_miyabi_c_showed_fails():
    """I_MPI_PIN_DOMAIN=auto: domains of four cores, cut from core 0."""
    text = "".join(_aff("n1", r, f"{4 * r}-{4 * r + 3}") for r in range(4))
    v = check_slot(SLOT, parse(text), ranks_expected=4)
    assert any("not pinned to one CPU" in p for p in v.problems)
    assert any("off the slot's CPUs" in p for p in v.problems)


def test_missing_and_unnumbered_ranks_fail():
    v = check_slot(SLOT, parse(_aff("n1", "?", 4) + _aff("n1", 1, 5)), ranks_expected=4)
    assert any("ranks reported 2 of 4" in p for p in v.problems)


def test_a_two_node_slot_must_use_both_nodes():
    slot = Slot(index=0, nodes=["n1", "n2"], cpu_ids=[0, 1], gpu_ids=[])
    one_host = "".join(_aff("n1", r, r % 2) for r in range(4))
    v = check_slot(slot, parse(one_host), ranks_expected=4)
    assert any("spread over" in p for p in v.problems)
    both = _aff("n1", 0, 0) + _aff("n1", 1, 1) + _aff("n2.example", 2, 0) + _aff("n2.example", 3, 1)
    assert check_slot(slot, parse(both), ranks_expected=4).ok


def test_gpus_and_overlap_between_slots():
    a = Slot(index=0, nodes=["g1"], cpu_ids=[0], gpu_ids=[0])
    b = Slot(index=1, nodes=["g1"], cpu_ids=[1], gpu_ids=[1])
    va = check_slot(a, parse(_aff("g1", 0, 0, "0")), ranks_expected=1)
    vb = check_slot(b, parse(_aff("g1", 0, 1, "0")), ranks_expected=1)
    assert va.ok
    assert any("see GPUs ['0']" in p for p in vb.problems)
    assert any("share" in m and "'0'" in m for m in overlaps([va, vb]))
    none = check_slot(a, parse(_aff("g1", 0, 0)), ranks_expected=1)
    assert any("no GPU visible" in p for p in none.problems)


def test_bind_none_does_not_ask_for_pinning():
    text = "".join(_aff("n1", r, "4-7") for r in range(4))
    assert check_slot(SLOT, parse(text), ranks_expected=4, pinned=False).ok
